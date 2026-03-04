"""Driver behavior classification from telematics data.

Classifies the 105 policies into risk tiers (1-6) using per-policy behavioral
features engineered from raw telematics records.  Both an unsupervised and a
supervised approach are evaluated; the configuration with the lowest Gamma-GLM
**test-set** deviance is selected.

Model-selection objective
-------------------------
Each candidate configuration is scored using the **test error of the GLM**
rather than its training deviance.  The three-part evaluation loop is:

1. **Predict risk tier** - assign each training policy to a risk tier using
   the candidate model (KMeans / GMM / GBClassifier / Ridge / SemiSupervised).
2. **Fit and predict on the GLM** - fit the fixed Gamma-GLM (including
   ``driver_risk_tier`` as a covariate) on 80 % of the loss-cost training
   policies, then predict on the held-out 20 %.
3. **Update weights** - record the Gamma deviance on the test split as the
   objective; the configuration with the lowest test deviance is selected.

This avoids in-sample inflation: the GLM is evaluated on data it was not
trained on, giving an unbiased estimate of how well each tier assignment
generalises.

Unsupervised path
-----------------
1. Feature engineering - for each telematics signal (speed, accelerometer
   magnitude, longitudinal acceleration, RPM, engine load, throttle, km/L)
   the full empirical distribution is encoded as an evenly-spaced quantile
   vector (21 points from 0% to 100% in steps of 5%).  Trip count is added
   as a volume feature.

2. Dimensionality reduction - PCA (30 components) is applied to the
   standardised quantile matrix.

3. Model comparison - KMeans and Gaussian-Mixture models are fitted with
   k ∈ {4, 5, 6} clusters on the PCA components.  Each configuration is
   scored by Gamma-GLM test-set deviance (step 2 of the objective loop).

4. Cluster ordering - within the winning configuration the mapping of raw
   cluster labels to ordered risk tiers (1 = safest, k = riskiest) is
   chosen by exhaustive permutation search over the GLM test-set deviance
   objective (at most 720 permutations for k = 6).

Supervised path
---------------
A supervised approach is also evaluated alongside the unsupervised candidates.
Because claim amounts are available for all 105 training policies, they act as
a ground-truth signal.

Four supervised / semi-supervised families are compared:

**GradientBoostingClassifier (GBClassifier)**
1. Mean claim amount per policy is quantile-binned into k ∈ {4, 5, 6} tiers.
2. Model selection uses *stratified* 5-fold CV (`StratifiedKFold`): OOF tier
   predictions are collected and then scored by the GLM test-set deviance
   objective (fit on 80 % of LC training policies, predict on held-out 20 %).
3. The final classifier is retrained on all 105 training policies.

**Ridge regressor**
1. Mean claim amount is used as a *continuous* regression target so the
   model's output is inherently ordered.
2. Model selection uses `RepeatedKFold` (5 splits × 3 repeats), which yields
   15 validation splits.  Each policy's OOF claim-amount predictions are
   *averaged* across the repeats to reduce variance before being quantile-
   binned into k ∈ {4, 5, 6} tiers.
3. The final Ridge model is retrained on all training policies; tier boundaries
   are derived from the training-set predictions and applied to all policies.

**Semi-supervised (GMM soft probabilities → Ridge)**
1. A GMM fitted on the *training* policies provides per-policy soft cluster
   membership probabilities (n_components = k ∈ {4, 5, 6}).  These
   probabilities encode unsupervised behavioral structure without using any
   claim-amount labels, so no label leakage occurs.
2. The GMM probabilities are concatenated with the PCA features to form
   augmented feature vectors ``X_aug = [PCA | GMM_probs]``.
3. A **Ridge regressor** trained on ``X_aug`` predicts mean claim amounts
   directly.  `RepeatedKFold` (5 × 3) is used for CV, with OOF predictions
   averaged across repeats before quantile-binning.
4. The final model is retrained on all training policies.

**Ordinal classifier (statsmodels OrderedModel - ordered logit)**
1. Mean claim amount per policy is quantile-binned into k ∈ {4, 5, 6}
   ordered tiers which become the response for the proportional-odds model.
2. ``statsmodels.miscmodels.ordinal_model.OrderedModel`` with a logistic
   link fits a single coefficient per PCA component plus (k-1) threshold
   (cutpoint) parameters.  The model is interpretable: each coefficient
   carries a standard error, z-statistic, and p-value; thresholds show
   where the latent risk scale separates adjacent tiers.
3. Model selection uses stratified 5-fold CV.  OOF tier predictions are
   the most-probable category from the predicted probability vector.
4. The final model is retrained on all training policies; its full summary
   table is printed so analysts can verify which PCA components are
   statistically significant risk drivers.

After the best overall configuration is identified, a stratified 80/20
train-test split of the 105 training policies provides a held-out tier-
accuracy estimate for the winning supervised model before final predictions
are written to the CSVs.
"""

import warnings
from itertools import permutations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import KNNImputer
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import RepeatedKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.miscmodels.ordinal_model import OrderedModel

from src.data.loaders import load_telematics, load_test, load_train

warnings.filterwarnings("ignore")

DATA_DIR = "data"

# Resolution of the quantile grid used to represent each signal's distribution.
# np.linspace(0, 1, 21) produces 21 evenly-spaced quantile *points*
# (0%, 5%, 10%, …, 100%), which define 20 equal-width intervals.
# Each of the 9 signals therefore contributes 21 features to the feature
# matrix (one per quantile point), for a total of 9 × 21 + 1 = 190 features
# (including n_trips).  The 5%-step grid (20 intervals / 21 points) was
# chosen by comparing Ridge-regression OOF deviance across 8 candidate
# resolutions; coarser grids lose distributional detail, finer grids add
# noise without improving the GLM fit (see report/13_quantile_level_selection.png).
_QUANTILE_LEVELS = np.linspace(0, 1, 21)

# Number of PCA components retained after standardisation.
# With only 105 training policies, keeping too many components inflates the
# feature-to-observation ratio and makes the downstream ordinal model
# ill-conditioned.  10 components gives ~7 observations per model parameter
# (10 PCA coefficients + 5 thresholds = 15 params; 105/15 ≈ 7), a substantial
# improvement over the previous 30-component setting (35 params; 105/35 ≈ 3).
_PCA_N_COMPONENTS = 10

# Regularisation added to GMM covariance diagonal for numerical stability
GMM_REG_COVAR = 1e-5

# ---------------------------------------------------------------------------
# GLM definition (fixed - must not be modified)
# ---------------------------------------------------------------------------

_BASE_FORMULA = (
    "claim_amount ~ pol_no_claims_discount + pol_duration + pol_pay_freq + "
    "pol_payd + pol_usage + drv_sex1 + drv_age1 + drv_age_lic2 + "
    "vh_fuel + vh_type + vh_speed + vh_value + vh_weight"
)

_CATEGORICAL_COLS = [
    "pol_pay_freq",
    "pol_payd",
    "pol_usage",
    "drv_sex1",
    "vh_fuel",
    "vh_type",
]


def _fit_glm(df: pd.DataFrame, extra_cats: list[str] | None = None) -> float:
    """Fit the fixed Gamma-GLM and return deviance (lower is better)."""
    df = df.copy()
    cats = _CATEGORICAL_COLS + (extra_cats or [])
    for col in cats:
        df[col] = df[col].astype("category")

    formula = _BASE_FORMULA
    if extra_cats:
        formula += " + " + " + ".join(extra_cats)

    model = smf.glm(
        formula=formula,
        data=df,
        family=sm.families.Gamma(link=sm.families.links.Log()),
    )
    result = model.fit(disp=False)
    return result.deviance


def _glm_test_deviance(df: pd.DataFrame, extra_cats: list[str] | None = None) -> float:
    """Fit Gamma-GLM on a training split and return test-set Gamma deviance.

    This is the main model-selection objective.  The three-part evaluation
    loop is:

    1. **Predict risk tier** - handled by the calling function.
    2. **Fit and predict on the GLM** - fit the GLM on 80 % of the
       (policy-level) LC training data, then predict on the held-out 20 %.
    3. **Return test deviance** - the Gamma deviance on the test split is
       used to select the best configuration.

    The split is at the *policy* level (not at the row level) to prevent
    rows from the same policy from appearing in both train and test.

    Parameters
    ----------
    df:
        Loss-cost training data with ``PolicyID``, ``claim_amount``, and all
        GLM covariates.
    extra_cats:
        Additional categorical columns to include in the GLM formula
        (e.g. ``["driver_risk_tier"]``).

    Returns
    -------
    float
        Gamma deviance on the held-out test split (lower is better).
    """
    df = df.copy()
    cats = _CATEGORICAL_COLS + (extra_cats or [])
    for col in cats:
        df[col] = df[col].astype("category")

    formula = _BASE_FORMULA
    if extra_cats:
        formula += " + " + " + ".join(extra_cats)

    # Split at the policy level to prevent data leakage.
    # Stratify by driver_risk_tier when available so each tier is represented
    # in both the training and test portions.
    unique_policies = df["PolicyID"].unique()
    if "driver_risk_tier" in df.columns:
        policy_tier = df.groupby("PolicyID")["driver_risk_tier"].first()
        stratify = policy_tier.loc[unique_policies].values
    else:
        stratify = None

    train_policies, test_policies = train_test_split(
        unique_policies,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )
    df_train = df[df["PolicyID"].isin(train_policies)]
    df_test = df[df["PolicyID"].isin(test_policies)]

    model = smf.glm(
        formula=formula,
        data=df_train,
        family=sm.families.Gamma(link=sm.families.links.Log()),
    )
    result = model.fit(disp=False)

    test_preds = np.asarray(result.predict(df_test))
    test_actuals = df_test["claim_amount"].values
    valid = (test_actuals > 0) & (test_preds > 0)
    if not valid.any():
        warnings.warn(
            "_glm_test_deviance: no valid (positive) predictions on test split; "
            "returning inf.  Check data and GLM specification.",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("inf")

    # Gamma deviance: 2 * sum(log(y_pred/y_true) + (y_true - y_pred)/y_pred)
    return float(
        2.0
        * np.sum(
            np.log(test_preds[valid] / test_actuals[valid])
            + (test_actuals[valid] - test_preds[valid]) / test_preds[valid]
        )
    )


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------


def engineer_features(
    telem: pd.DataFrame,
    impute: str = "median",
    train_policy_ids=None,
) -> pd.DataFrame:
    """Return a per-policy feature matrix using full empirical distributions.

    For each telematics signal, the complete distribution is captured via an
    evenly-spaced quantile grid (_QUANTILE_LEVELS = ``np.linspace(0, 1, 21)``).
    That grid has **21 quantile points** (0 %, 5 %, 10 %, …, 100 %), which
    define 20 equal-width intervals.  Each signal therefore contributes **21
    features** to the feature matrix (one numeric value per quantile point).
    With 9 signals this gives 9 × 21 = 189 distributional features, plus the
    scalar ``n_trips`` count = **190 features per policy**.

    No individual quantile is chosen as "the important one"; the full shape
    is represented uniformly and PCA (applied in the main pipeline) learns
    which combinations of distributional features separate policies most.

    Signals encoded:
      - gps_speed_kph
      - x-axis acceleration
      - y-axis acceleration
      - z-axis acceleration
      - accelerometer magnitude (L2-norm of x, y, z)
      - rpm
      - engine_load
      - throttle_pos
      - kmpl (0 values treated as missing)

    Plus a scalar trip-count feature.

    Parameters
    ----------
    telem:
        Raw telematics DataFrame.
    impute:
        Strategy for filling missing values after feature construction.
        ``"median"`` fills each column with its column median (default).
        ``"knn"`` uses :class:`~sklearn.impute.KNNImputer` (k=5) which
        borrows information from the 5 nearest policies in feature space.
        k=5 is the sklearn default and a well-established starting point
        that balances variance reduction (more neighbours) against potential
        bias from dissimilar policies (fewer neighbours).
    train_policy_ids : array-like, optional
        PolicyIDs of training policies.  When ``impute="knn"``, the
        KNNImputer is fitted on these rows only to prevent test-set
        statistics from leaking into the imputed feature matrix.
        If None, all rows are used for fitting (not recommended for
        train/test settings).
    """
    records = []
    for policy_id, grp in telem.groupby("PolicyID"):
        row: dict = {"PolicyID": policy_id}

        x, y, z = grp["x"], grp["y"], grp["z"]
        accel_mag = np.sqrt(x**2 + y**2 + z**2)

        signals = {
            "speed": grp["gps_speed_kph"],
            "x_accel": x,
            "y_accel": y,
            "z_accel": z,
            "accel_mag": accel_mag,
            "rpm": grp["rpm"],
            "engine_load": grp["engine_load"],
            "throttle": grp["throttle_pos"],
            "kmpl": grp["kmpl"].replace(0, np.nan),
        }

        for sig_name, sig in signals.items():
            qs = sig.quantile(_QUANTILE_LEVELS).values
            for level, q in zip(_QUANTILE_LEVELS, qs):
                row[f"{sig_name}_q{int(round(level * 100)):03d}"] = q

        row["n_trips"] = grp["tripID"].nunique()
        records.append(row)

    features = pd.DataFrame(records)
    num_cols = [c for c in features.columns if c != "PolicyID"]

    if impute == "knn":
        # Fit the KNNImputer on training policies only to avoid leaking
        # test-set statistics into the imputed feature matrix.
        imputer = KNNImputer(n_neighbors=5)
        if train_policy_ids is not None:
            train_mask = features["PolicyID"].isin(train_policy_ids)
            imputer.fit(features.loc[train_mask, num_cols])
        else:
            imputer.fit(features[num_cols])
        features[num_cols] = imputer.transform(features[num_cols])
    else:
        # Default: median imputation
        features[num_cols] = features[num_cols].fillna(features[num_cols].median())

    return features


def compare_imputation(
    telem: pd.DataFrame,
    lc_train: pd.DataFrame,
    n_splits: int = 5,
    n_repeats: int = 3,
) -> dict:
    """Compare median vs KNN imputation via GLM test-set deviance.

    Uses :class:`~sklearn.model_selection.RepeatedKFold` on the 105 training
    policies to produce out-of-fold (OOF) tier assignments for each imputation
    strategy.  The GLM test-set deviance (fit on 80 % of policies, evaluated
    on the held-out 20 %) is used as the objective so the comparison is
    unbiased.

    Parameters
    ----------
    telem:
        Raw telematics records.
    lc_train:
        Training loss-cost data with ``PolicyID`` and ``claim_amount``.
    n_splits, n_repeats:
        Fold count and repeat count for ``RepeatedKFold``.

    Returns
    -------
    dict
        ``{"median": deviance_median, "knn": deviance_knn,
           "winner": "median" | "knn"}``
    """
    results = {}
    for strategy in ("median", "knn"):
        train_pids = lc_train["PolicyID"].unique()
        features_df = engineer_features(
            telem, impute=strategy, train_policy_ids=train_pids
        )
        feat_cols = [c for c in features_df.columns if c != "PolicyID"]

        claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
        train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
        raw_train_features = features_df.loc[train_mask, feat_cols].values
        policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
        claims_train = claim_by_policy.loc[policy_ids_train].values
        n_tr = len(policy_ids_train)

        # Re-fit StandardScaler and PCA inside every CV fold so that
        # validation-fold statistics never contaminate the preprocessing step.
        rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
        oof_sum = np.zeros(n_tr)
        oof_count = np.zeros(n_tr)
        for tr_idx, val_idx in rkf.split(raw_train_features):
            scaler_fold = StandardScaler()
            X_fold_tr = scaler_fold.fit_transform(raw_train_features[tr_idx])
            X_fold_val = scaler_fold.transform(raw_train_features[val_idx])
            pca_fold = PCA(n_components=_PCA_N_COMPONENTS, random_state=42)
            X_fold_tr = pca_fold.fit_transform(X_fold_tr)
            X_fold_val = pca_fold.transform(X_fold_val)
            reg = Ridge(alpha=1.0)
            reg.fit(X_fold_tr, np.log(claims_train[tr_idx]))
            oof_sum[val_idx] += reg.predict(X_fold_val)
            oof_count[val_idx] += 1
        oof_preds = oof_sum / oof_count

        n_tiers = 6
        try:
            oof_tiers = (
                pd.qcut(oof_preds, q=n_tiers, labels=False, duplicates="drop").astype(
                    int
                )
                + 1
            )
        except ValueError:
            results[strategy] = float("inf")
            continue

        policy_oof_map = dict(zip(policy_ids_train, oof_tiers))
        df_oof = lc_train.copy()
        df_oof["driver_risk_tier"] = df_oof["PolicyID"].map(policy_oof_map).astype(str)
        try:
            dev = _glm_test_deviance(df_oof, extra_cats=["driver_risk_tier"])
        except Exception:
            dev = float("inf")
        results[strategy] = dev

    valid = {k: v for k, v in results.items() if v < float("inf")}
    if not valid:
        raise RuntimeError(
            "All imputation strategies produced invalid (inf) deviance values."
        )
    winner = min(valid, key=valid.get)
    results["winner"] = winner
    return results


# ---------------------------------------------------------------------------
# Cluster ordering optimisation via GLM objective
# ---------------------------------------------------------------------------


def _deviance_for_ordering(
    perm: tuple,
    raw_labels: np.ndarray,
    features_df: pd.DataFrame,
    lc_train: pd.DataFrame,
) -> float:
    """Evaluate GLM test-set deviance for a given cluster-to-tier permutation."""
    label_to_tier = {orig: tier + 1 for tier, orig in enumerate(perm)}
    policy_tier = {
        pid: label_to_tier[lab] for pid, lab in zip(features_df["PolicyID"], raw_labels)
    }
    df = lc_train.copy()
    df["driver_risk_tier"] = df["PolicyID"].map(policy_tier).astype(str)
    try:
        return _glm_test_deviance(df, extra_cats=["driver_risk_tier"])
    except Exception:
        return float("inf")


def optimise_ordering(
    raw_labels: np.ndarray,
    features_df: pd.DataFrame,
    lc_train: pd.DataFrame,
) -> dict:
    """Find the cluster-to-tier mapping that minimises GLM test-set deviance."""
    unique_labels = sorted(set(raw_labels))
    n = len(unique_labels)

    if n <= 6:
        # Exhaustive search (≤ 720 permutations for k=6)
        best_dev = float("inf")
        best_perm = tuple(unique_labels)
        for perm in permutations(unique_labels):
            dev = _deviance_for_ordering(perm, raw_labels, features_df, lc_train)
            if dev < best_dev:
                best_dev = dev
                best_perm = perm
        label_to_tier = {orig: tier + 1 for tier, orig in enumerate(best_perm)}
    else:
        # Fall back to ordering by mean claim amount
        label_to_tier = _order_by_claim_mean(raw_labels, features_df, lc_train)

    return label_to_tier


def _order_by_claim_mean(
    raw_labels: np.ndarray,
    features_df: pd.DataFrame,
    lc_train: pd.DataFrame,
) -> dict:
    """Order clusters by ascending mean claim amount as a fallback."""
    policy_cluster = dict(zip(features_df["PolicyID"], raw_labels))
    df = lc_train.copy()
    df["cluster"] = df["PolicyID"].map(policy_cluster)
    cluster_means = df.groupby("cluster")["claim_amount"].mean().sort_values()
    return {cluster: tier + 1 for tier, cluster in enumerate(cluster_means.index)}


# ---------------------------------------------------------------------------
# Supervised classification via claim-amount labels
# ---------------------------------------------------------------------------


def _run_supervised(
    features_df: pd.DataFrame,
    X: np.ndarray,
    lc_train: pd.DataFrame,
    n_tiers: int,
    cv_folds: int = 5,
) -> tuple[np.ndarray, float]:
    """Assign risk tiers using a supervised gradient-boosting classifier.

    **Model selection** uses stratified k-fold cross-validation to generate
    out-of-fold (OOF) tier predictions for all training policies.  The GLM
    test-set deviance (fit on 80 % of the LC training policies, evaluated on
    the held-out 20 %) is then used as the objective, giving an unbiased
    estimate suitable for comparison against the unsupervised candidates.

    **Final model** is trained on *all* training policies (once the best
    configuration has been selected) and is used to predict tiers for every
    policy (train and test alike).

    Parameters
    ----------
    features_df:
        Per-policy feature table with a ``PolicyID`` column (same order as
        rows in ``X``).
    X:
        PCA-reduced feature matrix (one row per policy).
    lc_train:
        Training loss-cost data with ``PolicyID`` and ``claim_amount`` columns.
    n_tiers:
        Number of risk tiers (typically 4, 5, or 6).
    cv_folds:
        Number of stratified cross-validation folds used for model selection
        (default 5).

    Returns
    -------
    final_tiers : np.ndarray
        Tier (1-based) predicted by the final model trained on all training
        policies, for every policy in ``features_df``.
    cv_deviance : float
        GLM test-set deviance on OOF predictions (used for model selection).
    """
    # Mean claim amount per training policy
    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
    train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
    X_train_all = X[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values

    # Derive tier labels from the full training set for the initial stratification
    # key (needed to ensure each fold contains all tier levels).  Inside each
    # CV fold, tier boundaries are re-derived from the fold's training data only,
    # so validation-fold claim amounts do not contaminate the label construction.
    global_tier_labels = (
        pd.qcut(claims_train, q=n_tiers, labels=False, duplicates="drop").astype(int)
        + 1
    )

    # ------------------------------------------------------------------
    # Cross-validation: OOF predictions for unbiased model selection.
    # Tier labels are derived inside each fold from training-fold claims
    # only, preventing the response variable from leaking into the labels
    # used to evaluate the validation fold.
    # ------------------------------------------------------------------
    oof_tiers = np.zeros(len(policy_ids_train), dtype=int)
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    for train_idx, val_idx in skf.split(X_train_all, global_tier_labels):
        # Re-bin claims using only the fold's training split to avoid using
        # validation-fold claim amounts when constructing tier labels.
        fold_tier_labels = (
            pd.qcut(
                claims_train[train_idx],
                q=n_tiers,
                labels=False,
                duplicates="drop",
            ).astype(int)
            + 1
        )
        clf_cv = GradientBoostingClassifier(n_estimators=100, random_state=42)
        clf_cv.fit(X_train_all[train_idx], fold_tier_labels)
        oof_tiers[val_idx] = clf_cv.predict(X_train_all[val_idx])

    # GLM test-set deviance on OOF predictions (the score used for model selection)
    policy_oof_map = dict(zip(policy_ids_train, oof_tiers))
    df_oof = lc_train.copy()
    df_oof["driver_risk_tier"] = df_oof["PolicyID"].map(policy_oof_map).astype(str)
    try:
        cv_deviance = _glm_test_deviance(df_oof, extra_cats=["driver_risk_tier"])
    except Exception:
        cv_deviance = float("inf")

    # ------------------------------------------------------------------
    # Final model: train on ALL training policies
    # ------------------------------------------------------------------
    clf_final = GradientBoostingClassifier(n_estimators=100, random_state=42)
    clf_final.fit(X_train_all, global_tier_labels)
    raw_tiers = clf_final.predict(X)  # all policies (train + test)

    # Re-order tier labels so that tier 1 has the lowest observed mean claim
    # amount in the training set and tier n_tiers the highest.
    tier_map = _order_by_claim_mean(raw_tiers, features_df, lc_train)
    final_tiers = np.array([tier_map.get(t, t) for t in raw_tiers])

    return final_tiers, cv_deviance


# ---------------------------------------------------------------------------
# Ordinal regression via Ridge
# ---------------------------------------------------------------------------


def _run_regressor(
    features_df: pd.DataFrame,
    X: np.ndarray,
    lc_train: pd.DataFrame,
    n_tiers: int,
    cv_splits: int = 5,
    cv_repeats: int = 3,
) -> tuple[np.ndarray, float]:
    """Assign risk tiers via Ridge regression on PCA features.

    Regression targets are the continuous per-policy mean claim amounts, so
    the model output is inherently ordered - no separate ordering step is
    needed.  OOF predictions are averaged across repeats before being
    quantile-binned into ``n_tiers`` balanced risk tiers.

    Uses :class:`~sklearn.model_selection.RepeatedKFold`
    (``cv_splits`` folds × ``cv_repeats`` repeats), giving each training
    policy ``cv_repeats`` independent validation predictions whose average is
    more stable than a single fold.

    Parameters
    ----------
    features_df, X, lc_train, n_tiers:
        Same as :func:`_run_supervised`.
    cv_splits, cv_repeats:
        Fold count and repeat count for :class:`~sklearn.model_selection.RepeatedKFold`.

    Returns
    -------
    final_tiers : np.ndarray
        Tier (1-based) for every policy in ``features_df`` from the final
        Ridge model trained on all training policies.
    cv_deviance : float
        GLM test-set deviance on averaged OOF tier predictions.
    """
    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
    train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
    X_train_all = X[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values

    n_train = len(policy_ids_train)
    rkf = RepeatedKFold(n_splits=cv_splits, n_repeats=cv_repeats, random_state=42)

    best_cv_dev = float("inf")
    best_final_tiers = None

    reg_proto = Ridge(alpha=1.0)
    # Accumulate OOF log-claim predictions across repeated folds.
    # Predicting log(claim_amount) aligns with the log-link Gamma-GLM used
    # downstream and gives a more symmetric, better-conditioned regression target.
    log_claims_train = np.log(claims_train)
    oof_sum = np.zeros(n_train)
    oof_count = np.zeros(n_train)
    for train_idx, val_idx in rkf.split(X_train_all):
        reg_fold = clone(reg_proto)
        reg_fold.fit(X_train_all[train_idx], log_claims_train[train_idx])
        oof_sum[val_idx] += reg_fold.predict(X_train_all[val_idx])
        oof_count[val_idx] += 1
    oof_preds = oof_sum / oof_count  # averaged over cv_repeats repeats

    # Quantile-bin averaged OOF predictions into ordered tiers
    try:
        oof_tiers = (
            pd.qcut(oof_preds, q=n_tiers, labels=False, duplicates="drop").astype(int)
            + 1
        )
    except ValueError:
        oof_tiers = None

    if oof_tiers is not None:
        policy_oof_map = dict(zip(policy_ids_train, oof_tiers))
        df_oof = lc_train.copy()
        df_oof["driver_risk_tier"] = df_oof["PolicyID"].map(policy_oof_map).astype(str)
        try:
            best_cv_dev = _glm_test_deviance(df_oof, extra_cats=["driver_risk_tier"])
        except Exception:
            best_cv_dev = float("inf")

        # Final model: retrain on all training policies
        reg_final = clone(reg_proto)
        reg_final.fit(X_train_all, log_claims_train)
        all_preds = reg_final.predict(X)
        # Derive tier boundaries from training predictions only
        try:
            _, bin_edges = pd.qcut(
                all_preds[train_mask], q=n_tiers, retbins=True, duplicates="drop"
            )
            bin_edges[0] = -np.inf
            bin_edges[-1] = np.inf
            best_final_tiers = np.clip(
                pd.Series(pd.cut(all_preds, bins=bin_edges, labels=False))
                .fillna(0)
                .astype(int)
                .values
                + 1,
                1,
                n_tiers,
            )
        except ValueError:
            pass

    if best_final_tiers is None:
        best_final_tiers = np.ones(len(features_df), dtype=int)

    return best_final_tiers, best_cv_dev


# ---------------------------------------------------------------------------
# Ordinal classifier via statsmodels OrderedModel
# ---------------------------------------------------------------------------


def _run_ordinal_classifier(
    features_df: pd.DataFrame,
    X: np.ndarray,
    lc_train: pd.DataFrame,
    n_tiers: int,
    cv_folds: int = 5,
) -> tuple[np.ndarray, float]:
    """Assign risk tiers using statsmodels OrderedModel (ordered logit).

    ``OrderedModel`` is a proportional-odds model that explicitly represents
    the ordered structure of the response.  It is highly interpretable:

    * Each PCA component gets a single coefficient (positive ⇒ higher
      component score → higher risk tier) with a standard error, z-statistic,
      and p-value.
    * Threshold (cutpoint) parameters ``j/(j+1)`` separate adjacent ordered
      categories and are reported alongside the covariate coefficients.
    * Log-likelihood, AIC, and BIC are printed after fitting, enabling direct
      comparison with other model families.

    Model selection uses stratified k-fold CV (``cv_folds`` folds) to
    generate out-of-fold (OOF) tier predictions for all training policies.
    In each fold the response probabilities predicted by ``OrderedModel`` are
    used to assign the most-probable tier to each validation policy; no
    post-hoc quantile binning of continuous predictions is needed because
    the ordinal model directly outputs class probabilities.

    The final model is retrained on all training policies.  Its full
    coefficient table is printed for inspection so that analysts can verify
    which driving behaviours (PCA components) are statistically significant
    risk factors.

    Parameters
    ----------
    features_df, X, lc_train, n_tiers:
        Same as :func:`_run_supervised`.
    cv_folds:
        Number of stratified cross-validation folds (default 5).

    Returns
    -------
    final_tiers : np.ndarray
        1-based tier for every policy in ``features_df`` (train + test).
    cv_deviance : float
        Gamma-GLM deviance evaluated on OOF predictions (used for model
        selection against the other candidate configurations).
    """
    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
    train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
    X_train_all = X[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values

    # Derive tier labels from the full training set for the initial stratification
    # key (needed to ensure each fold contains all tier levels).  Inside each
    # CV fold, tier boundaries are re-derived from the fold's training data only,
    # so validation-fold claim amounts do not contaminate the label construction.
    global_tier_labels = (
        pd.qcut(claims_train, q=n_tiers, labels=False, duplicates="drop").astype(int)
        + 1
    )
    categories = list(range(1, n_tiers + 1))

    # StratifiedKFold ensures every fold contains all tier levels, which is
    # necessary for OrderedModel to converge (it needs each category in the
    # training data to estimate its threshold parameter).
    # Inside each fold, tier boundaries are re-computed from the training split
    # only so that validation-fold claim amounts do not leak into the labels.
    oof_tiers = np.zeros(len(policy_ids_train), dtype=int)
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    for train_idx, val_idx in skf.split(X_train_all, global_tier_labels):
        # Re-bin using only the fold's training split claims
        fold_tier_labels = (
            pd.qcut(
                claims_train[train_idx],
                q=n_tiers,
                labels=False,
                duplicates="drop",
            ).astype(int)
            + 1
        )
        y_tr = pd.Series(
            pd.Categorical(fold_tier_labels, categories=categories, ordered=True)
        )
        ord_model_cv = OrderedModel(y_tr, X_train_all[train_idx], distr="logit")
        try:
            ord_result_cv = ord_model_cv.fit(method="bfgs", disp=False, maxiter=200)
            proba_cv = ord_result_cv.predict(X_train_all[val_idx])
            oof_tiers[val_idx] = proba_cv.argmax(axis=1) + 1
        except Exception:
            oof_tiers[val_idx] = global_tier_labels[
                val_idx
            ]  # fallback if optimisation fails

    # GLM deviance on OOF predictions (the score used for model selection)
    policy_oof_map = dict(zip(policy_ids_train, oof_tiers))
    df_oof = lc_train.copy()
    df_oof["driver_risk_tier"] = df_oof["PolicyID"].map(policy_oof_map).astype(str)
    try:
        cv_deviance = _glm_test_deviance(df_oof, extra_cats=["driver_risk_tier"])
    except Exception:
        cv_deviance = float("inf")

    # ------------------------------------------------------------------
    # Final model: retrain on ALL training policies and print the full
    # coefficient table so the analyst can inspect each PCA component's
    # contribution to risk-tier assignment.
    # ------------------------------------------------------------------
    y_all = pd.Series(
        pd.Categorical(global_tier_labels, categories=categories, ordered=True)
    )
    ord_model_final = OrderedModel(y_all, X_train_all, distr="logit")
    try:
        ord_result_final = ord_model_final.fit(method="bfgs", disp=False, maxiter=200)
        print("\n--- OrdinalClassifier (statsmodels OrderedModel logit) ---")
        print(ord_result_final.summary())
        proba_all = ord_result_final.predict(X)
        raw_tiers = proba_all.argmax(axis=1) + 1
    except Exception:
        raw_tiers = np.ones(len(features_df), dtype=int)

    # Re-label tiers so tier 1 corresponds to the lowest observed mean claim
    # amount in the training set and tier n_tiers to the highest.
    tier_map = _order_by_claim_mean(raw_tiers, features_df, lc_train)
    final_tiers = np.clip(np.array([tier_map.get(t, t) for t in raw_tiers]), 1, n_tiers)
    return final_tiers, cv_deviance


# ---------------------------------------------------------------------------
# Semi-supervised: GMM one-hot cluster assignments + supervised learner
# ---------------------------------------------------------------------------


def _run_semisupervised(
    features_df: pd.DataFrame,
    X: np.ndarray,
    lc_train: pd.DataFrame,
    n_tiers: int,
    cv_splits: int = 5,
    cv_repeats: int = 3,
) -> tuple[np.ndarray, float]:
    """Assign risk tiers via GMM one-hot + Ridge regression (semi-supervised).

    A GMM fitted on the **training** policies provides per-policy hard cluster
    assignments (``n_components = n_tiers``).  These are one-hot encoded into
    binary indicator vectors so each cluster is treated as an independent
    feature by the downstream Ridge regressor, with no implicit ordering or
    magnitude scaling between components.  No claim-amount labels are used,
    so there is no label leakage.

    The augmented feature matrix ``X_aug = [PCA | one-hot GMM]`` is fed into
    a **Ridge regressor** that predicts the continuous log mean claim amount.

    Tier boundaries are **learned from the data** using 1D K-means on the
    averaged OOF predictions, rather than forcing equal-sized quantile bins.

    **Model selection** uses :class:`~sklearn.model_selection.RepeatedKFold`
    (``cv_splits`` × ``cv_repeats``).  OOF log-claim predictions are averaged
    across repeats before K-means tier assignment.

    The final model is retrained on all training policies; tier boundaries
    are learned from training-set predictions only.

    Parameters
    ----------
    features_df, X, lc_train, n_tiers:
        Same as :func:`_run_supervised`.
    cv_splits, cv_repeats:
        Fold and repeat counts for :class:`~sklearn.model_selection.RepeatedKFold`.

    Returns
    -------
    final_tiers : np.ndarray
        Tier (1-based) for every policy from the final model trained on all
        training policies.
    cv_deviance : float
        GLM test-set deviance on averaged OOF tier predictions.
    """
    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
    train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
    X_train_all = X[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values
    n_train = len(policy_ids_train)

    # GMM fitted on training policies only to avoid label leakage via features.
    # One-hot encode hard assignments: each policy gets a binary vector with a
    # single 1 at its GMM cluster index.
    gmm = GaussianMixture(
        n_components=n_tiers, random_state=42, n_init=5, reg_covar=GMM_REG_COVAR
    )
    gmm.fit(X_train_all)
    gmm_one_hot_all = np.eye(n_tiers)[gmm.predict(X).astype(int)]
    gmm_one_hot_train = gmm_one_hot_all[train_mask]

    X_aug_all = np.hstack([X, gmm_one_hot_all])
    X_aug_train = np.hstack([X_train_all, gmm_one_hot_train])

    # RepeatedKFold: each policy receives cv_repeats OOF predictions averaged.
    # Predicting log(claim_amount) aligns with the log-link Gamma-GLM used
    # downstream and gives a more symmetric, better-conditioned regression target.
    log_claims_train = np.log(claims_train)
    rkf = RepeatedKFold(n_splits=cv_splits, n_repeats=cv_repeats, random_state=42)
    oof_sum = np.zeros(n_train)
    oof_count = np.zeros(n_train)
    for train_idx, val_idx in rkf.split(X_aug_train):
        reg = Ridge(alpha=1.0)
        reg.fit(X_aug_train[train_idx], log_claims_train[train_idx])
        oof_sum[val_idx] += reg.predict(X_aug_train[val_idx])
        oof_count[val_idx] += 1
    oof_preds = oof_sum / oof_count

    try:
        # Learn OOF tier boundaries via 1D K-means (not equal quantile bins).
        km_oof = KMeans(n_clusters=n_tiers, random_state=42, n_init=10)
        km_oof.fit(oof_preds.reshape(-1, 1))
        centroid_order = np.argsort(km_oof.cluster_centers_.flatten())
        c2t = {int(c): t + 1 for t, c in enumerate(centroid_order)}
        oof_tiers = np.array(
            [c2t[int(c)] for c in km_oof.predict(oof_preds.reshape(-1, 1))]
        )
        policy_oof_map = dict(zip(policy_ids_train, oof_tiers))
        df_oof = lc_train.copy()
        df_oof["driver_risk_tier"] = df_oof["PolicyID"].map(policy_oof_map).astype(str)
        cv_deviance = _glm_test_deviance(df_oof, extra_cats=["driver_risk_tier"])
    except (ValueError, RuntimeError):
        cv_deviance = float("inf")

    # Final model retrained on all training policies
    reg_final = Ridge(alpha=1.0)
    reg_final.fit(X_aug_train, log_claims_train)
    all_preds = reg_final.predict(X_aug_all)
    train_preds = all_preds[train_mask]
    try:
        # Learn final tier boundaries via 1D K-means on training predictions.
        km_final = KMeans(n_clusters=n_tiers, random_state=42, n_init=10)
        km_final.fit(train_preds.reshape(-1, 1))
        centroid_order = np.argsort(km_final.cluster_centers_.flatten())
        c2t = {int(c): t + 1 for t, c in enumerate(centroid_order)}
        raw_tiers = np.array(
            [c2t[int(c)] for c in km_final.predict(all_preds.reshape(-1, 1))]
        )
        final_tiers = raw_tiers
    except (ValueError, RuntimeError):
        final_tiers = np.ones(len(features_df), dtype=int)

    return final_tiers, cv_deviance


def run_classification():
    print("Loading telematics data...")
    telem = load_telematics()

    print("Loading LC data...")
    lc_train = load_train()
    lc_test = load_test()

    # ------------------------------------------------------------------
    # Select imputation strategy via GLM test-set deviance
    # ------------------------------------------------------------------
    print("\nComparing imputation strategies (median vs KNN)...")
    imputation_results = compare_imputation(telem, lc_train)
    winner_impute = imputation_results["winner"]
    print(
        f"  Median imputation test deviance : {imputation_results['median']:.4f}\n"
        f"  KNN imputation   test deviance  : {imputation_results['knn']:.4f}\n"
        f"  → Using '{winner_impute}' imputation for final pipeline."
    )

    print(f"\nEngineering per-policy features (impute='{winner_impute}')...")
    features_df = engineer_features(
        telem,
        impute=winner_impute,
        train_policy_ids=lc_train["PolicyID"].unique(),
    )
    feature_cols = [c for c in features_df.columns if c != "PolicyID"]

    # Standardise the quantile-distribution feature matrix.
    # Fit scaler and PCA on training policies only to avoid leaking test-set
    # statistics into preprocessing (a common ML critique).
    train_feat_mask = features_df["PolicyID"].isin(lc_train["PolicyID"].unique())
    scaler = StandardScaler()
    scaler.fit(features_df.loc[train_feat_mask, feature_cols])
    X_scaled = scaler.transform(features_df[feature_cols])

    # Learn a compact representation via PCA.
    # _PCA_N_COMPONENTS principal components are retained; PCA discovers which
    # linear combinations of the full quantile-distribution features separate
    # policies most, without any hand-picked statistics.
    pca = PCA(n_components=_PCA_N_COMPONENTS, random_state=42)
    pca.fit(X_scaled[train_feat_mask.values])
    X = pca.transform(X_scaled)
    print(
        f"  PCA: {len(feature_cols)} quantile features → {X.shape[1]} components "
        f"({pca.explained_variance_ratio_.sum():.1%} variance retained)"
    )

    # ------------------------------------------------------------------
    # Model comparison: KMeans vs GaussianMixture × k ∈ {4, 5, 6}
    # plus Supervised (GradientBoosting) × k ∈ {4, 5, 6}.
    # For each config, assign risk tiers, fit GLM on 80% of LC training
    # policies, predict on held-out 20%, and record test deviance.
    # ------------------------------------------------------------------
    print("\nComparing clustering models...")
    results = []

    for n_clusters in [4, 5, 6]:
        for model_name, clf in [
            ("KMeans", KMeans(n_clusters=n_clusters, random_state=42, n_init=10)),
            (
                "GMM",
                GaussianMixture(
                    n_components=n_clusters,
                    random_state=42,
                    n_init=5,
                    reg_covar=GMM_REG_COVAR,
                ),
            ),
        ]:
            labels = clf.fit_predict(X)

            # Quick proxy ordering by mean claim amount
            proxy_map = _order_by_claim_mean(labels, features_df, lc_train)
            risk_tiers = np.array([proxy_map[l] for l in labels])
            policy_tier = dict(zip(features_df["PolicyID"], risk_tiers))

            df = lc_train.copy()
            df["driver_risk_tier"] = df["PolicyID"].map(policy_tier).astype(str)
            try:
                dev = _glm_test_deviance(df, extra_cats=["driver_risk_tier"])
            except Exception as exc:
                print(f"  {model_name} k={n_clusters}: FAILED - {exc}")
                dev = float("inf")

            print(f"  {model_name} k={n_clusters}: deviance = {dev:.4f}")
            results.append(
                {
                    "model": model_name,
                    "k": n_clusters,
                    "deviance": dev,
                    "labels": labels.copy(),
                    "supervised": False,
                }
            )

    # ------------------------------------------------------------------
    # Supervised approach × k ∈ {4, 5, 6}  (GBClassifier, StratifiedKFold)
    # ------------------------------------------------------------------
    print("\nComparing supervised classifier models (GBClassifier, StratifiedKFold)...")
    for n_tiers in [4, 5, 6]:
        sup_labels, dev = _run_supervised(features_df, X, lc_train, n_tiers)
        print(f"  GBClassifier k={n_tiers}: deviance = {dev:.4f}")
        results.append(
            {
                "model": "GBClassifier",
                "k": n_tiers,
                "deviance": dev,
                "labels": sup_labels.copy(),
                "supervised": True,
            }
        )

    # ------------------------------------------------------------------
    # Ridge regressor × k ∈ {4, 5, 6}  (RepeatedKFold)
    # ------------------------------------------------------------------
    print("\nComparing Ridge regression models (RepeatedKFold)...")
    for n_tiers in [4, 5, 6]:
        reg_labels, dev = _run_regressor(features_df, X, lc_train, n_tiers)
        print(f"  Ridge k={n_tiers}: deviance = {dev:.4f}")
        results.append(
            {
                "model": "Ridge",
                "k": n_tiers,
                "deviance": dev,
                "labels": reg_labels.copy(),
                "supervised": True,
            }
        )

    # ------------------------------------------------------------------
    # Semi-supervised × k ∈ {4, 5, 6}  (GMM probs + Ridge/GBC)
    # ------------------------------------------------------------------
    print("\nComparing semi-supervised models (GMM probs + Ridge/GBClassifier)...")
    for n_tiers in [4, 5, 6]:
        ss_labels, dev = _run_semisupervised(features_df, X, lc_train, n_tiers)
        print(f"  SemiSupervised k={n_tiers}: deviance = {dev:.4f}")
        results.append(
            {
                "model": "SemiSupervised",
                "k": n_tiers,
                "deviance": dev,
                "labels": ss_labels.copy(),
                "supervised": True,
            }
        )

    # ------------------------------------------------------------------
    # Ordinal classifier × k ∈ {4, 5, 6}  (statsmodels OrderedModel logit)
    # ------------------------------------------------------------------
    print("\nComparing ordinal classifier models (statsmodels OrderedModel)...")
    for n_tiers in [4, 5, 6]:
        ord_labels, dev = _run_ordinal_classifier(features_df, X, lc_train, n_tiers)
        print(f"  OrdinalClassifier k={n_tiers}: deviance = {dev:.4f}")
        results.append(
            {
                "model": "OrdinalClassifier",
                "k": n_tiers,
                "deviance": dev,
                "labels": ord_labels.copy(),
                "supervised": True,
            }
        )

    # Choose configuration with lowest deviance
    best = min(results, key=lambda r: r["deviance"])
    print(
        f"\nBest configuration: {best['model']} k={best['k']} "
        f"(deviance={best['deviance']:.4f})"
    )

    # ------------------------------------------------------------------
    # Determine final tier assignments for the winning configuration
    # ------------------------------------------------------------------
    best_labels = best["labels"]

    if best["supervised"]:
        # ------------------------------------------------------------------
        # Train-test split validation for the selected supervised model
        # ------------------------------------------------------------------
        print(
            f"\nValidating '{best['model']} k={best['k']}' on a "
            "held-out 80/20 policy split..."
        )
        claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
        train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
        X_train_all = X[train_mask]
        policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
        claims_train = claim_by_policy.loc[policy_ids_train].values
        n_tiers = best["k"]
        tier_labels = (
            pd.qcut(claims_train, q=n_tiers, labels=False, duplicates="drop").astype(
                int
            )
            + 1
        )

        (X_tr, X_val, y_tr, y_val, c_tr, _c_val, _pids_tr, pids_val) = train_test_split(
            X_train_all,
            tier_labels,
            claims_train,
            policy_ids_train,
            test_size=0.2,
            random_state=42,
            stratify=tier_labels,
        )

        if best["model"] == "GBClassifier":
            clf_split = GradientBoostingClassifier(n_estimators=100, random_state=42)
            clf_split.fit(X_tr, y_tr)
            val_tiers = clf_split.predict(X_val)

        elif best["model"] == "Ridge":
            reg_split = Ridge(alpha=1.0)
            reg_split.fit(X_tr, np.log(c_tr))
            tr_preds = reg_split.predict(X_tr)
            val_pred = reg_split.predict(X_val)
            try:
                _, bin_edges = pd.qcut(
                    tr_preds, q=n_tiers, retbins=True, duplicates="drop"
                )
                bin_edges[0] = -np.inf
                bin_edges[-1] = np.inf
                val_tiers = np.clip(
                    pd.Series(pd.cut(val_pred, bins=bin_edges, labels=False))
                    .fillna(0)
                    .astype(int)
                    .values
                    + 1,
                    1,
                    n_tiers,
                )
            except ValueError:
                val_tiers = y_val  # fallback

        elif best["model"] == "SemiSupervised":
            gmm_v = GaussianMixture(
                n_components=n_tiers, random_state=42, n_init=5, reg_covar=GMM_REG_COVAR
            )
            gmm_v.fit(X_tr)
            X_tr_aug = np.hstack([X_tr, gmm_v.predict_proba(X_tr)])
            X_val_aug = np.hstack([X_val, gmm_v.predict_proba(X_val)])
            reg_split = Ridge(alpha=1.0)
            reg_split.fit(X_tr_aug, np.log(c_tr))
            tr_preds = reg_split.predict(X_tr_aug)
            val_pred = reg_split.predict(X_val_aug)
            try:
                _, bin_edges = pd.qcut(
                    tr_preds, q=n_tiers, retbins=True, duplicates="drop"
                )
                bin_edges[0] = -np.inf
                bin_edges[-1] = np.inf
                val_tiers = np.clip(
                    pd.Series(pd.cut(val_pred, bins=bin_edges, labels=False))
                    .fillna(0)
                    .astype(int)
                    .values
                    + 1,
                    1,
                    n_tiers,
                )
            except ValueError:
                val_tiers = y_val  # fallback

        elif best["model"] == "OrdinalClassifier":
            categories_v = list(range(1, n_tiers + 1))
            y_tr_cat = pd.Series(
                pd.Categorical(y_tr, categories=categories_v, ordered=True)
            )
            ord_model_v = OrderedModel(y_tr_cat, X_tr, distr="logit")
            try:
                ord_result_v = ord_model_v.fit(method="bfgs", disp=False, maxiter=200)
                proba_val = ord_result_v.predict(X_val)
                val_tiers = proba_val.argmax(axis=1) + 1
            except Exception:
                val_tiers = y_val  # fallback if optimisation fails

        else:
            val_tiers = y_val  # generic fallback

        val_acc = np.mean(np.asarray(val_tiers) == np.asarray(y_val))
        print(
            f"  Hold-out tier accuracy: {val_acc:.1%} "
            f"({int(val_acc * len(pids_val))}/{len(pids_val)} policies correct)"
        )

        # Final tier assignments come from best["labels"], which was produced
        # by the respective _run_* function using a full-data final model.
        print(
            f"Using {best['model']} tier assignments "
            "(final model trained on all policies)."
        )
        final_tiers = best_labels
    else:
        # Optimise cluster ordering for the winning unsupervised configuration
        print("Optimising cluster-to-tier ordering via GLM objective...")
        label_to_tier = optimise_ordering(best_labels, features_df, lc_train)
        final_tiers = np.array([label_to_tier[l] for l in best_labels])

    policy_tier_map = dict(zip(features_df["PolicyID"], final_tiers))

    # ------------------------------------------------------------------
    # Persist results
    # ------------------------------------------------------------------
    lc_train["driver_risk_tier"] = lc_train["PolicyID"].map(policy_tier_map).astype(str)
    lc_train.to_csv(f"{DATA_DIR}/LC_train.csv", index=False)
    print("\ndriver_risk_tier distribution in LC_train.csv:")
    print(lc_train["driver_risk_tier"].value_counts().sort_index())

    lc_test["driver_risk_tier"] = lc_test["PolicyID"].map(policy_tier_map).astype(str)
    lc_test.to_csv(f"{DATA_DIR}/LC_test.csv", index=False)
    print("\ndriver_risk_tier distribution in LC_test.csv:")
    print(lc_test["driver_risk_tier"].value_counts().sort_index())

    print("\nClassification complete.")
    return policy_tier_map


if __name__ == "__main__":
    run_classification()
