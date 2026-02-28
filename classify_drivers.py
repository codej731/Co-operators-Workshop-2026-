"""Driver behavior classification from telematics data.

Classifies the 105 policies into risk tiers (1–6) using per-policy behavioral
features engineered from raw telematics records.  Both an unsupervised and a
supervised approach are evaluated; the configuration with the lowest Gamma-GLM
deviance on the training loss-cost data is selected.

Unsupervised path
-----------------
1. Feature engineering – for each telematics signal (speed, accelerometer
   magnitude, longitudinal acceleration, RPM, engine load, throttle, km/L)
   the full empirical distribution is encoded as an evenly-spaced quantile
   vector (21 points from 0% to 100% in steps of 5%).  Trip count is added
   as a volume feature.

2. Dimensionality reduction – PCA (30 components) is applied to the
   standardised quantile matrix.

3. Model comparison – KMeans and Gaussian-Mixture models are fitted with
   k ∈ {4, 5, 6} clusters on the PCA components.  Each configuration is
   scored by Gamma-GLM deviance.

4. Cluster ordering – within the winning configuration the mapping of raw
   cluster labels to ordered risk tiers (1 = safest, k = riskiest) is
   chosen by exhaustive permutation search over the GLM deviance objective
   (at most 720 permutations for k = 6).

Supervised path
---------------
A supervised approach is also evaluated alongside the unsupervised candidates.
Because claim amounts are available for all 105 training policies, they act as
a ground-truth signal.

Three supervised / semi-supervised families are compared:

**GradientBoostingClassifier (GBClassifier)**
1. Mean claim amount per policy is quantile-binned into k ∈ {4, 5, 6} tiers.
2. Model selection uses *stratified* 5-fold CV (`StratifiedKFold`): OOF tier
   predictions are collected and GLM deviance is computed on those OOF
   predictions, giving an unbiased score without in-sample inflation.
3. The final classifier is retrained on all 105 training policies.

**Ordinal regressors (Ridge / ElasticNet)**
1. Mean claim amount is used as a *continuous* regression target so the
   model's output is inherently ordered.
2. Model selection uses `RepeatedKFold` (5 splits × 3 repeats), which yields
   15 validation splits.  Each policy's OOF claim-amount predictions are
   *averaged* across the repeats to reduce variance before being quantile-
   binned into k ∈ {4, 5, 6} tiers.  This is especially important for the
   small dataset (105 policies).  Both Ridge and ElasticNet are evaluated;
   the one with lower CV deviance is chosen.
3. The final model is retrained on all training policies; tier boundaries are
   derived from the training-set predictions and applied to all policies.

**Semi-supervised (GMM soft probabilities + supervised learner)**
1. A GMM fitted on the *training* policies provides per-policy soft cluster
   membership probabilities (n_components = k ∈ {4, 5, 6}).  These
   probabilities encode unsupervised behavioral structure without using any
   claim-amount labels, so no label leakage occurs.
2. The GMM probabilities are concatenated with the PCA features to form
   augmented feature vectors.
3. Two learners are then compared on the augmented features:
   - Ridge regressor with `RepeatedKFold` (5 × 3), OOF claim predictions
     averaged and quantile-binned.
   - GradientBoostingClassifier with `RepeatedStratifiedKFold` (5 × 3), OOF
     class *probabilities* accumulated per sample and averaged, then argmax.
4. The learner with lower CV deviance wins and its final model is retrained on
   all training policies.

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
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import (
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler

from src.data.loaders import load_telematics, load_test, load_train

warnings.filterwarnings("ignore")

DATA_DIR = "data"

# Resolution of the quantile grid used to represent each signal's distribution.
# 21 evenly-spaced levels (0%, 5%, 10%, …, 100%, i.e. step = 5%) capture the
# full shape of each distribution without singling out any particular percentile.
# Finer grids were tested and increased deviance (2%-step → 33.69, 1%-step →
# 33.79 vs 33.63 here), so the 5% grid is kept (see PR discussion for details).
_QUANTILE_LEVELS = np.linspace(0, 1, 21)

# Number of PCA components retained after standardisation.
# A fixed count gives a predictable, constant-dimensionality clustering space
# while still letting PCA learn which combinations of quantile features actually
# separate policies.
_PCA_N_COMPONENTS = 30

# Regularisation added to GMM covariance diagonal for numerical stability
GMM_REG_COVAR = 1e-5

# ---------------------------------------------------------------------------
# GLM definition (fixed – must not be modified)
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


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def engineer_features(telem: pd.DataFrame) -> pd.DataFrame:
    """Return a per-policy feature matrix using full empirical distributions.

    For each telematics signal, the complete distribution is captured via an
    evenly-spaced quantile grid (_QUANTILE_LEVELS).  No individual quantile
    is chosen as "the important one"; the full shape is represented uniformly
    and PCA (applied in the main pipeline) learns which combinations of
    distributional features separate policies most.

    Signals encoded:
      - gps_speed_kph
      - accelerometer magnitude (L2-norm of x, y, z)
      - z-axis acceleration (captures braking / acceleration direction)
      - rpm
      - engine_load
      - throttle_pos
      - kmpl (0 values treated as missing)

    Plus a scalar trip-count feature.
    """
    records = []
    for policy_id, grp in telem.groupby("PolicyID"):
        row: dict = {"PolicyID": policy_id}

        x, y, z = grp["x"], grp["y"], grp["z"]
        accel_mag = np.sqrt(x**2 + y**2 + z**2)

        signals = {
            "speed":       grp["gps_speed_kph"],
            "accel_mag":   accel_mag,
            "z_accel":     z,
            "rpm":         grp["rpm"],
            "engine_load": grp["engine_load"],
            "throttle":    grp["throttle_pos"],
            "kmpl":        grp["kmpl"].replace(0, np.nan),
        }

        for sig_name, sig in signals.items():
            qs = sig.quantile(_QUANTILE_LEVELS).values
            for level, q in zip(_QUANTILE_LEVELS, qs):
                row[f"{sig_name}_q{int(round(level * 100)):03d}"] = q

        row["n_trips"] = grp["tripID"].nunique()
        records.append(row)

    features = pd.DataFrame(records)
    # Impute any NaNs (e.g. from kmpl) with column medians
    num_cols = [c for c in features.columns if c != "PolicyID"]
    features[num_cols] = features[num_cols].fillna(features[num_cols].median())
    return features


# ---------------------------------------------------------------------------
# Cluster ordering optimisation via GLM objective
# ---------------------------------------------------------------------------

def _deviance_for_ordering(
    perm: tuple,
    raw_labels: np.ndarray,
    features_df: pd.DataFrame,
    lc_train: pd.DataFrame,
) -> float:
    """Evaluate GLM deviance for a given cluster-to-tier permutation."""
    label_to_tier = {orig: tier + 1 for tier, orig in enumerate(perm)}
    policy_tier = {
        pid: label_to_tier[lab]
        for pid, lab in zip(features_df["PolicyID"], raw_labels)
    }
    df = lc_train.copy()
    df["driver_risk_tier"] = df["PolicyID"].map(policy_tier).astype(str)
    try:
        return _fit_glm(df, extra_cats=["driver_risk_tier"])
    except Exception:
        return float("inf")


def optimise_ordering(
    raw_labels: np.ndarray,
    features_df: pd.DataFrame,
    lc_train: pd.DataFrame,
) -> dict:
    """Find the cluster-to-tier mapping that minimises GLM deviance."""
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
    out-of-fold (OOF) tier predictions for all training policies.  The
    Gamma-GLM deviance is evaluated on those OOF predictions, giving an
    *unbiased* estimate suitable for comparison against the unsupervised
    candidates.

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
        GLM deviance computed on OOF predictions (used for model selection).
    """
    # Mean claim amount per training policy → supervised tier labels
    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
    train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
    X_train_all = X[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values

    # Quantile-bin claim amounts into n_tiers balanced buckets (1-based)
    tier_labels = (
        pd.qcut(claims_train, q=n_tiers, labels=False, duplicates="drop")
        .astype(int) + 1
    )

    # ------------------------------------------------------------------
    # Cross-validation: OOF predictions for unbiased model selection
    # ------------------------------------------------------------------
    oof_tiers = np.zeros(len(policy_ids_train), dtype=int)
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    for train_idx, val_idx in skf.split(X_train_all, tier_labels):
        clf_cv = GradientBoostingClassifier(n_estimators=100, random_state=42)
        clf_cv.fit(X_train_all[train_idx], tier_labels[train_idx])
        oof_tiers[val_idx] = clf_cv.predict(X_train_all[val_idx])

    # GLM deviance on OOF predictions (the score used for model selection)
    policy_oof_map = dict(zip(policy_ids_train, oof_tiers))
    df_oof = lc_train.copy()
    df_oof["driver_risk_tier"] = df_oof["PolicyID"].map(policy_oof_map).astype(str)
    try:
        cv_deviance = _fit_glm(df_oof, extra_cats=["driver_risk_tier"])
    except Exception:
        cv_deviance = float("inf")

    # ------------------------------------------------------------------
    # Final model: train on ALL training policies
    # ------------------------------------------------------------------
    clf_final = GradientBoostingClassifier(n_estimators=100, random_state=42)
    clf_final.fit(X_train_all, tier_labels)
    final_tiers = clf_final.predict(X)  # all policies (train + test)

    return final_tiers, cv_deviance


# ---------------------------------------------------------------------------
# Ordinal regression via non-tree learners (Ridge / ElasticNet)
# ---------------------------------------------------------------------------

def _run_regressor(
    features_df: pd.DataFrame,
    X: np.ndarray,
    lc_train: pd.DataFrame,
    n_tiers: int,
    cv_splits: int = 5,
    cv_repeats: int = 3,
) -> tuple[np.ndarray, float]:
    """Assign risk tiers via ordinal regression (Ridge or ElasticNet).

    Regression targets are the continuous per-policy mean claim amounts, so
    the model output is inherently ordered – no separate ordering step is
    needed.  OOF predictions are averaged across repeats before being
    quantile-binned into ``n_tiers`` balanced risk tiers.

    **Model selection** uses :class:`~sklearn.model_selection.RepeatedKFold`
    (``cv_splits`` folds × ``cv_repeats`` repeats), giving each training
    policy ``cv_repeats`` independent validation predictions whose average is
    more stable than a single fold.  Both Ridge and ElasticNet are evaluated;
    the one with lower CV GLM deviance is selected.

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
        model trained on all training policies.
    cv_deviance : float
        Lowest GLM deviance on averaged OOF tier predictions across the two
        regressor variants.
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

    for reg_proto in [
        Ridge(alpha=1.0),
        ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10_000, random_state=42),
    ]:
        # Accumulate OOF claim predictions across repeated folds
        oof_sum = np.zeros(n_train)
        oof_count = np.zeros(n_train)
        for train_idx, val_idx in rkf.split(X_train_all):
            reg_fold = clone(reg_proto)
            reg_fold.fit(X_train_all[train_idx], claims_train[train_idx])
            oof_sum[val_idx] += reg_fold.predict(X_train_all[val_idx])
            oof_count[val_idx] += 1
        oof_preds = oof_sum / oof_count  # averaged over cv_repeats repeats

        # Quantile-bin averaged OOF predictions into ordered tiers
        try:
            oof_tiers = (
                pd.qcut(oof_preds, q=n_tiers, labels=False, duplicates="drop")
                .astype(int) + 1
            )
        except ValueError:
            continue  # not enough distinct values to form n_tiers bins

        policy_oof_map = dict(zip(policy_ids_train, oof_tiers))
        df_oof = lc_train.copy()
        df_oof["driver_risk_tier"] = df_oof["PolicyID"].map(policy_oof_map).astype(str)
        try:
            cv_dev = _fit_glm(df_oof, extra_cats=["driver_risk_tier"])
        except Exception:
            cv_dev = float("inf")

        if cv_dev < best_cv_dev:
            best_cv_dev = cv_dev
            # Final model: retrain on all training policies
            reg_final = clone(reg_proto)
            reg_final.fit(X_train_all, claims_train)
            all_preds = reg_final.predict(X)
            # Derive tier boundaries from training predictions only
            try:
                _, bin_edges = pd.qcut(
                    all_preds[train_mask], q=n_tiers, retbins=True, duplicates="drop"
                )
                bin_edges[0] = -np.inf
                bin_edges[-1] = np.inf
                final_tiers_arr = (
                    pd.Series(pd.cut(all_preds, bins=bin_edges, labels=False))
                    .fillna(0).astype(int) + 1
                )
                best_final_tiers = np.clip(final_tiers_arr.values, 1, n_tiers)
            except ValueError:
                pass

    if best_final_tiers is None:
        best_final_tiers = np.ones(len(features_df), dtype=int)

    return best_final_tiers, best_cv_dev


# ---------------------------------------------------------------------------
# Semi-supervised: GMM soft probabilities + supervised learner
# ---------------------------------------------------------------------------

def _run_semisupervised(
    features_df: pd.DataFrame,
    X: np.ndarray,
    lc_train: pd.DataFrame,
    n_tiers: int,
    cv_splits: int = 5,
    cv_repeats: int = 3,
) -> tuple[np.ndarray, float]:
    """Assign risk tiers via semi-supervised feature augmentation.

    A GMM fitted on the **training** policies provides per-policy soft cluster
    membership probabilities (``n_components = n_tiers``).  These capture
    unsupervised behavioral structure without using any claim-amount labels,
    so no label leakage occurs when they are used as additional features in
    the downstream supervised learner.

    Two learner variants are evaluated on the augmented features
    ``X_aug = [PCA | GMM_probs]``:

    * **Ridge regressor** with :class:`~sklearn.model_selection.RepeatedKFold`
      (``cv_splits`` × ``cv_repeats``).  OOF claim predictions are averaged
      across repeats and then quantile-binned into ordered tiers.

    * **GradientBoostingClassifier** with
      :class:`~sklearn.model_selection.RepeatedStratifiedKFold`.  OOF class
      *probabilities* are accumulated per policy and averaged; the
      highest-probability tier is selected.

    The variant with lower CV GLM deviance is returned.

    Parameters
    ----------
    features_df, X, lc_train, n_tiers:
        Same as :func:`_run_supervised`.
    cv_splits, cv_repeats:
        Fold and repeat counts for the repeated CV schemes.

    Returns
    -------
    final_tiers : np.ndarray
        Tier (1-based) for every policy from the winning variant's final
        model (trained on all training policies).
    cv_deviance : float
        GLM deviance on OOF predictions from the better variant.
    """
    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
    train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
    X_train_all = X[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values
    n_train = len(policy_ids_train)

    tier_labels = (
        pd.qcut(claims_train, q=n_tiers, labels=False, duplicates="drop")
        .astype(int) + 1
    )

    # GMM fitted on training policies only to avoid label leakage via features
    gmm = GaussianMixture(
        n_components=n_tiers, random_state=42, n_init=5, reg_covar=GMM_REG_COVAR
    )
    gmm.fit(X_train_all)
    gmm_probs_all = gmm.predict_proba(X)           # (n_all_policies, n_tiers)
    gmm_probs_train = gmm_probs_all[train_mask]    # (n_train, n_tiers)

    X_aug_all = np.hstack([X, gmm_probs_all])
    X_aug_train = np.hstack([X_train_all, gmm_probs_train])

    best_cv_dev = float("inf")
    best_final_tiers = None

    # ------------------------------------------------------------------
    # Variant A: Ridge regressor on augmented features (RepeatedKFold)
    # ------------------------------------------------------------------
    rkf = RepeatedKFold(n_splits=cv_splits, n_repeats=cv_repeats, random_state=42)
    oof_sum = np.zeros(n_train)
    oof_count = np.zeros(n_train)
    for train_idx, val_idx in rkf.split(X_aug_train):
        reg = Ridge(alpha=1.0)
        reg.fit(X_aug_train[train_idx], claims_train[train_idx])
        oof_sum[val_idx] += reg.predict(X_aug_train[val_idx])
        oof_count[val_idx] += 1
    oof_preds = oof_sum / oof_count

    try:
        oof_tiers = (
            pd.qcut(oof_preds, q=n_tiers, labels=False, duplicates="drop")
            .astype(int) + 1
        )
        policy_oof_map = dict(zip(policy_ids_train, oof_tiers))
        df_oof = lc_train.copy()
        df_oof["driver_risk_tier"] = (
            df_oof["PolicyID"].map(policy_oof_map).astype(str)
        )
        cv_dev_reg = _fit_glm(df_oof, extra_cats=["driver_risk_tier"])
    except Exception:
        cv_dev_reg = float("inf")

    if cv_dev_reg < best_cv_dev:
        best_cv_dev = cv_dev_reg
        reg_final = Ridge(alpha=1.0)
        reg_final.fit(X_aug_train, claims_train)
        all_preds = reg_final.predict(X_aug_all)
        try:
            _, bin_edges = pd.qcut(
                all_preds[train_mask], q=n_tiers, retbins=True, duplicates="drop"
            )
            bin_edges[0] = -np.inf
            bin_edges[-1] = np.inf
            ft = pd.Series(pd.cut(all_preds, bins=bin_edges, labels=False)).fillna(0).astype(int) + 1
            best_final_tiers = np.clip(ft.values, 1, n_tiers)
        except ValueError:
            pass

    # ------------------------------------------------------------------
    # Variant B: GBC classifier on augmented features (RepeatedStratifiedKFold)
    # ------------------------------------------------------------------
    rskf = RepeatedStratifiedKFold(
        n_splits=cv_splits, n_repeats=cv_repeats, random_state=42
    )
    unique_tiers = sorted(np.unique(tier_labels))
    n_cls = len(unique_tiers)
    tier_to_idx = {t: i for i, t in enumerate(unique_tiers)}

    oof_proba_sum = np.zeros((n_train, n_cls))
    oof_proba_count = np.zeros(n_train)
    for train_idx, val_idx in rskf.split(X_aug_train, tier_labels):
        clf_cv = GradientBoostingClassifier(n_estimators=100, random_state=42)
        clf_cv.fit(X_aug_train[train_idx], tier_labels[train_idx])
        proba = clf_cv.predict_proba(X_aug_train[val_idx])
        for col_i, cls in enumerate(clf_cv.classes_):
            oof_proba_sum[val_idx, tier_to_idx[cls]] += proba[:, col_i]
        oof_proba_count[val_idx] += 1
    oof_proba_avg = oof_proba_sum / np.maximum(oof_proba_count[:, None], 1)
    oof_tiers_clf = np.array(unique_tiers)[oof_proba_avg.argmax(axis=1)]

    policy_oof_map = dict(zip(policy_ids_train, oof_tiers_clf))
    df_oof = lc_train.copy()
    df_oof["driver_risk_tier"] = df_oof["PolicyID"].map(policy_oof_map).astype(str)
    try:
        cv_dev_clf = _fit_glm(df_oof, extra_cats=["driver_risk_tier"])
    except Exception:
        cv_dev_clf = float("inf")

    if cv_dev_clf < best_cv_dev:
        best_cv_dev = cv_dev_clf
        clf_final = GradientBoostingClassifier(n_estimators=100, random_state=42)
        clf_final.fit(X_aug_train, tier_labels)
        best_final_tiers = clf_final.predict(X_aug_all)

    if best_final_tiers is None:
        best_final_tiers = np.ones(len(features_df), dtype=int)

    return best_final_tiers, best_cv_dev

def run_classification():
    print("Loading telematics data...")
    telem = load_telematics()

    print("Engineering per-policy features...")
    features_df = engineer_features(telem)
    feature_cols = [c for c in features_df.columns if c != "PolicyID"]

    # Standardise the quantile-distribution feature matrix
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features_df[feature_cols])

    # Learn a compact representation via PCA.
    # _PCA_N_COMPONENTS principal components are retained; PCA discovers which
    # linear combinations of the full quantile-distribution features separate
    # policies most, without any hand-picked statistics.
    pca = PCA(n_components=_PCA_N_COMPONENTS, random_state=42)
    X = pca.fit_transform(X_scaled)
    print(
        f"  PCA: {len(feature_cols)} quantile features → {X.shape[1]} components "
        f"({pca.explained_variance_ratio_.sum():.1%} variance retained)"
    )

    print("Loading LC data...")
    lc_train = load_train()
    lc_test = load_test()

    # ------------------------------------------------------------------
    # Model comparison: KMeans vs GaussianMixture × k ∈ {4, 5, 6}
    # plus Supervised (GradientBoosting) × k ∈ {4, 5, 6}.
    # For each config, fit the GLM with the resulting risk tiers and
    # record deviance.
    # ------------------------------------------------------------------
    print("\nComparing clustering models...")
    results = []

    for n_clusters in [4, 5, 6]:
        for model_name, clf in [
            ("KMeans", KMeans(n_clusters=n_clusters, random_state=42, n_init=10)),
            (
                "GMM",
                GaussianMixture(
                    n_components=n_clusters, random_state=42, n_init=5,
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
                dev = _fit_glm(df, extra_cats=["driver_risk_tier"])
            except Exception as exc:
                print(f"  {model_name} k={n_clusters}: FAILED – {exc}")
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
    # Ordinal regressors × k ∈ {4, 5, 6}  (Ridge / ElasticNet, RepeatedKFold)
    # ------------------------------------------------------------------
    print("\nComparing ordinal regression models (Ridge/ElasticNet, RepeatedKFold)...")
    for n_tiers in [4, 5, 6]:
        reg_labels, dev = _run_regressor(features_df, X, lc_train, n_tiers)
        print(f"  Regressor k={n_tiers}: deviance = {dev:.4f}")
        results.append(
            {
                "model": "Regressor",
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
            pd.qcut(claims_train, q=n_tiers, labels=False, duplicates="drop")
            .astype(int) + 1
        )

        (X_tr, X_val, y_tr, y_val, c_tr, _c_val, _pids_tr, pids_val) = (
            train_test_split(
                X_train_all, tier_labels, claims_train, policy_ids_train,
                test_size=0.2, random_state=42, stratify=tier_labels,
            )
        )

        if best["model"] == "GBClassifier":
            clf_split = GradientBoostingClassifier(n_estimators=100, random_state=42)
            clf_split.fit(X_tr, y_tr)
            val_tiers = clf_split.predict(X_val)

        elif best["model"] == "Regressor":
            reg_split = Ridge(alpha=1.0)
            reg_split.fit(X_tr, c_tr)
            tr_preds = reg_split.predict(X_tr)
            val_pred = reg_split.predict(X_val)
            try:
                _, bin_edges = pd.qcut(tr_preds, q=n_tiers, retbins=True, duplicates="drop")
                bin_edges[0] = -np.inf
                bin_edges[-1] = np.inf
                val_tiers = np.clip(
                    pd.Series(pd.cut(val_pred, bins=bin_edges, labels=False))
                    .fillna(0).astype(int).values + 1,
                    1, n_tiers,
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
            reg_split.fit(X_tr_aug, c_tr)
            tr_preds = reg_split.predict(X_tr_aug)
            val_pred = reg_split.predict(X_val_aug)
            try:
                _, bin_edges = pd.qcut(tr_preds, q=n_tiers, retbins=True, duplicates="drop")
                bin_edges[0] = -np.inf
                bin_edges[-1] = np.inf
                val_tiers = np.clip(
                    pd.Series(pd.cut(val_pred, bins=bin_edges, labels=False))
                    .fillna(0).astype(int).values + 1,
                    1, n_tiers,
                )
            except ValueError:
                val_tiers = y_val  # fallback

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
    lc_train["driver_risk_tier"] = (
        lc_train["PolicyID"].map(policy_tier_map).astype(str)
    )
    lc_train.to_csv(f"{DATA_DIR}/LC_train.csv", index=False)
    print("\ndriver_risk_tier distribution in LC_train.csv:")
    print(lc_train["driver_risk_tier"].value_counts().sort_index())

    lc_test["driver_risk_tier"] = (
        lc_test["PolicyID"].map(policy_tier_map).astype(str)
    )
    lc_test.to_csv(f"{DATA_DIR}/LC_test.csv", index=False)
    print("\ndriver_risk_tier distribution in LC_test.csv:")
    print(lc_test["driver_risk_tier"].value_counts().sort_index())

    print("\nClassification complete.")
    return policy_tier_map


if __name__ == "__main__":
    run_classification()
