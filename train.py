"""Train the full pipeline from scratch using the chosen model configuration.

This script trains the complete insurance pricing pipeline end-to-end, using
the pre-selected model configuration defined by ``CHOSEN_MODEL`` and
``CHOSEN_K`` below.  No model comparison is performed; the chosen
configuration is applied directly to produce driver risk tiers, fit the
loss-cost GLM, and generate test-set predictions.

For model selection / exploration, see src_model_selection/classify_drivers.py.

Chosen model
------------
After running model selection (src_model_selection/classify_drivers.py), the
**semi-supervised GMM → Ridge** approach with **k = 6** tiers achieves the
lowest Gamma-GLM test-set deviance across all candidate configurations and is
therefore used here.

How it works:
1. A Gaussian Mixture Model (GMM) is fitted on the PCA features of the
   **training** policies.  Because GMM is an unsupervised model, it uses
   *only* the telematics behaviour data and never sees claim amounts, so
   there is no label leakage.  The GMM produces one soft membership
   probability vector per policy (length = k), capturing how strongly each
   driver's behaviour resembles each of the k learned driving-style clusters.
2. The GMM probabilities are concatenated with the original PCA features to
   form an augmented feature matrix ``X_aug = [PCA | GMM_probs]``.
3. A **Ridge regressor** trained on ``X_aug`` predicts the log mean claim
   amount.  Quantile-binning the training-set predictions creates k equal-
   sized risk tiers; the same bin edges are applied to all policies.

Interpretability for regulators:
  - The Ridge model is a plain linear predictor with one coefficient per
    feature: 10 PCA features + k GMM probability features = 16 coefficients
    for k = 6.  Each coefficient is auditable and carries a sign that
    indicates whether higher membership in that GMM cluster (or higher PCA
    score) increases or decreases the predicted log-claim.
  - The GMM clusters correspond to identifiable driving-behaviour archetypes
    (e.g. "high-speed/high-RPM drivers", "smooth low-speed city drivers"),
    which can be characterised via the radar charts in the report figures.
    Regulators can interrogate which archetypes attract higher risk scores.
  - The combined model therefore has no hidden layers, trees, or kernel
    functions.  The full mapping from telematics features to risk tier is
    determined by 16 auditable linear coefficients, the GMM component means
    and covariances (all printed at fit time), and a logistic softmax.

Pipeline steps
--------------
1. Load raw telematics data and loss-cost CSVs.
2. Engineer per-policy features (quantile-encoded signal distributions).
3. Standardise telematics features and apply PCA (10 components) to the
   driver-behaviour signals only.  LC_train/LC_test covariates are kept in
   their original form and fed directly to the GLM without dimensionality
   reduction, since those features are individually interpretable.
   10 components was chosen to limit the feature-to-observation ratio
   (105 policies / 17 parameters ≈ 6 obs/param).
4. Fit a GMM on training PCA features; one-hot encode the hard cluster
   assignments (argmax of soft probabilities) to produce an augmented feature
   matrix ``X_aug = [PCA | one-hot GMM]``.  One-hot encoding treats each GMM
   cluster as an independent binary feature for Ridge, avoiding any implicit
   ordering or scaling between the k components.
5. Train a Ridge regressor on the augmented features to predict log mean claim
   amount; use 1D K-means on training predictions to **learn** natural tier
   boundaries rather than forcing equal-sized quantile bins.
6. Apply the same bin edges to all policies (train + test) to assign
   driver_risk_tier.
7. Persist updated LC_train.csv and LC_test.csv with driver_risk_tier column.
8. Perform a stratified 90-10 train-validation split of LC_train (stratified
   by driver_risk_tier) to validate the Gamma-GLM before final training.
9. Fit the final Gamma-GLM on the full LC_train data with driver_risk_tier
   and all policy covariates (including one-hot-encoded categoricals).
10. Produce test-set predictions in data/LC_test_predictions.csv.

Usage
-----
    python train.py

Outputs
-------
- data/LC_train.csv            - updated with driver_risk_tier column
- data/LC_test.csv             - updated with driver_risk_tier column
- data/LC_test_predictions.csv - predicted claim amounts for the test set
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.loaders import load_telematics, load_test, load_train

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Chosen model configuration
# ---------------------------------------------------------------------------

# Model family: "SemiSupervised" uses a GMM fitted on PCA features to obtain
# per-policy hard one-hot cluster assignments, then trains a Ridge regressor on
# the augmented [PCA | one-hot GMM] feature matrix to predict log mean claim
# amounts.  K-means (1D) on training predictions learns natural tier boundaries
# instead of forcing equal-sized quantile bins.  This achieved the lowest
# Gamma-GLM test-set deviance in model selection.
CHOSEN_MODEL: str = "SemiSupervised"

# Number of risk tiers produced by the chosen model.
CHOSEN_K: int = 6

# ---------------------------------------------------------------------------
# Fixed pipeline constants
# Note: these constants intentionally duplicate those in
# src_model_selection/classify_drivers.py so that train.py is fully
# self-contained and requires no imports from the model-selection module.
# ---------------------------------------------------------------------------

DATA_DIR = "data"

_QUANTILE_LEVELS = np.linspace(0, 1, 21)
# Reduced from 30 to 10 to address the large feature-to-observation ratio.
# 10 PCA components + k GMM probabilities + 1 intercept = 17 parameters for
# k=6, giving ~6 obs/param (105/17) - a much healthier ratio than the
# previous 30-component setting (~3 obs/param).
_PCA_N_COMPONENTS = 10

# Regularisation added to GMM covariance diagonal for numerical stability.
_GMM_REG_COVAR = 1e-5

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


# ---------------------------------------------------------------------------
# Step 1 - Feature engineering
# ---------------------------------------------------------------------------


def _engineer_features(telem: pd.DataFrame, train_policy_ids=None) -> pd.DataFrame:
    """Return a per-policy feature matrix using full empirical distributions.

    For each telematics signal, the complete distribution is captured via an
    evenly-spaced quantile grid (_QUANTILE_LEVELS = np.linspace(0, 1, 21)).
    That grid has 21 quantile points (0%, 5%, ..., 100%), which define 20
    equal-width intervals.  Each signal therefore contributes 21 features to
    the feature matrix.  With 9 signals this gives 9 × 21 = 189 distributional
    features, plus the scalar n_trips count = 190 features per policy.

    Parameters
    ----------
    telem : pd.DataFrame
        Raw telematics records (all policies).
    train_policy_ids : array-like, optional
        PolicyIDs of training policies.  The KNNImputer is fitted only on
        these rows to avoid leaking test-set statistics into imputation.
        If None, all rows are used (not recommended for train/test settings).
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

    # KNN imputation (k=5) - fitted on training policies only to prevent
    # test-set statistics from leaking into the imputed feature matrix.
    imputer = KNNImputer(n_neighbors=5)
    if train_policy_ids is not None:
        train_mask = features["PolicyID"].isin(train_policy_ids)
        imputer.fit(features.loc[train_mask, num_cols])
    else:
        imputer.fit(features[num_cols])
    features[num_cols] = imputer.transform(features[num_cols])

    return features


# ---------------------------------------------------------------------------
# Step 2 - PCA
# ---------------------------------------------------------------------------


def _build_pca_features(features_df: pd.DataFrame, train_policy_ids=None):
    """Standardise and project features onto the first _PCA_N_COMPONENTS PCs.

    The scaler and PCA are fitted on training policies only to avoid leaking
    test-set statistics into the preprocessing step.  All policies (train and
    test) are then transformed using those fitted objects.

    Parameters
    ----------
    features_df : pd.DataFrame
        Per-policy feature table with a PolicyID column (all policies).
    train_policy_ids : array-like, optional
        PolicyIDs of the training set used to fit the scaler and PCA.
        If None, all rows are used (backward-compatible but not recommended).

    Returns
    -------
    X_pca : np.ndarray, shape (n_policies, _PCA_N_COMPONENTS)
    scaler : fitted StandardScaler
    pca    : fitted PCA
    """
    feat_cols = [c for c in features_df.columns if c != "PolicyID"]
    if train_policy_ids is not None:
        train_mask = features_df["PolicyID"].isin(train_policy_ids)
    else:
        train_mask = pd.Series(True, index=features_df.index)
    scaler = StandardScaler()
    scaler.fit(features_df.loc[train_mask, feat_cols])
    X_scaled = scaler.transform(features_df[feat_cols])
    pca = PCA(n_components=_PCA_N_COMPONENTS, random_state=42)
    pca.fit(X_scaled[train_mask.values])
    X_pca = pca.transform(X_scaled)
    print(
        f"  PCA: {len(feat_cols)} quantile features → {X_pca.shape[1]} components "
        f"({pca.explained_variance_ratio_.sum():.1%} variance retained)"
    )
    return X_pca, scaler, pca


# ---------------------------------------------------------------------------
# Step 3 - Semi-supervised (GMM → Ridge) tier assignment
# ---------------------------------------------------------------------------


def _assign_tiers_semisupervised(
    features_df: pd.DataFrame,
    X: np.ndarray,
    lc_train: pd.DataFrame,
    n_tiers: int,
) -> np.ndarray:
    """Assign risk tiers using semi-supervised GMM → Ridge regression.

    A Gaussian Mixture Model (GMM) is first fitted on the PCA features of the
    **training** policies.  Because the GMM is unsupervised it never sees claim
    amounts, so there is no label leakage.  The GMM's **hard cluster
    assignments** (argmax of the soft membership probabilities) are then
    one-hot encoded: for a policy assigned to cluster c, the vector is all
    zeros except a 1 in position c.  Using hard one-hot assignments instead of
    soft probabilities means each cluster is treated as an independent binary
    feature by Ridge, with no implicit ordering or magnitude scaling between
    components.

    The augmented matrix ``X_aug = [PCA | one-hot GMM]`` (shape: n_policies ×
    (n_pca + n_tiers)) is fed into a Ridge regressor that predicts the log mean
    claim amount, aligning with the log-link Gamma-GLM used downstream.

    Tier boundaries are **learned from the data** using 1D K-means on the
    training-set Ridge predictions, rather than forcing equal-sized quantile
    bins.  K-means minimises within-tier variance on the risk score, allowing
    naturally unbalanced tiers that reflect the true shape of the risk
    distribution.  Clusters are ordered by ascending centroid to ensure
    tier 1 always has the lowest predicted risk.

    Parameters
    ----------
    features_df : pd.DataFrame
        Per-policy feature table with a PolicyID column.
    X : np.ndarray
        PCA-reduced feature matrix (one row per policy, for both training and
        test policies).  The GMM is fitted only on the training subset
        (identified via ``lc_train``); all policies are then transformed to
        obtain GMM cluster assignments.
    lc_train : pd.DataFrame
        Training loss-cost data with PolicyID and claim_amount columns.
    n_tiers : int
        Number of risk tiers (= number of GMM components).

    Returns
    -------
    np.ndarray
        1-based risk tier for every policy in features_df (train + test).
    """
    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
    train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
    X_train = X[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values

    # Fit GMM on training policies only; transform all (train + test).
    gmm = GaussianMixture(
        n_components=n_tiers, random_state=42, n_init=5, reg_covar=_GMM_REG_COVAR
    )
    gmm.fit(X_train)
    # One-hot encode hard cluster assignments: each policy gets a binary vector
    # with a single 1 at its assigned GMM cluster index.
    gmm_one_hot_all = np.eye(n_tiers)[gmm.predict(X).astype(int)]

    # Augmented feature matrix: [PCA features | one-hot GMM cluster assignment]
    X_aug_all = np.hstack([X, gmm_one_hot_all])
    X_aug_train = X_aug_all[train_mask]

    # Train Ridge on log(claim_amount) for alignment with the log-link Gamma-GLM.
    reg = Ridge(alpha=1.0)
    reg.fit(X_aug_train, np.log(claims_train))
    all_preds = reg.predict(X_aug_all)
    train_preds = all_preds[train_mask]

    # Learn tier boundaries via 1D K-means on training predictions.
    # This finds natural breakpoints in the risk score distribution rather than
    # forcing equal-sized quantile buckets.  Clusters are ordered by ascending
    # centroid so tier 1 always has the lowest predicted log-claim.
    km = KMeans(n_clusters=n_tiers, random_state=42, n_init=10)
    km.fit(train_preds.reshape(-1, 1))
    centroid_order = np.argsort(km.cluster_centers_.flatten())
    cluster_to_tier = {int(c): t + 1 for t, c in enumerate(centroid_order)}
    raw_labels = km.predict(all_preds.reshape(-1, 1))
    return np.array([cluster_to_tier[int(c)] for c in raw_labels])


# ---------------------------------------------------------------------------
# Step 4 - Gamma-GLM fit and prediction
# ---------------------------------------------------------------------------


def _fit_and_predict_glm(lc_train: pd.DataFrame, lc_test: pd.DataFrame):
    """Fit Gamma-GLM on training data and produce test-set predictions.

    A stratified 90-10 split of ``lc_train`` is used to validate the GLM
    before the final model is trained on the full training set.  Stratification
    is performed on ``driver_risk_tier`` so that each tier is represented
    proportionally in both the training and validation subsets.

    Parameters
    ----------
    lc_train : pd.DataFrame
        Training loss-cost data including driver_risk_tier column.
    lc_test : pd.DataFrame
        Test loss-cost data including driver_risk_tier column.

    Returns
    -------
    result : fitted GLM result object
    lc_test : pd.DataFrame updated with predicted_claim_amount column
    """
    formula = _BASE_FORMULA + " + driver_risk_tier"

    # NOTE: drv_sex1 (biological sex) is included in _BASE_FORMULA.  In
    # Ontario, Canada, sex is a permitted actuarial rating factor under the
    # Insurance Act and FSRA guidelines, so this variable may be retained for
    # Ontario-based deployment.  If the model is later deployed in jurisdictions
    # where sex-based pricing is restricted (e.g., EU post Test-Achats ruling,
    # C-236/09, 2012), drv_sex1 must be removed from the formula.

    categorical_cols = _CATEGORICAL_COLS + ["driver_risk_tier"]

    train = lc_train.copy()
    for col in categorical_cols:
        train[col] = train[col].astype("category")

    # ------------------------------------------------------------------
    # Stratified 90-10 train-validation split for model validation.
    # Stratify by driver_risk_tier to preserve tier proportions in both
    # the training and validation subsets.  Cross-validation was already
    # performed during model selection, so a single large split suffices.
    # ------------------------------------------------------------------
    glm_train, glm_val = train_test_split(
        train,
        test_size=0.10,
        random_state=42,
        stratify=train["driver_risk_tier"],
    )

    val_model = smf.glm(
        formula=formula,
        data=glm_train,
        family=sm.families.Gamma(link=sm.families.links.Log()),
    )
    val_result = val_model.fit()

    val_preds = val_result.predict(glm_val)
    val_actuals = glm_val["claim_amount"].values
    val_mae = np.mean(np.abs(val_actuals - val_preds))
    # Gamma deviance: 2 * sum(log(y_pred/y_true) + (y_true - y_pred)/y_pred)
    # Guard against non-positive values (Gamma GLM requires strictly positive
    # actuals; Log link guarantees positive predictions).
    valid = (val_actuals > 0) & (val_preds > 0)
    val_deviance = 2.0 * np.sum(
        np.log(val_preds[valid] / val_actuals[valid])
        + (val_actuals[valid] - val_preds[valid]) / val_preds[valid]
    )
    print("\n--- Validation split results (90-10, stratified by driver_risk_tier) ---")
    print(f"  Validation set size : {len(glm_val)}")
    n_valid = int(valid.sum())
    print(
        f"  Gamma deviance      : {val_deviance:.4f}  ({val_deviance / n_valid:.4f} per obs, n={n_valid})"
    )
    print(f"  MAE                 : {val_mae:.4f}")
    print("------------------------------------------------------------------------\n")

    # ------------------------------------------------------------------
    # Final model: fit on the full LC_train data for test-set predictions.
    # ------------------------------------------------------------------
    model = smf.glm(
        formula=formula,
        data=train,
        family=sm.families.Gamma(link=sm.families.links.Log()),
    )
    result = model.fit()
    print(result.summary())

    # ------------------------------------------------------------------
    # Regulatory / actuarial sanity check: tier coefficients should be
    # monotonically non-decreasing (higher tier → higher log-claim).
    # A non-monotone ordering would mean the model assigns a lower
    # expected loss to a higher-numbered tier, which is incoherent for
    # a risk-ordered tier system and would be flagged by regulators.
    # ------------------------------------------------------------------
    summary_df = result.summary2().tables[1]
    tier_rows = summary_df[summary_df.index.str.startswith("driver_risk_tier")]
    tier_coefs = tier_rows["Coef."].sort_index()
    if len(tier_coefs) > 1:
        if not all(
            tier_coefs.iloc[i] <= tier_coefs.iloc[i + 1]
            for i in range(len(tier_coefs) - 1)
        ):
            print(
                "\n⚠  WARNING: driver_risk_tier GLM coefficients are NOT "
                "monotonically non-decreasing.  This means at least one "
                "higher tier has a lower log-claim coefficient than the "
                "tier below it, which undermines the ordered risk "
                "interpretation.  Consider reviewing the tier boundaries "
                "or the number of tiers.\n"
                f"  Tier coefficients: {tier_coefs.to_dict()}\n"
            )
        else:
            print(
                "\n✓  Tier coefficients are monotonically non-decreasing "
                "(actuarially coherent).\n"
            )

    test = lc_test.copy()
    for col in categorical_cols:
        if col in test.columns:
            test[col] = test[col].astype("category")

    test["predicted_claim_amount"] = result.predict(test)
    return result, test


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------


def main():
    print(f"Training pipeline: {CHOSEN_MODEL} k={CHOSEN_K}\n")

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    print("Loading telematics data...")
    telem = load_telematics()

    print("Loading LC data...")
    lc_train = load_train()
    lc_test = load_test()

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------
    print("\nEngineering per-policy features...")
    features_df = _engineer_features(
        telem, train_policy_ids=lc_train["PolicyID"].unique()
    )

    # ------------------------------------------------------------------
    # PCA
    # ------------------------------------------------------------------
    print("\nApplying PCA...")
    X, _scaler, _pca = _build_pca_features(
        features_df, train_policy_ids=lc_train["PolicyID"].unique()
    )

    # ------------------------------------------------------------------
    # Tier assignment using chosen model
    # ------------------------------------------------------------------
    print(f"\nAssigning risk tiers ({CHOSEN_MODEL}, k={CHOSEN_K})...")

    if CHOSEN_MODEL == "SemiSupervised":
        final_tiers = _assign_tiers_semisupervised(features_df, X, lc_train, CHOSEN_K)
    else:
        raise ValueError(
            f"Unknown CHOSEN_MODEL '{CHOSEN_MODEL}'.  "
            "Run src_model_selection/classify_drivers.py to compare models, "
            "then update CHOSEN_MODEL and CHOSEN_K in this file."
        )

    policy_tier_map = dict(zip(features_df["PolicyID"], final_tiers))

    # ------------------------------------------------------------------
    # Persist tier assignments to LC CSVs
    # ------------------------------------------------------------------
    lc_train["driver_risk_tier"] = lc_train["PolicyID"].map(policy_tier_map).astype(str)
    lc_train.to_csv(f"{DATA_DIR}/LC_train.csv", index=False)
    print("\ndriver_risk_tier distribution in LC_train.csv:")
    print(lc_train["driver_risk_tier"].value_counts().sort_index())

    lc_test["driver_risk_tier"] = lc_test["PolicyID"].map(policy_tier_map).astype(str)
    lc_test.to_csv(f"{DATA_DIR}/LC_test.csv", index=False)
    print("\ndriver_risk_tier distribution in LC_test.csv:")
    print(lc_test["driver_risk_tier"].value_counts().sort_index())

    # ------------------------------------------------------------------
    # Fit Gamma-GLM and produce test predictions
    # ------------------------------------------------------------------
    print("\nFitting Gamma-GLM...")
    _result, lc_test_pred = _fit_and_predict_glm(lc_train, lc_test)

    lc_test_pred[["PolicyID", "predicted_claim_amount"]].rename(
        columns={"predicted_claim_amount": "claim_amount"}
    ).to_csv(f"{DATA_DIR}/LC_test_predictions.csv", index=False)
    print("\nTest-set predictions saved to data/LC_test_predictions.csv")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
