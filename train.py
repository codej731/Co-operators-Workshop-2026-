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
**SemiSupervised** approach with **k = 6** tiers was found to achieve the
lowest Gamma-GLM deviance across all candidates.  This is the configuration
trained here.

Pipeline steps
--------------
1. Load raw telematics data and loss-cost CSVs.
2. Engineer per-policy features (quantile-encoded signal distributions).
3. Standardise features and apply PCA (30 components).
4. Fit a GMM on training policies (n_components = k); use its soft membership
   probabilities to augment the PCA features.
5. Train a Ridge regressor on augmented features to predict mean claim amount.
6. Quantile-bin training predictions into k risk tiers; apply the same bin
   edges to all policies (train + test) to assign driver_risk_tier.
7. Persist updated LC_train.csv and LC_test.csv with driver_risk_tier column.
8. Fit the Gamma-GLM with driver_risk_tier and all policy covariates.
9. Produce test-set predictions in data/LC_test_predictions.csv.

Usage
-----
    python train.py

Outputs
-------
- data/LC_train.csv            – updated with driver_risk_tier column
- data/LC_test.csv             – updated with driver_risk_tier column
- data/LC_test_predictions.csv – predicted claim amounts for the test set
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.data.loaders import load_telematics, load_test, load_train

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Chosen model configuration
# ---------------------------------------------------------------------------

# Model family: one of "SemiSupervised", "GBClassifier", "Regressor",
# "KMeans", or "GMM".  Change this (and CHOSEN_K) to retrain with a
# different configuration from the model-selection results.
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
_PCA_N_COMPONENTS = 30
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
# Step 1 – Feature engineering
# ---------------------------------------------------------------------------

def _engineer_features(telem: pd.DataFrame) -> pd.DataFrame:
    """Return a per-policy feature matrix using full empirical distributions.

    For each telematics signal, the complete distribution is captured via an
    evenly-spaced quantile grid (_QUANTILE_LEVELS = np.linspace(0, 1, 21)).
    That grid has 21 quantile points (0%, 5%, ..., 100%), which define 20
    equal-width intervals.  Each signal therefore contributes 21 features to
    the feature matrix.  With 7 signals this gives 7 × 21 = 147 distributional
    features, plus the scalar n_trips count = 148 features per policy.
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
    num_cols = [c for c in features.columns if c != "PolicyID"]

    # KNN imputation (k=5) – use the strategy favored by the model-selection
    # comparison in src_model_selection/classify_drivers.py.
    imputer = KNNImputer(n_neighbors=5)
    features[num_cols] = imputer.fit_transform(features[num_cols])

    return features


# ---------------------------------------------------------------------------
# Step 2 – PCA
# ---------------------------------------------------------------------------

def _build_pca_features(features_df: pd.DataFrame):
    """Standardise and project features onto the first _PCA_N_COMPONENTS PCs.

    Returns
    -------
    X_pca : np.ndarray, shape (n_policies, _PCA_N_COMPONENTS)
    scaler : fitted StandardScaler
    pca    : fitted PCA
    """
    feat_cols = [c for c in features_df.columns if c != "PolicyID"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features_df[feat_cols])
    pca = PCA(n_components=_PCA_N_COMPONENTS, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print(
        f"  PCA: {len(feat_cols)} quantile features → {X_pca.shape[1]} components "
        f"({pca.explained_variance_ratio_.sum():.1%} variance retained)"
    )
    return X_pca, scaler, pca


# ---------------------------------------------------------------------------
# Step 3 – SemiSupervised tier assignment (GMM + Ridge)
# ---------------------------------------------------------------------------

def _assign_tiers_semisupervised(
    features_df: pd.DataFrame,
    X: np.ndarray,
    lc_train: pd.DataFrame,
    n_tiers: int,
) -> np.ndarray:
    """Assign risk tiers using the semi-supervised GMM + Ridge approach.

    A GMM fitted on training policies provides soft cluster membership
    probabilities (n_components = n_tiers).  These are concatenated with the
    PCA features to form an augmented feature matrix X_aug = [PCA | GMM_probs].
    A Ridge regressor trained on X_aug predicts mean claim amounts; predictions
    are quantile-binned into n_tiers ordered risk tiers.

    Parameters
    ----------
    features_df : pd.DataFrame
        Per-policy feature table with a PolicyID column.
    X : np.ndarray
        PCA-reduced feature matrix (one row per policy).
    lc_train : pd.DataFrame
        Training loss-cost data with PolicyID and claim_amount columns.
    n_tiers : int
        Number of risk tiers.

    Returns
    -------
    np.ndarray
        1-based risk tier for every policy in features_df (train + test).
    """
    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
    train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
    X_train_all = X[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values

    # Fit GMM on training policies only to avoid leakage
    gmm = GaussianMixture(
        n_components=n_tiers, random_state=42, n_init=5, reg_covar=_GMM_REG_COVAR
    )
    gmm.fit(X_train_all)
    gmm_probs_all = gmm.predict_proba(X)           # (n_all_policies, n_tiers)
    gmm_probs_train = gmm_probs_all[train_mask]    # (n_train_policies, n_tiers)

    X_aug_all = np.hstack([X, gmm_probs_all])
    X_aug_train = np.hstack([X_train_all, gmm_probs_train])

    # Train Ridge regressor on augmented training features
    reg = Ridge(alpha=1.0)
    reg.fit(X_aug_train, claims_train)
    all_preds = reg.predict(X_aug_all)

    # Derive tier boundaries from training predictions only
    _, bin_edges = pd.qcut(
        all_preds[train_mask], q=n_tiers, retbins=True, duplicates="drop"
    )
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    final_tiers_arr = (
        pd.Series(pd.cut(all_preds, bins=bin_edges, labels=False))
        .fillna(0).astype(int) + 1
    )
    return np.clip(final_tiers_arr.values, 1, n_tiers)


# ---------------------------------------------------------------------------
# Step 4 – Gamma-GLM fit and prediction
# ---------------------------------------------------------------------------

def _fit_and_predict_glm(lc_train: pd.DataFrame, lc_test: pd.DataFrame):
    """Fit Gamma-GLM on training data and produce test-set predictions.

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

    categorical_cols = _CATEGORICAL_COLS + ["driver_risk_tier"]

    train = lc_train.copy()
    for col in categorical_cols:
        train[col] = train[col].astype("category")

    model = smf.glm(
        formula=formula,
        data=train,
        family=sm.families.Gamma(link=sm.families.links.Log()),
    )
    result = model.fit()
    print(result.summary())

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
    features_df = _engineer_features(telem)

    # ------------------------------------------------------------------
    # PCA
    # ------------------------------------------------------------------
    print("\nApplying PCA...")
    X, _scaler, _pca = _build_pca_features(features_df)

    # ------------------------------------------------------------------
    # Tier assignment using chosen model
    # ------------------------------------------------------------------
    print(f"\nAssigning risk tiers ({CHOSEN_MODEL}, k={CHOSEN_K})...")

    if CHOSEN_MODEL == "SemiSupervised":
        final_tiers = _assign_tiers_semisupervised(
            features_df, X, lc_train, CHOSEN_K
        )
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

    # ------------------------------------------------------------------
    # Fit Gamma-GLM and produce test predictions
    # ------------------------------------------------------------------
    print("\nFitting Gamma-GLM...")
    _result, lc_test_pred = _fit_and_predict_glm(lc_train, lc_test)

    lc_test_pred.to_csv(f"{DATA_DIR}/LC_test_predictions.csv", index=False)
    print("\nTest-set predictions saved to data/LC_test_predictions.csv")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
