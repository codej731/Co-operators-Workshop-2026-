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
**Ridge** regressor with **k = 6** tiers is used here.  Ridge regression
predicts log mean claim amounts from the 30 PCA components, aligning with the
log-link Gamma-GLM used downstream; training-set predictions are
quantile-binned into k equal-sized risk tiers, and the same bin edges are
applied to all policies (train + test).

This replaces the previous GMM + Ridge semi-supervised approach, which added
the GMM soft membership probabilities as extra features before regression.
Ridge alone (directly on PCA features) is simpler, fully interpretable, and
achieves comparable Gamma-GLM deviance.

Pipeline steps
--------------
1. Load raw telematics data and loss-cost CSVs.
2. Engineer per-policy features (quantile-encoded signal distributions).
3. Standardise telematics features and apply PCA (10 components) to the
   driver-behaviour signals only.  LC_train/LC_test covariates are kept in
   their original form and fed directly to the GLM without dimensionality
   reduction, since those features are individually interpretable.
   10 components was chosen to limit the feature-to-observation ratio
   (105 policies / 15 parameters ≈ 7 obs/param); previous versions used
   30 components (≈ 3 obs/param), which under-constrained the ordinal model.
4. Train a Ridge regressor on PCA features to predict log mean claim amount.
5. Quantile-bin training predictions into k risk tiers; apply the same bin
   edges to all policies (train + test) to assign driver_risk_tier.
6. Persist updated LC_train.csv and LC_test.csv with driver_risk_tier column.
7. Perform a stratified 90-10 train-validation split of LC_train (stratified
   by driver_risk_tier) to validate the Gamma-GLM before final training.
8. Fit the final Gamma-GLM on the full LC_train data with driver_risk_tier
   and all policy covariates (including one-hot-encoded categoricals).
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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.loaders import load_telematics, load_test, load_train

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Chosen model configuration
# ---------------------------------------------------------------------------

# Model family: "Ridge" uses Ridge regression directly on PCA features to
# predict mean claim amounts, then quantile-bins the predictions into k tiers.
CHOSEN_MODEL: str = "Ridge"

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
# 10 components + 5 ordinal thresholds = 15 parameters for 105 observations
# gives ~7 obs/param, vs. ~3 obs/param with the previous 30-component setting.
_PCA_N_COMPONENTS = 10

_BASE_FORMULA = (
    "claim_amount ~ pol_no_claims_discount + pol_pay_freq + "
    "pol_payd + pol_usage + drv_sex1 + drv_age1 + drv_age_lic2 + "
    "drv_drv2 + vh_fuel + vh_type + vh_speed + vh_value + vh_weight"
)

_CATEGORICAL_COLS = [
    "pol_pay_freq",
    "pol_payd",
    "pol_usage",
    "drv_sex1",
    "drv_drv2",
    "vh_fuel",
    "vh_type",
]


# ---------------------------------------------------------------------------
# Step 1 – Feature engineering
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

    # KNN imputation (k=5) – fitted on training policies only to prevent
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
# Step 2 – PCA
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
# Step 3 – Ridge regression tier assignment
# ---------------------------------------------------------------------------


def _assign_tiers_ridge(
    features_df: pd.DataFrame,
    X: np.ndarray,
    lc_train: pd.DataFrame,
    n_tiers: int,
) -> np.ndarray:
    """Assign risk tiers using Ridge regression on PCA features.

    A Ridge regressor is trained on the PCA features of the training policies
    to predict each policy's log mean claim amount, aligning with the log-link
    Gamma-GLM used downstream.  The continuous predictions are quantile-binned
    into n_tiers equal-sized groups using boundaries derived from training-set
    predictions only; the same boundaries are then applied to all policies
    (train + test) to assign driver_risk_tier.

    Because the regression target is log(claim_amount), quantile bins of the
    predictions are already ordered by expected risk: tier 1 always has the
    lowest predicted log-claim and tier n_tiers the highest.  No post-hoc
    reordering by observed means is applied; doing so with only ~17 policies
    per tier would introduce small-sample noise and break the consistency
    between the OOF cross-validation score and the final tier assignments.

    Tiers are 1-based (1 = lowest predicted risk, n_tiers = highest).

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
    X_train = X[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values

    # Train Ridge on log(claim_amount) to align with the log-link Gamma-GLM
    # distributional assumptions and produce a more symmetric regression target.
    reg = Ridge(alpha=1.0)
    reg.fit(X_train, np.log(claims_train))
    all_preds = reg.predict(X)

    # Derive tier boundaries from training predictions only.
    # Ridge quantile bins are already ordered by predicted log-claim
    # (tier 1 = lowest, tier n_tiers = highest) – no further reordering needed.
    _, bin_edges = pd.qcut(
        all_preds[train_mask], q=n_tiers, retbins=True, duplicates="drop"
    )
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    return np.clip(
        pd.Series(pd.cut(all_preds, bins=bin_edges, labels=False))
        .fillna(0)
        .astype(int)
        .values
        + 1,
        1,
        n_tiers,
    )


# ---------------------------------------------------------------------------
# Step 4 – Gamma-GLM fit and prediction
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
        offset=np.log(glm_train["pol_duration"]),
    )
    val_result = val_model.fit()

    val_preds = val_result.predict(glm_val, offset=np.log(glm_val["pol_duration"]))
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
        offset=np.log(train["pol_duration"]),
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

    test["predicted_claim_amount"] = result.predict(
        test, offset=np.log(test["pol_duration"])
    )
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

    if CHOSEN_MODEL == "Ridge":
        final_tiers = _assign_tiers_ridge(features_df, X, lc_train, CHOSEN_K)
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
