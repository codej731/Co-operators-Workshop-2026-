"""Apply the trained pipeline to new (unseen) data.

On competition day we may receive new telematics parquet files and new
loss-cost CSVs.  This script makes it easy to:

  1. Re-train the full pipeline on the **original** training data so that all
     fitted objects (scaler, PCA, GMM, Ridge, GLM) are available.
  2. Apply those fitted objects to the **new** data to produce risk-tier
     assignments and claim-amount predictions.

Usage
-----
Minimal (new telematics + new LC test CSV in data/):

    python predict.py --new-telematics data/new_telematics.parquet \
                      --new-lc-test data/new_LC_test.csv

Multiple new telematics files:

    python predict.py --new-telematics data/new_part_1.parquet data/new_part_2.parquet \
                      --new-lc-test data/new_LC_test.csv

Optionally replace the training data as well (if the competition provides
updated training labels):

    python predict.py --new-telematics data/new_part_1.parquet \
                      --new-lc-test data/new_LC_test.csv \
                      --new-lc-train data/new_LC_train.csv

Output
------
The file specified by ``--output`` (default ``data/new_predictions.csv``) will
contain ``PolicyID`` and ``claim_amount`` columns for the new test policies.
"""

import argparse
import os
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
from sklearn.preprocessing import StandardScaler

from src.data.loaders import load_telematics, load_train

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Pipeline constants (must match train.py)
# ---------------------------------------------------------------------------

CHOSEN_K: int = 6

_QUANTILE_LEVELS = np.linspace(0, 1, 21)
_PCA_N_COMPONENTS = 10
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
# Feature engineering (mirrors train.py)
# ---------------------------------------------------------------------------


def _engineer_features(telem: pd.DataFrame, train_policy_ids) -> pd.DataFrame:
    """Return a per-policy feature matrix using full empirical distributions."""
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

    imputer = KNNImputer(n_neighbors=5)
    train_mask = features["PolicyID"].isin(train_policy_ids)
    imputer.fit(features.loc[train_mask, num_cols])
    features[num_cols] = imputer.transform(features[num_cols])

    return features


# ---------------------------------------------------------------------------
# PCA (mirrors train.py)
# ---------------------------------------------------------------------------


def _build_pca_features(features_df: pd.DataFrame, train_policy_ids):
    """Standardise and project features onto the first _PCA_N_COMPONENTS PCs."""
    feat_cols = [c for c in features_df.columns if c != "PolicyID"]
    train_mask = features_df["PolicyID"].isin(train_policy_ids)

    scaler = StandardScaler()
    scaler.fit(features_df.loc[train_mask, feat_cols])
    X_scaled = scaler.transform(features_df[feat_cols])

    pca = PCA(n_components=_PCA_N_COMPONENTS, random_state=42)
    pca.fit(X_scaled[train_mask.values])
    X_pca = pca.transform(X_scaled)

    print(
        f"  PCA: {len(feat_cols)} quantile features -> {X_pca.shape[1]} components "
        f"({pca.explained_variance_ratio_.sum():.1%} variance retained)"
    )
    return X_pca, scaler, pca


# ---------------------------------------------------------------------------
# Tier assignment (mirrors train.py)
# ---------------------------------------------------------------------------


def _assign_tiers(features_df, X, lc_train, n_tiers):
    """Assign risk tiers using semi-supervised GMM -> Ridge regression."""
    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
    train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
    X_train = X[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values

    gmm = GaussianMixture(
        n_components=n_tiers, random_state=42, n_init=5, reg_covar=_GMM_REG_COVAR
    )
    gmm.fit(X_train)
    gmm_one_hot_all = np.eye(n_tiers)[gmm.predict(X).astype(int)]

    X_aug_all = np.hstack([X, gmm_one_hot_all])
    X_aug_train = X_aug_all[train_mask]

    reg = Ridge(alpha=1.0)
    reg.fit(X_aug_train, np.log(claims_train))
    all_preds = reg.predict(X_aug_all)
    train_preds = all_preds[train_mask]

    km = KMeans(n_clusters=n_tiers, random_state=42, n_init=10)
    km.fit(train_preds.reshape(-1, 1))
    centroid_order = np.argsort(km.cluster_centers_.flatten())
    cluster_to_tier = {int(c): t + 1 for t, c in enumerate(centroid_order)}
    raw_labels = km.predict(all_preds.reshape(-1, 1))
    return np.array([cluster_to_tier[int(c)] for c in raw_labels])


# ---------------------------------------------------------------------------
# GLM fit + predict (mirrors train.py)
# ---------------------------------------------------------------------------


def _fit_and_predict_glm(lc_train, lc_test, verbose=True):
    """Fit Gamma-GLM on training data and produce test-set predictions."""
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
    if verbose:
        print(result.summary())

    test = lc_test.copy()
    for col in categorical_cols:
        if col in test.columns:
            test[col] = test[col].astype("category")

    test["predicted_claim_amount"] = result.predict(test)
    return result, test


# ---------------------------------------------------------------------------
# Main prediction pipeline
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Apply the trained pipeline to new (unseen) data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--new-telematics",
        nargs="+",
        required=True,
        help="Path(s) to new telematics parquet file(s).",
    )
    parser.add_argument(
        "--new-lc-test",
        required=True,
        help="Path to new loss-cost test CSV (with PolicyID and covariates, "
        "but without claim_amount).",
    )
    parser.add_argument(
        "--new-lc-train",
        default=None,
        help="Path to replacement training loss-cost CSV. If not provided, "
        "the original data/LC_train.csv is used.",
    )
    parser.add_argument(
        "--output",
        default="data/new_predictions.csv",
        help="Output CSV path (default: data/new_predictions.csv).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress detailed GLM summary output.",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load training data (original or replacement)
    # ------------------------------------------------------------------
    if args.new_lc_train:
        print(f"Loading training LC data from {args.new_lc_train}...")
        lc_train = pd.read_csv(args.new_lc_train)
    else:
        print("Loading original training LC data...")
        lc_train = load_train()

    # Remove any pre-existing driver_risk_tier (will be re-assigned)
    if "driver_risk_tier" in lc_train.columns:
        lc_train = lc_train.drop(columns=["driver_risk_tier"])

    # ------------------------------------------------------------------
    # Load new test data
    # ------------------------------------------------------------------
    print(f"Loading new test LC data from {args.new_lc_test}...")
    lc_test = pd.read_csv(args.new_lc_test)
    if "driver_risk_tier" in lc_test.columns:
        lc_test = lc_test.drop(columns=["driver_risk_tier"])

    # ------------------------------------------------------------------
    # Load telematics: original + new
    # ------------------------------------------------------------------
    print("Loading original telematics data...")
    telem_original = load_telematics()

    new_parts = []
    for path in args.new_telematics:
        print(f"Loading new telematics from {path}...")
        new_parts.append(pd.read_parquet(path))

    telem_new = pd.concat(new_parts, ignore_index=True)
    telem_all = pd.concat([telem_original, telem_new], ignore_index=True)

    train_ids = lc_train["PolicyID"].unique()

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------
    print("\nEngineering per-policy features...")
    features_df = _engineer_features(telem_all, train_policy_ids=train_ids)

    # ------------------------------------------------------------------
    # PCA
    # ------------------------------------------------------------------
    print("\nApplying PCA...")
    X, _scaler, _pca = _build_pca_features(features_df, train_policy_ids=train_ids)

    # ------------------------------------------------------------------
    # Tier assignment
    # ------------------------------------------------------------------
    print(f"\nAssigning risk tiers (SemiSupervised, k={CHOSEN_K})...")
    final_tiers = _assign_tiers(features_df, X, lc_train, CHOSEN_K)
    policy_tier_map = dict(zip(features_df["PolicyID"], final_tiers))

    lc_train["driver_risk_tier"] = lc_train["PolicyID"].map(policy_tier_map).astype(str)
    lc_test["driver_risk_tier"] = lc_test["PolicyID"].map(policy_tier_map).astype(str)

    print("\ndriver_risk_tier distribution (train):")
    print(lc_train["driver_risk_tier"].value_counts().sort_index())
    print("\ndriver_risk_tier distribution (new test):")
    print(lc_test["driver_risk_tier"].value_counts().sort_index())

    # ------------------------------------------------------------------
    # Fit GLM and predict
    # ------------------------------------------------------------------
    print("\nFitting Gamma-GLM...")
    _result, lc_test_pred = _fit_and_predict_glm(
        lc_train, lc_test, verbose=not args.quiet
    )

    # ------------------------------------------------------------------
    # Save predictions
    # ------------------------------------------------------------------
    output_path = args.output
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    lc_test_pred[["PolicyID", "predicted_claim_amount"]].rename(
        columns={"predicted_claim_amount": "claim_amount"}
    ).to_csv(output_path, index=False)
    print(f"\nPredictions saved to {output_path}")
    print("Done.")


if __name__ == "__main__":
    main()
