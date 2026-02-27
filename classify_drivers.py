"""Driver behavior classification from telematics data.

Classifies the 105 policies into risk tiers (1–6) using per-policy behavioral
features engineered from raw telematics records.  The best clustering
configuration (model type and number of clusters) is selected by minimising
the Gamma-GLM deviance on the training loss-cost data.  Within a chosen
configuration the cluster-to-tier ordering is also optimised via the same GLM
objective so that tier 1 = lowest risk and tier 6 = highest risk.

Classification process (< 200 words)
-------------------------------------
1. Feature engineering – one row per PolicyID is constructed from the raw
   telematics time-series.  Features capture speed behaviour (mean, max,
   std, % above 120 km/h), lateral/longitudinal aggressiveness (mean &
   std of accelerometer magnitude, rate of harsh-acceleration and
   harsh-braking events), engine stress (mean RPM, % high-RPM, mean engine
   load, mean throttle position), fuel efficiency (mean km/L), and trip
   volume.

2. Model comparison – KMeans and Gaussian-Mixture models are fitted with
   k ∈ {4, 5, 6} clusters on standardised features.  For each
   configuration the resulting risk-tier column is merged into the training
   data and the fixed Gamma-GLM is re-fitted; the configuration with the
   lowest deviance wins.

3. Cluster ordering – within the winning configuration the mapping of raw
   cluster labels to ordered risk tiers (1 = safest, k = riskiest) is
   chosen by exhaustive permutation search over the GLM deviance objective
   (at most 720 permutations for k = 6).

4. Output – driver_risk_tier is appended to both LC_train.csv and
   LC_test.csv as a string category.
"""

import warnings
from itertools import permutations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.data.loaders import load_telematics, load_test, load_train

warnings.filterwarnings("ignore")

DATA_DIR = "data"

# ---------------------------------------------------------------------------
# Thresholds for driving-event classification
# ---------------------------------------------------------------------------
HIGH_SPEED_THRESHOLD_KPH = 120  # speed above which a reading is "high speed"
HARSH_ACCEL_THRESHOLD = 0.5     # z-axis g-force above which = harsh acceleration
HARSH_BRAKE_THRESHOLD = -0.5    # z-axis g-force below which = harsh braking
HIGH_RPM_THRESHOLD = 3000       # RPM above which engine is under high stress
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
    """Return a DataFrame with one row per PolicyID containing behavioural features."""
    records = []
    for policy_id, grp in telem.groupby("PolicyID"):
        speed = grp["gps_speed_kph"]
        x, y, z = grp["x"], grp["y"], grp["z"]
        accel_mag = np.sqrt(x**2 + y**2 + z**2)

        records.append(
            {
                "PolicyID": policy_id,
                # Speed
                "mean_speed": speed.mean(),
                "max_speed": speed.max(),
                "std_speed": speed.std(),
                "pct_high_speed": (speed > HIGH_SPEED_THRESHOLD_KPH).mean(),
                # Accelerometer
                "mean_accel_mag": accel_mag.mean(),
                "std_accel_mag": accel_mag.std(),
                "harsh_accel_rate": (z > HARSH_ACCEL_THRESHOLD).mean(),
                "harsh_brake_rate": (z < HARSH_BRAKE_THRESHOLD).mean(),
                # Engine
                "mean_rpm": grp["rpm"].mean(),
                "pct_high_rpm": (grp["rpm"] > HIGH_RPM_THRESHOLD).mean(),
                "mean_engine_load": grp["engine_load"].mean(),
                "mean_throttle": grp["throttle_pos"].mean(),
                # Efficiency / volume
                "mean_kmpl": grp["kmpl"].replace(0, np.nan).mean(),
                "n_trips": grp["tripID"].nunique(),
            }
        )

    features = pd.DataFrame(records)
    # Impute any NaNs with column medians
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
# Main pipeline
# ---------------------------------------------------------------------------

def run_classification():
    print("Loading telematics data...")
    telem = load_telematics()

    print("Engineering per-policy features...")
    features_df = engineer_features(telem)
    feature_cols = [c for c in features_df.columns if c != "PolicyID"]

    scaler = StandardScaler()
    X = scaler.fit_transform(features_df[feature_cols])

    print("Loading LC data...")
    lc_train = load_train()
    lc_test = load_test()

    # ------------------------------------------------------------------
    # Model comparison: KMeans vs GaussianMixture × k ∈ {4, 5, 6}
    # For each config, order clusters by mean claim amount (fast proxy),
    # fit the GLM, and record deviance.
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
                }
            )

    # Choose configuration with lowest deviance
    best = min(results, key=lambda r: r["deviance"])
    print(
        f"\nBest configuration: {best['model']} k={best['k']} "
        f"(deviance={best['deviance']:.4f})"
    )

    # ------------------------------------------------------------------
    # Optimise cluster ordering for the winning configuration
    # ------------------------------------------------------------------
    print("Optimising cluster-to-tier ordering via GLM objective...")
    best_labels = best["labels"]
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
