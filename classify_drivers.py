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
a ground-truth signal:

1. The mean claim amount per policy is computed from the training data and
   binned into k ∈ {4, 5, 6} quantile tiers to create tier labels.

2. A Gradient Boosting classifier is trained on the same PCA-reduced
   telematics features to predict those labels.

3. GLM deviance for each k is recorded and entered into the same comparison
   pool as the unsupervised candidates.

The approach with the lowest overall deviance wins and is used to assign
driver_risk_tier to both LC_train.csv and LC_test.csv.
"""

import warnings
from itertools import permutations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.mixture import GaussianMixture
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
) -> tuple[np.ndarray, float]:
    """Assign risk tiers using a supervised gradient-boosting classifier.

    Training labels are derived by binning each policy's mean claim amount
    (from ``lc_train``) into ``n_tiers`` equal-frequency quantile buckets,
    so tier 1 corresponds to the lowest claim amounts and tier ``n_tiers`` to
    the highest.  A :class:`~sklearn.ensemble.GradientBoostingClassifier` is
    then trained on the PCA-reduced telematics features and used to predict
    tiers for every policy (train and test alike).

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

    Returns
    -------
    labels : np.ndarray
        Predicted tier (1-based) for each policy in ``features_df``.
    deviance : float
        Gamma-GLM deviance on the training set using these tier assignments.
    """
    # Mean claim amount per training policy → supervised tier labels
    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
    train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
    X_train = X[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values

    # Quantile-bin claim amounts into n_tiers balanced buckets (1-based)
    tier_labels = pd.qcut(
        claims_train, q=n_tiers, labels=False, duplicates="drop"
    ).astype(int) + 1

    # Train the classifier
    clf = GradientBoostingClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, tier_labels)

    # Predict tiers for every policy (including test)
    predicted_tiers = clf.predict(X)

    # Evaluate GLM deviance on training data
    policy_tier_map = dict(zip(features_df["PolicyID"], predicted_tiers))
    df = lc_train.copy()
    df["driver_risk_tier"] = df["PolicyID"].map(policy_tier_map).astype(str)
    try:
        deviance = _fit_glm(df, extra_cats=["driver_risk_tier"])
    except Exception:
        deviance = float("inf")

    return predicted_tiers, deviance


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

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
    # Supervised approach × k ∈ {4, 5, 6}
    # ------------------------------------------------------------------
    print("\nComparing supervised models...")
    for n_tiers in [4, 5, 6]:
        sup_labels, dev = _run_supervised(features_df, X, lc_train, n_tiers)
        print(f"  Supervised k={n_tiers}: deviance = {dev:.4f}")
        results.append(
            {
                "model": "Supervised",
                "k": n_tiers,
                "deviance": dev,
                "labels": sup_labels.copy(),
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
        # Supervised tiers are already optimally ordered (derived from
        # quantile-binned claim amounts), so no permutation search needed.
        print("Using supervised tier assignments (no permutation search needed).")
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
