"""Generate a visual report of the telematics driver-risk-tier classification.

Produces a series of labelled PNG figures inside report/ that together document
the full pipeline, model selection, and predictive performance of the updated
loss cost GLM.

Styling convention
------------------
- seaborn is used *only* for global style/palette setup (whitegrid + pastel).
- All actual plotting is done with matplotlib (plt / ax calls).
- FIGSIZE is defined once and used for every figure for visual consistency.

Usage
-----
    python generate_report.py

Figures produced
----------------
01_pipeline_overview.png         - annotated flow diagram of the 5-step pipeline
02_pca_explained_variance.png    - cumulative explained variance vs. n components
03_pca_scatter.png               - policies in PC1-PC2 space coloured by risk tier
04_model_selection_deviance.png  - GLM deviance for all 6 clustering configs + 3 supervised configs + baseline
05_tier_distribution.png         - policy count per risk tier (train set)
06_claim_by_tier.png             - claim amount box plots by risk tier
07_glm_coefficients.png          - forest plot of risk-tier dummy coefficients
08_deviance_improvement.png      - baseline vs. final model deviance comparison
09_predicted_vs_actual.png       - predicted vs. actual claim amounts (both models)
10_tier_driving_profiles_radar.png - radar chart of median signal values per tier
11_tier_signal_distributions.png   - box plots of each key signal broken down by tier
12_quantile_encoding.png           - illustration of quantile-level feature encoding
13_quantile_level_selection.png    - GLM deviance vs. number of quantile levels (justifies 20)
14_imputation_comparison.png       - median vs KNN imputation cross-validated deviance
15_gmm_ridge_tier_assignment.png    - GMM→Ridge semi-supervised predictions → quantile bins → 6 risk tiers
16_glm_held_out_comparison.png     - held-out LC GLM deviance and MAE for each tier assignment method (k=6)
"""

import os
import warnings

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import RepeatedKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.miscmodels.ordinal_model import OrderedModel

from src.data.loaders import load_telematics, load_train

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------

sns.set_style("whitegrid")
sns.set_palette("pastel")

FIGSIZE = (10, 6)  # default figure dimensions used throughout
REPORT_DIR = "report"
os.makedirs(REPORT_DIR, exist_ok=True)

# Tier colour map - consistent across all figures that show individual tiers
TIER_COLORS = {str(t): sns.color_palette("pastel")[t - 1] for t in range(1, 7)}

# ---------------------------------------------------------------------------
# Shared constants (must match train.py)
# ---------------------------------------------------------------------------

_QUANTILE_LEVELS = np.linspace(0, 1, 21)
# Reduced from 30 to 10 to address the large feature-to-observation ratio.
# With 105 training policies, 10 components + 5 ordinal thresholds = 15
# parameters gives ~7 observations per parameter - a much healthier ratio
# than the previous 35 parameters (30 components + 5 thresholds; ~3 obs/param).
_PCA_N_COMPONENTS = 10
_PCA_PLOT_COMPONENTS = 30  # Show up to 30 PCs in the explained-variance plot
_GMM_REG_COVAR = 1e-5

_BASE_FORMULA = (
    "claim_amount ~ pol_no_claims_discount + pol_duration + pol_pay_freq + "
    "pol_payd + pol_usage + drv_sex1 + drv_age1 + drv_age_lic2 + "
    "vh_fuel + vh_type + vh_speed + vh_value + vh_weight"
)
_FULL_FORMULA = _BASE_FORMULA + " + driver_risk_tier"

_CATEGORICAL_COLS = [
    "pol_pay_freq",
    "pol_payd",
    "pol_usage",
    "drv_sex1",
    "vh_fuel",
    "vh_type",
]


# ---------------------------------------------------------------------------
# Helper: fit GLM and return result object
# ---------------------------------------------------------------------------


def _fit_glm(df: pd.DataFrame, formula: str, extra_cats=None):
    df = df.copy()
    cats = _CATEGORICAL_COLS + (extra_cats or [])
    for col in cats:
        if col in df.columns:
            df[col] = df[col].astype("category")
    return smf.glm(
        formula=formula,
        data=df,
        family=sm.families.Gamma(link=sm.families.links.Log()),
    ).fit(disp=False)


def _order_by_claim_mean(raw_labels, features_df, lc_train):
    """Map raw cluster labels to 1-based risk tiers ordered by ascending mean claim.

    Parameters
    ----------
    raw_labels : array-like
        Cluster label for each policy (same order as features_df).
    features_df : pd.DataFrame
        Per-policy feature table; must contain a 'PolicyID' column.
    lc_train : pd.DataFrame
        Training loss-cost data; must contain 'PolicyID' and 'claim_amount'.

    Returns
    -------
    dict
        Mapping {raw_label: risk_tier (int, 1-based)}.
    """
    policy_cluster = dict(zip(features_df["PolicyID"], raw_labels))
    df = lc_train.copy()
    df["cluster"] = df["PolicyID"].map(policy_cluster)
    cluster_means = df.groupby("cluster")["claim_amount"].mean().sort_values()
    return {cluster: tier + 1 for tier, cluster in enumerate(cluster_means.index)}


def _deviance_only(df):
    """Fit the baseline GLM (no risk tier) and return its deviance."""
    return _fit_glm(df, _BASE_FORMULA).deviance


# ---------------------------------------------------------------------------
# Build feature matrix + PCA (shared across multiple figures)
# ---------------------------------------------------------------------------


def build_pca_space(telem, lc_train):
    """Return (features_df, X_pca, pca, scaler).

    The StandardScaler and PCA are fitted on training policies only to avoid
    leaking test-set statistics into the preprocessing step.  All policies
    (train and test) are then transformed using those fitted objects.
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
    features_df = pd.DataFrame(records)
    num_cols = [c for c in features_df.columns if c != "PolicyID"]
    features_df[num_cols] = features_df[num_cols].fillna(features_df[num_cols].median())

    # Fit scaler and PCA on training policies only; transform all policies.
    train_mask = features_df["PolicyID"].isin(lc_train["PolicyID"].unique())
    scaler = StandardScaler()
    scaler.fit(features_df.loc[train_mask, num_cols])
    X_scaled = scaler.transform(features_df[num_cols])
    pca = PCA(n_components=_PCA_N_COMPONENTS, random_state=42)
    pca.fit(X_scaled[train_mask.values])
    X_pca = pca.transform(X_scaled)
    return features_df, X_pca, pca, scaler


# ---------------------------------------------------------------------------
# Figure 1 - Pipeline overview
# ---------------------------------------------------------------------------


def fig_pipeline_overview():
    palette = sns.color_palette("pastel")
    c_data, c_feat, c_model, c_output = palette[0], palette[1], palette[2], palette[3]

    fw, fh = 11, 10
    fig, ax = plt.subplots(figsize=(fw, fh))
    ax.set_xlim(0, fw)
    ax.set_ylim(0, fh)
    ax.axis("off")

    bw, bh = 3.6, 0.8  # default box size

    def _box(cx, cy, label, color, w=bw, h=bh, bold=False):
        rect = mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.1",
            linewidth=1.4,
            edgecolor="#888888",
            facecolor=color,
        )
        ax.add_patch(rect)
        wt = "bold" if bold else "normal"
        ax.text(
            cx,
            cy,
            label,
            ha="center",
            va="center",
            fontsize=10,
            fontweight=wt,
            multialignment="center",
        )

    def _arr(x0, y0, x1, y1, cs="arc3,rad=0"):
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="->", color="#555555", lw=1.5, connectionstyle=cs
            ),
        )

    def _lbl(x, y, txt):
        ax.text(
            x,
            y,
            txt,
            ha="center",
            va="center",
            fontsize=8,
            color="#555555",
            style="italic",
            bbox=dict(
                boxstyle="round,pad=0.12",
                facecolor="white",
                edgecolor="none",
                alpha=0.85,
            ),
            zorder=5,
        )

    hh = bh / 2  # half-height

    # Row 1 – inputs
    _box(3.0, 9.0, "1  Telematics Signals\n(speed, accel, RPM, \u2026)", c_data)
    _box(8.5, 9.0, "LC Data\n(claims + covariates)", c_data)

    # Row 2 – feature engineering
    _box(3.0, 7.5, "2  Quantile Vectors + PCA\n(10 components)", c_feat)

    # Row 3 – candidate models (wide)
    _box(
        4.0,
        5.8,
        "3  Candidate Tier Models\n"
        "KMeans \u00b7 GMM \u00b7 Ridge \u00b7 GMM\u2009\u2192\u2009Ridge \u00b7 Ordinal",
        c_model,
        w=5.5,
        h=1.0,
        bold=True,
    )

    # Row 4 – tiers
    _box(3.5, 4.0, "4  Risk Tiers (1\u20136)", c_output)

    # Row 5 – GLM
    _box(8.0, 2.8, "Gamma-GLM\n(tiers + rating factors)", c_model, w=3.8)

    # Row 6 – deviance / output
    _box(5.5, 1.2, "5  Best Configuration\nSelected", c_output, w=4.0, bold=True)

    # Arrows
    _arr(3.0, 9.0 - hh, 3.0, 7.5 + hh)  # telem → features
    _arr(3.0, 7.5 - hh, 4.0, 5.8 + 0.5)  # features → models
    _arr(8.5, 9.0 - hh, 4.0 + 2.75, 5.8 + 0.5, cs="arc3,rad=0.25")  # LC claims → models
    _lbl(7.5, 7.5, "claim amounts")
    _arr(4.0, 5.8 - 0.5, 3.5, 4.0 + hh)  # models → tiers
    _arr(3.5 + bw / 2, 4.0, 8.0 - 3.8 / 2, 2.8 + hh, cs="arc3,rad=-0.15")  # tiers → GLM
    _lbl(5.8, 3.6, "tier covariate")
    _arr(8.5, 9.0 - hh, 8.0 + 1.2, 2.8 + hh, cs="arc3,rad=-0.2")  # LC covariates → GLM
    _lbl(9.5, 6.0, "policy / driver /\nvehicle factors")
    _arr(8.0, 2.8 - hh, 5.5 + 2.0, 1.2 + hh, cs="arc3,rad=-0.1")  # GLM → best config

    ax.set_title("Pipeline Overview", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "01_pipeline_overview.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Figure 2 - PCA explained variance
# ---------------------------------------------------------------------------


def fig_pca_explained_variance(pca):
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_full = len(cumvar)
    cumvar_at_k = cumvar[_PCA_N_COMPONENTS - 1] * 100

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(
        range(1, n_full + 1),
        cumvar * 100,
        marker="o",
        markersize=4,
        linewidth=1.8,
        color=sns.color_palette("pastel")[0],
    )
    # ax.axhline(95, color="#aaaaaa", linestyle="--", linewidth=1, label="95% threshold")
    # ax.axhline(
    #     cumvar_at_k,
    #     color="#888888",
    #     linestyle=":",
    #     linewidth=1,
    #     label=f"{cumvar_at_k:.1f}% ({_PCA_N_COMPONENTS} components)",
    # )
    # ax.axvline(
    #     _PCA_N_COMPONENTS,
    #     color=sns.color_palette("pastel")[1],
    #     linestyle="--",
    #     linewidth=1.5,
    #     label=f"Chosen: {_PCA_N_COMPONENTS} components",
    # )
    ax.fill_between(
        range(1, n_full + 1),
        cumvar * 100,
        alpha=0.15,
        color=sns.color_palette("pastel")[0],
    )
    ax.set_xlabel("Number of PCA Components", fontsize=11)
    ax.set_ylabel("Cumulative Explained Variance (%)", fontsize=11)
    ax.set_title(
        "PCA - Cumulative Explained Variance of Quantile Features", fontsize=12
    )
    # ax.legend(fontsize=9)
    ax.set_xlim(1, n_full)
    ax.set_ylim(0, 101)

    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "02_pca_explained_variance.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Figure 3 - Policies in PCA space
# ---------------------------------------------------------------------------


def fig_pca_scatter(features_df, X_pca, lc_train):
    # Map PolicyID → tier from lc_train
    policy_tier = (
        lc_train[["PolicyID", "driver_risk_tier"]]
        .drop_duplicates("PolicyID")
        .set_index("PolicyID")["driver_risk_tier"]
        .astype(str)
    )
    tiers = features_df["PolicyID"].map(policy_tier).fillna("?")

    fig, ax = plt.subplots(figsize=FIGSIZE)
    for tier in sorted(tiers.unique()):
        mask = tiers == tier
        color = TIER_COLORS.get(tier, "#cccccc")
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            c=[color],
            label=f"Tier {tier}",
            s=60,
            edgecolors="white",
            linewidths=0.5,
        )

    ax.set_xlabel("Principal Component 1", fontsize=11)
    ax.set_ylabel("Principal Component 2", fontsize=11)
    ax.set_title(
        "Policies in PCA Space (PC1 vs PC2) Coloured by Risk Tier", fontsize=12
    )
    ax.legend(title="Risk Tier", fontsize=9, title_fontsize=9)

    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "03_pca_scatter.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Figure 4 - Model selection deviance comparison
# ---------------------------------------------------------------------------


def fig_model_selection(features_df, X_pca, lc_train):
    baseline_dev = _fit_glm(lc_train, _BASE_FORMULA).deviance

    model_deviances = []
    for model_name, clf_factory in [
        ("KMeans", lambda n: KMeans(n_clusters=n, random_state=42, n_init=10)),
        (
            "GMM",
            lambda n: GaussianMixture(
                n_components=n,
                random_state=42,
                n_init=5,
                reg_covar=_GMM_REG_COVAR,
            ),
        ),
    ]:
        for n_clusters in [4, 5, 6]:
            clf = clf_factory(n_clusters)
            labels = clf.fit_predict(X_pca)
            proxy_map = _order_by_claim_mean(labels, features_df, lc_train)
            policy_tier = dict(
                zip(features_df["PolicyID"], [proxy_map[l] for l in labels])
            )
            df = lc_train.copy()
            df["driver_risk_tier"] = df["PolicyID"].map(policy_tier).astype(str)
            try:
                dev = _fit_glm(
                    df, _FULL_FORMULA, extra_cats=["driver_risk_tier"]
                ).deviance
            except (np.linalg.LinAlgError, ValueError):
                dev = float("nan")
            model_deviances.append((f"{model_name}\nk={n_clusters}", dev))

    # Shared training setup (used by all supervised / semi-supervised blocks)
    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
    train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
    X_train = X_pca[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values
    n_tr = len(policy_ids_train)

    # ------------------------------------------------------------------
    # GBClassifier (StratifiedKFold 5-fold)
    # Tier labels are re-derived per fold from training-fold claims only
    # to prevent the response from leaking into the label construction.
    # ------------------------------------------------------------------
    """
    for n_tiers in [4, 5, 6]:
        global_tiers = (
            pd.qcut(claims_train, q=n_tiers, labels=False, duplicates="drop").astype(
                int
            )
            + 1
        )
        oof_tiers = np.zeros(n_tr, dtype=int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for train_idx, val_idx in skf.split(X_train, global_tiers):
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
            clf_cv.fit(X_train[train_idx], fold_tier_labels)
            oof_tiers[val_idx] = clf_cv.predict(X_train[val_idx])
        policy_tier = dict(zip(policy_ids_train, oof_tiers))
        df = lc_train.copy()
        df["driver_risk_tier"] = df["PolicyID"].map(policy_tier).astype(str)
        try:
            dev = _fit_glm(df, _FULL_FORMULA, extra_cats=["driver_risk_tier"]).deviance
        except (np.linalg.LinAlgError, ValueError):
            dev = float("nan")
        model_deviances.append((f"GBClassifier\nk={n_tiers}", dev))
    """

    # ------------------------------------------------------------------
    # Ordinal regression: Ridge only (RepeatedKFold 5×3)
    # ------------------------------------------------------------------
    rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    for n_tiers in [4, 5, 6]:
        oof_sum = np.zeros(n_tr)
        oof_count = np.zeros(n_tr)
        for train_idx, val_idx in rkf.split(X_train):
            reg_fold = Ridge(alpha=1.0)
            reg_fold.fit(X_train[train_idx], np.log(claims_train[train_idx]))
            oof_sum[val_idx] += reg_fold.predict(X_train[val_idx])
            oof_count[val_idx] += 1
        oof_preds = oof_sum / oof_count
        try:
            oof_tiers = (
                pd.qcut(oof_preds, q=n_tiers, labels=False, duplicates="drop").astype(
                    int
                )
                + 1
            )
            policy_tier = dict(zip(policy_ids_train, oof_tiers))
            df = lc_train.copy()
            df["driver_risk_tier"] = df["PolicyID"].map(policy_tier).astype(str)
            dev = _fit_glm(df, _FULL_FORMULA, extra_cats=["driver_risk_tier"]).deviance
        except (np.linalg.LinAlgError, ValueError):
            dev = float("nan")
        model_deviances.append((f"Ridge\nk={n_tiers}", dev))

    # ------------------------------------------------------------------
    # Semi-supervised: GMM one-hot → Ridge (RepeatedKFold 5×3)
    # ------------------------------------------------------------------
    for n_tiers in [4, 5, 6]:
        gmm_fig = GaussianMixture(
            n_components=n_tiers, random_state=42, n_init=5, reg_covar=_GMM_REG_COVAR
        )
        gmm_fig.fit(X_train)
        gmm_one_hot = np.eye(n_tiers)[gmm_fig.predict(X_train).astype(int)]
        X_aug = np.hstack([X_train, gmm_one_hot])

        oof_sum = np.zeros(n_tr)
        oof_count = np.zeros(n_tr)
        for train_idx, val_idx in rkf.split(X_aug):
            reg = Ridge(alpha=1.0)
            reg.fit(X_aug[train_idx], np.log(claims_train[train_idx]))
            oof_sum[val_idx] += reg.predict(X_aug[val_idx])
            oof_count[val_idx] += 1
        oof_preds = oof_sum / oof_count
        try:
            km_oof = KMeans(n_clusters=n_tiers, random_state=42, n_init=10)
            km_oof.fit(oof_preds.reshape(-1, 1))
            c_ord = np.argsort(km_oof.cluster_centers_.flatten())
            c2t = {int(c): t + 1 for t, c in enumerate(c_ord)}
            oof_tiers = np.array(
                [c2t[int(c)] for c in km_oof.predict(oof_preds.reshape(-1, 1))]
            )
            policy_tier = dict(zip(policy_ids_train, oof_tiers))
            df = lc_train.copy()
            df["driver_risk_tier"] = df["PolicyID"].map(policy_tier).astype(str)
            dev = _fit_glm(df, _FULL_FORMULA, extra_cats=["driver_risk_tier"]).deviance
        except (np.linalg.LinAlgError, ValueError):
            dev = float("nan")
        model_deviances.append((f"GMM\nRidge\nk={n_tiers}", dev))

    # ------------------------------------------------------------------
    # OrdinalClassifier: statsmodels OrderedModel logit (StratifiedKFold 5-fold)
    # Tier labels are re-derived per fold from training-fold claims only.
    # ------------------------------------------------------------------
    for n_tiers in [4, 5, 6]:
        global_tiers_ord = (
            pd.qcut(claims_train, q=n_tiers, labels=False, duplicates="drop").astype(
                int
            )
            + 1
        )
        categories = list(range(1, n_tiers + 1))
        oof_tiers = np.zeros(n_tr, dtype=int)
        skf_ord = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for train_idx, val_idx in skf_ord.split(X_train, global_tiers_ord):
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
            ord_cv = OrderedModel(y_tr, X_train[train_idx], distr="logit")
            try:
                ord_res_cv = ord_cv.fit(method="bfgs", disp=False, maxiter=200)
                proba_cv = ord_res_cv.predict(X_train[val_idx])
                oof_tiers[val_idx] = proba_cv.argmax(axis=1) + 1
            except Exception:
                oof_tiers[val_idx] = global_tiers_ord[val_idx]
        policy_tier = dict(zip(policy_ids_train, oof_tiers))
        df = lc_train.copy()
        df["driver_risk_tier"] = df["PolicyID"].map(policy_tier).astype(str)
        try:
            dev = _fit_glm(df, _FULL_FORMULA, extra_cats=["driver_risk_tier"]).deviance
        except (np.linalg.LinAlgError, ValueError):
            dev = float("nan")
        model_deviances.append((f"Ordinal\nk={n_tiers}", dev))

    labels_x = ["Baseline"] + [m[0] for m in model_deviances]
    deviances = [baseline_dev] + [m[1] for m in model_deviances]

    # Colour groups for readability
    group_colors = (
        ["#aec6e8"]  # Baseline
        + ["#ffb347"] * 3  # KMeans k=4,5,6
        + ["#90ee90"] * 3  # GMM k=4,5,6
        # + ["#c0c0c0"] * 3  # GBClassifier k=4,5,6
        + ["#c9b8d8"] * 3  # Ridge k=4,5,6
        + ["#80cbc4"] * 3  # SemiSup k=4,5,6
        + ["#ffaacc"] * 3  # OrdinalClassifier k=4,5,6
    )
    valid_deviances = [d for d in deviances if not np.isnan(d)]
    if not valid_deviances:
        raise RuntimeError("All configurations failed during model selection.")
    best_idx = deviances.index(min(valid_deviances))
    colors = [
        sns.color_palette("Set2")[2] if i == best_idx else group_colors[i]
        for i in range(len(labels_x))
    ]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(labels_x, deviances, color=colors, edgecolor="#888888", width=0.6)
    ax.axhline(
        baseline_dev,
        color="#cc4444",
        linestyle="--",
        linewidth=1.2,
        label=f"Baseline ({baseline_dev:.2f})",
    )

    for bar, dev in zip(bars, deviances):
        if not np.isnan(dev):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                f"{dev:.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_ylabel("Gamma-GLM Deviance", fontsize=11)
    ax.set_title("Model Selection: GLM Deviance by Configuration", fontsize=13)
    ax.legend(fontsize=9)
    ax.set_ylim(bottom=min(valid_deviances) - 1)

    # Legend patches for model groups
    legend_patches = [
        mpatches.Patch(color="#aec6e8", label="Baseline"),
        mpatches.Patch(color="#ffb347", label="KMeans"),
        mpatches.Patch(color="#90ee90", label="GMM"),
        # mpatches.Patch(color="#c0c0c0", label="GBClassifier (StratifiedKFold)"),
        mpatches.Patch(color="#c9b8d8", label="Ridge"),
        mpatches.Patch(color="#80cbc4", label="GMM+Ridge Hybrid"),
        mpatches.Patch(color="#ffaacc", label="OrdinalClassifier"),
        mpatches.Patch(color=sns.color_palette("Set2")[2], label="Winner"),
    ]
    ax.legend(handles=legend_patches, fontsize=9.5, loc="upper right")

    # Annotate winner
    ax.text(
        bars[best_idx].get_x() + bars[best_idx].get_width() / 2,
        bars[best_idx].get_height() + 0.45,
        "★ Winner",
        ha="center",
        fontsize=8.5,
        color="#226622",
    )

    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "04_model_selection_deviance.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")
    return baseline_dev


# ---------------------------------------------------------------------------
# Figure 5 - Risk tier distribution
# ---------------------------------------------------------------------------


def fig_tier_distribution(lc_train):
    policy_tiers = lc_train[["PolicyID", "driver_risk_tier"]].drop_duplicates(
        "PolicyID"
    )
    counts = policy_tiers["driver_risk_tier"].astype(str).value_counts().sort_index()

    fig, ax = plt.subplots(figsize=FIGSIZE)
    bars = ax.bar(
        counts.index,
        counts.values,
        color=[TIER_COLORS.get(t, "#cccccc") for t in counts.index],
        edgecolor="#888888",
    )
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            str(val),
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_xlabel("Driver Risk Tier", fontsize=11)
    ax.set_ylabel("Number of Policies", fontsize=11)
    ax.set_title("Risk Tier Distribution (Training Set - 105 Policies)", fontsize=12)
    ax.set_xticks(counts.index)

    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "05_tier_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Figure 6 - Claim amount by risk tier
# ---------------------------------------------------------------------------


def fig_claim_by_tier(lc_train):
    df = lc_train.copy()
    df["driver_risk_tier"] = df["driver_risk_tier"].astype(str)
    tiers = sorted(df["driver_risk_tier"].unique())

    data_by_tier = [
        df[df["driver_risk_tier"] == t]["claim_amount"].values for t in tiers
    ]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    bp = ax.boxplot(
        data_by_tier,
        patch_artist=True,
        medianprops=dict(color="#555555", linewidth=1.8),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker="o", markersize=3, alpha=0.5),
    )
    for patch, tier in zip(bp["boxes"], tiers):
        patch.set_facecolor(TIER_COLORS.get(tier, "#cccccc"))

    # Overlay mean markers
    means = [np.mean(d) for d in data_by_tier]
    ax.plot(
        range(1, len(tiers) + 1),
        means,
        "D",
        color="#cc4444",
        markersize=6,
        label="Mean",
        zorder=5,
    )

    ax.set_xticklabels([f"Tier {t}" for t in tiers])
    ax.set_xlabel("Driver Risk Tier", fontsize=11)
    ax.set_ylabel("Claim Amount", fontsize=11)
    ax.set_title("Claim Amount Distribution by Driver Risk Tier", fontsize=12)
    ax.legend(fontsize=9)

    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "06_claim_by_tier.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Figure 7 - GLM coefficient forest plot (risk tier dummies)
# ---------------------------------------------------------------------------


def fig_glm_coefficients(lc_train):
    result = _fit_glm(lc_train, _FULL_FORMULA, extra_cats=["driver_risk_tier"])
    summary_df = result.summary2().tables[1]

    # Keep only driver_risk_tier terms
    tier_rows = summary_df[summary_df.index.str.startswith("driver_risk_tier")]

    coefs = tier_rows["Coef."]
    ci_low = tier_rows["[0.025"]
    ci_high = tier_rows["0.975]"]
    pvals = tier_rows["P>|z|"]

    labels = [
        idx.replace("driver_risk_tier[T.", "Tier ").rstrip("]")
        for idx in tier_rows.index
    ]
    y_pos = range(len(labels))

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.axvline(0, color="#888888", linewidth=1, linestyle="--")

    for i, (label, coef, lo, hi, pv) in enumerate(
        zip(labels, coefs, ci_low, ci_high, pvals)
    ):
        color = sns.color_palette("pastel")[i % 6]
        sig_marker = "●" if pv < 0.05 else "○"
        ax.plot([lo, hi], [i, i], linewidth=2, color=color)
        ax.plot(
            coef,
            i,
            "o",
            markersize=8,
            color=color,
            markeredgecolor="#555555",
            markeredgewidth=0.8,
        )
        ax.text(hi + 0.01, i, f"{sig_marker} p={pv:.3f}", va="center", fontsize=9)

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Log-Scale Coefficient (Gamma-GLM)", fontsize=11)
    ax.set_title("GLM Coefficients: Driver Risk Tier", fontsize=13)

    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "07_glm_coefficients.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")
    return result


# ---------------------------------------------------------------------------
# Figure 8 - Baseline vs final deviance
# ---------------------------------------------------------------------------


def fig_deviance_improvement(baseline_dev, final_dev):
    labels = ["Baseline\n(no risk tier)", "New Model\n(with risk tier)"]
    deviances = [baseline_dev, final_dev]
    improvement = (baseline_dev - final_dev) / baseline_dev * 100

    palette = sns.color_palette("pastel")
    colors = [palette[0], palette[2]]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, deviances, color=colors, edgecolor="#888888", width=0.4)
    for bar, dev in zip(bars, deviances):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            f"{dev:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.annotate(
        f"{improvement:.1f}% reduction\nin deviance",
        xy=(1, final_dev + 0.3),
        xytext=(0.55, (baseline_dev + final_dev) / 2 + 0.3),
        arrowprops=dict(arrowstyle="->", color="#226622", lw=1.5),
        fontsize=11,
        color="#226622",
        fontweight="bold",
    )

    ax.set_ylabel(
        "Total Gamma Deviance  D = 2·Σ[log(ŷ/y) + (y−ŷ)/ŷ]",
        fontsize=9,
    )
    ax.set_title(
        "Model Performance Improvement\nfrom Adding Driver Risk Tier", fontsize=12
    )
    ax.set_ylim(bottom=min(deviances) - 1.5)

    # Footnote explaining the deviance scale
    # fig.text(
    #     0.5,
    #     0.01,
    #     "Gamma deviance measures lack of fit relative to a saturated model.  "
    #     "Lower = better.  A reduction indicates the telematics tier adds\n"
    #     "predictive information beyond traditional rating factors.",
    #     ha="center",
    #     fontsize=7.5,
    #     color="#555555",
    #     style="italic",
    # )

    fig.tight_layout(rect=[0, 0.07, 1, 1])
    path = os.path.join(REPORT_DIR, "08_deviance_improvement.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Figure 9 - Predicted vs actual (baseline vs new model)
# ---------------------------------------------------------------------------


def fig_predicted_vs_actual(lc_train):
    result_base = _fit_glm(lc_train, _BASE_FORMULA)
    result_new = _fit_glm(lc_train, _FULL_FORMULA, extra_cats=["driver_risk_tier"])

    actual = lc_train["claim_amount"].values
    pred_base = result_base.fittedvalues.values
    pred_new = result_new.fittedvalues.values

    palette = sns.color_palette("pastel")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    lim = (actual.min() * 0.9, actual.max() * 1.05)

    for ax, pred, title, color in zip(
        axes,
        [pred_base, pred_new],
        ["Baseline Model (no risk tier)", "New Model (with risk tier)"],
        [palette[0], palette[2]],
    ):
        ax.scatter(actual, pred, alpha=0.45, s=18, color=color, edgecolors="none")
        ax.plot(lim, lim, "--", color="#888888", linewidth=1.2, label="Perfect fit")
        # Correlation
        corr = np.corrcoef(actual, pred)[0, 1]
        ax.text(
            0.05,
            0.92,
            f"r = {corr:.3f}",
            transform=ax.transAxes,
            fontsize=10,
            color="#333333",
        )
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Actual Claim Amount", fontsize=10)
        ax.set_ylabel("Predicted Claim Amount", fontsize=10)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=9)

    fig.suptitle(
        "Predicted vs. Actual Claim Amounts - In-Sample (Training Set)\n"
        "Note: r values reflect in-sample fit; out-of-sample deviance is "
        "reported via cross-validation in Figure 04.",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "09_predicted_vs_actual.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Helper: per-policy signal summaries joined with risk tier
# ---------------------------------------------------------------------------


def build_per_policy_signals(telem, lc_train):
    """Return a per-policy DataFrame with median signal values and risk tier.

    Signals computed
    ----------------
    speed_median       - median GPS speed (km/h)
    accel_mag_median   - median accelerometer magnitude (overall g-force)
    z_accel_p95        - 95th-percentile z-axis accel (aggressive braking/acceleration proxy)
    rpm_median         - median engine RPM
    engine_load_median - median engine load (%)
    throttle_median    - median throttle position (%)
    kmpl_median        - median fuel efficiency (km/L); 0 replaced with NaN

    The z_accel_p95 column intentionally captures the *tail* of the
    z-acceleration distribution rather than its median, because extreme events
    (hard braking, rapid acceleration) distinguish risky drivers even when their
    typical driving is similar to safer peers.
    """
    records = []
    for policy_id, grp in telem.groupby("PolicyID"):
        accel_x, accel_y, accel_z = grp["x"], grp["y"], grp["z"]
        accel_mag = np.sqrt(accel_x**2 + accel_y**2 + accel_z**2)
        kmpl = grp["kmpl"].replace(0, np.nan)
        records.append(
            {
                "PolicyID": policy_id,
                "speed_median": grp["gps_speed_kph"].median(),
                "accel_mag_median": accel_mag.median(),
                "z_accel_p95": accel_z.quantile(0.95),
                "rpm_median": grp["rpm"].median(),
                "engine_load_median": grp["engine_load"].median(),
                "throttle_median": grp["throttle_pos"].median(),
                "kmpl_median": kmpl.median(),
            }
        )
    sig_df = pd.DataFrame(records)

    # Join tier from lc_train (one tier per policy)
    tier_map = lc_train[["PolicyID", "driver_risk_tier"]].drop_duplicates("PolicyID")
    sig_df = sig_df.merge(tier_map, on="PolicyID", how="left")
    sig_df["driver_risk_tier"] = sig_df["driver_risk_tier"].astype(str)
    return sig_df


# ---------------------------------------------------------------------------
# Figure 10 - Driving profile radar chart
# ---------------------------------------------------------------------------

_SIGNAL_LABELS = {
    "speed_median": "Median\nSpeed",
    "accel_mag_median": "Median\nAccel Mag",
    "z_accel_p95": "Harsh Accel\n(z p95)",
    "rpm_median": "Median\nRPM",
    "engine_load_median": "Engine\nLoad",
    "throttle_median": "Throttle\nPosition",
    "kmpl_median": "Fuel\nEfficiency",
}

# More saturated colours and distinct markers for the radar chart so that
# overlapping tier polygons remain easy to distinguish.
_RADAR_COLORS = {
    "1": "#1f77b4",  # blue
    "2": "#2ca02c",  # green
    "3": "#ff7f0e",  # orange
    "4": "#d62728",  # red
    "5": "#9467bd",  # purple
    "6": "#8c564b",  # brown
}
_RADAR_MARKERS = {
    "1": "o",  # circle
    "2": "s",  # square
    "3": "^",  # triangle up
    "4": "D",  # diamond
    "5": "X",  # x-filled
    "6": "P",  # plus-filled
}


def fig_tier_driving_profiles_radar(sig_df):
    """
    Radar chart of median signal values per tier, normalised to [0, 1].

    Plots a polar (spider/radar) chart with one polygon per risk tier.  Each
    axis represents a key telematics signal (speed, acceleration magnitude,
    harsh-acceleration proxy, RPM, engine load, throttle position, fuel
    efficiency).  Per-tier medians are min-max normalised to [0, 1] across
    tiers so that all signals share a common scale.

    Tiers whose polygons extend further from the centre exhibit higher values
    on those signals, generally indicating more aggressive or intense driving
    behaviour.  The chart makes it straightforward to compare driving profiles
    across risk tiers at a glance and to identify which signals most
    differentiate safer drivers (inner polygons) from riskier ones (outer
    polygons).

    Parameters
    ----------
    sig_df : pandas.DataFrame
        Per-policy signal summary produced by ``build_per_policy_signals()``,
        containing columns for each signal in ``_SIGNAL_LABELS`` plus a
        ``driver_risk_tier`` column.
    """
    signal_cols = list(_SIGNAL_LABELS.keys())
    tiers = sorted(sig_df["driver_risk_tier"].dropna().unique())

    # Tier medians then normalise each axis to [0, 1]
    medians = sig_df.groupby("driver_risk_tier")[signal_cols].median()
    col_min = medians.min()
    col_range = medians.max() - col_min
    # Avoid division by zero for constant columns (value stays at 0 after norm).
    col_range = col_range.replace(0, 1)
    normed = (medians - col_min) / col_range

    n_vars = len(signal_cols)
    angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for tier in tiers:
        if tier not in normed.index:
            continue
        values = normed.loc[tier, signal_cols].tolist()
        values += values[:1]
        color = _RADAR_COLORS.get(tier, "#cccccc")
        marker = _RADAR_MARKERS.get(tier, "o")
        ax.plot(
            angles,
            values,
            linewidth=2,
            linestyle="solid",
            label=f"Tier {tier}",
            color=color,
            marker=marker,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )
        ax.fill(angles, values, alpha=0.08, color=color)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(
        np.degrees(angles[:-1]),
        [_SIGNAL_LABELS[c] for c in signal_cols],
        fontsize=9,
    )
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7, color="#666666")
    ax.yaxis.set_tick_params(labelsize=7)

    ax.set_title(
        "Driving Profile by Risk Tier",
        fontsize=13,
        fontweight="bold",
        pad=20,
    )
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.35, 1.15),
        fontsize=9,
        title="Risk Tier",
        title_fontsize=9,
    )

    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "10_tier_driving_profiles_radar.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Figure 11 - Per-signal distributions by tier
# ---------------------------------------------------------------------------


def fig_tier_signal_distributions(sig_df):
    """2×4 grid of box plots showing each key signal's distribution by tier."""
    signal_cols = list(_SIGNAL_LABELS.keys())
    tiers = sorted(sig_df["driver_risk_tier"].dropna().unique())
    n_signals = len(signal_cols)
    n_cols = 4
    n_rows = (n_signals + n_cols - 1) // n_cols  # ceiling division

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 6))
    axes_flat = axes.flatten()

    for i, (col, label) in enumerate(zip(signal_cols, _SIGNAL_LABELS.values())):
        ax = axes_flat[i]
        data_by_tier = [
            sig_df.loc[sig_df["driver_risk_tier"] == t, col].dropna().values
            for t in tiers
        ]
        bp = ax.boxplot(
            data_by_tier,
            patch_artist=True,
            medianprops=dict(color="#555555", linewidth=1.6),
            whiskerprops=dict(linewidth=1.0),
            capprops=dict(linewidth=1.0),
            flierprops=dict(marker="o", markersize=2, alpha=0.4),
            widths=0.55,
        )
        for patch, tier in zip(bp["boxes"], tiers):
            patch.set_facecolor(TIER_COLORS.get(tier, "#cccccc"))

        ax.set_xticklabels([f"T{t}" for t in tiers], fontsize=8)
        ax.set_title(label.replace("\n", " "), fontsize=9)
        ax.tick_params(axis="y", labelsize=8)

    # Hide unused axes
    for j in range(n_signals, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        "Key Telematics Signal Distributions by Driver Risk Tier",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "11_tier_signal_distributions.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Figure 12 - Quantile encoding illustration
# ---------------------------------------------------------------------------


def fig_quantile_encoding(telem):
    """Illustrate how a raw telematics signal is encoded as quantile features.

    Shows a single policy's speed distribution alongside the 21 quantile
    levels (0 %, 5 %, …, 100 %) used to represent it.  A second panel
    shows the resulting 21-element feature vector, making it easy to see that
    the whole shape of the distribution is captured, not just a single statistic.
    """
    # Pick a representative policy (first alphabetically for reproducibility)
    sample_policy = sorted(telem["PolicyID"].unique())[0]
    speeds = (
        telem.loc[telem["PolicyID"] == sample_policy, "gps_speed_kph"].dropna().values
    )

    levels = np.linspace(0, 1, 21)
    qs = np.quantile(speeds, levels)

    palette = sns.color_palette("pastel")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel - KDE + quantile tick marks
    ax_kde = axes[0]
    from matplotlib.ticker import AutoMinorLocator

    ax_kde.hist(
        speeds,
        bins=40,
        density=True,
        color=palette[0],
        edgecolor="white",
        linewidth=0.4,
        alpha=0.8,
        label="Speed distribution",
    )
    for i, (lvl, q) in enumerate(zip(levels, qs)):
        color = "#cc4444" if lvl in (0.0, 0.5, 1.0) else "#888888"
        lw = 1.6 if lvl in (0.0, 0.5, 1.0) else 0.8
        ax_kde.axvline(q, color=color, linewidth=lw, alpha=0.75)
    # Annotate a few key levels
    y_max = ax_kde.get_ylim()[1]
    y_offset = y_max * 0.02 if y_max > 0 else 0.01
    for lvl_label, lvl in [
        ("Q0\n(min)", 0.0),
        ("Q50\n(median)", 0.5),
        ("Q100\n(max)", 1.0),
    ]:
        q = np.quantile(speeds, lvl)
        ax_kde.text(
            q,
            y_offset,
            lvl_label,
            ha="center",
            va="bottom",
            fontsize=8,
            color="#cc4444",
            fontweight="bold",
        )
    ax_kde.set_xlabel("GPS Speed (km/h)", fontsize=11)
    ax_kde.set_ylabel("Density", fontsize=11)
    ax_kde.set_title("Speed Distribution with Quantile Points", fontsize=11)
    ax_kde.legend(fontsize=9)
    ax_kde.xaxis.set_minor_locator(AutoMinorLocator())

    # Right panel - the 21 quantile values as a feature vector
    ax_feat = axes[1]
    bar_colors = ["#cc4444" if lvl in (0.0, 0.5, 1.0) else palette[1] for lvl in levels]
    x_labels = [f"{int(round(l * 100))}%" for l in levels]
    bars = ax_feat.bar(x_labels, qs, color=bar_colors, edgecolor="#888888", width=0.7)
    ax_feat.set_xlabel("Quantile Point", fontsize=11)
    ax_feat.set_ylabel("Speed value (km/h)", fontsize=11)
    ax_feat.set_title("Resulting Feature Vector (21 Quantile Values)", fontsize=11)
    ax_feat.set_xticks(range(len(x_labels)))
    ax_feat.set_xticklabels(x_labels, rotation=60, fontsize=7)
    # Annotate bar heights for key percentiles
    for bar, lvl, q in zip(bars, levels, qs):
        if lvl in (0.0, 0.5, 1.0):
            ax_feat.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{q:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#cc4444",
            )

    # Legend for key quantile highlights
    red_patch = mpatches.Patch(color="#cc4444", label="Min / Median / Max")
    gray_patch = mpatches.Patch(color=palette[1], label="Other quantiles")
    ax_feat.legend(handles=[red_patch, gray_patch], fontsize=8)

    fig.suptitle(
        "Quantile-Point Feature Encoding of a Telematics Signal",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "12_quantile_encoding.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Figure 13 - Quantile level selection (justify 20 intervals / 21 points)
# ---------------------------------------------------------------------------


def fig_quantile_level_selection(telem, lc_train):
    """Show Gamma-GLM deviance as a function of the quantile-grid resolution.

    Candidate grids ranging from coarse (4 intervals / 5 points, step 25 %)
    to fine (50 intervals / 51 points, step 2 %) are evaluated.  For each
    grid a **Ridge regressor** (the same model family used by the live
    pipeline) is scored with **RepeatedKFold** (5 folds × 3 repeats) OOF
    deviance, so the comparison is unbiased and directly comparable to the
    pipeline evaluation.  The chosen grid (20 intervals / 21 points, step
    5 %) is highlighted.

    Note on feature counts
    ----------------------
    ``np.linspace(0, 1, n_pts)`` produces ``n_pts`` quantile **points**,
    which define ``n_pts - 1`` equal-width **intervals**.  Because we store
    one feature per *point*, a grid labelled "20 intervals" produces 21
    features per signal.
    """
    # Candidate resolutions: (n_intervals, n_points) pairs
    # n_intervals = number of equal-width steps across [0, 1]
    # n_points    = n_intervals + 1  (fence-post count; one feature per point)
    candidates = [
        (4, 5),  # step 25 %
        (5, 6),  # step 20 %
        (10, 11),  # step 10 %
        (15, 16),  # step  ~6.7 %
        (20, 21),  # step  5 %  ← chosen
        (25, 26),  # step  4 %
        (33, 34),  # step  ~3 %
        (50, 51),  # step  2 %
    ]

    deviances = []

    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()

    for n_intervals, n_pts in candidates:
        q_levels = np.linspace(0, 1, n_pts)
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
                qs = sig.quantile(q_levels).values
                for lvl, q in zip(q_levels, qs):
                    row[f"{sig_name}_q{int(round(lvl * 100)):03d}"] = q
            row["n_trips"] = grp["tripID"].nunique()
            records.append(row)
        feat_df = pd.DataFrame(records)
        num_cols = [c for c in feat_df.columns if c != "PolicyID"]
        feat_df[num_cols] = feat_df[num_cols].fillna(feat_df[num_cols].median())

        n_pca = min(_PCA_N_COMPONENTS, len(num_cols) - 1)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(feat_df[num_cols])
        pca = PCA(n_components=n_pca, random_state=42)
        X_pca = pca.fit_transform(X_scaled)

        # Ridge regression OOF evaluation (matches the live pipeline)
        train_mask = feat_df["PolicyID"].isin(claim_by_policy.index)
        X_train = X_pca[train_mask]
        policy_ids_train = feat_df.loc[train_mask, "PolicyID"].values
        claims_train = claim_by_policy.loc[policy_ids_train].values
        n_tr = len(policy_ids_train)

        rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
        oof_sum = np.zeros(n_tr)
        oof_count = np.zeros(n_tr)
        for tr_idx, val_idx in rkf.split(X_train):
            reg = Ridge(alpha=1.0)
            reg.fit(X_train[tr_idx], np.log(claims_train[tr_idx]))
            oof_sum[val_idx] += reg.predict(X_train[val_idx])
            oof_count[val_idx] += 1
        oof_preds = oof_sum / oof_count

        try:
            oof_tiers = (
                pd.qcut(oof_preds, q=6, labels=False, duplicates="drop").astype(int) + 1
            )
            policy_oof_map = dict(zip(policy_ids_train, oof_tiers))
            df_oof = lc_train.copy()
            df_oof["driver_risk_tier"] = (
                df_oof["PolicyID"].map(policy_oof_map).astype(str)
            )
            dev = _fit_glm(
                df_oof, _FULL_FORMULA, extra_cats=["driver_risk_tier"]
            ).deviance
        except Exception:
            dev = float("nan")

        deviances.append(dev)

    labels = [f"{n_int} intervals" for n_int, n_pt in candidates]

    # Auto-detect winner (lowest valid OOF deviance)
    valid_deviances = [(i, d) for i, d in enumerate(deviances) if not np.isnan(d)]
    winner_idx = min(valid_deviances, key=lambda x: x[1])[0] if valid_deviances else 0
    winner_n_intervals = candidates[winner_idx][0]

    palette = sns.color_palette("pastel")
    colors = [
        sns.color_palette("Set2")[2] if i == winner_idx else palette[0]
        for i in range(len(candidates))
    ]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    bars = ax.bar(labels, deviances, color=colors, edgecolor="#888888", width=0.6)

    for bar, dev in zip(bars, deviances):
        if not np.isnan(dev):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.03,
                f"{dev:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    # Annotate the winner
    ax.text(
        bars[winner_idx].get_x() + bars[winner_idx].get_width() / 2,
        bars[winner_idx].get_height() + 0.25,
        "★ Best",
        ha="center",
        fontsize=9,
        color="#226622",
        fontweight="bold",
    )

    winner_n_pts = candidates[winner_idx][1]
    winner_patch = mpatches.Patch(
        color=sns.color_palette("Set2")[2],
        label=f"Best ({winner_n_intervals} intervals / {winner_n_pts} pts)",
    )
    other_patch = mpatches.Patch(color=palette[0], label="Other resolutions")
    ax.legend(handles=[winner_patch, other_patch], fontsize=9)

    ax.set_xlabel("Quantile-Grid Resolution", fontsize=11)
    ax.set_ylabel("Gamma-GLM Deviance - OOF", fontsize=11)
    ax.set_title(
        "Quantile-Interval Selection - OOF Deviance vs. Grid Resolution", fontsize=13
    )
    valid = [d for d in deviances if not np.isnan(d)]
    if valid:
        ax.set_ylim(bottom=min(valid) - 0.5)

    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "13_quantile_level_selection.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Figure 14 - Imputation strategy comparison
# ---------------------------------------------------------------------------


def fig_imputation_comparison(telem, lc_train):
    """Compare median and KNN imputation via cross-validated Gamma-GLM deviance.

    Uses :class:`~sklearn.model_selection.RepeatedKFold` (5 folds × 3 repeats)
    to produce out-of-fold tier assignments for each imputation strategy.  The
    Gamma-GLM deviance evaluated on those OOF assignments is an unbiased
    estimate that prevents overfitting.  The lower-deviance strategy is
    highlighted as the winner.
    """
    strategies = ("median", "knn")
    deviances = {}

    for strategy in strategies:
        # Build features with this imputation strategy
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
                for lvl, q in zip(_QUANTILE_LEVELS, qs):
                    row[f"{sig_name}_q{int(round(lvl * 100)):03d}"] = q
            row["n_trips"] = grp["tripID"].nunique()
            records.append(row)

        feat_df = pd.DataFrame(records)
        num_cols = [c for c in feat_df.columns if c != "PolicyID"]

        if strategy == "knn":
            # Fit KNNImputer on training policies only (no test-set leakage)
            imputer = KNNImputer(n_neighbors=5)
            train_mask_imp = feat_df["PolicyID"].isin(lc_train["PolicyID"].unique())
            imputer.fit(feat_df.loc[train_mask_imp, num_cols])
            feat_df[num_cols] = imputer.transform(feat_df[num_cols])
        else:
            feat_df[num_cols] = feat_df[num_cols].fillna(feat_df[num_cols].median())

        claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
        train_mask = feat_df["PolicyID"].isin(claim_by_policy.index)
        raw_train_features = feat_df.loc[train_mask, num_cols].values
        policy_ids_train = feat_df.loc[train_mask, "PolicyID"].values
        claims_train = claim_by_policy.loc[policy_ids_train].values
        n_tr = len(policy_ids_train)

        # Re-fit StandardScaler and PCA inside every CV fold so that
        # validation-fold statistics never contaminate the preprocessing step.
        rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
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

        try:
            oof_tiers = (
                pd.qcut(oof_preds, q=6, labels=False, duplicates="drop").astype(int) + 1
            )
            policy_oof_map = dict(zip(policy_ids_train, oof_tiers))
            df_oof = lc_train.copy()
            df_oof["driver_risk_tier"] = (
                df_oof["PolicyID"].map(policy_oof_map).astype(str)
            )
            dev = _fit_glm(
                df_oof, _FULL_FORMULA, extra_cats=["driver_risk_tier"]
            ).deviance
        except Exception:
            dev = float("nan")
        deviances[strategy] = dev

    valid_deviances = {k: v for k, v in deviances.items() if not np.isnan(v)}
    if not valid_deviances:
        raise RuntimeError(
            "All imputation strategies produced invalid deviance values."
        )
    winner = min(valid_deviances, key=valid_deviances.get)

    palette = sns.color_palette("pastel")
    bar_labels = ["Median\nImputation", "KNN\nImputation\n(k=5)"]
    bar_deviances = [deviances["median"], deviances["knn"]]
    colors = [
        sns.color_palette("Set2")[2] if s == winner else palette[0] for s in strategies
    ]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        bar_labels, bar_deviances, color=colors, edgecolor="#888888", width=0.4
    )

    for bar, dev in zip(bars, bar_deviances):
        if not np.isnan(dev):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{dev:.4f}",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )

    # Annotate winner
    winner_idx = list(strategies).index(winner)
    ax.text(
        bars[winner_idx].get_x() + bars[winner_idx].get_width() / 2,
        bars[winner_idx].get_height() + 0.18,
        "★ Winner",
        ha="center",
        fontsize=10,
        color="#226622",
        fontweight="bold",
    )

    winner_patch = mpatches.Patch(color=sns.color_palette("Set2")[2], label="Winner")
    other_patch = mpatches.Patch(color=palette[0], label="Other strategy")
    ax.legend(handles=[winner_patch, other_patch], fontsize=9)

    ax.set_ylabel("Gamma-GLM Deviance - OOF (lower = better)", fontsize=11)
    ax.set_title("Imputation Strategy Comparison", fontsize=13)
    valid = [d for d in bar_deviances if not np.isnan(d)]
    if valid:
        ax.set_ylim(bottom=min(valid) - 0.5)

    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "14_imputation_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")
    return winner, deviances


def fig_semisupervised_tier_assignment(features_df, X_pca, lc_train):
    """Show how GMM→Ridge semi-supervised predictions are assigned to 6 risk tiers.

    Two panels:
    - Left: policies sorted by GMM→Ridge predicted score, coloured by final tier,
      with vertical band boundaries learned by 1D K-means (not equal quantile bins).
    - Right: bar chart of policy count per tier (shows natural, possibly unequal tiers).

    Parameters
    ----------
    features_df : pd.DataFrame
        Per-policy feature table with a PolicyID column.
    X_pca : np.ndarray
        PCA-reduced feature matrix (one row per policy, same order as features_df).
    lc_train : pd.DataFrame
        Training loss-cost data with PolicyID and claim_amount columns.

    Saves
    -----
    report/15_gmm_ridge_tier_assignment.png
    """
    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
    train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
    X_train = X_pca[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values

    n_tiers = 6
    # Fit GMM on training policies; one-hot encode hard cluster assignments.
    gmm = GaussianMixture(
        n_components=n_tiers, random_state=42, n_init=5, reg_covar=_GMM_REG_COVAR
    )
    gmm.fit(X_train)
    gmm_ohe_train = np.eye(n_tiers)[gmm.predict(X_train).astype(int)]
    X_aug_train = np.hstack([X_train, gmm_ohe_train])

    reg = Ridge(alpha=1.0)
    reg.fit(X_aug_train, np.log(claims_train))
    train_preds = reg.predict(X_aug_train)

    # Learn tier boundaries via 1D K-means (not equal quantile bins).
    km = KMeans(n_clusters=n_tiers, random_state=42, n_init=10)
    km.fit(train_preds.reshape(-1, 1))
    centroid_order = np.argsort(km.cluster_centers_.flatten())
    cluster_to_tier = {int(c): t + 1 for t, c in enumerate(centroid_order)}
    tiers = np.array(
        [cluster_to_tier[int(c)] for c in km.predict(train_preds.reshape(-1, 1))]
    )

    # Boundary values: midpoints between adjacent sorted centroids
    sorted_centroids = np.sort(km.cluster_centers_.flatten())
    boundaries = (sorted_centroids[:-1] + sorted_centroids[1:]) / 2

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel - sorted predictions coloured by tier
    ax_left = axes[0]
    sorted_idx = np.argsort(train_preds)
    sorted_preds = train_preds[sorted_idx]
    sorted_tiers = tiers[sorted_idx]

    for t in range(1, n_tiers + 1):
        mask = sorted_tiers == t
        ax_left.scatter(
            np.where(mask)[0],
            sorted_preds[mask],
            c=[TIER_COLORS.get(str(t), "#cccccc")],
            label=f"Tier {t}",
            s=55,
            zorder=3,
        )

    # Draw K-means tier boundary lines
    for edge in boundaries:
        ax_left.axhline(edge, color="#555555", linewidth=1.2, linestyle="--", alpha=0.6)

    ax_left.set_xlabel("Policy rank (sorted by GMM→Ridge score)", fontsize=11)
    ax_left.set_ylabel("GMM→Ridge Predicted Log Claim Amount", fontsize=11)
    ax_left.set_title(
        "Step 1 - Sort by GMM→Ridge Score", fontsize=12, fontweight="bold"
    )
    ax_left.legend(title="Risk Tier", fontsize=9, title_fontsize=9)

    # Right panel - policy count per tier
    ax_right = axes[1]
    tier_vals, counts = np.unique(tiers, return_counts=True)
    bars = ax_right.bar(
        [f"Tier {t}" for t in tier_vals],
        counts,
        color=[TIER_COLORS.get(str(t), "#cccccc") for t in tier_vals],
        edgecolor="#888888",
    )
    for bar, count in zip(bars, counts):
        ax_right.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.1,
            str(count),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax_right.set_xlabel("Risk Tier", fontsize=11)
    ax_right.set_ylabel("Number of Policies", fontsize=11)
    ax_right.set_title(
        "Step 2 - K-means Learned Boundaries → 6 Tiers", fontsize=12, fontweight="bold"
    )

    fig.suptitle(
        "GMM→Ridge Semi-Supervised → Discrete Risk Tier Assignment\n"
        "(one-hot GMM features · K-means learned tier boundaries)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "15_gmm_ridge_tier_assignment.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Figure 16 - LC GLM held-out performance by tier assignment method
# ---------------------------------------------------------------------------


def fig_glm_held_out_comparison(features_df, X_pca, lc_train):
    """Compare LC GLM held-out performance for different tier assignment methods.

    For each method, tiers are assigned from telematics-derived PCA features,
    then a Gamma-GLM is fitted on an 80% row split of lc_train and evaluated
    on the held-out 20%.  Held-out Gamma deviance and MAE are reported.

    Methods compared
    ----------------
    - Baseline (no tier variable)
    - GMM k=6  (unsupervised)
    - KMeans k=6
    - Ridge k=6  (RepeatedKFold OOF)
    - GMM→Ridge k=6  (semi-supervised, chosen model)

    Saves
    -----
    report/16_glm_held_out_comparison.png
    """
    claim_by_policy = lc_train.groupby("PolicyID")["claim_amount"].mean()
    train_mask = features_df["PolicyID"].isin(claim_by_policy.index)
    X_tr = X_pca[train_mask]
    policy_ids_train = features_df.loc[train_mask, "PolicyID"].values
    claims_train = claim_by_policy.loc[policy_ids_train].values
    n_tr = len(policy_ids_train)

    def _held_out(df_with_tier=None):
        if df_with_tier is None:
            df_fit = lc_train.copy()
            formula = _BASE_FORMULA
            extra_cats = None
        else:
            df_fit = df_with_tier.copy()
            formula = _FULL_FORMULA
            extra_cats = ["driver_risk_tier"]
        try:
            strat = (
                df_fit["driver_risk_tier"].astype(str)
                if "driver_risk_tier" in df_fit.columns
                else None
            )
            tr_df, te_df = train_test_split(
                df_fit, test_size=0.20, random_state=42, stratify=strat
            )
        except Exception:
            tr_df, te_df = train_test_split(df_fit, test_size=0.20, random_state=42)
        try:
            res = _fit_glm(tr_df, formula, extra_cats)
            preds = res.predict(te_df)
            actuals = te_df["claim_amount"].values
            mae = np.mean(np.abs(actuals - preds))
            valid = (actuals > 0) & (preds > 0)
            dev = 2.0 * np.sum(
                np.log(preds[valid] / actuals[valid])
                + (actuals[valid] - preds[valid]) / preds[valid]
            )
            return dev, mae
        except Exception:
            return float("nan"), float("nan")

    method_names = []
    method_devs = []
    method_maes = []

    # Baseline (no tier)
    d, m = _held_out(None)
    method_names.append("Baseline\n(no tier)")
    method_devs.append(d)
    method_maes.append(m)

    # GMM k=6
    gmm6 = GaussianMixture(
        n_components=6, random_state=42, n_init=5, reg_covar=_GMM_REG_COVAR
    )
    labels = gmm6.fit_predict(X_pca)
    pm = _order_by_claim_mean(labels, features_df, lc_train)
    df = lc_train.copy()
    df["driver_risk_tier"] = (
        df["PolicyID"]
        .map(dict(zip(features_df["PolicyID"], [pm[l] for l in labels])))
        .astype(str)
    )
    d, m = _held_out(df)
    method_names.append("GMM\nk=6")
    method_devs.append(d)
    method_maes.append(m)

    # KMeans k=6
    km6 = KMeans(n_clusters=6, random_state=42, n_init=10)
    labels = km6.fit_predict(X_pca)
    pm = _order_by_claim_mean(labels, features_df, lc_train)
    df = lc_train.copy()
    df["driver_risk_tier"] = (
        df["PolicyID"]
        .map(dict(zip(features_df["PolicyID"], [pm[l] for l in labels])))
        .astype(str)
    )
    d, m = _held_out(df)
    method_names.append("KMeans\nk=5")
    method_devs.append(d)
    method_maes.append(m)

    # Ridge k=6 (RepeatedKFold OOF)
    n_tiers = 6
    rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    oof_sum = np.zeros(n_tr)
    oof_count = np.zeros(n_tr)
    for tri, vli in rkf.split(X_tr):
        reg = Ridge(alpha=1.0)
        reg.fit(X_tr[tri], np.log(claims_train[tri]))
        oof_sum[vli] += reg.predict(X_tr[vli])
        oof_count[vli] += 1
    oof_preds = oof_sum / oof_count
    try:
        oof_tiers = (
            pd.qcut(oof_preds, q=n_tiers, labels=False, duplicates="drop").astype(int)
            + 1
        )
        df = lc_train.copy()
        df["driver_risk_tier"] = (
            df["PolicyID"].map(dict(zip(policy_ids_train, oof_tiers))).astype(str)
        )
        d, m = _held_out(df)
    except Exception:
        d, m = float("nan"), float("nan")
    method_names.append("Ridge\nk=6")
    method_devs.append(d)
    method_maes.append(m)

    # GMM→Ridge k=6 (semi-supervised, chosen model)
    n_tiers = 6
    rkf2 = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    oof_sum2 = np.zeros(n_tr)
    oof_count2 = np.zeros(n_tr)
    for tri, vli in rkf2.split(X_tr):
        # Re-fit GMM on fold's training subset to avoid leakage; one-hot encode.
        gmm_fold = GaussianMixture(
            n_components=n_tiers, random_state=42, n_init=5, reg_covar=_GMM_REG_COVAR
        )
        gmm_fold.fit(X_tr[tri])
        X_fold_tr = np.hstack(
            [X_tr[tri], np.eye(n_tiers)[gmm_fold.predict(X_tr[tri]).astype(int)]]
        )
        X_fold_vl = np.hstack(
            [X_tr[vli], np.eye(n_tiers)[gmm_fold.predict(X_tr[vli]).astype(int)]]
        )
        reg2 = Ridge(alpha=1.0)
        reg2.fit(X_fold_tr, np.log(claims_train[tri]))
        oof_sum2[vli] += reg2.predict(X_fold_vl)
        oof_count2[vli] += 1
    oof_preds2 = oof_sum2 / oof_count2
    try:
        # Learn tier boundaries via 1D K-means (not equal quantile bins).
        km2 = KMeans(n_clusters=n_tiers, random_state=42, n_init=10)
        km2.fit(oof_preds2.reshape(-1, 1))
        c_ord2 = np.argsort(km2.cluster_centers_.flatten())
        c2t2 = {int(c): t + 1 for t, c in enumerate(c_ord2)}
        oof_tiers2 = np.array(
            [c2t2[int(c)] for c in km2.predict(oof_preds2.reshape(-1, 1))]
        )
        df = lc_train.copy()
        df["driver_risk_tier"] = (
            df["PolicyID"].map(dict(zip(policy_ids_train, oof_tiers2))).astype(str)
        )
        d, m = _held_out(df)
    except Exception:
        d, m = float("nan"), float("nan")
    method_names.append("GMM→Ridge\nk=6")
    method_devs.append(d)
    method_maes.append(m)

    # ---- Plot ----
    palette = sns.color_palette("pastel")
    _BASE_COLOR = "#aec6e8"
    _SS_COLOR = "#80cbc4"  # teal for the chosen GMM→Ridge model

    def _bar_colors(values, use_green_for_best=True):
        valid = [v for v in values if not np.isnan(v)]
        best_val = min(valid) if valid else None
        cols = []
        for i, (name, val) in enumerate(zip(method_names, values)):
            if use_green_for_best and val == best_val:
                cols.append(sns.color_palette("Set2")[2])
            elif "GMM→Ridge" in name:
                cols.append(_SS_COLOR)
            elif "Baseline" in name:
                cols.append(_BASE_COLOR)
            else:
                cols.append(palette[i % len(palette)])
        return cols, best_val

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, values, ylabel, title in [
        (
            axes[0],
            method_devs,
            "Held-out Gamma Deviance",
            "Held-out GLM Deviance by Tier Method",
        ),
        (
            axes[1],
            method_maes,
            "Held-out MAE",
            "Held-out GLM MAE by Tier Method",
        ),
    ]:
        colors, best_val = _bar_colors(values)
        bars = ax.bar(
            method_names, values, color=colors, edgecolor="#888888", width=0.6
        )
        for bar, val in zip(bars, values):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.01,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )
        best_idx = values.index(best_val) if best_val is not None else 0
        ax.text(
            bars[best_idx].get_x() + bars[best_idx].get_width() / 2,
            bars[best_idx].get_height() * 1.08,
            "★ Best",
            ha="center",
            fontsize=9,
            color="#226622",
            fontweight="bold",
        )
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        valid = [v for v in values if not np.isnan(v)]
        if valid:
            ax.set_ylim(bottom=min(valid) * 0.92)

    legend_patches = [
        mpatches.Patch(color=_BASE_COLOR, label="Baseline (no tier)"),
        mpatches.Patch(color=_SS_COLOR, label="GMM→Ridge (chosen model)"),
        mpatches.Patch(color=sns.color_palette("Set2")[2], label="Best"),
    ]
    axes[0].legend(handles=legend_patches, fontsize=8, loc="upper right")

    fig.suptitle(
        "LC GLM Held-out Performance (80-20 Split) by Tier Assignment Method\n"
        "Lower deviance and MAE indicate better out-of-sample GLM generalization",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    path = os.path.join(REPORT_DIR, "16_glm_held_out_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def main():
    print("Loading data...")
    lc_train = load_train()
    telem = load_telematics()

    print("Building PCA space...")
    features_df, X_pca, pca, scaler = build_pca_space(telem, lc_train)

    # Fit a wider PCA for the explained-variance plot only (visualization).
    # This does NOT affect the pipeline — pca and X_pca remain unchanged.
    num_cols = [c for c in features_df.columns if c != "PolicyID"]
    train_mask = features_df["PolicyID"].isin(lc_train["PolicyID"].unique())
    X_train_scaled = scaler.transform(features_df.loc[train_mask, num_cols])
    n_plot = min(_PCA_PLOT_COMPONENTS, X_train_scaled.shape[0] - 1)
    pca_plot = PCA(n_components=n_plot, random_state=42)
    pca_plot.fit(X_train_scaled)

    print("Building per-policy signal summaries...")
    sig_df = build_per_policy_signals(telem, lc_train)

    print("Generating figures...")

    fig_pipeline_overview()
    fig_pca_explained_variance(pca_plot)
    fig_pca_scatter(features_df, X_pca, lc_train)
    baseline_dev = fig_model_selection(features_df, X_pca, lc_train)
    fig_tier_distribution(lc_train)
    fig_claim_by_tier(lc_train)
    result_new = fig_glm_coefficients(lc_train)
    fig_deviance_improvement(baseline_dev, result_new.deviance)
    fig_predicted_vs_actual(lc_train)
    fig_tier_driving_profiles_radar(sig_df)
    fig_tier_signal_distributions(sig_df)
    fig_quantile_encoding(telem)
    fig_quantile_level_selection(telem, lc_train)
    fig_imputation_comparison(telem, lc_train)
    fig_semisupervised_tier_assignment(features_df, X_pca, lc_train)
    fig_glm_held_out_comparison(features_df, X_pca, lc_train)

    print(f"\nAll figures saved to {REPORT_DIR}/")


if __name__ == "__main__":
    main()
