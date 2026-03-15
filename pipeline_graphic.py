"""Generate pipeline overview graphics for the insurance pricing project.

Produces two PNGs in the report/ directory:
  report/pipeline_overview_1_model_selection.png  - src_model_selection / classify_drivers.py
  report/pipeline_overview_2_training.png         - train.py (production)

The diagrams show the **non-linear** data flow: two data sources feed into
different stages, PCA branches into GMM and the augmented feature matrix,
and the resulting risk tiers are composed with traditional covariates as an
additional input to the Gamma-GLM.

Usage
-----
    python pipeline_graphic.py
"""

import os

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
C_DATA = "#AED6F1"  # light blue  - data files
C_FEAT = "#A9DFBF"  # light green - feature engineering
C_MODEL = "#FAD7A0"  # light orange - model / training
C_OUTPUT = "#D2B4DE"  # light purple - outputs
C_ARROW = "#444444"

LABEL_FONTSIZE = 11  # main box text
TITLE_FONTSIZE = 15  # panel title


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def _box(ax, cx, cy, label, color, w=4.2, h=0.9, fontsize=LABEL_FONTSIZE, bold=False):
    """Draw a rounded rectangle with centred text at (*cx*, *cy*)."""
    rect = mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle="round,pad=0.10",
        facecolor=color,
        edgecolor="#555555",
        linewidth=1.4,
        zorder=3,
    )
    ax.add_patch(rect)
    weight = "bold" if bold else "normal"
    ax.text(
        cx,
        cy,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        zorder=4,
        color="#1A1A1A",
        multialignment="center",
    )


def _arrow(ax, x0, y0, x1, y1, color=C_ARROW, connectionstyle="arc3,rad=0"):
    """Draw a directed arrow, optionally curved via *connectionstyle*."""
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=1.8,
            mutation_scale=18,
            connectionstyle=connectionstyle,
        ),
        zorder=2,
    )


def _edge_label(ax, x, y, text, fontsize=9, color="#555555"):
    """Place a small italic label near an arrow."""
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=color,
        style="italic",
        bbox=dict(
            boxstyle="round,pad=0.15",
            facecolor="white",
            edgecolor="none",
            alpha=0.85,
        ),
        zorder=5,
    )


def _legend(ax):
    legend_items = [
        mpatches.Patch(facecolor=C_DATA, edgecolor="#555", label="Data"),
        mpatches.Patch(facecolor=C_FEAT, edgecolor="#555", label="Feature engineering"),
        mpatches.Patch(facecolor=C_MODEL, edgecolor="#555", label="Model / GLM"),
        mpatches.Patch(facecolor=C_OUTPUT, edgecolor="#555", label="Output"),
    ]
    ax.legend(
        handles=legend_items,
        loc="lower center",
        fontsize=10,
        framealpha=0.9,
        edgecolor="#AAAAAA",
        ncol=2,
        bbox_to_anchor=(0.5, 0.01),
    )


# ---------------------------------------------------------------------------
# Figure 1 – Model Selection  (classify_drivers.py)
# ---------------------------------------------------------------------------
def fig_model_selection():
    """Save pipeline_overview_1_model_selection.png.

    Shows the non-linear flow: two data sources (telematics + LC data)
    feed into candidate tier models.  LC claims drive supervised models,
    while LC covariates and the resulting tiers both feed into the
    Gamma-GLM whose test-set deviance is the comparison metric.
    """
    FIG_W, FIG_H = 13, 14
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")
    fig.patch.set_facecolor("#FAFAFA")

    # Panel background
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.4, 0.6),
            FIG_W - 0.8,
            12.2,
            boxstyle="round,pad=0.15",
            facecolor="#FFFBF0",
            edgecolor="#E59866",
            linewidth=2.0,
            zorder=1,
        )
    )

    # Title
    ax.text(
        FIG_W / 2,
        13.4,
        "Model Selection",
        ha="center",
        va="center",
        fontsize=TITLE_FONTSIZE,
        fontweight="bold",
        color="#B7770D",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="#FDEBD0",
            edgecolor="#E59866",
            linewidth=1.5,
        ),
    )
    ax.text(
        FIG_W / 2,
        12.9,
        "classify_drivers.py",
        ha="center",
        va="center",
        fontsize=10,
        color="#888888",
        style="italic",
    )

    # ── Boxes ──────────────────────────────────────────────────────────
    # Row 1 – data inputs (side by side)
    _box(ax, 3.5, 11.8, "Raw Telematics Data", C_DATA, w=4.0)
    _box(ax, 10.0, 11.8, "LC Train Data\n(claims + covariates)", C_DATA, w=4.0)

    # Row 2 – feature engineering
    _box(ax, 3.5, 10.2, "Feature Engineering\n(Quantile Vectors + PCA)", C_FEAT, w=5.0)

    # Row 3 – candidate tier models (wide box)
    _box(
        ax,
        4.5,
        8.0,
        "Candidate Tier Models\n"
        "KMeans · GMM · GBClassifier\n"
        "Ridge · GMM\u2009\u2192\u2009Ridge (semi-sup.) · Ordinal",
        C_MODEL,
        w=6.0,
        h=1.3,
        bold=True,
    )

    # Row 4 – risk tiers
    _box(ax, 4.0, 6.0, "Risk Tiers (1\u20136)", C_OUTPUT, w=3.8)

    # Row 5 – Gamma-GLM
    _box(
        ax,
        9.5,
        4.5,
        "Gamma-GLM\n(tiers + policy/driver/vehicle factors)",
        C_MODEL,
        w=5.6,
        h=1.0,
    )

    # Row 6 – deviance metric
    _box(ax, 9.5, 3.0, "GLM Test-Set Deviance\n(comparison metric)", C_OUTPUT, w=5.0)

    # Row 7 – best config
    _box(
        ax,
        6.5,
        1.5,
        "Best Configuration Selected\n"
        "(Semi-Supervised GMM\u2009\u2192\u2009Ridge, k\u2009=\u20096)",
        C_OUTPUT,
        w=6.5,
        bold=True,
    )

    # ── Arrows ─────────────────────────────────────────────────────────
    BH = 0.45  # default half-height

    # Telematics → Features
    _arrow(ax, 3.5, 11.8 - BH, 3.5, 10.2 + BH)

    # Features → Candidate Models
    _arrow(ax, 3.5, 10.2 - BH, 4.5, 8.0 + 0.65)

    # LC Data → Candidate Models  (claims drive supervised models)
    _arrow(ax, 10.0, 11.8 - BH, 4.5 + 3.0, 8.0 + 0.65, connectionstyle="arc3,rad=0.25")
    _edge_label(ax, 8.8, 10.0, "claim amounts")

    # Candidate Models → Tiers
    _arrow(ax, 4.5, 8.0 - 0.65, 4.0, 6.0 + BH)

    # Tiers → GLM  (the key non-linear connection)
    _arrow(ax, 4.0 + 1.9, 6.0, 9.5 - 2.5, 4.5 + 0.5, connectionstyle="arc3,rad=-0.2")
    _edge_label(ax, 7.0, 5.5, "tier covariate")

    # LC Data → GLM  (covariates)
    _arrow(ax, 10.0, 11.8 - BH, 9.5 + 1.5, 4.5 + 0.5, connectionstyle="arc3,rad=-0.25")
    _edge_label(ax, 11.4, 8.2, "policy / driver /\nvehicle factors")

    # GLM → Deviance
    _arrow(ax, 9.5, 4.5 - 0.5, 9.5, 3.0 + BH)

    # Deviance → Best Config
    _arrow(ax, 9.5, 3.0 - BH, 6.5 + 1.5, 1.5 + BH, connectionstyle="arc3,rad=-0.1")

    _legend(ax)
    plt.tight_layout(pad=0.5)
    out = os.path.join("report", "pipeline_overview_1_model_selection.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Pipeline graphic saved to {out}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 – Production Training  (train.py)
# ---------------------------------------------------------------------------
def fig_training():
    """Save pipeline_overview_2_training.png.

    Shows the non-linear composition: PCA branches into GMM and the
    augmented feature matrix, LC claims feed Ridge regression, and the
    resulting risk tiers are re-introduced as a covariate in the
    Gamma-GLM alongside traditional covariates from the LC data.
    """
    FIG_W, FIG_H = 13, 16
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(-1.2, FIG_H)
    ax.axis("off")
    fig.patch.set_facecolor("#FAFAFA")

    # Panel background
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.3, -0.7),
            FIG_W - 0.6,
            14.5,
            boxstyle="round,pad=0.15",
            facecolor="#F0FFF4",
            edgecolor="#52BE80",
            linewidth=2.0,
            zorder=1,
        )
    )

    # Title
    ax.text(
        FIG_W / 2,
        14.3,
        "Production Training",
        ha="center",
        va="center",
        fontsize=TITLE_FONTSIZE,
        fontweight="bold",
        color="#1A7A4A",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="#A9DFBF",
            edgecolor="#52BE80",
            linewidth=1.5,
        ),
    )
    ax.text(
        FIG_W / 2,
        13.8,
        "train.py",
        ha="center",
        va="center",
        fontsize=10,
        color="#888888",
        style="italic",
    )

    # ── Boxes ──────────────────────────────────────────────────────────
    BH = 0.45  # default half-height

    # Row 1 – data inputs
    _box(ax, 3.5, 12.8, "Raw Telematics Data", C_DATA, w=4.2)
    _box(ax, 10.0, 12.8, "LC Data\n(train + test)", C_DATA, w=3.5)

    # Row 2 – feature engineering
    _box(
        ax,
        3.5,
        11.2,
        "Feature Engineering\n(Quantile Vectors: 190 features)",
        C_FEAT,
        w=5.2,
    )

    # Row 3 – PCA
    _box(ax, 3.5, 9.6, "PCA Reduction\n(\u2192 10 components)", C_FEAT, w=4.5)

    # Row 4 – GMM (branches left from PCA)
    _box(
        ax, 1.8, 8.0, "GMM Clustering\n(unsupervised, k\u2009=\u20096)", C_MODEL, w=3.3
    )

    # Row 5 – augmented features
    _box(ax, 5.0, 6.4, "Augmented Features\n(PCA + GMM one-hot)", C_FEAT, w=4.5)

    # Row 6 – Ridge
    _box(
        ax,
        6.5,
        4.8,
        "Ridge Regression\n(predict log-claims)",
        C_MODEL,
        w=4.5,
        bold=True,
    )

    # Row 7 – K-means
    _box(ax, 6.5, 3.2, "1D K-means\n(tier boundaries)", C_MODEL, w=4.0)

    # Row 8 – Tiers + GLM (side by side)
    _box(ax, 3.5, 1.6, "Risk Tiers (1\u20136)", C_OUTPUT, w=3.5)
    _box(ax, 9.5, 1.6, "Gamma-GLM\n(log link)", C_MODEL, w=3.5, h=1.0)

    # Row 9 – predictions
    _box(ax, 9.5, 0.0, "Predicted\nClaim Amounts", C_OUTPUT, w=3.5)

    # ── Arrows ─────────────────────────────────────────────────────────

    # --- Main telematics chain ---
    # Telematics → Features
    _arrow(ax, 3.5, 12.8 - BH, 3.5, 11.2 + BH)
    # Features → PCA
    _arrow(ax, 3.5, 11.2 - BH, 3.5, 9.6 + BH)

    # --- PCA branches ---
    # PCA → GMM (left branch)
    _arrow(ax, 3.5 - 2.25, 9.6 - BH, 1.8, 8.0 + BH, connectionstyle="arc3,rad=0.15")

    # PCA → Augmented (right branch – PCA features pass through)
    _arrow(
        ax, 3.5 + 2.25, 9.6 - BH, 5.0 + 2.25, 6.4 + BH, connectionstyle="arc3,rad=-0.25"
    )
    _edge_label(ax, 6.8, 8.0, "PCA features")

    # GMM → Augmented (merge)
    _arrow(
        ax, 1.8 + 1.65, 8.0 - BH, 5.0 - 2.25, 6.4 + BH, connectionstyle="arc3,rad=-0.15"
    )
    _edge_label(ax, 2.8, 7.1, "cluster IDs")

    # --- Ridge and onwards ---
    # Augmented → Ridge
    _arrow(ax, 5.0, 6.4 - BH, 6.5, 4.8 + BH)

    # LC Data → Ridge  (claims drive supervised prediction)
    _arrow(ax, 10.0, 12.8 - BH, 6.5 + 2.25, 4.8 + BH, connectionstyle="arc3,rad=0.25")
    _edge_label(ax, 10.0, 9.0, "claim amounts")

    # Ridge → K-means
    _arrow(ax, 6.5, 4.8 - BH, 6.5, 3.2 + BH)

    # K-means → Tiers
    _arrow(
        ax, 6.5 - 2.0, 3.2 - BH, 3.5 + 1.75, 1.6 + BH, connectionstyle="arc3,rad=0.15"
    )

    # --- Non-linear composition: Tiers → GLM alongside covariates ---
    # Tiers → GLM  (horizontal – the key function-composition link)
    _arrow(ax, 3.5 + 1.75, 1.6, 9.5 - 1.75, 1.6)
    _edge_label(ax, 6.5, 1.85, "tier covariate")

    # LC Data → GLM  (covariates – long path down the right side)
    _arrow(ax, 10.0, 12.8 - BH, 9.5, 1.6 + 0.5, connectionstyle="arc3,rad=-0.2")
    _edge_label(ax, 11.2, 7.5, "policy / driver /\nvehicle factors")

    # GLM → Predictions
    _arrow(ax, 9.5, 1.6 - 0.5, 9.5, 0.0 + BH)

    _legend(ax)
    plt.tight_layout(pad=0.5)
    out = os.path.join("report", "pipeline_overview_2_training.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Pipeline graphic saved to {out}")
    plt.close(fig)


def main():
    fig_model_selection()
    fig_training()


if __name__ == "__main__":
    main()
