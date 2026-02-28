"""Generate a pipeline overview graphic for the insurance pricing project.

Produces ``pipeline_overview.png`` in the repository root, showing the
complete end-to-end pipeline as an annotated flow diagram.

Usage
-----
    python pipeline_graphic.py
"""

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------
FIG_W, FIG_H = 16, 11
BOX_W, BOX_H = 2.6, 0.72
ARROW_KW = dict(arrowstyle="-|>", color="#444444", lw=1.6,
                mutation_scale=18, connectionstyle="arc3,rad=0.0")

# Colour palette
C_DATA    = "#AED6F1"   # light blue  – data files
C_FEAT    = "#A9DFBF"   # light green – feature engineering
C_MODEL   = "#FAD7A0"   # light orange – model / training
C_OUTPUT  = "#D2B4DE"   # light purple – outputs
C_SEL     = "#FDEBD0"   # pale yellow  – model selection (separate module)
C_ARROW   = "#444444"


def _box(ax, cx, cy, label, color, fontsize=9.5, bold=False, sub=None):
    """Draw a rounded rectangle with centred text at (cx, cy)."""
    rect = mpatches.FancyBboxPatch(
        (cx - BOX_W / 2, cy - BOX_H / 2),
        BOX_W, BOX_H,
        boxstyle="round,pad=0.08",
        facecolor=color, edgecolor="#555555", linewidth=1.2,
        zorder=3,
    )
    ax.add_patch(rect)
    weight = "bold" if bold else "normal"
    y_text = cy + (0.10 if sub else 0)
    ax.text(cx, y_text, label, ha="center", va="center",
            fontsize=fontsize, fontweight=weight, zorder=4, color="#1A1A1A")
    if sub:
        ax.text(cx, cy - 0.16, sub, ha="center", va="center",
                fontsize=7.8, color="#555555", zorder=4, style="italic")


def _arrow(ax, x0, y0, x1, y1, label="", bend=0.0, color=C_ARROW):
    """Draw a directed arrow from (x0, y0) to (x1, y1)."""
    con = f"arc3,rad={bend}"
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5,
                        mutation_scale=16, connectionstyle=con),
        zorder=2,
    )
    if label:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        ax.text(mx + 0.08, my, label, fontsize=8, color=color, zorder=5,
                style="italic")


def main():
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")

    fig.patch.set_facecolor("#FAFAFA")

    # -----------------------------------------------------------------------
    # Title
    # -----------------------------------------------------------------------
    ax.text(FIG_W / 2, 10.55, "Insurance Pricing Pipeline – End-to-End Overview",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color="#1A1A1A")

    # -----------------------------------------------------------------------
    # ── LEFT COLUMN: src_model_selection (exploration) ──────────────────────
    # -----------------------------------------------------------------------
    sel_x = 3.5
    # Background panel
    panel_sel = mpatches.FancyBboxPatch(
        (0.3, 3.2), 6.3, 6.7,
        boxstyle="round,pad=0.15",
        facecolor="#FFFBF0", edgecolor="#E59866", linewidth=1.8, zorder=1,
    )
    ax.add_patch(panel_sel)
    ax.text(sel_x, 9.7, "src_model_selection/classify_drivers.py",
            ha="center", va="center", fontsize=9.5, fontweight="bold",
            color="#B7770D",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDEBD0",
                      edgecolor="#E59866", linewidth=1.2))

    # Data inputs (shared)
    _box(ax, sel_x, 8.85, "Raw Telematics Data", C_DATA,
         sub="dataset_part_1/2/3.parquet")
    _box(ax, sel_x, 7.85, "Feature Engineering", C_FEAT,
         sub="quantile vectors per signal + PCA")
    _box(ax, sel_x, 6.85, "Model Comparison", C_MODEL, bold=True,
         sub="KMeans, GMM, GBClassifier, Regressor, SemiSupervised")
    _box(ax, sel_x, 5.85, "Best Config Selected", C_MODEL,
         sub="lowest Gamma-GLM deviance wins")
    _box(ax, sel_x, 4.85, "Tier Assignments Written", C_OUTPUT,
         sub="LC_train.csv  ·  LC_test.csv")
    _box(ax, sel_x, 3.85, "Gamma-GLM Fit + Report", C_OUTPUT,
         sub="generate_report.py  ·  report/*.png")

    _arrow(ax, sel_x, 8.49, sel_x, 8.22)
    _arrow(ax, sel_x, 7.49, sel_x, 7.22)
    _arrow(ax, sel_x, 6.49, sel_x, 6.22)
    _arrow(ax, sel_x, 5.49, sel_x, 5.22)
    _arrow(ax, sel_x, 4.49, sel_x, 4.22)

    # -----------------------------------------------------------------------
    # ── RIGHT COLUMN: train.py (production training) ─────────────────────
    # -----------------------------------------------------------------------
    trn_x = 12.5
    panel_trn = mpatches.FancyBboxPatch(
        (9.4, 1.2), 6.3, 8.7,
        boxstyle="round,pad=0.15",
        facecolor="#F0FFF4", edgecolor="#52BE80", linewidth=1.8, zorder=1,
    )
    ax.add_patch(panel_trn)
    ax.text(trn_x, 9.7, "train.py  (chosen model, no comparison)",
            ha="center", va="center", fontsize=9.5, fontweight="bold",
            color="#1A7A4A",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#A9DFBF",
                      edgecolor="#52BE80", linewidth=1.2))

    _box(ax, trn_x, 8.85, "Raw Telematics Data", C_DATA,
         sub="dataset_part_1/2/3.parquet")
    _box(ax, trn_x, 7.85, "Feature Engineering", C_FEAT,
         sub="quantile vectors per signal + PCA")
    _box(ax, trn_x, 6.75, "Apply Chosen Model", C_MODEL, bold=True,
         sub=f"CHOSEN_MODEL = SemiSupervised  |  CHOSEN_K = 6")
    _box(ax, trn_x, 5.65, "Tier Assignments Written", C_OUTPUT,
         sub="LC_train.csv  ·  LC_test.csv")
    _box(ax, trn_x, 4.55, "Gamma-GLM Fit", C_MODEL,
         sub="Gamma(log link) with driver_risk_tier")
    _box(ax, trn_x, 3.45, "Test Predictions Saved", C_OUTPUT,
         sub="data/LC_test_predictions.csv")
    _box(ax, trn_x, 2.35, "LC Data (train + test)", C_DATA,
         sub="LC_train.csv  ·  LC_test.csv")

    _arrow(ax, trn_x, 8.49, trn_x, 8.22)
    _arrow(ax, trn_x, 7.49, trn_x, 7.10)
    _arrow(ax, trn_x, 6.39, trn_x, 5.99)
    _arrow(ax, trn_x, 5.29, trn_x, 4.89)
    _arrow(ax, trn_x, 4.19, trn_x, 3.80)
    _arrow(ax, trn_x, 2.71, trn_x, 3.11, bend=0.0)  # LC data feeds GLM

    # -----------------------------------------------------------------------
    # ── CENTRE: bridging label ──────────────────────────────────────────────
    # -----------------------------------------------------------------------
    ax.text(8.0, 5.85, "Choose best\nmodel →", ha="center", va="center",
            fontsize=9, color="#555555", style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="#AAAAAA", linewidth=1.0))
    _arrow(ax, 6.82, 5.85, 7.55, 5.85, color="#888888")
    _arrow(ax, 8.45, 5.85, 9.22, 6.50, color="#888888", bend=-0.25)

    # -----------------------------------------------------------------------
    # ── BOTTOM: shared data files note ──────────────────────────────────────
    # -----------------------------------------------------------------------
    bottom_y = 0.75
    ax.text(FIG_W / 2, bottom_y,
            "data/  ─  LC_train.csv · LC_test.csv · LC_test_predictions.csv "
            "· dataset_part_1/2/3.parquet",
            ha="center", va="center", fontsize=8.5, color="#555555",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#EBF5FB",
                      edgecolor="#AED6F1", linewidth=1.2))

    # -----------------------------------------------------------------------
    # ── Legend ──────────────────────────────────────────────────────────────
    # -----------------------------------------------------------------------
    legend_items = [
        mpatches.Patch(facecolor=C_DATA,   edgecolor="#555", label="Data files"),
        mpatches.Patch(facecolor=C_FEAT,   edgecolor="#555", label="Feature engineering / PCA"),
        mpatches.Patch(facecolor=C_MODEL,  edgecolor="#555", label="Model / GLM step"),
        mpatches.Patch(facecolor=C_OUTPUT, edgecolor="#555", label="Output / persisted file"),
    ]
    ax.legend(handles=legend_items, loc="lower left", fontsize=8.5,
              framealpha=0.9, edgecolor="#AAAAAA",
              bbox_to_anchor=(0.01, 0.07))

    plt.tight_layout(pad=0.5)
    out_path = "pipeline_overview.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"Pipeline graphic saved to {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
