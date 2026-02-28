"""Generate a pipeline overview graphic for the insurance pricing project.

Produces ``pipeline_overview.png`` in the repository root, showing the
complete end-to-end pipeline as an annotated flow diagram.

Usage
-----
    python pipeline_graphic.py
"""

import textwrap

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------
FIG_W, FIG_H = 18, 12
BOX_W, BOX_H = 3.2, 0.80   # wider boxes to avoid text overflow

# Colour palette
C_DATA    = "#AED6F1"   # light blue  – data files
C_FEAT    = "#A9DFBF"   # light green – feature engineering
C_MODEL   = "#FAD7A0"   # light orange – model / training
C_OUTPUT  = "#D2B4DE"   # light purple – outputs
C_SEL     = "#FDEBD0"   # pale yellow  – model selection (separate module)
C_ARROW   = "#444444"

# Max characters per line for sub-text inside boxes
_SUB_WRAP = 38


def _wrap_sub(text: str) -> str:
    """Wrap sub-text so it fits inside a box without overflowing."""
    return "\n".join(textwrap.wrap(text, width=_SUB_WRAP))


def _box(ax, cx, cy, label, color, fontsize=9.5, bold=False, sub=None):
    """Draw a rounded rectangle with centred text at (cx, cy)."""
    n_sub_lines = sub.count("\n") + 1 if sub else 0
    extra_h = max(0, (n_sub_lines - 1) * 0.14)
    h = BOX_H + extra_h
    rect = mpatches.FancyBboxPatch(
        (cx - BOX_W / 2, cy - h / 2),
        BOX_W, h,
        boxstyle="round,pad=0.08",
        facecolor=color, edgecolor="#555555", linewidth=1.2,
        zorder=3,
    )
    ax.add_patch(rect)
    weight = "bold" if bold else "normal"
    y_label = cy + (0.13 if sub else 0)
    ax.text(cx, y_label, label, ha="center", va="center",
            fontsize=fontsize, fontweight=weight, zorder=4, color="#1A1A1A")
    if sub:
        ax.text(cx, cy - 0.18, sub, ha="center", va="center",
                fontsize=7.8, color="#555555", zorder=4, style="italic",
                multialignment="center")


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
    ax.text(FIG_W / 2, 11.4, "Insurance Pricing Pipeline – End-to-End Overview",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color="#1A1A1A")

    # -----------------------------------------------------------------------
    # ── LEFT COLUMN: src_model_selection (exploration) ──────────────────────
    # -----------------------------------------------------------------------
    sel_x = 4.0
    panel_sel = mpatches.FancyBboxPatch(
        (0.4, 3.4), 7.2, 7.3,
        boxstyle="round,pad=0.15",
        facecolor="#FFFBF0", edgecolor="#E59866", linewidth=1.8, zorder=1,
    )
    ax.add_patch(panel_sel)
    ax.text(sel_x, 10.5, "src_model_selection/classify_drivers.py",
            ha="center", va="center", fontsize=9.5, fontweight="bold",
            color="#B7770D",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDEBD0",
                      edgecolor="#E59866", linewidth=1.2))

    _box(ax, sel_x, 9.6, "Raw Telematics Data", C_DATA,
         sub=_wrap_sub("dataset_part_1/2/3.parquet"))
    _box(ax, sel_x, 8.55, "Feature Engineering", C_FEAT,
         sub=_wrap_sub("quantile vectors per signal + PCA"))
    _box(ax, sel_x, 7.45, "Model Comparison", C_MODEL, bold=True,
         sub="KMeans, GMM,\nRidge/ElasticNet, SemiSupervised")
    _box(ax, sel_x, 6.35, "Best Config Selected", C_MODEL,
         sub=_wrap_sub("lowest Gamma-GLM deviance wins"))
    _box(ax, sel_x, 5.25, "Tier Assignments Written", C_OUTPUT,
         sub=_wrap_sub("LC_train.csv · LC_test.csv"))
    _box(ax, sel_x, 4.15, "Gamma-GLM Fit + Report", C_OUTPUT,
         sub=_wrap_sub("generate_report.py · report/*.png"))

    _arrow(ax, sel_x, 9.20, sel_x, 8.97)
    _arrow(ax, sel_x, 8.15, sel_x, 7.87)
    _arrow(ax, sel_x, 7.05, sel_x, 6.78)
    _arrow(ax, sel_x, 5.97, sel_x, 5.68)
    _arrow(ax, sel_x, 4.88, sel_x, 4.57)

    # -----------------------------------------------------------------------
    # ── RIGHT COLUMN: train.py (production training) ─────────────────────
    # -----------------------------------------------------------------------
    trn_x = 14.0
    panel_trn = mpatches.FancyBboxPatch(
        (10.4, 1.4), 7.2, 9.3,
        boxstyle="round,pad=0.15",
        facecolor="#F0FFF4", edgecolor="#52BE80", linewidth=1.8, zorder=1,
    )
    ax.add_patch(panel_trn)
    ax.text(trn_x, 10.5, "train.py  (chosen model, no comparison)",
            ha="center", va="center", fontsize=9.5, fontweight="bold",
            color="#1A7A4A",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#A9DFBF",
                      edgecolor="#52BE80", linewidth=1.2))

    _box(ax, trn_x, 9.6, "Raw Telematics Data", C_DATA,
         sub=_wrap_sub("dataset_part_1/2/3.parquet"))
    _box(ax, trn_x, 8.55, "Feature Engineering", C_FEAT,
         sub=_wrap_sub("quantile vectors per signal + PCA"))
    _box(ax, trn_x, 7.40, "Apply Chosen Model", C_MODEL, bold=True,
         sub="SemiSupervised  ·  k = 6")
    _box(ax, trn_x, 6.25, "Tier Assignments Written", C_OUTPUT,
         sub=_wrap_sub("LC_train.csv · LC_test.csv"))
    _box(ax, trn_x, 5.10, "Gamma-GLM Fit", C_MODEL,
         sub=_wrap_sub("Gamma(log link) with driver_risk_tier"))
    _box(ax, trn_x, 3.95, "Test Predictions Saved", C_OUTPUT,
         sub=_wrap_sub("data/LC_test_predictions.csv"))
    _box(ax, trn_x, 2.80, "LC Data (train + test)", C_DATA,
         sub=_wrap_sub("LC_train.csv · LC_test.csv"))

    _arrow(ax, trn_x, 9.20, trn_x, 8.97)
    _arrow(ax, trn_x, 8.15, trn_x, 7.82)
    _arrow(ax, trn_x, 6.98, trn_x, 6.67)
    _arrow(ax, trn_x, 5.83, trn_x, 5.52)
    _arrow(ax, trn_x, 4.68, trn_x, 4.37)
    _arrow(ax, trn_x, 3.20, trn_x, 3.57, bend=0.0)  # LC data feeds GLM

    # -----------------------------------------------------------------------
    # ── CENTRE: bridging label ──────────────────────────────────────────────
    # -----------------------------------------------------------------------
    ax.text(9.0, 6.35, "Choose best\nmodel →", ha="center", va="center",
            fontsize=9, color="#555555", style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="#AAAAAA", linewidth=1.0))
    _arrow(ax, 7.62, 6.35, 8.35, 6.35, color="#888888")
    _arrow(ax, 9.65, 6.35, 10.22, 7.15, color="#888888", bend=-0.25)

    # -----------------------------------------------------------------------
    # ── BOTTOM: shared data files note ──────────────────────────────────────
    # -----------------------------------------------------------------------
    ax.text(FIG_W / 2, 0.70,
            "data/   LC_train.csv · LC_test.csv · LC_test_predictions.csv"
            " · dataset_part_1/2/3.parquet",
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
