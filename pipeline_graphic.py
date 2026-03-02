"""Generate pipeline overview graphics for the insurance pricing project.

Produces two PNGs in the repository root:
  pipeline_overview_1_model_selection.png  - src_model_selection / classify_drivers.py
  pipeline_overview_2_training.png         - train.py (production)

Usage
-----
    python pipeline_graphic.py
"""

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Layout constants (single-panel, portrait)
# ---------------------------------------------------------------------------
FIG_W, FIG_H = 9, 11
BOX_W, BOX_H = 5.5, 1.0
CX = FIG_W / 2  # centre x for all boxes

# Colour palette
C_DATA = "#AED6F1"  # light blue  - data files
C_FEAT = "#A9DFBF"  # light green - feature engineering
C_MODEL = "#FAD7A0"  # light orange - model / training
C_OUTPUT = "#D2B4DE"  # light purple - outputs
C_ARROW = "#444444"

LABEL_FONTSIZE = 12  # main box text
TITLE_FONTSIZE = 15  # panel title


def _box(ax, cx, cy, label, color, fontsize=LABEL_FONTSIZE, bold=False):
    """Draw a rounded rectangle with centred text at (cx, cy)."""
    rect = mpatches.FancyBboxPatch(
        (cx - BOX_W / 2, cy - BOX_H / 2),
        BOX_W,
        BOX_H,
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


def _arrow(ax, x0, y0, x1, y1, color=C_ARROW):
    """Draw a directed arrow from (x0, y0) to (x1, y1)."""
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, mutation_scale=20),
        zorder=2,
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


def fig_model_selection():
    """Save pipeline_overview_1_model_selection.png."""
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")
    fig.patch.set_facecolor("#FAFAFA")

    # Panel background
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.4, 1.8),
            FIG_W - 0.8,
            8.5,
            boxstyle="round,pad=0.15",
            facecolor="#FFFBF0",
            edgecolor="#E59866",
            linewidth=2.0,
            zorder=1,
        )
    )

    # Panel title
    ax.text(
        CX,
        10.6,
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
        CX,
        10.1,
        "classify_drivers.py",
        ha="center",
        va="center",
        fontsize=10,
        color="#888888",
        style="italic",
    )

    # Step boxes
    y_positions = [9.2, 7.9, 6.6, 5.3, 4.0, 2.8]
    labels = [
        "Raw Telematics Data",
        "Feature Engineering\n(Quantile Vectors + PCA)",
        "Model Comparison\n(KMeans, GMM, Ridge, …)",
        "Best Configuration Selected",
        "Tier Assignments Written",
        "Gamma-GLM Fit + Report",
    ]
    colors = [C_DATA, C_FEAT, C_MODEL, C_MODEL, C_OUTPUT, C_OUTPUT]
    bolds = [False, False, True, False, False, False]

    for y, label, color, bold in zip(y_positions, labels, colors, bolds):
        _box(ax, CX, y, label, color, bold=bold)

    # Arrows between boxes
    for i in range(len(y_positions) - 1):
        _arrow(ax, CX, y_positions[i] - BOX_H / 2, CX, y_positions[i + 1] + BOX_H / 2)

    _legend(ax)
    plt.tight_layout(pad=0.5)
    out = "pipeline_overview_1_model_selection.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Pipeline graphic saved to {out}")
    plt.close(fig)


def fig_training():
    """Save pipeline_overview_2_training.png."""
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")
    fig.patch.set_facecolor("#FAFAFA")

    # Panel background
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.4, 1.0),
            FIG_W - 0.8,
            9.3,
            boxstyle="round,pad=0.15",
            facecolor="#F0FFF4",
            edgecolor="#52BE80",
            linewidth=2.0,
            zorder=1,
        )
    )

    # Panel title
    ax.text(
        CX,
        10.6,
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
        CX,
        10.1,
        "train.py",
        ha="center",
        va="center",
        fontsize=10,
        color="#888888",
        style="italic",
    )

    # Step boxes
    y_positions = [9.2, 8.0, 6.8, 5.6, 4.4, 3.2, 2.0]
    labels = [
        "Raw Telematics Data",
        "Feature Engineering\n(Quantile Vectors + PCA)",
        "Apply Chosen Model\n(GMM→Ridge Semi-Supervised  ·  k = 6)",
        "Tier Assignments Written",
        "Gamma-GLM Fit",
        "Test Predictions Saved",
        "LC Data (train + test)",
    ]
    colors = [C_DATA, C_FEAT, C_MODEL, C_OUTPUT, C_MODEL, C_OUTPUT, C_DATA]
    bolds = [False, False, True, False, False, False, False]

    for y, label, color, bold in zip(y_positions, labels, colors, bolds):
        _box(ax, CX, y, label, color, bold=bold)

    # Straight-down arrows for main flow (skip last)
    for i in range(len(y_positions) - 1):
        _arrow(ax, CX, y_positions[i] - BOX_H / 2, CX, y_positions[i + 1] + BOX_H / 2)

    _legend(ax)
    plt.tight_layout(pad=0.5)
    out = "pipeline_overview_2_training.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Pipeline graphic saved to {out}")
    plt.close(fig)


def main():
    fig_model_selection()
    fig_training()


if __name__ == "__main__":
    main()
