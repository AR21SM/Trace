from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap


def rect_box(ax, x, y, w, h, fc="#ffffff", ec="#222222", lw=0.8, ls="-", z=3):
    r = patches.Rectangle(
        (x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z
    )
    ax.add_patch(r)
    return r


def arrow(ax, x1, y1, x2, y2, color="#1a1a1a", lw=0.85):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.36,head_width=0.18",
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=6,
    )


def main():
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.8,
    })

    df = pd.read_csv("results/v2_directed_pairs_w2l.csv")
    pair_lookup = {
        (r.identity, r.clip1_name, r.clip2_name): r.same_id_prob
        for r in df.itertuples()
    }
    members = ["R1_w2l", "R2_w2l", "R3_clean", "R4_clean", "R5_clean"]
    ident = "id00068"
    mat = np.full((5, 5), np.nan)
    for i in range(5):
        for j in range(5):
            if i != j:
                mat[i, j] = pair_lookup[(ident, members[i], members[j])]
    meds = [float(np.nanmedian(mat[i])) for i in range(5)]

    W, H = 7.14, 2.34
    fig = plt.figure(figsize=(W, H), dpi=300, facecolor="#ffffff")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    rect_box(ax, 0.02, 0.04, 4.74, 2.08, fc="#ffffff", ec="#555555", lw=0.75, ls="--", z=1)
    ax.text(
        0.06, 2.16,
        "(a) Offline Directed Gallery Self-Screening (TRACE, run once at enrollment)",
        fontsize=8.2, fontweight="bold", color="#111111", ha="left", va="bottom", zorder=4,
    )

    rect_box(ax, 4.94, 0.04, 2.18, 2.08, fc="#ffffff", ec="#555555", lw=0.75, ls="--", z=1)
    ax.text(
        4.98, 2.16,
        "(b) Online Query Inference",
        fontsize=8.2, fontweight="bold", color="#111111", ha="left", va="bottom", zorder=4,
    )

    ax.text(
        0.62, 1.99, "Gallery $\\mathcal{G}$ ($K=5$)",
        fontsize=7.7, fontweight="bold", color="#111111", ha="center", va="center", zorder=4,
    )
    ax.text(
        0.62, 1.84, "id00068 (40% poisoned)",
        fontsize=6.7, style="italic", color="#444444", ha="center", va="center", zorder=4,
    )

    items = [
        ("$R_1^*$", "Wav2Lip", True),
        ("$R_2^*$", "Wav2Lip", True),
        ("$R_3$", "Clean", False),
        ("$R_4$", "Clean", False),
        ("$R_5$", "Clean", False),
    ]
    slot_h = 0.225
    y_centers = [1.52, 1.24, 0.96, 0.68, 0.40]
    for (name, tag, is_p), yc in zip(items, y_centers):
        ys = yc - slot_h / 2
        fc = "#f7e8e8" if is_p else "#edf3f8"
        ec = "#7a2e2e" if is_p else "#2b4c6f"
        rect_box(ax, 0.11, ys, 1.02, slot_h, fc=fc, ec=ec, lw=0.75, z=3)
        stripe_fc = "#c98a8a" if is_p else "#6c91b5"
        stripe = patches.Rectangle(
            (0.11, ys), 0.08, slot_h,
            facecolor=stripe_fc, edgecolor=ec, linewidth=0.55,
            hatch="///" if is_p else "", zorder=4,
        )
        ax.add_patch(stripe)
        ax.text(
            0.24, yc, name,
            fontsize=7.8, fontweight="bold", color="#111111", va="center", ha="left", zorder=5,
        )
        ax.text(
            1.08, yc, tag,
            fontsize=6.8, color="#222222", va="center", ha="right", zorder=5,
        )

    ax.plot([1.13, 1.22, 1.22, 1.13], [1.52, 1.52, 0.40, 0.40], color="#333333", lw=0.7, zorder=4)
    arrow(ax, 1.22, 0.96, 1.54, 0.96, lw=0.85)
    ax.text(
        1.37, 1.02, "Directed\n$f(R_i, R_j)$",
        fontsize=6.6, color="#111111", ha="center", va="bottom", linespacing=1.15, zorder=5,
    )
    ax.text(
        1.37, 0.89, "20 pairs",
        fontsize=6.3, style="italic", color="#444444", ha="center", va="top", zorder=5,
    )

    ax.text(
        2.53, 1.99, "Directed Matrix $P(\\mathrm{SameID} \\mid R_i, R_j)$",
        fontsize=7.6, fontweight="bold", color="#111111", ha="center", va="center", zorder=4,
    )

    hm_x, hm_y, hm_w, hm_h = 1.90, 0.37, 1.26, 1.22
    ax_hm = fig.add_axes([hm_x / W, hm_y / H, hm_w / W, hm_h / H])
    cmap = LinearSegmentedColormap.from_list(
        "trace_matrix", ["#d99b9b", "#f2d6d6", "#f7f7f7", "#c7dce8", "#6d9bc3"]
    )
    masked = np.ma.masked_invalid(mat)
    cmap.set_bad(color="#eaeaea")
    ax_hm.imshow(masked, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    ticks = ["$R_1^*$", "$R_2^*$", "$R_3$", "$R_4$", "$R_5$"]
    ax_hm.set_xticks(range(5))
    ax_hm.set_xticklabels(ticks, fontsize=7.1)
    ax_hm.xaxis.tick_top()
    ax_hm.set_yticks(range(5))
    ax_hm.set_yticklabels(ticks, fontsize=7.1)
    ax_hm.set_xlabel("Reference Slot ($R_j$)", fontsize=6.9, color="#111111", labelpad=2.5)
    ax_hm.xaxis.set_label_position("top")
    ax_hm.set_ylabel("Target Slot ($R_i$)", fontsize=6.9, color="#111111", labelpad=2.0)
    ax_hm.tick_params(length=2.0, width=0.6, pad=1.5)

    for i in range(5):
        for j in range(5):
            if i == j:
                ax_hm.text(j, i, "--", ha="center", va="center", fontsize=7.2, color="#666666")
            else:
                val = mat[i, j]
                ax_hm.text(
                    j, i, f"{val:.2f}",
                    ha="center", va="center", fontsize=6.6,
                    fontweight="bold" if (i < 2 or j < 2) else "normal",
                    color="#111111",
                )

    for e in np.arange(-0.5, 5, 1):
        ax_hm.axhline(e, color="#ffffff", lw=0.8)
        ax_hm.axvline(e, color="#ffffff", lw=0.8)
    for sp in ax_hm.spines.values():
        sp.set_edgecolor("#222222")
        sp.set_linewidth(0.75)

    c_lo = float(np.nanmin(mat[2:, :2]))
    c_hi = float(np.nanmax(mat[2:, :2]))
    r_lo = float(np.nanmin(mat[:2, :]))
    r_hi = float(np.nanmax(mat[:2, :]))
    ax.text(
        2.53, 0.17,
        f"Clean rows in cols 1–2: {c_lo:.2f}–{c_hi:.2f}\nPoisoned target rows 1–2: {r_lo:.2f}–{r_hi:.2f}",
        fontsize=6.2, style="italic", color="#222222", ha="center", va="center", linespacing=1.18, zorder=4,
    )

    arrow(ax, 3.20, 0.98, 3.49, 0.98, lw=0.85)
    ax.text(
        3.345, 1.04, "Row\nmed.",
        fontsize=6.5, color="#111111", ha="center", va="bottom", linespacing=1.1, zorder=5,
    )

    ax.text(
        4.12, 1.99, "Trust Score & Filter",
        fontsize=7.6, fontweight="bold", color="#111111", ha="center", va="center", zorder=4,
    )
    ax.text(
        4.12, 1.83, "$s_{\\mathrm{trust}}(R_i) = \\mathrm{med}_{j \\neq i}\\, p_{\\mathrm{id}}[i,j]$",
        fontsize=6.7, color="#222222", ha="center", va="center", zorder=4,
    )

    bar_x, bar_y, bar_w, bar_h = 3.55, 0.37, 1.03, 1.22
    ax_bar = fig.add_axes([bar_x / W, bar_y / H, bar_w / W, bar_h / H])
    y_pos = np.arange(5)
    bcols = ["#d99b9b" if m < 0.5 else "#6d9bc3" for m in meds]
    bars = ax_bar.barh(
        y_pos, meds, height=0.54, color=bcols, edgecolor="#222222", linewidth=0.65, zorder=3
    )
    for b, m in zip(bars, meds):
        if m < 0.5:
            b.set_hatch("///")
    ax_bar.axvline(0.5, color="#111111", linestyle="--", linewidth=0.85, zorder=4)
    ax_bar.text(0.54, -0.56, "$\\tau{=}0.5$", fontsize=6.5, color="#111111", ha="left", va="bottom")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(["", "", "", "", ""])
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0.0, 1.54)
    ax_bar.set_xticks([0.0, 0.5, 1.0])
    ax_bar.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=6.6)
    ax_bar.tick_params(length=2.0, width=0.6, pad=1.5)
    ax_bar.grid(axis="x", linestyle=":", color="#bbbbbb", linewidth=0.45, zorder=1)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_linewidth(0.7)
    ax_bar.spines["bottom"].set_linewidth(0.7)

    for i, val in enumerate(meds):
        if val < 0.5:
            ax_bar.text(
                val + 0.04, i, f"{val:.2f}",
                va="center", ha="left", fontsize=6.4, color="#7a2e2e", fontweight="bold",
            )
            ax_bar.text(
                0.56, i, "(drop)",
                va="center", ha="left", fontsize=6.2, style="italic", color="#7a2e2e",
            )
        else:
            ax_bar.text(
                val + 0.04, i, f"{val:.2f}",
                va="center", ha="left", fontsize=6.5, color="#111111",
            )

    ax.text(
        4.12, 0.11, "Keep $s_{\\mathrm{trust}} \\geq 0.5$ (or Top-1)",
        fontsize=6.3, style="italic", color="#222222", ha="center", va="center", zorder=4,
    )

    ax.plot([4.62, 4.85, 4.85], [0.98, 0.98, 1.77], color="#1a1a1a", lw=0.85, zorder=5)
    arrow(ax, 4.85, 1.77, 5.04, 1.77, lw=0.85)

    rect_box(ax, 5.05, 1.55, 0.98, 0.44, fc="#edf3f8", ec="#2b4c6f", lw=0.8, z=3)
    ax.text(
        5.54, 1.84, "Trusted Set $\\mathcal{G}^*$",
        fontsize=7.3, fontweight="bold", color="#111111", ha="center", va="center", zorder=4,
    )
    ax.text(
        5.54, 1.66, "$\\{R_3, R_4, R_5\\}$",
        fontsize=7.0, color="#1f3b57", ha="center", va="center", zorder=4,
    )

    rect_box(ax, 6.11, 1.55, 0.91, 0.44, fc="#f5f5f5", ec="#222222", lw=0.8, z=3)
    ax.text(
        6.565, 1.84, "Query Clip $T$",
        fontsize=7.3, fontweight="bold", color="#111111", ha="center", va="center", zorder=4,
    )
    ax.text(
        6.565, 1.66, "(Test video)",
        fontsize=6.6, style="italic", color="#444444", ha="center", va="center", zorder=4,
    )

    arrow(ax, 5.54, 1.55, 5.54, 1.30, lw=0.85)
    ax.text(5.48, 1.425, "ref $R$", fontsize=6.4, color="#222222", ha="right", va="center", zorder=5)
    arrow(ax, 6.565, 1.55, 6.565, 1.30, lw=0.85)
    ax.text(6.62, 1.425, "target $T$", fontsize=6.4, color="#222222", ha="left", va="center", zorder=5)

    rect_box(ax, 5.05, 0.80, 1.97, 0.50, fc="#eaeef2", ec="#111111", lw=0.95, z=3)
    rect_box(ax, 5.08, 0.83, 1.91, 0.44, fc="none", ec="#555555", lw=0.45, z=4)
    ax.text(
        6.035, 1.13, "Frozen Referee $f(T, R)$",
        fontsize=7.6, fontweight="bold", color="#111111", ha="center", va="center", zorder=5,
    )
    ax.text(
        6.035, 0.94, "Evaluate $\\forall R \\in \\mathcal{G}^*$ (no retraining)",
        fontsize=6.6, color="#333333", ha="center", va="center", zorder=5,
    )

    arrow(ax, 6.035, 0.80, 6.035, 0.56, lw=0.85)
    ax.text(6.10, 0.68, "$P(\\mathrm{Fake}\\mid T, R)$", fontsize=6.4, color="#222222", ha="left", va="center", zorder=5)

    rect_box(ax, 5.05, 0.11, 1.97, 0.45, fc="#ffffff", ec="#111111", lw=0.9, z=3)
    ax.text(
        6.035, 0.42, "Trusted-Median Aggregation",
        fontsize=7.4, fontweight="bold", color="#111111", ha="center", va="center", zorder=4,
    )
    ax.text(
        6.035, 0.22, "$\\hat{p}_{\\mathrm{fake}}(T) = \\mathrm{med}_{R \\in \\mathcal{G}^*}\\, P(\\mathrm{Fake} \\mid T, R)$",
        fontsize=7.0, color="#111111", ha="center", va="center", zorder=4,
    )

    out_dir = Path("paper/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_dir / "fig1_architecture.pdf"), format="pdf", dpi=300)
    fig.savefig(str(out_dir / "fig1_architecture.png"), format="png", dpi=300)
    plt.close(fig)
    print(f"Saved v2 Fig. 1 (id00068 meds={[round(x, 2) for x in meds]})")


if __name__ == "__main__":
    main()
