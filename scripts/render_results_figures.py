import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def configure_plot_style():
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.8,
        "axes.titlesize": 8.1,
        "axes.labelsize": 7.7,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.55,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def save_both(fig, stem_path):
    p = Path(stem_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(p.with_suffix(".pdf")), format="pdf", dpi=300)
    fig.savefig(str(p.with_suffix(".png")), format="png", dpi=300)
    plt.close(fig)


def make_fig2_vulnerability(rep, out_dir):
    s = rep["single_ref_audit"]
    fig, axes = plt.subplots(1, 3, figsize=(7.14, 1.82), dpi=300)

    conds = ["Clean", "Video\nSham", "Wav2Lip", "Audio\nSham", "HiFi-GAN"]
    ckeys = ["clean", "video_sham", "wav2lip", "audio_sham", "hifigan"]
    colors = ["#4f8a6e", "#b0bac4", "#b84a4a", "#c8d0d8", "#d4884a"]
    hatches = ["", "///", "", "///", ""]

    ax = axes[0]
    fnrs = [s["all_fake"][k]["err"] * 100 for k in ckeys]
    fprs = [s["all_real"][k]["err"] * 100 for k in ckeys]
    x = np.arange(len(conds))
    w = 0.36
    b1 = ax.bar(x - w / 2, fnrs, w, label="Fake FNR", color="#b84a4a", edgecolor="#222222", linewidth=0.6)
    b2 = ax.bar(x + w / 2, fprs, w, label="Real FPR", color="#4a7aa8", edgecolor="#222222", linewidth=0.6, hatch="///")
    ax.set_xticks(x)
    ax.set_xticklabels(conds, fontsize=6.6)
    ax.set_ylabel("Error Rate at $\\tau=0.5$ (%)")
    ax.set_title("(a) Operating-Point Shift ($N=100$)", fontweight="bold", pad=4)
    ax.set_ylim(0, 17.5)
    ax.grid(axis="y", linestyle=":", color="#aaaaaa")
    ax.set_axisbelow(True)
    for b, v in zip(b1, fnrs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.0f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#7a2020")
    for b, v in zip(b2, fprs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.0f}", ha="center", va="bottom", fontsize=6.1, color="#1f4466")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#cccccc", borderpad=0.22, handlelength=1.1, columnspacing=0.8)

    ax = axes[1]
    rvfa = [s["rvfa_B"][k]["err"] * 100 for k in ckeys]
    bars = ax.bar(np.arange(len(conds)), rvfa, width=0.56, color=colors, edgecolor="#222222", linewidth=0.65)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    ax.set_xticks(np.arange(len(conds)))
    ax.set_xticklabels(conds, fontsize=6.6)
    ax.set_ylabel("Voice-Clone (RVFA) FNR (%)")
    ax.set_title("(b) Voice-Clone FNR ($N=33$)", fontweight="bold", pad=4)
    ax.set_ylim(0, 44.0)
    ax.grid(axis="y", linestyle=":", color="#aaaaaa")
    ax.set_axisbelow(True)
    for b, v in zip(bars, rvfa):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")

    ax = axes[2]
    cats = ["RVFA\n(Voice)", "FVRA\n(Swap)", "FVFA\n(AV)", "RVRA\n(Real)"]
    gkeys = ["rvfa_B", "fvra_C", "fvfa_D", "all_real"]
    d_sham = [s[g]["contrasts"]["clean_to_vsham"]["margin"]["mean_diff"] for g in gkeys]
    d_w2l = [s[g]["contrasts"]["vsham_to_w2l"]["margin"]["mean_diff"] for g in gkeys]
    ci_l = [s[g]["contrasts"]["vsham_to_w2l"]["margin"]["ci95"][0] for g in gkeys]
    ci_h = [s[g]["contrasts"]["vsham_to_w2l"]["margin"]["ci95"][1] for g in gkeys]
    yerr = [[abs(m - l) for m, l in zip(d_w2l, ci_l)], [abs(h - m) for m, h in zip(d_w2l, ci_h)]]

    xc = np.arange(len(cats))
    wc = 0.34
    ax.bar(xc - wc / 2, d_sham, wc, label="Clean$\\rightarrow$Sham", color="#b0bac4", edgecolor="#222222", linewidth=0.6, hatch="///")
    ax.bar(xc + wc / 2, d_w2l, wc, yerr=yerr, capsize=2.0, error_kw={"elinewidth": 0.75}, label="Sham$\\rightarrow$Wav2Lip", color="#b84a4a", edgecolor="#222222", linewidth=0.6)
    ax.axhline(0, color="#222222", linewidth=0.65)
    for xi, val in zip(xc, d_w2l):
        if abs(val) < 0.05:
            ax.text(xi + wc / 2, val - 0.08, f"{val:.2f}", ha="center", va="top", fontsize=6.0, color="#555555")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=6.6)
    ax.set_ylabel("Mean $\\Delta$ RF Logit Margin")
    ax.set_title("(c) Causal Margin Shift (95% CI)", fontweight="bold", pad=4)
    ax.set_ylim(-1.32, 0.24)
    ax.grid(axis="y", linestyle=":", color="#aaaaaa")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#cccccc", borderpad=0.25, handlelength=1.1)

    plt.tight_layout(w_pad=0.85)
    save_both(fig, out_dir / "fig2_vulnerability")


def make_fig3_screening(rep, out_dir):
    sc = rep["screening"]
    hf = rep["hifi_screening"]
    asym = rep["asymmetry_and_controls"]
    fig, axes = plt.subplots(1, 3, figsize=(7.14, 1.84), dpi=300)

    ax = axes[0]
    methods = ["Face", "Spk.", "Sym.\nAvg", "1-Peer\nTRACE", "TRACE", "HiFi\n(OOD)"]
    x = np.arange(len(methods))
    w = 0.25
    v20 = [sc["20%"]["face_med"]["roc_auc"], sc["20%"]["speaker_med"]["roc_auc"], sc["20%"]["sym_avg_med"]["roc_auc"], sc["20%"]["trace_1peer"]["roc_auc"], sc["20%"]["trace_sameid_med"]["roc_auc"], hf["20%"]["roc_auc"]]
    v40 = [sc["40%"]["face_med"]["roc_auc"], sc["40%"]["speaker_med"]["roc_auc"], sc["40%"]["sym_avg_med"]["roc_auc"], sc["40%"]["trace_1peer"]["roc_auc"], sc["40%"]["trace_sameid_med"]["roc_auc"], hf["40%"]["roc_auc"]]
    v80 = [sc["80%"]["face_med"]["roc_auc"], sc["80%"]["speaker_med"]["roc_auc"], sc["80%"]["sym_avg_med"]["roc_auc"], sc["80%"]["trace_1peer"]["roc_auc"], sc["80%"]["trace_sameid_med"]["roc_auc"], hf["80%"]["roc_auc"]]
    ax.bar(x - w, v20, w, label="20%", color="#4f8a6e", edgecolor="#222222", linewidth=0.55)
    ax.bar(x, v40, w, label="40%", color="#4a7aa8", edgecolor="#222222", linewidth=0.55)
    ax.bar(x + w, v80, w, label="80%", color="#b84a4a", edgecolor="#222222", linewidth=0.55)
    ax.axhline(0.5, color="#555555", linestyle="--", linewidth=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=6.4)
    ax.set_ylabel("Screening ROC-AUC")
    ax.set_title("(a) Screening ROC-AUC", fontweight="bold", pad=4)
    ax.set_ylim(0.38, 1.16)
    ax.grid(axis="y", linestyle=":", color="#aaaaaa")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, edgecolor="#cccccc", borderpad=0.22, handlelength=0.9, columnspacing=0.6)

    ax = axes[1]
    cond_lbls = ["Clean\n(Tgt)", "V-Sham\n(Tgt)", "HiFi\n(Tgt)", "W2L\n(Tgt)", "W2L\n(Ref)"]
    meds = [
        asym["w2l_asymmetry"]["clean_vs_clean"]["same_id_median"],
        asym["sham_control"]["same_id_median"],
        asym["hifi_asymmetry"]["hifigan_vs_clean"]["same_id_median"],
        asym["w2l_asymmetry"]["wav2lip_vs_clean"]["same_id_median"],
        asym["w2l_asymmetry"]["clean_vs_wav2lip"]["same_id_median"],
    ]
    bcols = ["#4f8a6e", "#b0bac4", "#d4884a", "#b84a4a", "#4a7aa8"]
    hatches = ["", "///", "", "", "///"]
    bars = ax.bar(np.arange(len(cond_lbls)), meds, width=0.56, color=bcols, edgecolor="#222222", linewidth=0.65)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    ax.axhline(0.5, color="#111111", linestyle="--", linewidth=0.8)
    ax.set_xticks(np.arange(len(cond_lbls)))
    ax.set_xticklabels(cond_lbls, fontsize=6.4)
    ax.set_ylabel("Median $P(\\mathrm{SameID})$")
    ax.set_title("(b) Target-Slot & Sham Control", fontweight="bold", pad=4)
    ax.set_ylim(0, 1.14)
    ax.grid(axis="y", linestyle=":", color="#aaaaaa")
    ax.set_axisbelow(True)
    for b, v in zip(bars, meds):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")

    ax = axes[2]
    pcts = ["20%", "40%", "60%", "80%"]
    xp = np.arange(len(pcts))
    ax.plot(xp, [sc[p]["trace_sameid_med"]["adapt_excl"] * 100 for p in pcts], "^-", color="#2f6f4e", linewidth=1.6, markersize=4.6, label="W2L Excl.")
    ax.plot(xp, [sc[p]["trace_sameid_med"]["adapt_clean_recall"] * 100 for p in pcts], "o--", color="#4a7aa8", linewidth=1.45, markersize=4.2, label="Clean Recall")
    ax.plot(xp, [sc[p]["sym_avg_med"]["adapt_clean_recall"] * 100 for p in pcts], "s:", color="#d4884a", linewidth=1.35, markersize=4.0, label="Sym. Clean Rec.")
    ax.plot(xp, [hf[p]["adapt_excl"] * 100 for p in pcts], "d-.", color="#b84a4a", linewidth=1.35, markersize=4.0, label="HiFi Excl. (OOD)")
    ax.set_xticks(xp)
    ax.set_xticklabels(pcts)
    ax.set_xlabel("Gallery Contamination")
    ax.set_ylabel("Rate at $\\tau=0.5$ (%)")
    ax.set_title("(c) Exclusion vs. Clean Recall", fontweight="bold", pad=4)
    ax.set_ylim(15, 108)
    ax.grid(True, linestyle=":", color="#aaaaaa")
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.95, edgecolor="#cccccc", borderpad=0.22, handlelength=1.1, columnspacing=0.6, fontsize=6.0)

    plt.tight_layout(w_pad=0.85)
    save_both(fig, out_dir / "fig3_screening")


def make_fig4_defense(rep, out_dir):
    df_def = rep["defense"]
    fig, axes = plt.subplots(1, 3, figsize=(7.14, 1.92), dpi=300)
    pct_nums = [0, 20, 40, 60, 80]
    pct_strs = [f"{p}%" for p in pct_nums]

    series = [
        ("blind_mean", "Blind Mean", "o--", "#b84a4a", 1.25),
        ("blind_median", "Blind Median", "s--", "#d4884a", 1.35),
        ("face_top3", "Face Top-3", "d:", "#7a8694", 1.2),
        ("trace_top1", "TRACE (Top-1)", "v-", "#4a7aa8", 1.5),
        ("trace_adapt", "TRACE (Adaptive)", "^-", "#2f6f4e", 1.7),
        ("oracle_clean", "Oracle Clean", ":", "#111111", 1.3),
    ]

    ax = axes[0]
    for key, lbl, fmt, col, lw in series:
        vals = [df_def[p][key]["avg_fake_fnr"] * 100 for p in pct_strs]
        ax.plot(pct_nums, vals, fmt, color=col, linewidth=lw, markersize=4.0, label=lbl)
    ax.set_xticks(pct_nums)
    ax.set_xticklabels(pct_strs)
    ax.set_xlabel("Gallery Contamination")
    ax.set_ylabel("Fake Target FNR (%)")
    ax.set_title("(a) Fake FNR ($N=100$)", fontweight="bold", pad=4)
    ax.set_ylim(7.2, 14.0)
    ax.grid(True, linestyle=":", color="#aaaaaa")

    ax = axes[1]
    for key, lbl, fmt, col, lw in series:
        vals = [df_def[p][key]["avg_real_fpr"] * 100 for p in pct_strs]
        ax.plot(pct_nums, vals, fmt, color=col, linewidth=lw, markersize=4.0, label=lbl)
    ax.set_xticks(pct_nums)
    ax.set_xticklabels(pct_strs)
    ax.set_xlabel("Gallery Contamination")
    ax.set_ylabel("Real Target FPR (%)")
    ax.set_title("(b) Real FPR ($N=100$)", fontweight="bold", pad=4)
    ax.set_ylim(4.0, 12.2)
    ax.grid(True, linestyle=":", color="#aaaaaa")

    ax = axes[2]
    for key, lbl, fmt, col, lw in series:
        vals = [df_def[p][key]["avg_fake_margin"] for p in pct_strs]
        ax.plot(pct_nums, vals, fmt, color=col, linewidth=lw, markersize=4.0, label=lbl)
    ax.set_xticks(pct_nums)
    ax.set_xticklabels(pct_strs)
    ax.set_xlabel("Gallery Contamination")
    ax.set_ylabel("Mean RF Logit Margin")
    ax.set_title("(c) RF Margin Preservation", fontweight="bold", pad=4)
    ax.set_ylim(6.18, 6.88)
    ax.grid(True, linestyle=":", color="#aaaaaa")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05),
        ncol=6, frameon=True, framealpha=0.95, edgecolor="#cccccc",
        columnspacing=0.9, handlelength=1.4, borderpad=0.25,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92], w_pad=0.85)
    save_both(fig, out_dir / "fig4_defense")


def main():
    configure_plot_style()
    with open("results/v2_paper_verified_results.json", encoding="utf-8") as f:
        rep = json.load(f)
    out_dir = Path("paper/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig2_vulnerability(rep, out_dir)
    make_fig3_screening(rep, out_dir)
    make_fig4_defense(rep, out_dir)
    print("Saved v2 verified Figs 2-4 (Type-42 STIX)!")


if __name__ == "__main__":
    main()
