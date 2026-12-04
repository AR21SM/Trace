# TRACE: Reference Contamination and Directed Self-Screening in Audio-Visual Deepfake Detection

**Capstone Project Group:** `CPG 2026-162` | **B.E. CSE, Thapar Institute of Engineering and Technology, Patiala**  
**Mentor:** Dr. Neeraj Kumar (Professor & Head, CSED; Dean DCT)

---

## Overview

Reference-guided deepfake detectors such as **Referee** verify suspect videos against an enrolled speaker gallery $\mathcal{G} = \{R_1, \dots, R_K\}$, assuming every enrolled reference is genuine. Across **100 speaker-matched identities** (200 path-verified queries, 500 five-session VoxCeleb2 references, SHA-256 locked 3.0s audio-visual crops, and matched H.264/AAC codec shams), we audit what happens when gallery clips are contaminated with same-identity lip-sync (`Wav2Lip`) or audio vocoding (`HiFi-GAN`), and introduce **Directed TRACE**, a zero-retraining offline gallery screening method.

![TRACE Architecture and Speaker id00068 Matrix](paper/figures/fig1_architecture.png)

## Key Verified Results

All numbers are reproduced directly from [`results/v2_paper_verified_results.json`](results/v2_paper_verified_results.json) on frozen Referee (`fed10f86`, 21,000 directed evaluations, speaker-clustered paired Wilcoxon, 10,000-resample bootstrap CIs, and exact McNemar tests):

| Experiment | Metric | Result |
| :--- | :--- | :--- |
| **Single-Reference Audit** (`N = 100`) | Causal RF logit shift (Wav2Lip vs. Video Sham) | `-0.420` all fakes (`p = 1.7e-15`); `-1.007` RVFA voice clones (`p = 2.3e-10`) |
| **Threshold vs. AUC Divergence** | RVFA FNR vs. Global ROC-AUC (200 targets) | RVFA FNR `30.3% -> 36.4%` (`39.4%` at 80% poison) while AUC stays `0.9776 -> 0.9768` |
| **Slot Asymmetry** (`18,000` pairs) | Median `P(SameID)` on Wav2Lip | `0.9883` in reference slot vs. `0.0026` in target slot (`82.4%` Video Sham retention) |
| **Gallery Screening** (`3,000` galleries) | ROC-AUC across 20% to 80% poisoning | **Directed TRACE:** `0.968–0.974` (`94.6–98.6%` excl.); **1-Peer TRACE `O(K)`:** `0.966–0.969` vs. FaceNet `0.506–0.534` & ECAPA `0.502` |
| **Target-Level Defense** (`3,100` galleries) | Fake FNR / RVFA FNR at 80% poisoning | Blind Median `13.0% / 39.4%` -> **TRACE Adaptive** `10.2% / 30.9%` (`p = 0.041`, Oracle gap `p = 0.280`); **TRACE Top-1** `9.4% / 28.5%` (`p = 0.039`) |
| **Out-of-Domain Boundary** | Unseen HiFi-GAN audio vocoder screening | `0.718–0.720` AUC (`40.3–47.6%` exclusion), motivating paired waveform anti-spoofing |

## Repository Layout

```text
.
├── modal_app.py                             # Serverless GPU synthesis & Modal container runtime
├── scripts/
│   ├── extract_verified_targets.py          # Speaker-directory target verification & split audit
│   ├── modal_verified_eval.py               # SHA-256 locked 3.0s crop & 50-worker Referee audit
│   ├── modal_directed_pairs.py              # 18,000-pair slot asymmetry, sham & HiFi-GAN sweep
│   ├── build_verified_results.py            # 3,100-gallery combinatorial screening, defense & stats
│   ├── render_architecture_figure.py        # Generates Figure 1 (architecture & id00068 matrix)
│   └── render_results_figures.py            # Generates Figures 2, 3, and 4 from verified JSON
├── results/
│   ├── v2_paper_verified_results.json       # Verified summary metrics & paired statistical tests
│   └── v2_*.csv                             # Per-pair, single-ref, and identity-level audit tables
├── paper/
│   ├── main.tex                             # Research manuscript LaTeX source
│   ├── TRACE_Research_Paper.pdf             # Compiled 8-page research paper PDF
│   └── figures/                             # Vector PDF & PNG publication figures (Figs. 1 to 4)
├── capstone_report/
│   ├── CPG_2026_162_Capstone_Report.pdf     # Final TIET B.E. CSE Capstone Report
│   ├── CPG_2026_162_Capstone_Report.tex     # LaTeX source
│   ├── mermaid/                             # 8 UML Mermaid sources (.mmd)
│   └── figures/                             # Rendered vector UML diagrams & plots
├── poster/
│   └── CPG_2026_162_Poster.pdf              # Final presentation poster (A3 Landscape)
├── demo/
│   └── CPG_2026_162_Project_Demo.mp4        # Project demonstration video
├── requirements.txt
└── THIRD_PARTY.md
```

## Quick Start

Install local dependencies for analysis and figure generation:

```bash
pip install -r requirements.txt
```

Reproduce the publication figures directly from the verified results JSON:

```bash
python scripts/render_architecture_figure.py
python scripts/render_results_figures.py
```

Run the distributed cloud evaluation pipeline on [Modal](https://modal.com) (requires dataset access per [`THIRD_PARTY.md`](THIRD_PARTY.md)):

```bash
python scripts/extract_verified_targets.py
modal run scripts/modal_verified_eval.py
modal run scripts/modal_directed_pairs.py
python scripts/build_verified_results.py
```

## Deliverables

- **Research Paper:** [`paper/TRACE_Research_Paper.pdf`](paper/TRACE_Research_Paper.pdf)
- **TIET Capstone Report (`CPG 2026-162`):** [`capstone_report/CPG_2026_162_Capstone_Report.pdf`](capstone_report/CPG_2026_162_Capstone_Report.pdf)
- **Presentation Poster:** [`poster/CPG_2026_162_Poster.pdf`](poster/CPG_2026_162_Poster.pdf)
- **Project Demonstration Video:** [`demo/CPG_2026_162_Project_Demo.mp4`](demo/CPG_2026_162_Project_Demo.mp4)

## Team (`CPG 2026-162`)

- **Ashish Mahajan** (`102483088`)
- **Karanveer Singh** (`102303762`)
- **Tejvir Singh Grewal** (`102316081`)
- **Ishan Pathak** (`102315209`)
- **Ruel Bhati** (`102303765`)

**Under the mentorship of:** Dr. Neeraj Kumar, Professor & Head (CSED), Dean DCT, Thapar Institute of Engineering and Technology, Patiala.
