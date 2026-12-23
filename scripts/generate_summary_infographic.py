"""Generate a crisp, publication-grade visual summary infographic for FT-04 AML Tester."""
from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

OUT_PATHS = [
    Path(__file__).resolve().parents[3] / "outputs" / "ft04_results_and_roadmap.png",
    Path(__file__).resolve().parents[1] / "results" / "ft04_results_and_roadmap.png",
    Path(r"C:\Users\Akhilesh\.gemini\antigravity\brain\d533c89a-db89-473c-b064-6ac5d4833c82\ft04_results_and_roadmap.png"),
]

# Dark sleek slate theme for readability & presentation appeal
BG = "#0B1120"
PANEL = "#111A2E"
GRID = "#22304D"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
ACCENT_BLUE = "#38BDF8"
ACCENT_TEAL = "#2DD4BF"
ACCENT_GREEN = "#4ADE80"
ACCENT_AMBER = "#FBBF24"
ACCENT_PURPLE = "#A78BFA"
ACCENT_CORAL = "#FB7185"
ACCENT_GRAY = "#64748B"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "font.family": "DejaVu Sans",
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.alpha": 0.55,
})

fig = plt.figure(figsize=(18, 11.2), dpi=180)
gs = fig.add_gridspec(
    3, 2,
    height_ratios=[0.18, 1.0, 0.92],
    width_ratios=[1.24, 1.0],
    hspace=0.42,
    wspace=0.26,
    left=0.06, right=0.96, top=0.94, bottom=0.06,
)

# ---------------------------------------------------------------------
# HEADER BANNER
# ---------------------------------------------------------------------
ax_head = fig.add_subplot(gs[0, :])
ax_head.set_facecolor(BG)
ax_head.axis("off")

ax_head.text(
    0.0, 0.72,
    "FT-04 AML Tester — Results, Bootstrap CIs & SOTA Comparison",
    fontsize=18.5, fontweight="bold", color=TEXT, va="center",
)
ax_head.text(
    0.0, 0.30,
    "Synthetic IBM AML HI-Small (Sep 3–10, 2022) • 3,207,867 tx • Chronological 60/20/20 Split • Strictly past-only (ts < t)\n"
    "Test base rate: 0.1287% (826 / 641,622 positives) • Random PR-AUC baseline ≈ 0.0013 • 17/17 pytest checks passing",
    fontsize=9.2, color=MUTED, va="center", linespacing=1.45,
)

# KPI pills on right of header
kpis = [
    ("BEST PR-AUC", "0.5957", "463× random", ACCENT_GREEN),
    ("BEST F1", "0.6540", "CB+MultiGNN avg", ACCENT_TEAL),
    ("BEST ROC-AUC", "0.9776", "3-way logit blend", ACCENT_BLUE),
    ("TOP-1% RECALL", "68.0%", "Logit blend avg", ACCENT_AMBER),
]
for idx, (label, val, sub, col) in enumerate(kpis):
    x0 = 0.595 + idx * 0.102
    rect = mpatches.FancyBboxPatch(
        (x0, 0.05), 0.090, 0.88,
        boxstyle="round,pad=0.012,rounding_size=0.03",
        facecolor=PANEL, edgecolor=col, linewidth=1.4,
        transform=ax_head.transAxes,
        clip_on=False,
    )
    ax_head.add_patch(rect)
    ax_head.text(x0 + 0.045, 0.74, label, fontsize=6.5, color=MUTED, ha="center", va="center", fontweight="bold")
    ax_head.text(x0 + 0.045, 0.46, val, fontsize=13.5, color=col, ha="center", va="center", fontweight="bold")
    ax_head.text(x0 + 0.045, 0.18, sub, fontsize=6.6, color=TEXT, ha="center", va="center")

# ---------------------------------------------------------------------
# PANEL A (Top-Left): Model Progression — Test PR-AUC & F1 (3-seed mean)
# ---------------------------------------------------------------------
ax1 = fig.add_subplot(gs[1, 0])
models = [
    "M0\n(tx-only\nXGB)",
    "Temporal\nGNN\n(G2–G5)",
    "M1\n(G1–G5\nXGB)",
    "XGBoost\nM1\n(Full)",
    "CatBoost\nM1\n(Raw Cats)",
    "Old Logit\nBlend\n(3-way)",
    "CatBoost\n+MultiGNN\n(1500 GPU)",
    "New Logit\nBlend\n(3-way)",
]
pr_auc = [0.0491, 0.2255, 0.2593, 0.2626, 0.3846, 0.4171, 0.5883, 0.5919]
pr_std = [0.0049, 0.0441, 0.0177, 0.0225, 0.0068, 0.0209, 0.0040, 0.0052]
f1_scores = [0.1339, 0.2912, 0.2964, 0.3052, 0.4123, 0.4557, 0.6434, 0.6411]

x = np.arange(len(models))
w = 0.38

b1 = ax1.bar(
    x - w/2, pr_auc, width=w, yerr=pr_std, capsize=3,
    error_kw={"ecolor": MUTED, "lw": 1.1},
    color=[ACCENT_GRAY, ACCENT_PURPLE, ACCENT_BLUE, ACCENT_BLUE, ACCENT_AMBER, ACCENT_TEAL, "#10B981", ACCENT_GREEN],
    edgecolor=BG, linewidth=0.6, label="Test PR-AUC (3-seed mean ± SD)",
)
b2 = ax1.bar(
    x + w/2, f1_scores, width=w, color="#1E293B", edgecolor=TEXT, linewidth=0.9,
    hatch="///", alpha=0.88, label="Minority F1 (3-seed mean)",
)

for rect, val in zip(b1, pr_auc):
    ax1.text(rect.get_x() + rect.get_width()/2, val + 0.016, f"{val:.3f}",
             ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=TEXT)
for rect, val in zip(b2, f1_scores):
    ax1.text(rect.get_x() + rect.get_width()/2, val + 0.010, f"{val:.3f}",
             ha="center", va="bottom", fontsize=6.6, color=MUTED)

ax1.axhline(0.0013, color=ACCENT_CORAL, linestyle=":", lw=1.3, label="Random PR-AUC baseline (≈ 0.0013)")

ax1.annotate(
    "12.1× PR-AUC\nvs M0",
    xy=(7 - w/2, 0.5919), xytext=(5.55, 0.67),
    arrowprops=dict(arrowstyle="->", color=ACCENT_GREEN, lw=1.3),
    fontsize=8.2, fontweight="bold", color=ACCENT_GREEN, ha="center",
)
ax1.annotate(
    "+0.204\nMultiGNN feats\n+ bank CTR",
    xy=(6 - w/2, 0.5883), xytext=(4.15, 0.55),
    arrowprops=dict(arrowstyle="->", color="#10B981", lw=1.2),
    fontsize=7.6, fontweight="bold", color="#34D399", ha="center",
)

ax1.set_title("1. Model Progression — Test PR-AUC & Minority F1 (3 Seeds)", fontsize=12.5, fontweight="bold", pad=12, loc="left")
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=7.8)
ax1.set_ylim(0, 0.74)
ax1.set_ylabel("Score (0 to 1)", fontsize=9.5)
ax1.grid(axis="y")
ax1.set_axisbelow(True)
ax1.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.8)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# ---------------------------------------------------------------------
# PANEL B (Top-Right): Bootstrap 95% CIs on Paired PR-AUC Deltas
# ---------------------------------------------------------------------
ax2 = fig.add_subplot(gs[1, 1])

labels_ci = [
    "CB+MultiGNN\n− XGBoost Full",
    "New Logit Blend\n− Old CatBoost M1",
    "CB+MultiGNN\n− Old CatBoost M1",
    "New Logit Blend\n− CB+MultiGNN",
]
means_ci = [0.3140, 0.2031, 0.1992, 0.0039]
lo_ci = [0.2849, 0.1786, 0.1728, 0.0002]
hi_ci = [0.3439, 0.2274, 0.2251, 0.0079]
colors_ci = [ACCENT_GREEN, ACCENT_TEAL, ACCENT_AMBER, ACCENT_BLUE]

y_pos = np.arange(len(labels_ci))[::-1]
ax2.axvline(0.0, color=ACCENT_CORAL, linestyle="--", lw=1.4, label="No improvement (Δ = 0)")

for y, m, lo, hi, c in zip(y_pos, means_ci, lo_ci, hi_ci, colors_ci):
    ax2.plot([lo, hi], [y, y], color=c, lw=4.0, solid_capstyle="round")
    ax2.scatter([m], [y], color=TEXT, edgecolor=c, s=95, zorder=5, lw=2.2)
    ax2.text(hi + 0.008, y, f"+{m:.4f}\n[{lo:+.3f}, {hi:+.3f}]",
             va="center", ha="left", fontsize=7.8, color=TEXT, fontweight="bold")

ax2.set_title("2. Paired Bootstrap 95% CIs (Δ PR-AUC, B=1,000)", fontsize=12.5, fontweight="bold", pad=12, loc="left")
ax2.set_yticks(y_pos)
ax2.set_yticklabels(labels_ci, fontsize=8.4, fontweight="bold")
ax2.set_xlim(-0.02, 0.445)
ax2.set_ylim(-0.6, 3.65)
ax2.set_xlabel("PR-AUC Improvement on Held-Out Test Split (3-seed averaged scores)", fontsize=8.9)
ax2.grid(axis="x")
ax2.set_axisbelow(True)
ax2.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.0)
ax2.text(0.008, 3.40, "All 4 gains strictly exclude zero → statistically significant on HI-Small test",
         fontsize=7.5, color=ACCENT_GREEN, style="italic")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

# ---------------------------------------------------------------------
# PANEL C (Bottom-Left): Recall@Top 1%
# ---------------------------------------------------------------------
ax3 = fig.add_subplot(gs[2, 0])
r1_models = [
    "Standalone\nRules\n(ANY_RULE)",
    "M0\n(tx-only\nXGB)",
    "XGBoost\nM1\n(Full)",
    "Temporal\nGNN\n(G2–G5)",
    "Old Logit\nBlend",
    "Old CatBoost\nM1",
    "CB+MultiGNN\n(1500 avg)",
    "New Logit\nBlend (avg)",
]
r1_vals = [16.8, 40.4, 55.8, 56.2, 63.0, 65.8, 67.3, 68.0]
r1_cols = [ACCENT_CORAL, ACCENT_GRAY, ACCENT_BLUE, ACCENT_PURPLE, ACCENT_TEAL, ACCENT_AMBER, "#10B981", ACCENT_GREEN]

y3 = np.arange(len(r1_models))
bars3 = ax3.barh(y3, r1_vals, height=0.62, color=r1_cols, edgecolor=BG, linewidth=0.8)
for rect, val in zip(bars3, r1_vals):
    ax3.text(val + 1.0, rect.get_y() + rect.get_height()/2, f"{val:.1f}%",
             va="center", ha="left", fontsize=8.4, fontweight="bold", color=TEXT)

ax3.set_title("3. Laundering Caught in Top 1% of Alerts (Recall@1%)", fontsize=12.5, fontweight="bold", pad=12, loc="left")
ax3.set_yticks(y3)
ax3.set_yticklabels(r1_models, fontsize=7.9)
ax3.set_xlim(0, 80)
ax3.set_xlabel("% of Synthetic Laundering Transactions Captured (6,416 alerts out of 641,622)", fontsize=8.5)
ax3.grid(axis="x")
ax3.set_axisbelow(True)
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)

# ---------------------------------------------------------------------
# PANEL D (Bottom-Right): Benchmark vs Published SOTA (Minority F1)
# ---------------------------------------------------------------------
ax4 = fig.add_subplot(gs[2, 1])

stages = [
    "Basic Tabular\nBaseline (Lit.)",
    "Our M1/M2\nXGBoost",
    "Our Old\nCatBoost M1",
    "Our Old 3-Way\nLogit Blend",
    "NEW CB+MultiGNN\n(3-seed avg)",
    "IBM Multi-GNN\n5.08M tx (AAAI)",
    "Next: Full 5.08M\n+ Motifs + Multi-GNN",
]
stage_vals = [0.245, 0.296, 0.422, 0.484, 0.654, 0.680, 0.720]
is_proj = [False, False, False, False, False, False, True]
stage_cols = [ACCENT_GRAY, ACCENT_BLUE, ACCENT_AMBER, ACCENT_TEAL, ACCENT_GREEN, ACCENT_PURPLE, "#34D399"]

y4 = np.arange(len(stages))
for i, (val, col, proj) in enumerate(zip(stage_vals, stage_cols, is_proj)):
    ax4.barh(
        y4[i], val, height=0.58,
        color=col if not proj else "none",
        edgecolor=col,
        linewidth=2.0 if proj else 0.7,
        hatch="//" if proj else None,
        linestyle="--" if proj else "-",
    )
    if i == 0:
        tag = f"~{val:.2f} (lit.)"
    elif i == 5:
        tag = f"~{val:.2f} (lit. AAAI)"
    elif i == 6:
        tag = f"~{val:.2f}+ (target)"
    else:
        tag = f"{val:.3f}"
    ax4.text(val + 0.012, y4[i], tag, va="center", ha="left", fontsize=8.0, fontweight="bold", color=TEXT if not proj else col)

ax4.axhline(5.5, color=MUTED, linestyle=":", lw=1.2)
ax4.text(0.885, 5.38, "▲ Future stretch target", fontsize=7.2, color=ACCENT_TEAL, va="top", ha="right",
         bbox=dict(boxstyle="round,pad=0.2", facecolor=BG, edgecolor=GRID, lw=0.8))

ax4.set_title("4. Where We Stand vs Published SOTA (Minority F1)", fontsize=12.0, fontweight="bold", pad=12, loc="left")
ax4.set_yticks(y4)
ax4.set_yticklabels(stages, fontsize=7.8)
ax4.set_xlim(0, 0.90)
ax4.set_xlabel("Minority-Class F1 (solid = measured/reported; dashed = stretch target)", fontsize=8.4)
ax4.grid(axis="x")
ax4.set_axisbelow(True)
ax4.spines["top"].set_visible(False)
ax4.spines["right"].set_visible(False)

fig.text(
    0.06, 0.015,
    "Note: IBM AML HI-Small is synthetic agent-based simulation data. Literature references: GFP (arXiv:2402.08593) & IBM Multi-GNN (Egressy, Altman et al., AAAI; full 5.08M tx). "
    "Our CB+MultiGNN (1500 iters, 3-seed avg) reaches F1=0.6540 [0.6257, 0.6822] strictly past-only on Sep 3–10.",
    fontsize=7.3, color=MUTED,
)

for out in OUT_PATHS:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, facecolor=BG)
    print(f"Saved: {out}")
