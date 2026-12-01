"""Figures for the DTS article (reads outputs/ produced by dts_analysis.py)."""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs"); FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
R = json.load(open(os.path.join(OUT, "dts_results.json")))
M = pd.read_csv(os.path.join(OUT, "segment_scores.csv"), index_col=0)
SC = pd.read_csv(os.path.join(OUT, "scenario_scores.csv"), index_col=0)
WD = pd.read_csv(os.path.join(OUT, "weights_dimension.csv"), index_col=0)
PRED = pd.read_csv(os.path.join(OUT, "ml_loocv_predictions.csv"), index_col=0)
DIMS = ["OE", "PQC", "AR", "RP", "BV"]
INK, GRID, TEAL, AQUA, GREY, ORANGE = "#1F2A30", "#D5E2E4", "#0F4C5C", "#1A9AA0", "#9AA5AA", "#C9733A"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)


# Fig 2 - dimension weights
fig, ax = plt.subplots(figsize=(7.2, 3.4))
cols = [("Guideline", GREY), ("Entropy", AQUA), ("CRITIC", TEAL)]
x = np.arange(len(DIMS)); bw = 0.26
for i, (k, c) in enumerate(cols):
    v = WD.loc[DIMS, k].values
    b = ax.bar(x + (i - 1) * bw, v, bw, color=c, label=k + (" (adopted)" if k == "CRITIC" else ""))
    for xi, vi in zip(x + (i - 1) * bw, v):
        ax.text(xi, vi + 0.006, f"{vi:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
ax.set_xticks(x, ["Operational\nEfficiency", "Process Quality\n& Compliance", "Automation\nReadiness",
                  "Resource\nPerformance", "Business Value\n(realised)"])
ax.set_ylabel("Dimension weight"); ax.set_ylim(0, 0.42); ax.legend(frameon=False, ncol=3, loc="upper right")
ax.set_title("Data-driven weights give Operational Efficiency the largest share", loc="left", fontsize=11, color=INK)
save(fig, "fig2_weights.png")

# Fig 3 - DTS over time by product line with subsampling intervals
fig, ax = plt.subplots(figsize=(7.6, 3.8))
qs = sorted(M.quarter.unique()); qi = {q: i for i, q in enumerate(qs)}
colors = {"P1": TEAL, "P2": ORANGE, "P3": AQUA, "P-other": GREY}
for pl, g in M.groupby("product_line"):
    g = g.sort_values("quarter"); xs = g.quarter.map(qi) + {"P1": -.15, "P2": -.05, "P3": .05, "P-other": .15}[pl]
    ax.errorbar(xs, g.DTS, yerr=[g.DTS - g.DTS_lo, g.DTS_hi - g.DTS], fmt="-o", ms=4, lw=1.2, capsize=2,
                color=colors[pl], label=pl)
for y0 in (40, 60, 80):
    ax.axhline(y0, color=GREY, lw=0.8, ls="--")
ax.text(len(qs) - 0.4, 61, "Advanced", fontsize=8, color=GREY, ha="right")
ax.text(len(qs) - 0.4, 41, "Developing", fontsize=8, color=GREY, ha="right")
ax.set_xticks(range(len(qs)), [q.replace("20", "'", 1) for q in qs], rotation=45, fontsize=8)
ax.set_ylabel("DTS (0-100)"); ax.set_ylim(30, 85); ax.legend(frameon=False, ncol=4, loc="upper left", title="Product line")
ax.set_title("DTS of 38 quarter x product segments rose until 2012 and fell in 2013", loc="left", fontsize=11, color=INK)
save(fig, "fig3_dts_segments.png")

# Fig 4 - scenario dimension profiles
fig, ax = plt.subplots(figsize=(7.6, 3.5))
order = ["AS-IS", "A", "B", "C"]; sc_cols = {"AS-IS": GREY, "A": AQUA, "B": TEAL, "C": ORANGE}
x = np.arange(len(DIMS) + 1); bw = 0.2
for i, s in enumerate(order):
    v = list(SC.loc[s, DIMS].values) + [SC.loc[s, "DTS"]]
    ax.bar(x + (i - 1.5) * bw, v, bw, color=sc_cols[s], label=f"{s} (DTS {SC.loc[s, 'DTS']:.1f})")
ax.set_xticks(x, DIMS + ["DTS"]); ax.set_ylabel("Score (0-100)"); ax.set_ylim(0, 112)
ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=8.5)
ax.set_title("Scenario B lifts efficiency to the top of the scale; C adds almost nothing", loc="left", fontsize=11, color=INK)
save(fig, "fig4_scenarios.png")

# Fig 5 - LOOCV predicted vs replay-measured, and SHAP by dimension
T = [("delay_red_d", "Delay reduction (days)"), ("compl_gain_pp", "Compliance improvement (pp)"), ("roi", "ROI of Scenario B")]
fig, axs = plt.subplots(2, 3, figsize=(10, 6.2))
for j, (t, lab) in enumerate(T):
    best = R["ml"][t]["best"]; y = M[t]; p = PRED[f"{t}|{best}"]
    ax = axs[0, j]; ax.scatter(y, p, s=16, color=TEAL)
    lo, hi = min(y.min(), p.min()), max(y.max(), p.max()); ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8, ls="--")
    ax.set_title(f"{lab}\n{best}, LOOCV R² = {R['ml'][t][best]['R2']:.2f}", fontsize=9.5, loc="left")
    ax.set_xlabel("Measured by replay"); ax.set_ylabel("Predicted" if j == 0 else "")
    sh = pd.Series(R["shap"][t]["mean_abs"]).reindex(DIMS + ["Volume"])
    ax = axs[1, j]; ax.barh(sh.index[::-1], sh.values[::-1], color=AQUA)
    ax.set_xlabel("Mean |Shapley value|"); ax.grid(axis="y", visible=False)
fig.suptitle("The predictive layer: models estimate Scenario B outcomes; Shapley values show which dimension drives each",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout()
save(fig, "fig5_ml_shap.png")

# Fig 6 - weight sensitivity (Dirichlet) is summarised numerically; draw one-at-a-time tau
oat = pd.Series(R["validation"]["one_at_a_time_tau"])
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.bar(range(len(oat)), oat.values, color=[TEAL if "x1.5" in k else AQUA for k in oat.index])
ax.set_xticks(range(len(oat)), oat.index, rotation=45, fontsize=8); ax.set_ylim(0, 1)
ax.axhline(0.7, color=ORANGE, lw=1, ls="--"); ax.text(len(oat) - 0.5, 0.72, "tau = 0.7", color=ORANGE, fontsize=8, ha="right")
ax.set_ylabel("Kendall tau vs adopted ranking")
ax.set_title("Changing any dimension weight by ±50% keeps the ranking largely intact", loc="left", fontsize=11, color=INK)
save(fig, "fig6_sensitivity.png")
print(sorted(os.listdir(FIG)))
