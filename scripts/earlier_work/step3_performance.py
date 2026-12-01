"""Step 3: Performance analysis + Deliverable 2 dashboard (A1 Task 4)."""
import os, json, warnings
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "out"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d8d7d2"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})

log = pd.read_pickle(f"{OUT}/log.pkl").sort_values(["case:concept:name", "time:timestamp"])
n_cases = log["case:concept:name"].nunique()
P = {}

# ---------- throughput / case duration ----------
g = log.groupby("case:concept:name")
dur = ((g["time:timestamp"].max() - g["time:timestamp"].min()).dt.total_seconds() / 86400)
TERMINAL = {"Closed", "RESOLVED", "VERIFIED", "INVALID", "DUPLICATE"}
complete = g["concept:name"].last().isin(TERMINAL)
dur_c = dur[complete]
P["dur_mean"] = round(dur_c.mean(), 2); P["dur_median"] = round(dur_c.median(), 2)
P["dur_p90"] = round(dur_c.quantile(.9), 2); P["dur_min"] = round(dur_c.min(), 2)
P["dur_max"] = round(dur_c.max(), 2); P["dur_std"] = round(dur_c.std(), 2)
P["n_complete"] = int(complete.sum())

# ---------- waiting time per activity ----------
lg = log.copy()
lg["next"] = lg.groupby("case:concept:name")["time:timestamp"].shift(-1)
lg["wait_h"] = (lg["next"] - lg["time:timestamp"]).dt.total_seconds() / 3600
w = lg.groupby("concept:name")["wait_h"].agg(n="count", mean="mean", median="median", total="sum")
w["total_days"] = w["total"] / 24
w = w.sort_values("median", ascending=False)
w.round(2).to_csv(f"{OUT}/waiting_time_by_activity.csv")
MIN_N = 30
w_rel = w[w["n"] >= MIN_N].sort_values("median", ascending=False)
P["excluded_activities"] = sorted(w[w["n"] < MIN_N].index.tolist())
P["top_waits"] = [(a, round(r["median"], 1), int(r["n"])) for a, r in w_rel.head(4).iterrows()]

# hand-off (edge) level waiting
lg["next_act"] = lg.groupby("case:concept:name")["concept:name"].shift(-1)
edge = lg.dropna(subset=["next_act"]).groupby(["concept:name", "next_act"])["wait_h"].agg(
    n="count", median="median", total="sum")
edge = edge[edge["n"] >= MIN_N].sort_values("total", ascending=False)
edge["total_days"] = edge["total"] / 24
edge.round(2).to_csv(f"{OUT}/handoff_waiting_time.csv")
P["top_handoffs"] = [(f"{a} -> {b}", round(r["median"], 1), int(r["n"]), round(r["total_days"], 0))
                     for (a, b), r in edge.head(5).iterrows()]

# ---------- rework ----------
rw = g["concept:name"].apply(lambda x: x.duplicated().sum())
P["pct_rework"] = round((rw > 0).mean() * 100, 1)
P["rework_events"] = int(rw.sum())
rep_by_act = {}
tr = log.groupby("case:concept:name")["concept:name"].apply(list)
for a in ["Take in charge ticket", "Resolve ticket", "Assign seriousness", "Wait"]:
    rep_by_act[a] = int(tr.apply(lambda t: t.count(a) > 1).sum())
P["rework_by_activity"] = rep_by_act

# ---------- resources ----------
res = log.groupby("Resource").agg(events=("concept:name", "size"),
                                  cases=("case:concept:name", "nunique")).sort_values("events", ascending=False)
P["n_resources"] = int(len(res))
P["res_top3"] = [(i, int(r["events"])) for i, r in res.head(3).iterrows()]
P["res_share_top3"] = round(res["events"].head(3).sum() / len(log) * 100, 1)
P["res_share_bottom11"] = round(res["events"].tail(11).sum() / len(log) * 100, 1)
res.to_csv(f"{OUT}/resource_workload.csv")

# ---------- activity frequency / variants ----------
af = log["concept:name"].value_counts()
variants = tr.apply(tuple).value_counts()
P["n_variants"] = int(len(variants))
P["top10_cov"] = round(variants.head(10).sum() / n_cases * 100, 1)

# ================= CHARTS =================
def barh(ax, labels, values, color, xlabel, title, fmt="{:,.0f}", notes=None):
    y = np.arange(len(labels))
    ax.barh(y, values, color=color, height=.68)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.invert_yaxis(); ax.set_xlabel(xlabel); ax.set_title(title, loc="left", fontweight="bold", color=INK)
    ax.xaxis.grid(True, color=GRID, lw=.7); ax.set_axisbelow(True)
    m = max(values) if len(values) else 1
    for i, v in enumerate(values):
        lab = fmt.format(v) + (f"  (n={notes[i]:,})" if notes else "")
        ax.text(v + m * .015, i, lab, va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(0, m * 1.28)

# C1 activity frequency
fig, ax = plt.subplots(figsize=(8, 4.6))
barh(ax, af.index.tolist(), af.values.tolist(), BLUE, "Number of events",
     "Activity frequency  ·  21,221 events / 4,580 cases")
fig.tight_layout(); fig.savefig(f"{OUT}/D2_chart1_activity_frequency.png", dpi=170); plt.close(fig)

# C2 case duration
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.hist(dur_c, bins=40, color=BLUE)
ax.axvline(dur_c.median(), color=ORANGE, lw=2, ls="--")
ax.text(dur_c.median(), ax.get_ylim()[1] * .95, f"  median {dur_c.median():.1f} d",
        color=ORANGE, fontsize=9, va="top", fontweight="bold")
ax.set_xlabel("Case duration (days)"); ax.set_ylabel("Number of cases")
ax.set_title(f"Case duration distribution  ·  {P['n_complete']:,} completed cases",
             loc="left", fontweight="bold", color=INK)
ax.yaxis.grid(True, color=GRID, lw=.7); ax.set_axisbelow(True)
ax.text(.99, .78, f"range {dur_c.min():.1f}–{dur_c.max():.1f} d\nno case closes in under a month",
        transform=ax.transAxes, ha="right", fontsize=8.5, color=INK2)
fig.tight_layout(); fig.savefig(f"{OUT}/D2_chart2_case_duration.png", dpi=170); plt.close(fig)

# C3 bottleneck (median, n>=30)
fig, ax = plt.subplots(figsize=(8, 4.6))
barh(ax, w_rel.index.tolist(), w_rel["median"].tolist(), ORANGE, "Median waiting time until the next event (hours)",
     f"Bottleneck indicator  ·  median hand-off delay  (n ≥ {MIN_N})",
     fmt="{:,.1f} h", notes=w_rel["n"].astype(int).tolist())
fig.tight_layout(); fig.savefig(f"{OUT}/D2_chart3_bottleneck.png", dpi=170); plt.close(fig)

# C4 top variants
vl = [f"V{i+1}" for i in range(10)]
vv = variants.head(10).values.tolist()
fig, ax = plt.subplots(figsize=(8, 4.6))
barh(ax, vl, vv, AQUA, "Number of cases",
     f"Top 10 process variants  ·  {P['top10_cov']}% of all cases  ·  {P['n_variants']} variants in total",
     fmt="{:,.0f}")
for i, v in enumerate(vv):
    ax.text(max(vv) * .012, i, f"{v/n_cases*100:.1f}%", va="center", fontsize=8, color="white", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{OUT}/D2_chart4_top_variants.png", dpi=170); plt.close(fig)

# C5 resource workload (supplementary)
fig, ax = plt.subplots(figsize=(8, 4.2))
barh(ax, res.index.tolist(), res["events"].tolist(), YELLOW, "Number of events handled",
     f"Resource workload  ·  {P['n_resources']} resources  ·  top 3 handle {P['res_share_top3']}% of all events")
fig.tight_layout(); fig.savefig(f"{OUT}/D2_chart5_resource_workload.png", dpi=170); plt.close(fig)

# combined one-page dashboard
fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2))
barh(axes[0, 0], af.index.tolist(), af.values.tolist(), BLUE, "Number of events", "1 · Activity frequency")
axes[0, 1].hist(dur_c, bins=40, color=BLUE)
axes[0, 1].axvline(dur_c.median(), color=ORANGE, lw=2, ls="--")
axes[0, 1].set_xlabel("Case duration (days)"); axes[0, 1].set_ylabel("Number of cases")
axes[0, 1].set_title(f"2 · Case duration (median {dur_c.median():.1f} d, range {dur_c.min():.0f}–{dur_c.max():.0f} d)",
                     loc="left", fontweight="bold", color=INK)
axes[0, 1].yaxis.grid(True, color=GRID, lw=.7); axes[0, 1].set_axisbelow(True)
barh(axes[1, 0], w_rel.index.tolist(), w_rel["median"].tolist(), ORANGE, "Median wait to next event (hours)",
     f"3 · Bottleneck indicator (n ≥ {MIN_N})", fmt="{:,.1f} h", notes=w_rel["n"].astype(int).tolist())
barh(axes[1, 1], vl, vv, AQUA, "Number of cases", f"4 · Top 10 variants ({P['top10_cov']}% of cases)")
fig.suptitle("DELIVERABLE 2 · Process Performance Dashboard — IT Help Desk log (4,580 cases · 21,221 events · Jan 2010 – Jan 2014)",
             fontsize=13, fontweight="bold", x=.008, ha="left", y=.985)
fig.tight_layout(rect=[0, 0, 1, .96]); fig.savefig(f"{OUT}/D2_dashboard_onepage.png", dpi=165); plt.close(fig)

# ---------- summary file ----------
with open(f"{OUT}/performance_summary.txt", "w") as f:
    f.write("TASK 4 - PERFORMANCE ANALYSIS SUMMARY\n\n")
    f.write("THROUGHPUT TIME (completed cases only, n=%d)\n" % P["n_complete"])
    f.write(f"  Mean   : {P['dur_mean']:.2f} days\n  Median : {P['dur_median']:.2f} days\n")
    f.write(f"  P90    : {P['dur_p90']:.2f} days\n  Range  : {P['dur_min']:.2f} - {P['dur_max']:.2f} days "
            f"(std {P['dur_std']:.2f})\n")
    f.write("  DATA-QUALITY CAVEAT: no case completes in under 30.6 days and none exceeds 60.0 days.\n")
    f.write("  A help-desk throughput distribution is normally right-skewed with a mode of hours or days.\n")
    f.write("  This bounded, near-symmetric distribution indicates the extract has been truncated or the\n")
    f.write("  closure timestamps are synthetic/batch-generated. Absolute durations must therefore be read\n")
    f.write("  as relative indicators only; the RANKING of delays remains valid.\n\n")
    f.write(f"WAITING TIME (bottlenecks) - activities with fewer than {MIN_N} observations excluded:\n")
    f.write(f"  Excluded (insufficient n): {P['excluded_activities']}\n")
    for a, med, n in P["top_waits"]:
        f.write(f"  {a}: median {med:.1f} h wait to the next event (n={n:,})\n")
    f.write("\n  NOTE ON METHOD: the median is reported, not the mean. Mean waiting time is dominated by a\n")
    f.write("  long right tail (e.g. 'Assign seriousness' mean 88.9 h vs median 4.9 h) and by activities\n")
    f.write("  observed once or twice, which produces a misleading bottleneck ranking.\n\n")
    f.write("TOP HAND-OFFS BY TOTAL WAITING TIME ACCUMULATED:\n")
    for e, med, n, td in P["top_handoffs"]:
        f.write(f"  {e}: median {med:.1f} h, n={n:,}, {td:,.0f} case-days of waiting accumulated\n")
    f.write(f"\nREWORK\n  Cases with at least one repeated activity: {P['pct_rework']:.1f}%\n")
    for a, n in rep_by_act.items():
        f.write(f"  '{a}' repeated in {n:,} cases ({n/n_cases*100:.1f}%)\n")
    f.write(f"\nRESOURCES\n  Distinct resources: {P['n_resources']}\n")
    f.write(f"  Top 3 by volume: {P['res_top3']} = {P['res_share_top3']}% of all events\n")
    f.write(f"  Bottom 11 resources together handle only {P['res_share_bottom11']}% of events\n")
    f.write(f"\nCOMPLEXITY\n  Distinct variants: {P['n_variants']}; top 10 cover {P['top10_cov']}% of cases\n")

json.dump(P, open(f"{OUT}/performance.json", "w"), indent=2, default=str)
print(json.dumps(P, indent=2, default=str))
