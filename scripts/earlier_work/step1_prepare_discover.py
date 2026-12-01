"""Step 1: Event log preparation (A1 Task 2) + Process discovery (A1 Task 3)."""
import os, json, warnings
warnings.filterwarnings("ignore")
import pandas as pd
import pm4py

SRC = "/root/.claude/uploads/1b17f872-c036-574b-8d88-655b0d861337/3a9fbbeb-helpdesk.csv"
OUT = "out"
os.makedirs(OUT, exist_ok=True)
prep_log = []
def note(s):
    print(s); prep_log.append(s)

# ---------------- TASK 2: EVENT LOG PREPARATION ----------------
raw = pd.read_csv(SRC)
note(f"Raw rows read from helpdesk.csv: {len(raw)}")
note(f"Raw columns ({len(raw.columns)}): {list(raw.columns)}")

# duplicate 'Variant' column appears twice -> pandas renames; keep first only
raw = raw.loc[:, ~raw.columns.duplicated()]

raw["ts"] = pd.to_datetime(raw["Complete Timestamp"], format="%Y/%m/%d %H:%M:%S.%f")
note(f"Timestamps parsed with format %Y/%m/%d %H:%M:%S.%f -- failures: {raw['ts'].isna().sum()}")

# FILTER 1: exact duplicate events (same case + activity + timestamp)
before = len(raw)
df = raw.drop_duplicates(subset=["Case ID", "Activity", "Complete Timestamp"]).copy()
note(f"FILTER 1 - removed exact duplicate events (same Case ID + Activity + Timestamp): "
     f"{before - len(df)} rows removed ({(before-len(df))/before*100:.2f}%), {len(df)} remain")

# sort per case
df = df.sort_values(["Case ID", "ts"]).reset_index(drop=True)
note("Events sorted chronologically within each case.")

# FILTER 2 (reported, NOT applied): incomplete cases
TERMINAL = {"Closed", "RESOLVED", "VERIFIED", "INVALID", "DUPLICATE"}
last_act = df.groupby("Case ID")["Activity"].last()
incomplete = sorted(last_act[~last_act.isin(TERMINAL)].index)
note(f"FILTER 2 - incomplete cases identified (last event not a terminal status): {len(incomplete)} cases "
     f"({len(incomplete)/df['Case ID'].nunique()*100:.2f}%). RETAINED deliberately: they are the evidence "
     f"for conformance Rule 3 (Task 5). All duration statistics are therefore computed on complete cases only "
     f"where stated.")

# map to standard pm4py column names
log = pm4py.format_dataframe(df, case_id="Case ID", activity_key="Activity", timestamp_key="Complete Timestamp")
note("Columns mapped to case:concept:name / concept:name / time:timestamp.")

n_cases = log["case:concept:name"].nunique()
n_events = len(log)
acts = sorted(log["concept:name"].unique())
tmin, tmax = log["time:timestamp"].min(), log["time:timestamp"].max()

# export prepared log to XES for reproducibility (slide 19 step 2)
pm4py.write_xes(log, f"{OUT}/helpdesk_prepared.xes")
note(f"Prepared log exported to helpdesk_prepared.xes ({n_cases} cases / {n_events} events).")

# attribute usability audit
attr_rows = []
for c in ["Resource", "seriousness", "customer", "product", "responsible_section",
          "seriousness_2", "service_level", "service_type", "support_section", "workgroup", "Variant"]:
    if c in df.columns:
        attr_rows.append((c, df[c].nunique(), str(df[c].dropna().unique()[:3])))

with open(f"{OUT}/dataset_summary.txt", "w") as f:
    f.write("TASK 1 - DATASET UNDERSTANDING\n")
    f.write("Domain: IT Help Desk / ticket handling process of an Italian software company\n")
    f.write("Objective: track a support ticket from creation through triage, handling and resolution to closure\n")
    f.write(f"Cases: {n_cases}\nEvents: {n_events}\nDistinct activities ({len(acts)}): {acts}\n")
    f.write(f"Time span: {tmin} -> {tmax}\n")
    f.write(f"Events per case: min {log.groupby('case:concept:name').size().min()}, "
            f"mean {log.groupby('case:concept:name').size().mean():.2f}, "
            f"max {log.groupby('case:concept:name').size().max()}\n\n")
    f.write("ATTRIBUTE AUDIT (name | distinct values | sample)\n")
    for a, n, s in attr_rows:
        f.write(f"  {a} | {n} | {s}\n")
    f.write("\nUsable for analysis: Resource (22 distinct -> workload/handover KPIs).\n")
    f.write("Not usable: seriousness, customer, product, responsible_section, service_level, service_type,\n")
    f.write("  support_section, workgroup - all pseudonymised to 'Value N' with no code book, so no\n")
    f.write("  domain-specific business KPI can be derived from them.\n")

with open(f"{OUT}/log_preparation.txt", "w") as f:
    f.write("TASK 2 - EVENT LOG PREPARATION: FILTERS AND DECISIONS\n\n")
    f.write("\n".join(prep_log))
    f.write(f"\n\nIncomplete case IDs (first 25): {incomplete[:25]}\n")

# ---------------- TASK 3: DISCOVERY ----------------
print("\n=== DISCOVERY ===")
res = {}

# 3.1 Directly-follows graph
dfg, sa, ea = pm4py.discover_dfg(log)
pm4py.save_vis_dfg(dfg, sa, ea, f"{OUT}/D1_dfg_full.png")
with open(f"{OUT}/dfg_edges.txt", "w") as f:
    f.write("DIRECTLY-FOLLOWS RELATIONS (frequency)\n")
    for (a, b), n in sorted(dfg.items(), key=lambda x: -x[1]):
        f.write(f"{a} -> {b} : {n}\n")
res["dfg_nodes"] = len(acts); res["dfg_edges"] = len(dfg)
print(f"DFG: {len(acts)} nodes, {len(dfg)} edges")

# filtered DFG for readability
dfg_f = {k: v for k, v in dfg.items() if v >= 20}
keep = {a for e in dfg_f for a in e}
sa_f = {k: v for k, v in sa.items() if k in keep}
ea_f = {k: v for k, v in ea.items() if k in keep}
pm4py.save_vis_dfg(dfg_f, sa_f, ea_f, f"{OUT}/D1_dfg_filtered_freq20.png")
res["dfg_edges_filtered"] = len(dfg_f)

# 3.2 Inductive miner Petri net
net_i, im_i, fm_i = pm4py.discover_petri_net_inductive(log, noise_threshold=0.2)
pm4py.save_vis_petri_net(net_i, im_i, fm_i, f"{OUT}/D1_petrinet_inductive.png")
bpmn = pm4py.convert_to_bpmn(net_i, im_i, fm_i)
pm4py.save_vis_bpmn(bpmn, f"{OUT}/D1_bpmn_inductive.png")
pm4py.write_bpmn(bpmn, f"{OUT}/AS_IS_model.bpmn")
pm4py.write_pnml(net_i, im_i, fm_i, f"{OUT}/AS_IS_model.pnml")
res["im_places"] = len(net_i.places); res["im_transitions"] = len(net_i.transitions); res["im_arcs"] = len(net_i.arcs)
res["im_silent"] = sum(1 for t in net_i.transitions if t.label is None)
print(f"Inductive Petri net: {res['im_places']} places, {res['im_transitions']} transitions "
      f"({res['im_silent']} silent), {res['im_arcs']} arcs")

# 3.3 Heuristic miner
net_h, im_h, fm_h = pm4py.discover_petri_net_heuristics(log, dependency_threshold=0.99)
pm4py.save_vis_petri_net(net_h, im_h, fm_h, f"{OUT}/D1_petrinet_heuristic.png")
hn = pm4py.discover_heuristics_net(log, dependency_threshold=0.99)
pm4py.save_vis_heuristics_net(hn, f"{OUT}/D1_heuristics_net.png")
res["hm_places"] = len(net_h.places); res["hm_transitions"] = len(net_h.transitions); res["hm_arcs"] = len(net_h.arcs)
res["hm_silent"] = sum(1 for t in net_h.transitions if t.label is None)
print(f"Heuristic Petri net: {res['hm_places']} places, {res['hm_transitions']} transitions, {res['hm_arcs']} arcs")

# 3.4 Variants
variants = pm4py.get_variants(log)
vc = sorted(((v, len(c) if isinstance(c, list) else c) for v, c in variants.items()), key=lambda x: -x[1])
res["n_variants"] = len(variants)
top10_cov = sum(n for _, n in vc[:10]) / n_cases * 100
res["top10_coverage"] = round(top10_cov, 1)
res["top1_coverage"] = round(vc[0][1] / n_cases * 100, 1)
with open(f"{OUT}/top_variants.txt", "w") as f:
    f.write(f"Total distinct variants: {len(variants)} (out of {n_cases} cases)\n")
    f.write(f"Top 10 variants cover {top10_cov:.1f}% of all cases\n\n")
    for i, (v, n) in enumerate(vc[:10], 1):
        seq = " -> ".join(v) if isinstance(v, tuple) else str(v)
        f.write(f"Variant {i} ({n} cases, {n/n_cases*100:.1f}%): {seq}\n")
print(f"Variants: {len(variants)} distinct, top-10 cover {top10_cov:.1f}%")

json.dump(res, open(f"{OUT}/discovery_stats.json", "w"), indent=2)
# persist objects for next step
import pickle
pickle.dump({"net_i": net_i, "im_i": im_i, "fm_i": fm_i,
             "net_h": net_h, "im_h": im_h, "fm_h": fm_h}, open(f"{OUT}/models.pkl", "wb"))
log.to_pickle(f"{OUT}/log.pkl")
print("\nStep 1 complete.")
