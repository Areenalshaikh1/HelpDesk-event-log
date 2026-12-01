"""Step 2: Four-dimension model quality (A1 Task 3) + Conformance analysis (A1 Task 5)."""
import os, json, pickle, warnings
warnings.filterwarnings("ignore")
import pandas as pd
import pm4py
from pm4py.algo.evaluation.generalization import algorithm as gen_eval
from pm4py.algo.evaluation.simplicity import algorithm as simp_eval

OUT = "out"
log = pd.read_pickle(f"{OUT}/log.pkl")
M = pickle.load(open(f"{OUT}/models.pkl", "rb"))
stats = json.load(open(f"{OUT}/discovery_stats.json"))
n_cases = log["case:concept:name"].nunique()
q = {}

def evaluate(tag, net, im, fm):
    f = pm4py.fitness_token_based_replay(log, net, im, fm)
    p = pm4py.precision_token_based_replay(log, net, im, fm)
    g = gen_eval.apply(pm4py.convert_to_event_log(log), net, im, fm)
    s = simp_eval.apply(net)
    q[tag] = {"fitness_log": round(f["log_fitness"], 4),
              "fitness_perc_fit_traces": round(f["percentage_of_fitting_traces"], 2),
              "fitness_avg_trace": round(f["average_trace_fitness"], 4),
              "precision": round(p, 4),
              "generalization": round(g, 4),
              "simplicity": round(s, 4)}
    print(tag, q[tag])
    return f

f_i = evaluate("inductive_noise0.2", M["net_i"], M["im_i"], M["fm_i"])
f_h = evaluate("heuristic_dep0.99", M["net_h"], M["im_h"], M["fm_h"])

# alignment-based fitness on the chosen model (more accurate than token replay)
try:
    fa = pm4py.fitness_alignments(log, M["net_i"], M["im_i"], M["fm_i"])
    q["inductive_noise0.2"]["fitness_alignment_log"] = round(fa["log_fitness"], 4)
    q["inductive_noise0.2"]["fitness_alignment_perc_fit"] = round(fa["percentage_of_fitting_traces"], 2)
    print("alignment fitness:", fa["log_fitness"])
except Exception as e:
    print("alignment fitness failed:", e)

with open(f"{OUT}/model_quality.txt", "w") as f:
    f.write("TASK 3 - AS-IS MODEL QUALITY: THE FOUR COMPETING DIMENSIONS\n")
    f.write("Measured with PM4Py 2.7.23 on the prepared log (4,580 cases / 21,221 events).\n\n")
    f.write("CANDIDATE A - Inductive Miner (noise_threshold = 0.2)\n")
    a = q["inductive_noise0.2"]
    f.write(f"  Fitness (token-based replay), log fitness : {a['fitness_log']:.4f}\n")
    f.write(f"  Fitness - perfectly fitting traces        : {a['fitness_perc_fit_traces']:.2f}%\n")
    if "fitness_alignment_log" in a:
        f.write(f"  Fitness (alignment-based), log fitness    : {a['fitness_alignment_log']:.4f}\n")
        f.write(f"  Fitness (alignment) - fitting traces      : {a['fitness_alignment_perc_fit']:.2f}%\n")
    f.write(f"  Precision (ETConformance / token replay)  : {a['precision']:.4f}\n")
    f.write(f"  Generalisation                            : {a['generalization']:.4f}\n")
    f.write(f"  Simplicity                                : {a['simplicity']:.4f}\n")
    f.write(f"  Structure: {stats['im_places']} places, {stats['im_transitions']} transitions "
            f"({stats['im_silent']} silent/tau), {stats['im_arcs']} arcs\n\n")
    f.write("CANDIDATE B - Heuristic Miner (dependency_threshold = 0.99)\n")
    b = q["heuristic_dep0.99"]
    f.write(f"  Fitness (token-based replay), log fitness : {b['fitness_log']:.4f}\n")
    f.write(f"  Fitness - perfectly fitting traces        : {b['fitness_perc_fit_traces']:.2f}%\n")
    f.write(f"  Precision (ETConformance / token replay)  : {b['precision']:.4f}\n")
    f.write(f"  Generalisation                            : {b['generalization']:.4f}\n")
    f.write(f"  Simplicity                                : {b['simplicity']:.4f}\n")
    f.write(f"  Structure: {stats['hm_places']} places, {stats['hm_transitions']} transitions "
            f"({stats['hm_silent']} silent/tau), {stats['hm_arcs']} arcs\n\n")
    f.write("REFERENCE - Directly-Follows Graph (unfiltered)\n")
    f.write(f"  {stats['dfg_nodes']} nodes, {stats['dfg_edges']} edges "
            f"({stats['dfg_edges_filtered']} edges after frequency>=20 filter)\n")
    f.write("  Fitness is 1.0 by construction (the DFG is built from observed behaviour), which is why a\n")
    f.write("  DFG cannot be used as the formal AS-IS model: it has no precision guarantee and cannot be\n")
    f.write("  replayed for conformance checking. It is reported here as a process map only.\n\n")
    f.write(f"  Variant coverage: {stats['n_variants']} distinct variants; top 10 cover "
            f"{stats['top10_coverage']}% of cases; the single happy path covers {stats['top1_coverage']}%.\n")
json.dump(q, open(f"{OUT}/quality.json", "w"), indent=2)

# ---------------- TASK 5: CONFORMANCE ----------------
print("\n=== CONFORMANCE ===")
traces = log.sort_values(["case:concept:name", "time:timestamp"]).groupby("case:concept:name")["concept:name"].apply(list)
TERMINAL = {"Closed", "RESOLVED", "VERIFIED", "INVALID", "DUPLICATE"}

def rule1(a):  # Take in charge must precede Resolve
    if "Resolve ticket" not in a: return False
    if "Take in charge ticket" not in a: return True
    return a.index("Take in charge ticket") > a.index("Resolve ticket")

def rule2(a):  # Assign seriousness (triage) must precede Take in charge
    if "Take in charge ticket" not in a: return False
    if "Assign seriousness" not in a: return True
    return a.index("Assign seriousness") > a.index("Take in charge ticket")

def rule3(a):  # must end in a terminal status
    return a[-1] not in TERMINAL

v = pd.DataFrame({"trace": traces})
v["r1"] = v["trace"].apply(rule1)
v["r2"] = v["trace"].apply(rule2)
v["r3"] = v["trace"].apply(rule3)
v["any"] = v[["r1", "r2", "r3"]].any(axis=1)

# token-based replay diagnostics against the discovered Petri net
rep = pm4py.conformance_diagnostics_token_based_replay(log, M["net_i"], M["im_i"], M["fm_i"])
case_order = sorted(log["case:concept:name"].unique())
fit_flags = {c: r.get("trace_is_fit", True) for c, r in zip(case_order, rep)}
v["model_fit"] = v.index.map(fit_flags)
n_unfit = int((~v["model_fit"]).sum())

# deviation pattern classification
pat = {
    "Skipped triage: 'Assign seriousness' never recorded":
        int(v["trace"].apply(lambda a: "Assign seriousness" not in a).sum()),
    "Skipped ownership: resolved without 'Take in charge ticket'":
        int(v["trace"].apply(lambda a: "Resolve ticket" in a and "Take in charge ticket" not in a).sum()),
    "Out-of-order: 'Resolve ticket' before 'Take in charge ticket'":
        int(v["trace"].apply(lambda a: "Take in charge ticket" in a and "Resolve ticket" in a
                             and a.index("Take in charge ticket") > a.index("Resolve ticket")).sum()),
    "Rework loop: 'Take in charge ticket' repeated":
        int(v["trace"].apply(lambda a: a.count("Take in charge ticket") > 1).sum()),
    "Rework loop: 'Resolve ticket' repeated (re-opened ticket)":
        int(v["trace"].apply(lambda a: a.count("Resolve ticket") > 1).sum()),
    "Rework loop: 'Assign seriousness' repeated (re-triage)":
        int(v["trace"].apply(lambda a: a.count("Assign seriousness") > 1).sum()),
    "Unterminated: case does not end in a terminal status":
        int(v["r3"].sum()),
    "Missing intake: no 'Insert ticket' event recorded":
        int(v["trace"].apply(lambda a: "Insert ticket" not in a).sum()),
}

with open(f"{OUT}/conformance_report.txt", "w") as f:
    f.write("TASK 5 - CONFORMANCE / NON-COMPLIANCE ANALYSIS\n")
    f.write(f"Total cases checked: {n_cases}\n\n")
    f.write("PART A - EXPLICIT BUSINESS RULES (declarative ordering constraints)\n\n")
    f.write("RULE 1 - A ticket must be taken in charge before it is resolved.\n")
    f.write("         ('Take in charge ticket' must precede 'Resolve ticket'; a ticket resolved without ever\n")
    f.write("          being taken in charge also violates the rule.)\n")
    f.write(f"  Violating cases: {int(v['r1'].sum())} ({v['r1'].mean()*100:.2f}%)\n\n")
    f.write("RULE 2 - A ticket must be triaged before it is actioned.\n")
    f.write("         ('Assign seriousness' must precede 'Take in charge ticket'.)\n")
    f.write(f"  Violating cases: {int(v['r2'].sum())} ({v['r2'].mean()*100:.2f}%)\n\n")
    f.write("RULE 3 - Every case must end in a terminal status (Closed/RESOLVED/VERIFIED/INVALID/DUPLICATE).\n")
    f.write(f"  Violating cases: {int(v['r3'].sum())} ({v['r3'].mean()*100:.2f}%)\n\n")
    f.write(f"COMBINED: {int(v['any'].sum())} cases ({v['any'].mean()*100:.2f}%) violate at least one rule.\n\n")
    f.write("PART B - REPLAY AGAINST THE DISCOVERED NORMATIVE MODEL\n")
    f.write("Token-based replay of every case against the Inductive Miner Petri net:\n")
    f.write(f"  Non-conforming cases (token replay): {n_unfit} ({n_unfit/n_cases*100:.2f}%)\n")
    f.write(f"  Log fitness: {q['inductive_noise0.2']['fitness_log']:.4f}\n")
    if "fitness_alignment_log" in q["inductive_noise0.2"]:
        f.write(f"  Alignment-based log fitness: {q['inductive_noise0.2']['fitness_alignment_log']:.4f} "
                f"({q['inductive_noise0.2']['fitness_alignment_perc_fit']:.2f}% perfectly fitting traces)\n")
    f.write("\nPART C - DEVIATION PATTERNS (cases per pattern; a case may appear in more than one)\n")
    for k, n in sorted(pat.items(), key=lambda x: -x[1]):
        f.write(f"  {n:>5} cases ({n/n_cases*100:5.2f}%)  {k}\n")

out = v.copy()
out["trace"] = out["trace"].apply(lambda a: " -> ".join(a))
out = out.rename(columns={"r1": "rule1_violation", "r2": "rule2_violation",
                          "r3": "rule3_violation", "model_fit": "fits_discovered_model"})
out[out["any"] | ~out["fits_discovered_model"]].drop(columns=["any"]).to_csv(f"{OUT}/violating_cases.csv")
json.dump({"rule1": int(v["r1"].sum()), "rule2": int(v["r2"].sum()), "rule3": int(v["r3"].sum()),
           "any": int(v["any"].sum()), "unfit_model": n_unfit, "patterns": pat},
          open(f"{OUT}/conformance.json", "w"), indent=2)
print("Rules:", int(v["r1"].sum()), int(v["r2"].sum()), int(v["r3"].sum()), "| any:", int(v["any"].sum()),
      "| model-unfit:", n_unfit)
print("Step 2 complete.")
