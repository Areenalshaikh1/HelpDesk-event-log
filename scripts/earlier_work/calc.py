"""Assignment 2 - single source of truth for every number in the corrected report.

Inputs
  out/replay/replay_results.json  - measured AS-IS metrics and re-simulated Scenario A/B/C logs
                                     (tobe_replay.py on the A1 prepared event log)
  out/ml/model_results_v2.csv      - Task 4 re-run (identical DT / LR results to the original run)
Planning assumptions are collected in PARAM and labelled as such in every output.
Run:  python calc.py  -> out/results.json + supporting CSV files
"""
import json, csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
RP = json.load(open(os.path.join(OUT, "replay", "replay_results.json")))
AS, SA, SB, SC = RP["AS-IS"], RP["A"], RP["B"], RP["C"]

N, E, Y = 4580, 21221, 4
A1 = dict(cases=N, events=E, years=Y, closure_cases=4558, closure_case_days=133897, closure_share=0.716,
          median_ct_d=AS["median_ct"], mean_ct_d=AS["mean_ct"], r1=300, r2=78, r3=22, violators=398,
          redundant_events=AS["redundant_human_events"], rework_case_share=AS["rework_case_share"],
          resources=22, top3_share=0.516, insert_present=118, activities=AS["activities"], variants=AS["variants"],
          happy_path=AS["top1_share"], top10=AS["top10_share"], total_wait_d=AS["total_wait_d"])

PARAM = dict(
    loaded_cost=35.0,            # EUR/h loaded internal cost (planning assumption; not in A1)
    day_rate=480.0,              # EUR/person-day for integration & analysis work (8 h x EUR 60)
    admin_h=0.10,                # administrative touch: manual closure, duplicate entry, owner record
    rework_h=0.50,               # handling effort per avoided re-triage / re-assignment event
    violation_h=1.0,             # handling effort per non-compliant case
    realisation=0.95,            # benefit-realisation factor on prevented violations
    confirm_window_h=72,         # TO-BE confirmation window before auto-close (design parameter)
    model_recall=108 / 127,      # Logistic Regression test recall (0.850)
    alert_response=0.80,         # share of model alerts acted on in time
    alert_review_h=0.25,         # team-lead review per alert
    discount=0.08, horizon=3,
    top3_target=0.35,            # management target after workload-based routing
)
P = PARAM
annual = N / Y


def hours(s):
    """annual hours saved per scenario, each line traced to a replay count"""
    rA, rB = SA["rules"], SB["rules"]
    h = {}
    h["Re-triage removed (A1: re-triage events)"] = rA["retriage_removed"] * P["rework_h"]
    h["Intake merged into registration"] = rA["insert_merged"] * P["admin_h"]
    h["Mandatory triage added where missing"] = -rA["registration_added"] * P["admin_h"]
    if s in "BC":
        h["Re-assignment removed (routing)"] = rB["reassign_removed"] * P["rework_h"]
        h["Duplicate resolve removed"] = rB["dup_resolve_removed"] * P["admin_h"]
        h["Manual closure automated"] = rB["closure_manual_replaced"] * P["admin_h"]
        h["Owner record added (R1 block)"] = -rB["owner_added"] * P["admin_h"]
    prevented = {"A": A1["violators"] - SA["violators"], "B": A1["violators"] - SB["violators"],
                 "C": A1["violators"] - SB["violators"]}[s]
    h["Violation handling avoided"] = prevented * P["violation_h"] * P["realisation"]
    if s == "C":
        h["Residual R3 caught by model"] = SB["violators"] * P["model_recall"] * P["alert_response"] * P["violation_h"]
        h["Alert review effort"] = -SC["rules"]["alerts"] * P["alert_review_h"]
    return {k: v / Y for k, v in h.items()}


scen = {}
for s, R in (("A", SA), ("B", SB), ("C", SC)):
    h = hours(s)
    remaining = R["violators"] if s != "C" else SB["violators"] * (1 - P["model_recall"] * P["alert_response"])
    prevented = A1["violators"] - remaining
    scen[s] = dict(
        mean_ct=R["mean_ct"], median_ct=R["median_ct"],
        mean_red=1 - R["mean_ct"] / AS["mean_ct"], median_red=1 - R["median_ct"] / AS["median_ct"],
        hours=h, hours_total=sum(h.values()), eur=sum(h.values()) * P["loaded_cost"],
        prevented=prevented, prevented_share=prevented / A1["violators"], remaining=remaining,
        compliance=1 - remaining / N, touches=R["touches_per_case"], variants=R["variants"],
        activities=R["activities"], redundant=R["redundant_human_events"], rework_share=R["rework_case_share"],
        top1=R["top1_share"], wait_removed_d=R["rules"]["wait_removed_d"], rules=R["rules"],
    )

# ------------------------------------------------------------------ costs
D = P["day_rate"]
train_base = A1["resources"] * 2 * P["loaded_cost"] + 500           # 2 h per agent + materials
COST = {
    "A": {"Software acquisition & licences": 0.0,
          "Integration & development": 3 * D,
          "Training & change management": train_base,
          "Process redesign & analysis": 3 * D},
    "B": {"Software acquisition & licences": 1800.0,
          "Integration & development": 14 * D,
          "Training & change management": train_base,
          "Process redesign & analysis": 3 * D},
    "C": {"Software acquisition & licences": 1800.0 + 1200.0,
          "Integration & development": (14 + 12) * D,
          "Training & change management": train_base + A1["resources"] * 1 * P["loaded_cost"],
          "Process redesign & analysis": (3 + 5) * D},
}
COST_BASIS = {
    "A": {"Software acquisition & licences": "None - uses the existing ticketing tool",
          "Integration & development": "3 person-days x EUR 480: structured intake form, mandatory seriousness field",
          "Training & change management": "22 agents x 2 h x EUR 35 + EUR 500 materials",
          "Process redesign & analysis": "3 person-days x EUR 480: SOPs, standard paths, queue-balancing rules"},
    "B": {"Software acquisition & licences": "Workflow/automation module set-up and first-year licence",
          "Integration & development": "14 person-days x EUR 480: intake form 3, confirmation timer & auto-close 4, state blocks 3, logging & routing 4",
          "Training & change management": "22 agents x 2 h x EUR 35 + EUR 500 materials",
          "Process redesign & analysis": "3 person-days x EUR 480: TO-BE model, rule specification, test cases"},
    "C": {"Software acquisition & licences": "B licence + EUR 1,200 model hosting / MLOps tooling",
          "Integration & development": "26 person-days x EUR 480: B scope + 12 days model service & alert integration",
          "Training & change management": "B training + 22 agents x 1 h x EUR 35 on alert handling",
          "Process redesign & analysis": "8 person-days x EUR 480: B scope + 5 days data preparation & model governance"},
}
RECUR = {"A": 500.0, "B": 2000.0, "C": 2000.0 + 4 * D + 600.0}
RECUR_BASIS = {"A": "SOP and form upkeep", "B": "Licence renewal and rule maintenance",
               "C": "B + 4 person-days monitoring/retraining + EUR 600 hosting"}


def fin(benefit, invest, recur, rate=P["discount"], years=P["horizon"]):
    af = sum(1 / (1 + rate) ** t for t in range(1, years + 1))
    net = benefit - recur
    npv = net * af - invest
    pv_b = benefit * af
    pv_c = invest + recur * af
    roi = (benefit * years - (invest + recur * years)) / (invest + recur * years)
    payback = invest / net if net > 0 else float("inf")
    cum = [-invest + net * t for t in range(0, years + 1)]
    return dict(npv=npv, roi=roi, payback=payback, bcr=pv_b / pv_c, pv_benefits=pv_b, pv_costs=pv_c,
                annual_net=net, af=af, cumulative=cum)


for s in "ABC":
    inv = sum(COST[s].values())
    scen[s].update(invest=inv, recur=RECUR[s], fin=fin(scen[s]["eur"], inv, RECUR[s]))

incC = dict(d_invest=scen["C"]["invest"] - scen["B"]["invest"], d_recur=RECUR["C"] - RECUR["B"],
            d_benefit=scen["C"]["eur"] - scen["B"]["eur"], d_npv=scen["C"]["fin"]["npv"] - scen["B"]["fin"]["npv"])
incC["breakeven_risk_value"] = -incC["d_npv"] / scen["B"]["fin"]["af"]

sens = []
for label, kw in [("Base case", {}), ("Benefits -25%", {"bf": 0.75}), ("Benefits +25%", {"bf": 1.25}),
                  ("Implementation cost +25%", {"cf": 1.25}), ("Implementation cost -25%", {"cf": 0.75}),
                  ("Discount rate 12%", {"rate": 0.12}), ("Horizon 5 years", {"years": 5})]:
    row = {"case": label}
    for s in "ABC":
        row[s] = fin(scen[s]["eur"] * kw.get("bf", 1), scen[s]["invest"] * kw.get("cf", 1), RECUR[s],
                     rate=kw.get("rate", P["discount"]), years=kw.get("years", P["horizon"]))["npv"]
    sens.append(row)
# break-even benefit factor for B and A
be = {s: (scen[s]["invest"] / scen[s]["fin"]["af"] + RECUR[s]) / scen[s]["eur"] for s in "ABC"}

B = scen["B"]
asis_tobe = [
    ("Activities (distinct)", f"{A1['activities']}", f"12 in the model ({B['activities']} observed in replay)",
     f"-2", "A1 dataset summary; TO-BE model and replayed log"),
    ("Variants", f"{A1['variants']}", f"{B['variants']}", f"-{(1 - B['variants']/A1['variants'])*100:.0f}%",
     "A1 variant count; replay of all 4,580 A1 traces through the TO-BE rules"),
    ("Share of cases on the main path", f"{A1['happy_path']*100:.1f}%", f"{B['top1']*100:.1f}%",
     f"+{(B['top1']-A1['happy_path'])*100:.1f} pp", "A1 top variant; replay"),
    ("Median cycle time (complete cases)", f"{A1['median_ct_d']:.1f} d", f"{B['median_ct']:.1f} d",
     f"-{B['median_red']*100:.0f}%", "A1 performance summary; replay with 72 h confirmation window"),
    ("Mean cycle time (complete cases)", f"{A1['mean_ct_d']:.1f} d", f"{B['mean_ct']:.1f} d",
     f"-{B['mean_red']*100:.0f}%", "As above"),
    ("Manual touches per case", f"{E/N:.2f}", f"{B['touches']:.2f}", f"-{(1-B['touches']/(E/N))*100:.0f}%",
     "Human-performed events per case (system steps excluded)"),
    ("Compliance rate (R1-R3)", f"{(1-A1['violators']/N)*100:.1f}%", f"{B['compliance']*100:.1f}%",
     f"+{(B['compliance']-(1-A1['violators']/N))*100:.1f} pp", "A1 rule check re-run on the replayed log"),
    ("Cases with rework", f"{A1['rework_case_share']*100:.1f}%", f"{B['rework_share']*100:.1f}%",
     f"-{(A1['rework_case_share']-B['rework_share'])*100:.1f} pp", "Repeated human activity in a case"),
    ("Redundant (repeated) events", f"{A1['redundant_events']:,}", f"{B['redundant']:,}",
     f"-{(1-B['redundant']/A1['redundant_events'])*100:.0f}%", "As above, events"),
    ("Creation event logged", f"{A1['insert_present']/N*100:.1f}% of cases", "100%", "", "System writes the intake event"),
    ("Top-3 resource share of events", f"{A1['top3_share']*100:.1f}%", f"<= {P['top3_target']*100:.0f}% (target)", "",
     "A1 resource profile; target for workload-based routing, to be verified after go-live"),
]

res = dict(A1=A1, PARAM=P, scen=scen, COST=COST, COST_BASIS=COST_BASIS, RECUR=RECUR, RECUR_BASIS=RECUR_BASIS,
           incC=incC, sens=sens, breakeven_factor=be, asis_tobe=asis_tobe, replay=RP)
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1,
          default=lambda o: None if o == float("inf") else str(o))


def wcsv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


names = {"A": "A - Process simplification", "B": "B - Workflow automation & controls",
         "C": "C - AI-assisted decision support"}
wcsv("asis_tobe_comparison.csv", ["Criterion", "AS-IS (A1)", "TO-BE (Scenario B design)", "Change", "Source"], asis_tobe)
wcsv("scenario_analysis.csv",
     ["Scenario", "Mean cycle time (d)", "Mean reduction (%)", "Median cycle time (d)", "Median reduction (%)",
      "Waiting removed (case-days, 4 yrs)", "Hours saved per year", "Resource saving (EUR/yr)",
      "Violations prevented", "Violations observed", "Compliance improvement (% of violations)",
      "Compliance rate (%)", "Manual touches per case", "Variants"],
     [[names[s], round(sc["mean_ct"], 2), round(sc["mean_red"] * 100, 1), round(sc["median_ct"], 2),
       round(sc["median_red"] * 100, 1), round(sc["wait_removed_d"], 0), round(sc["hours_total"], 1),
       round(sc["eur"], 0), round(sc["prevented"], 1), A1["violators"], round(sc["prevented_share"] * 100, 1),
       round(sc["compliance"] * 100, 2), round(sc["touches"], 2), sc["variants"]] for s, sc in scen.items()])
rows = []
for s, sc in scen.items():
    for k, v in sc["hours"].items():
        rows.append([names[s], k, round(v, 2), round(v * P["loaded_cost"], 0)])
wcsv("resource_savings_detail.csv", ["Scenario", "Line", "Hours per year", "EUR per year"], rows)
rows = [[item] + [round(COST[s][item], 0) for s in "ABC"] + [COST_BASIS["B"][item]] for item in COST["A"]]
rows.append(["Total initial investment"] + [round(scen[s]["invest"], 0) for s in "ABC"] + [""])
rows.append(["Annual recurring cost"] + [round(RECUR[s], 0) for s in "ABC"] + [RECUR_BASIS["B"]])
wcsv("cost_breakdown.csv", ["Cost line (EUR)", "Scenario A", "Scenario B", "Scenario C", "Basis (Scenario B)"], rows)
wcsv("business_case_comparison.csv",
     ["Scenario", "Initial investment (EUR)", "Recurring (EUR/yr)", "Annual benefit (EUR)", "3-yr ROI (%)",
      "Payback (yrs)", "NPV @8% (EUR)", "Cost-benefit ratio"],
     [[names[s], round(sc["invest"]), round(RECUR[s]), round(sc["eur"]), round(sc["fin"]["roi"] * 100, 1),
       (f"{sc['fin']['payback']:.2f} (beyond horizon)" if sc["fin"]["payback"] > P["horizon"] else round(sc["fin"]["payback"], 2)),
       round(sc["fin"]["npv"]), round(sc["fin"]["bcr"], 2)] for s, sc in scen.items()])
wcsv("sensitivity_analysis.csv", ["Case", "NPV A (EUR)", "NPV B (EUR)", "NPV C (EUR)"],
     [[x["case"], round(x["A"]), round(x["B"]), round(x["C"])] for x in sens])
rows = [["Annual cases", annual, "A1: 4,580 cases over 4 years"],
        ["Loaded hourly cost (EUR)", P["loaded_cost"], "Planning assumption; not in A1"],
        ["Person-day rate (EUR)", D, "Planning assumption"],
        ["Administrative touch (h)", P["admin_h"], "Planning assumption"],
        ["Rework handling (h/event)", P["rework_h"], "Planning assumption"],
        ["Violation handling (h/case)", P["violation_h"], "Planning assumption"],
        ["Benefit realisation factor", P["realisation"], "Planning assumption"],
        ["Confirmation window (h)", P["confirm_window_h"], "TO-BE design parameter"],
        ["Discount rate", P["discount"], "Planning assumption"],
        ["Time horizon (years)", P["horizon"], "Planning assumption"],
        ["Initial investment B (EUR)", B["invest"], "Cost breakdown"],
        ["Annual recurring B (EUR)", RECUR["B"], "Planning assumption"],
        ["Annual gross benefit B (EUR)", B["eur"], "Calculated from replay counts"],
        ["ROI B (%)", B["fin"]["roi"] * 100, "Calculated"],
        ["Payback B (years)", B["fin"]["payback"], "Calculated"],
        ["NPV B (EUR)", B["fin"]["npv"], "Calculated"],
        ["Cost-benefit ratio B", B["fin"]["bcr"], "Calculated"]]
wcsv("business_case_calculations.csv", ["Item", "Value", "Basis"], rows)

if __name__ == "__main__":
    for s, sc in scen.items():
        f = sc["fin"]
        print(f"== {s}: meanCT {sc['mean_ct']:.2f} (-{sc['mean_red']*100:.1f}%) median {sc['median_ct']:.2f} "
              f"(-{sc['median_red']*100:.1f}%) | hours {sc['hours_total']:.1f} EUR {sc['eur']:,.0f} | prevented "
              f"{sc['prevented']:.1f} ({sc['prevented_share']*100:.1f}%) comp {sc['compliance']*100:.2f}% | touches "
              f"{sc['touches']:.2f} var {sc['variants']}")
        print("   ", {k: round(v, 1) for k, v in sc["hours"].items()})
        print(f"   invest {sc['invest']:,.0f} recur {RECUR[s]:,.0f} NPV {f['npv']:,.0f} ROI {f['roi']*100:.1f}% "
              f"payback {f['payback']:.2f} BCR {f['bcr']:.3f}")
    print("incC", {k: round(v) for k, v in incC.items()})
    for x in sens:
        print(f"{x['case']:28s}", {s: round(x[s]) for s in "ABC"})
    print("break-even benefit factor", {k: round(v, 3) for k, v in be.items()})

# ------------------------------------------------------------ model results bundle for the report build
try:
    import pandas as pd
    v2 = pd.read_csv(os.path.join(OUT, "ml", "model_results_v2.csv"))
    orig = pd.read_csv(os.path.join(OUT, "ml", "model_results.csv"))
    pi = pd.read_csv(os.path.join(OUT, "ml", "feature_importance_permutation.csv"))
    ml = dict(orig=orig.to_dict(orient="records"), v2=v2.to_dict(orient="records"),
              summary=json.load(open(os.path.join(OUT, "ml", "predictive_summary.json"))),
              perm=pi.pivot(index="Feature", columns="Model", values="F1_drop_mean").to_dict(),
              lr=v2[v2.Model == "Logistic Regression"].iloc[0].to_dict())
    json.dump(ml, open(os.path.join(OUT, "ml.json"), "w"), indent=1, default=float)
except FileNotFoundError as e:
    print("model results not found yet:", e)
