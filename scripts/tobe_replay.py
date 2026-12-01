"""Re-simulate Scenarios A, B and C by replaying every A1 trace through the TO-BE rules.

Each AS-IS case (real activities, resources and timestamps from the A1 prepared log)
is transformed by the rules of a scenario; time saved is the waiting that the rule
removes. The transformed logs give measured TO-BE activities, variants, cycle time,
manual touches, rework and rule compliance.

Rules
  Scenario A - process simplification (no new automation)
    A1  Insert ticket is merged into one registration step (Δ2): Insert ticket events disappear.
    A2  Registration records seriousness (mandatory field): exactly one 'Assign seriousness' at the
        start of every case; repeated triage (re-triage) is removed and its waiting gap compressed.
  Scenario B - workflow automation & controls = A plus
    B1  'Create ticket' is written by the system at case start (Δ1, automated).
    B2  R1 hard block (Δ5): if 'Resolve ticket' occurs before any 'Take in charge ticket', an owner
        record ('Take in charge ticket') is inserted just before it (zero time, one manual touch).
    B3  Skill/workload routing (Δ3): an immediate repeat of 'Take in charge ticket' (re-assignment)
        is removed and its gap compressed.
    B4  State machine: an immediate repeat of 'Resolve ticket' is removed (a resolved ticket cannot be
        resolved again) and its gap compressed.
    B5  Closure (Δ6/Δ7): after 'Resolve ticket' the system sends 'Request confirmation'; a manual
        Closed/RESOLVED/VERIFIED is replaced by automatic 'Close ticket' at min(observed gap, 72 h),
        later events shift earlier by the removed wait. A case that stopped at 'Resolve ticket' is
        auto-closed 72 h later. INVALID/DUPLICATE become 'Reject ticket' (Δ11). Repeated terminal
        events collapse into one.
  Scenario C - AI decision support = B plus
    C1  'Score compliance risk' (automated) after registration for every case.
    C2  'Review risk alert' (team lead, manual) for cases the logistic-regression model flags.

Usage: python tobe_replay.py events.csv out_dir
"""
import sys, os, json
import numpy as np, pandas as pd
from datetime import timedelta

src = sys.argv[1]; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
x = pd.read_csv(src, parse_dates=["timestamp"]).sort_values(["case", "timestamp"])
TERM = {"Closed", "RESOLVED", "VERIFIED", "INVALID", "DUPLICATE"}
AUTO = {"Create ticket", "Request confirmation", "Close ticket", "Score compliance risk"}
WINDOW = timedelta(hours=72)

cases = {c: list(zip(g.activity, g.timestamp, g.resource.fillna("Unknown"))) for c, g in x.groupby("case", sort=False)}

# ---- Scenario C flags: logistic regression exactly as in Task 4 (fit on the earliest 80% of cases)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
rows = []
for c, ev in cases.items():
    acts = [e[0] for e in ev]; times = [e[1] for e in ev]; res = [e[2] for e in ev]
    r1 = "Resolve ticket" in acts and ("Take in charge ticket" not in acts or acts.index("Take in charge ticket") > acts.index("Resolve ticket"))
    r2 = "Take in charge ticket" in acts and ("Assign seriousness" not in acts or acts.index("Assign seriousness") > acts.index("Take in charge ticket"))
    r3 = acts[-1] not in TERM
    k = min(2, len(ev)); pref = acts[:k]
    rows.append(dict(case=c, start=times[0], target=int(r1 or r2 or r3), first_activity=pref[0],
                     second_activity=pref[1] if k > 1 else "NONE", current_resource=res[k - 1],
                     elapsed_h=(times[k - 1] - times[0]).total_seconds() / 3600 if k > 1 else 0, prefix_events=k,
                     triage_seen=int("Assign seriousness" in pref), ownership_seen=int("Take in charge ticket" in pref),
                     wait_seen=int("Wait" in pref)))
d = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
cut = int(len(d) * .8)
cat = ["first_activity", "second_activity", "current_resource"]
num = ["elapsed_h", "prefix_events", "triage_seen", "ownership_seen", "wait_seen"]
pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                         ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num)])
lr = Pipeline([("pre", pre), ("m", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))])
lr.fit(d.iloc[:cut][cat + num], d.iloc[:cut].target)
d["flag"] = lr.predict(d[cat + num])
flagged = set(d.loc[d.flag == 1, "case"])
test_flag_rate = d.iloc[cut:].flag.mean()


def shift(seq, i, delta):
    """move events i.. earlier by delta"""
    return seq[:i] + [(a, t - delta, r, m) for a, t, r, m in seq[i:]]


def scen_A(ev, stats):
    t0 = ev[0][1]
    seq = []
    for a, t, r in ev:
        if a == "Insert ticket":
            stats["insert_merged"] += 1; continue
        seq.append((a, t, r, True))
    acts = [e[0] for e in seq]
    if "Assign seriousness" not in acts:
        stats["registration_added"] += 1           # triage missing -> mandatory at registration
    else:
        fa = acts.index("Assign seriousness")
        if "Take in charge ticket" in acts[:fa] or "Resolve ticket" in acts[:fa]:
            stats["triage_moved"] += 1             # late triage moved to registration (no saving)
    out = [("Assign seriousness", t0, seq[0][2] if seq else "Unknown", True)]
    first = True
    j = 0
    while j < len(seq):
        a, t, r, m = seq[j]
        if a == "Assign seriousness":
            if first:
                first = False; j += 1; continue    # becomes the registration placed at t0
            prev = out[-1]
            if prev[0] == "Assign seriousness":    # immediate re-triage: its waiting gap disappears
                gap = t - prev[1]
                if gap.total_seconds() > 0:
                    seq = shift(seq, j + 1, gap); stats["wait_removed_d"] += gap.total_seconds() / 86400
            stats["retriage_removed"] += 1
            j += 1; continue
        out.append((a, t, r, m)); j += 1
    return out


def scen_B(ev, stats, c):
    seq = scen_A(ev, stats)
    # B3/B4: immediate repeats of Take in charge (re-assignment) and Resolve ticket (re-resolve) removed
    j = 1
    while j < len(seq):
        a, t, r, m = seq[j]
        if a in ("Take in charge ticket", "Resolve ticket") and seq[j - 1][0] == a:
            gap = t - seq[j - 1][1]
            stats["reassign_removed" if a == "Take in charge ticket" else "dup_resolve_removed"] += 1
            if gap.total_seconds() > 0:
                stats["wait_removed_d"] += gap.total_seconds() / 86400
            seq = seq[:j] + [(b, u - gap, q, n) for b, u, q, n in seq[j + 1:]]
            continue
        j += 1
    out = [("Create ticket", seq[0][1], "System", False)]
    j = 0
    owner = False
    while j < len(seq):
        a, t, r, m = seq[j]
        prev = out[-1]
        if a == "Take in charge ticket":
            owner = True
        if a == "Resolve ticket":
            if not owner:                                          # R1 block -> owner recorded first
                out.append(("Take in charge ticket", t, r, True)); stats["owner_added"] += 1; owner = True
            out.append((a, t, r, m))
            out.append(("Request confirmation", t, "System", False))
            nxt = seq[j + 1] if j + 1 < len(seq) else None
            if nxt is None:                                        # stopped at Resolve -> auto-close
                out.append(("Close ticket", t + WINDOW, "System", False)); stats["autoclose_of_stalled"] += 1
            elif nxt[0] in ("Closed", "RESOLVED", "VERIFIED"):
                gap = nxt[1] - t
                keep = min(gap, WINDOW)
                removed = gap - keep
                stats["closure_manual_replaced"] += 1
                stats["wait_removed_d"] += removed.total_seconds() / 86400
                out.append(("Close ticket", t + keep, "System", False))
                seq = shift(seq, j + 2, removed)
                j += 2; continue
            j += 1; continue
        if a in TERM:
            lab = "Reject ticket" if a in ("INVALID", "DUPLICATE") else "Close ticket"
            if prev[0] in ("Close ticket", "Reject ticket"):     # repeated terminal status
                gap = t - prev[1]; seq = shift(seq, j + 1, gap)
                stats["wait_removed_d"] += max(gap.total_seconds(), 0) / 86400
                stats["terminal_collapsed"] += 1; j += 1; continue
            if lab == "Close ticket":
                stats["closure_manual_replaced"] += 1
                out.append(("Close ticket", t, "System", False))
            else:
                out.append(("Reject ticket", t, r, True))
            j += 1; continue
        out.append((a, t, r, m)); j += 1
    return out


def scen_C(ev, stats, c):
    seq = scen_B(ev, stats, c)
    out = []
    for i, e in enumerate(seq):
        out.append(e)
        if e[0] == "Assign seriousness" and i <= 1:
            out.append(("Score compliance risk", e[1], "System", False))
            if c in flagged:
                out.append(("Review risk alert", e[1], "Team lead", True)); stats["alerts"] += 1
    return out


def metrics(logs, complete_cases):
    acts = set(); variants = {}
    dur, touches, redundant = [], 0, 0
    r1 = r2 = r3 = 0; viol = 0
    for c, seq in logs.items():
        a = [e[0] for e in seq]
        acts.update(a)
        variants[tuple(a)] = variants.get(tuple(a), 0) + 1
        if c in complete_cases:
            dur.append((seq[-1][1] - seq[0][1]).total_seconds() / 86400)
        human = [e[0] for e in seq if e[3]]
        touches += len(human)
        redundant += len(human) - len(set(human))
        v1 = "Resolve ticket" in a and ("Take in charge ticket" not in a or a.index("Take in charge ticket") > a.index("Resolve ticket"))
        v2 = "Take in charge ticket" in a and ("Assign seriousness" not in a or a.index("Assign seriousness") > a.index("Take in charge ticket"))
        v3 = a[-1] not in TERM | {"Close ticket", "Reject ticket"}
        r1 += v1; r2 += v2; r3 += v3; viol += (v1 or v2 or v3)
    n = len(logs)
    vc = sorted(variants.values(), reverse=True)
    return dict(activities=len(acts), activity_list=sorted(acts), variants=len(variants),
                top1_share=vc[0] / n, top10_share=sum(vc[:10]) / n,
                mean_ct=float(np.mean(dur)), median_ct=float(np.median(dur)), p90_ct=float(np.percentile(dur, 90)),
                touches_per_case=touches / n, redundant_human_events=redundant,
                r1=int(r1), r2=int(r2), r3=int(r3), violators=int(viol), compliance=1 - viol / n,
                rework_case_share=sum(1 for s in logs.values() if len([e[0] for e in s if e[3]]) != len(set(e[0] for e in s if e[3]))) / n)


complete = {c for c, ev in cases.items() if ev[-1][0] in TERM}
asis = {c: [(a, t, r, True) for a, t, r in ev] for c, ev in cases.items()}
res = {"AS-IS": metrics(asis, complete)}
logs = {}
for s, fn in (("A", lambda ev, st, c: scen_A(ev, st)), ("B", scen_B), ("C", scen_C)):
    st = dict(insert_merged=0, retriage_removed=0, registration_added=0, triage_moved=0, reassign_removed=0, dup_resolve_removed=0,
              owner_added=0, closure_manual_replaced=0, autoclose_of_stalled=0, terminal_collapsed=0,
              wait_removed_d=0.0, alerts=0)
    logs[s] = {c: fn(ev, st, c) for c, ev in cases.items()}
    res[s] = metrics(logs[s], complete); res[s]["rules"] = st
    # export transformed log
    rows = [(c, a, r, t.isoformat(), "manual" if m else "automated") for c, seq in logs[s].items() for a, t, r, m in seq]
    pd.DataFrame(rows, columns=["case", "activity", "resource", "timestamp", "touch"]).to_csv(
        f"{OUT}/tobe_log_scenario_{s}.csv", index=False)
res["C_model"] = dict(flagged_cases=len(flagged), flag_rate_all=len(flagged) / len(cases), test_flag_rate=float(test_flag_rate))
res["AS-IS"]["total_wait_d"] = float(sum((ev[-1][1] - ev[0][1]).total_seconds() for ev in cases.values()) / 86400)

json.dump(res, open(f"{OUT}/replay_results.json", "w"), indent=1, default=str)
for k in ("AS-IS", "A", "B", "C"):
    m = res[k]
    print(f"{k:5s} act {m['activities']:2d} var {m['variants']:3d} meanCT {m['mean_ct']:.2f} medCT {m['median_ct']:.2f} "
          f"touch {m['touches_per_case']:.3f} redund {m['redundant_human_events']} rework% {m['rework_case_share']*100:.1f} "
          f"R1 {m['r1']} R2 {m['r2']} R3 {m['r3']} viol {m['violators']} comp {m['compliance']*100:.2f}% top1 {m['top1_share']*100:.1f}%")
    if "rules" in m:
        print("      ", {a: (round(b, 1) if isinstance(b, float) else b) for a, b in m["rules"].items()})
print(res["C_model"]); print("B activities:", res["B"]["activity_list"])
