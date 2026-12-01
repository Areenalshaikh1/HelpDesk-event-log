"""Digital Transformation Score (DTS) - full analysis pipeline.

Steps
  1. Case table: AS-IS case measures + per-case replay of Scenario B (observed savings).
  2. Process segments: calendar quarter x product line (>= 30 cases).
  3. 13 indicators in five dimensions per segment, and for the AS-IS / A / B / C logs.
  4. Min-max normalisation (direction-aware) and data-driven weights (Entropy, CRITIC).
  5. DTS, dimension scores and maturity levels.
  6. Validation: discrimination, predictive validity, leave-one-dimension-out, value relation,
     benchmark rankings, weight sensitivity (Dirichlet), bootstrap stability, scenario ranking.
  7. Predictive layer: ML models that predict delay reduction, compliance improvement and ROI of
     Scenario B from segment characteristics, with exact Shapley (SHAP) attributions by dimension.

Run:  python dts_analysis.py   (from the repository root; needs data/events.csv, data/helpdesk_raw.csv
      and outputs/replay/tobe_log_scenario_{A,B,C}.csv produced by tobe_replay.py)
"""
import os, sys, json, itertools, math
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from replay_core import scen_B, TERM  # noqa: E402

OUT = os.path.join(ROOT, "outputs"); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(42)

# ---------------------------------------------------------------- parameters (Assignment 2, unchanged)
P = dict(rate=35.0, admin_h=0.10, rework_h=0.50, violation_h=1.0, realisation=0.95,
         invest_B=12000.0, recur_B=2000.0, horizon=3, min_cases=30)
END = TERM | {"Close ticket", "Reject ticket"}

# ---------------------------------------------------------------- 1. load
ev = pd.read_csv(os.path.join(ROOT, "data", "events.csv"), parse_dates=["timestamp"]).sort_values(["case", "timestamp", "idx"])
ev["resource"] = ev["resource"].fillna("Unknown")
raw = pd.read_csv(os.path.join(ROOT, "data", "helpdesk_raw.csv")).groupby("Case ID").first()
cases = {c: list(zip(g.activity, g.timestamp, g.resource)) for c, g in ev.groupby("case", sort=False)}


def case_measures(seq):
    """seq: list of (activity, timestamp, resource, manual)."""
    a = [e[0] for e in seq]
    human = [e for e in seq if e[3]]
    ha = [e[0] for e in human]
    complete = a[-1] in END
    cyc = (seq[-1][1] - seq[0][1]).total_seconds() / 86400
    v1 = "Resolve ticket" in a and ("Take in charge ticket" not in a or a.index("Take in charge ticket") > a.index("Resolve ticket"))
    v2 = "Take in charge ticket" in a and ("Assign seriousness" not in a or a.index("Assign seriousness") > a.index("Take in charge ticket"))
    v3 = not complete
    # closure wait: last resolve -> terminal
    cw = np.nan
    if complete and "Resolve ticket" in a:
        i = len(a) - 1 - a[::-1].index("Resolve ticket")
        cw = (seq[-1][1] - seq[i][1]).total_seconds() / 86400
    tic = np.nan
    if "Take in charge ticket" in a:
        tic = (seq[a.index("Take in charge ticket")][1] - seq[0][1]).total_seconds() / 3600
    res = [e[2] for e in human]
    hand = sum(1 for x, y in zip(res, res[1:]) if x != y)
    return dict(complete=complete, cycle_d=cyc if complete else np.nan, violator=int(v1 or v2 or v3),
                rework=int(len(ha) != len(set(ha))), redundant=len(ha) - len(set(ha)), touches=len(human),
                variant="|".join(a), closure_wait_d=cw, tic_h=tic, handovers=hand,
                resources=res, res_days={(e[2], e[1].date()) for e in human})


rows, brow = [], []
for c, e in cases.items():
    seq = [(x[0], x[1], x[2], True) for x in e]
    m = case_measures(seq); m["case"] = c; m["start"] = e[0][1]
    rows.append(m)
    st = dict(insert_merged=0, retriage_removed=0, registration_added=0, triage_moved=0, reassign_removed=0,
              dup_resolve_removed=0, owner_added=0, closure_manual_replaced=0, autoclose_of_stalled=0,
              terminal_collapsed=0, wait_removed_d=0.0, alerts=0)
    sb = scen_B(e, st, c)
    mb = case_measures(sb)
    brow.append(dict(case=c, b_cycle_d=mb["cycle_d"] if m["complete"] else np.nan, b_violator=mb["violator"],
                     b_touches=mb["touches"], **{f"st_{k}": v for k, v in st.items()}))
C = pd.DataFrame(rows).merge(pd.DataFrame(brow), on="case")
# observed savings per case (hours), A2 effort parameters, traced to replay counts
C["hours_saved"] = (C.st_retriage_removed * P["rework_h"] + C.st_insert_merged * P["admin_h"]
                    - C.st_registration_added * P["admin_h"] + C.st_reassign_removed * P["rework_h"]
                    + C.st_dup_resolve_removed * P["admin_h"] + C.st_closure_manual_replaced * P["admin_h"]
                    - C.st_owner_added * P["admin_h"]
                    + ((C.violator == 1) & (C.b_violator == 0)) * P["violation_h"] * P["realisation"])
C["value_eur"] = C.hours_saved * P["rate"]
N = len(C); annual_cases = N / 4
cost_per_case = (P["invest_B"] + P["recur_B"] * P["horizon"]) / (annual_cases * P["horizon"])

# attributes
for col in ["product", "service_level", "service_type", "workgroup", "seriousness_2"]:
    C[col] = C.case.map(raw[col])
C["product_line"] = C["product"].where(C["product"].isin(["Value 1", "Value 2", "Value 3"]), "Other")
C["product_line"] = C["product_line"].map({"Value 1": "P1", "Value 2": "P2", "Value 3": "P3", "Other": "P-other"})
C["quarter"] = C.start.dt.tz_localize(None).dt.to_period("Q").astype(str)
C["segment"] = C.quarter + " " + C.product_line
TOP_VARIANT = C.variant.value_counts().index[0]

# ---------------------------------------------------------------- 2-3. indicators
IND = [  # code, dimension, label, direction (+1 higher is better)
    ("OE1", "OE", "Median cycle time (days)", -1),
    ("OE2", "OE", "Mean closure wait (days)", -1),
    ("OE3", "OE", "Median time to ownership (hours)", -1),
    ("PQC1", "PQC", "Rule compliance rate", +1),
    ("PQC2", "PQC", "Rework rate", -1),
    ("PQC3", "PQC", "Normalised variant entropy", -1),
    ("AR1", "AR", "Manual touches per case", -1),
    ("AR2", "AR", "Main-path share", +1),
    ("RP1", "RP", "Top-3 resource share", -1),
    ("RP2", "RP", "Workload Gini", -1),
    ("RP3", "RP", "Handovers per case", -1),
    ("BV1", "BV", "Closed cases per resource-day", +1),
    ("BV2", "BV", "Observed handling cost per closed case (EUR)", -1),
]
CODES = [i[0] for i in IND]; DIM = {i[0]: i[1] for i in IND}; DIRN = {i[0]: i[3] for i in IND}
LABEL = {i[0]: i[2] for i in IND}; DIMS = ["OE", "PQC", "AR", "RP", "BV"]
DIMNAME = dict(OE="Operational Efficiency", PQC="Process Quality & Compliance", AR="Automation Readiness",
               RP="Resource Performance", BV="Business Value (realised)")


def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())) if n and x.sum() else 0.0


def indicators(df, top=None):
    """top: reference main path (default: dominant AS-IS variant; scenario logs use their own)."""
    top = TOP_VARIANT if top is None else top
    n = len(df)
    res = [r for rs in df.resources for r in rs if r not in ("System",)]
    vc = pd.Series(res).value_counts()
    vv = df.variant.value_counts(normalize=True)
    ent = float(-(vv * np.log(vv)).sum() / np.log(n)) if n > 1 else 0.0
    closed = int(df.complete.sum())
    rd = set().union(*df.res_days) if n else set()
    effort_h = (df.touches.sum() * P["admin_h"] + df.redundant.sum() * P["rework_h"] + df.violator.sum() * P["violation_h"])
    return dict(
        OE1=float(df.cycle_d.median()), OE2=float(df.closure_wait_d.mean()), OE3=float(df.tic_h.median()),
        PQC1=1 - df.violator.mean(), PQC2=df.rework.mean(), PQC3=ent,
        AR1=df.touches.mean(), AR2=(df.variant == top).mean(),
        RP1=vc.iloc[:3].sum() / vc.sum(), RP2=gini(vc.values), RP3=df.handovers.mean(),
        BV1=closed / max(len(rd), 1), BV2=effort_h * P["rate"] / max(closed, 1))


seg_sizes = C.segment.value_counts()
SEGS = sorted(seg_sizes[seg_sizes >= P["min_cases"]].index)
X = pd.DataFrame({s: indicators(C[C.segment == s]) for s in SEGS}).T[CODES]
meta = pd.DataFrame({s: dict(quarter=s.split()[0], product_line=s.split()[1], n_cases=int(seg_sizes[s])) for s in SEGS}).T
meta["n_cases"] = meta.n_cases.astype(int)

# scenario logs (whole log): AS-IS and replayed A, B, C
def log_cases(path):
    L = pd.read_csv(path, parse_dates=["timestamp"])
    out = []
    for c, g in L.groupby("case", sort=False):
        seq = list(zip(g.activity, g.timestamp, g.resource.fillna("Unknown"), g.touch == "manual"))
        m = case_measures(seq); m["case"] = c; out.append(m)
    D = pd.DataFrame(out).set_index("case")
    # cycle time only on cases complete in the AS-IS log (as in A2)
    D.loc[~D.index.isin(C.case[C.complete]), "cycle_d"] = np.nan
    return D


SC = {"AS-IS": C.set_index("case")}
for s in "ABC":
    SC[s] = log_cases(os.path.join(OUT, "replay", f"tobe_log_scenario_{s}.csv"))
XS = pd.DataFrame({k: indicators(v, v.variant.value_counts().index[0]) for k, v in SC.items()}).T[CODES]

# ---------------------------------------------------------------- 4. normalisation & weights
LO, HI = X.min(), X.max()


def normalise(df):
    z = (df - LO) / (HI - LO)
    for c in CODES:
        if DIRN[c] < 0:
            z[c] = 1 - z[c]
    return (z.clip(0, 1) * 100)


Z, ZS = normalise(X), normalise(XS)


def entropy_w(z):
    p = (z + 1e-9) / (z + 1e-9).sum()
    e = -(p * np.log(p)).sum() / np.log(len(z))
    d = 1 - e
    return d / d.sum()


def critic_w(z):
    s = z.std(ddof=1); r = z.corr().fillna(0)
    c = s * (1 - r).sum()
    return c / c.sum()


W = pd.DataFrame({
    "Entropy": entropy_w(Z),
    "CRITIC": critic_w(Z),
    "Equal": pd.Series(1 / len(CODES), index=CODES),
    "Guideline": pd.Series({c: dict(OE=.25, PQC=.20, AR=.20, RP=.15, BV=.20)[DIM[c]] / sum(DIM[k] == DIM[c] for k in CODES) for c in CODES}),
})
W["Combined"] = (W.Entropy + W.CRITIC) / 2
WD = W.groupby(pd.Series(DIM)).sum().loc[DIMS]
PRIMARY = "CRITIC"


def dts(z, w):
    return z[CODES].dot(w[CODES])


def dim_scores(z, w):
    return pd.DataFrame({d: z[[c for c in CODES if DIM[c] == d]].dot(w[[c for c in CODES if DIM[c] == d]]) /
                         w[[c for c in CODES if DIM[c] == d]].sum() for d in DIMS})


def level(x):
    return pd.cut(x, [-0.01, 20, 40, 60, 80, 100.01], labels=["Initial", "Emerging", "Developing", "Advanced", "Transforming"])


S = pd.DataFrame({k: dts(Z, W[k]) for k in W.columns})
SS = pd.DataFrame({k: dts(ZS, W[k]) for k in W.columns})
DS = dim_scores(Z, W[PRIMARY]); DSS = dim_scores(ZS, W[PRIMARY])
meta["DTS"] = S[PRIMARY]; meta["level"] = level(meta.DTS)
for d in DIMS:
    meta[d] = DS[d]

# ---------------------------------------------------------------- segment outcomes (targets for value relation & ML)
T = {}
for s in SEGS:
    g = C[C.segment == s]
    T[s] = dict(delay_red_d=float(g.cycle_d.median() - g.b_cycle_d.median()),
                delay_red_pct=float(1 - g.b_cycle_d.median() / g.cycle_d.median()),
                compl_gain_pp=float((g.violator.mean() - g.b_violator.mean()) * 100),
                roi=float(g.value_eur.mean() / cost_per_case - 1))
T = pd.DataFrame(T).T
meta = meta.join(T)

# ---------------------------------------------------------------- 6. validation
V = {}
tau = lambda a, b: float(stats.kendalltau(a, b)[0])
rho = lambda a, b: stats.spearmanr(a, b)

# V1 discrimination: case outcomes by maturity level of their segment
C["level"] = C.segment.map(meta.level.astype(str))
C["DTS"] = C.segment.map(meta.DTS)
cc = C[C.level.notna() & (C.level != "nan")]
V1 = {}
for col in ["cycle_d", "violator", "rework", "touches"]:
    groups = [g[col].dropna().values for _, g in cc.groupby("level")]
    H, p = stats.kruskal(*groups)
    k, n = len(groups), sum(len(x) for x in groups)
    V1[col] = dict(H=float(H), p=float(p), eps2=float((H - k + 1) / (n - k)),
                   by_level=cc.groupby("level")[col].agg(["mean", "median", "count"]).round(3).to_dict("index"))
V["discrimination"] = V1
V["levels_count"] = meta.level.astype(str).value_counts().to_dict()
V["kw_eds_by_product"] = dict(zip(["H", "p"], map(float, stats.kruskal(*[g.DTS.values for _, g in meta.groupby("product_line")]))))
qidx = meta.quarter.map({q: i for i, q in enumerate(sorted(meta.quarter.unique()))})
r = rho(qidx, meta.DTS); V["trend_rho"] = dict(rho=float(r[0]), p=float(r[1]))

# V2 predictive validity: DTS in quarter t vs outcomes of the same product line in t+1
pairs = []
qs = sorted(meta.quarter.unique())
for s in SEGS:
    q, pl = meta.loc[s, "quarter"], meta.loc[s, "product_line"]
    i = qs.index(q)
    if i + 1 < len(qs) and f"{qs[i+1]} {pl}" in meta.index:
        n2 = f"{qs[i+1]} {pl}"
        pairs.append(dict(eds_t=meta.loc[s, "DTS"], ct_t=X.loc[s, "OE1"], comp_t=X.loc[s, "PQC1"],
                          ct_t1=X.loc[n2, "OE1"], comp_t1=X.loc[n2, "PQC1"], cost_t1=X.loc[n2, "BV2"],
                          rework_t1=X.loc[n2, "PQC2"], eds_t1=meta.loc[n2, "DTS"]))
PV = pd.DataFrame(pairs)
V2 = {"n_pairs": len(PV)}
for tgt in ["ct_t1", "comp_t1", "rework_t1", "cost_t1", "eds_t1"]:
    a = rho(PV.eds_t, PV[tgt]); b = rho(PV.ct_t, PV[tgt]); c = rho(PV.comp_t, PV[tgt])
    V2[tgt] = dict(eds_rho=float(a[0]), eds_p=float(a[1]), cycle_only_rho=float(b[0]), compliance_only_rho=float(c[0]))
V["predictive_validity"] = V2

# V3 leave-one-dimension-out (convergent validity)
V3 = {}
for d in DIMS:
    keep = [c for c in CODES if DIM[c] != d]
    w = critic_w(Z[keep]); rest = Z[keep].dot(w)
    a = rho(rest, DS[d]); V3[d] = dict(rho=float(a[0]), p=float(a[1]))
V["leave_one_dimension_out"] = V3

# V4 relation with realised and potential value
V4 = {}
for tgt in ["roi", "delay_red_d", "compl_gain_pp"]:
    a = rho(meta.DTS, meta[tgt]); V4[tgt] = dict(rho=float(a[0]), p=float(a[1]))
a = rho(meta.DTS, X.BV2); V4["handling_cost"] = dict(rho=float(a[0]), p=float(a[1]))
V["value_relation"] = V4

# V5 benchmark rankings (Kendall tau with DTS ranking)
bench = {"KPI-only: median cycle time": -X.OE1, "KPI-only: compliance": X.PQC1,
         "Cost-only: handling cost": -X.BV2, "ROI-only (Scenario B potential, inverse)": -meta.roi,
         "Guideline-weighted score": S.Guideline, "Equal-weighted score": S.Equal,
         "Entropy-weighted score": S.Entropy}
V["benchmark_tau"] = {k: tau(S[PRIMARY], v) for k, v in bench.items()}

# V6 weight sensitivity: Dirichlet random weights
taus = []
for _ in range(10000):
    w = pd.Series(rng.dirichlet(np.ones(len(CODES))), index=CODES)
    taus.append(tau(S[PRIMARY], dts(Z, w)))
taus = np.array(taus)
V["weight_sensitivity"] = dict(median_tau=float(np.median(taus)), p05=float(np.percentile(taus, 5)),
                               p95=float(np.percentile(taus, 95)), share_tau_gt_0_7=float((taus > 0.7).mean()))
# dimension weight +-50% one-at-a-time
oat = {}
for d in DIMS:
    for f in (0.5, 1.5):
        w = W[PRIMARY].copy(); w[[c for c in CODES if DIM[c] == d]] *= f; w /= w.sum()
        oat[f"{d} x{f}"] = tau(S[PRIMARY], dts(Z, w))
V["one_at_a_time_tau"] = oat

# V7 stability: subsampling 80% of cases without replacement (avoids duplicate-case bias of the bootstrap
#    on entropy, concentration and resource-day measures)
Bn = 300
boot = {s: [] for s in SEGS}
segc = {s: C[C.segment == s].reset_index(drop=True) for s in SEGS}
for b in range(Bn):
    xb = pd.DataFrame({s: indicators(g.iloc[rng.choice(len(g), int(round(0.8 * len(g))), replace=False)]) for s, g in segc.items()}).T[CODES]
    eb = dts(normalise(xb), W[PRIMARY])
    for s in SEGS:
        boot[s].append(eb[s])
BT = pd.DataFrame(boot)
meta["DTS_lo"] = BT.quantile(.025); meta["DTS_hi"] = BT.quantile(.975)
same_level = {s: float((level(BT[s]).astype(str) == str(meta.loc[s, "level"])).mean()) for s in SEGS}
meta["level_stability"] = pd.Series(same_level)
rank_b = BT.rank(axis=1, ascending=False)
meta["rank"] = meta.DTS.rank(ascending=False).astype(int)
meta["rank_lo"] = rank_b.quantile(.025).astype(int); meta["rank_hi"] = rank_b.quantile(.975).astype(int)
V["bootstrap"] = dict(B=Bn, mean_ci_width=float((meta.DTS_hi - meta.DTS_lo).mean()),
                      share_level_stable_80=float((meta.level_stability >= .8).mean()),
                      median_level_stability=float(meta.level_stability.median()))

# V8 scenario ranking
sc_tab = pd.DataFrame({"DTS": SS[PRIMARY], "DTS_guideline": SS.Guideline, "level": level(SS[PRIMARY]).astype(str)}).join(DSS)
V["scenario"] = sc_tab.round(2).to_dict("index")
V["scenario_npv_reference"] = {"AS-IS": 0, "A": 409, "B": 7159, "C": -11959}

# ---------------------------------------------------------------- 7. predictive layer (segment level)
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error

F = X.copy(); F["log_volume"] = np.log(meta.n_cases.astype(float))
FEATS = list(F.columns)
GROUPS = {d: [c for c in CODES if DIM[c] == d] for d in DIMS}; GROUPS["Volume"] = ["log_volume"]
MODELS = {"Ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))),
          "RandomForest": lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=42),
          "GradientBoosting": lambda: GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05,
                                                                subsample=0.8, random_state=42)}
TARGETS = {"delay_red_d": "Delay reduction (days, median)", "compl_gain_pp": "Compliance improvement (pp)",
           "roi": "ROI of Scenario B (3 years)"}
ML, BEST, PRED = {}, {}, {}
for t in TARGETS:
    y = meta[t].astype(float).values
    ML[t] = {"baseline_mean_MAE": float(np.mean(np.abs(y - y.mean())))}
    for name, mk in MODELS.items():
        p = cross_val_predict(mk(), F.values, y, cv=LeaveOneOut())
        ML[t][name] = dict(R2=float(r2_score(y, p)), MAE=float(mean_absolute_error(y, p)),
                           spearman=float(stats.spearmanr(y, p)[0]))
        PRED[(t, name)] = p
    BEST[t] = max(MODELS, key=lambda m: ML[t][m]["R2"])
    ML[t]["best"] = BEST[t]


def shapley_groups(model, Xbg, Xexp, groups):
    """Exact interventional Shapley values over feature groups (2^G coalitions)."""
    names = list(groups); G = len(names)
    idx = {g: [FEATS.index(f) for f in groups[g]] for g in names}
    cache = {}

    def v(coal):
        if coal in cache:
            return cache[coal]
        cols = [i for g in coal for i in idx[g]]
        out = np.zeros(len(Xexp))
        for k, xe in enumerate(Xexp):
            Z_ = Xbg.copy(); Z_[:, cols] = xe[cols]
            out[k] = model.predict(Z_).mean()
        cache[coal] = out
        return out
    phi = np.zeros((len(Xexp), G))
    for gi, g in enumerate(names):
        others = [o for o in names if o != g]
        for r_ in range(len(others) + 1):
            for sub in itertools.combinations(others, r_):
                wgt = math.factorial(r_) * math.factorial(G - r_ - 1) / math.factorial(G)
                phi[:, gi] += wgt * (v(tuple(sorted(sub + (g,)))) - v(tuple(sorted(sub))))
    return pd.DataFrame(phi, columns=names), v(tuple())


SHAP = {}
for t in TARGETS:
    m = MODELS[BEST[t]](); m.fit(F.values, meta[t].astype(float).values)
    phi, base = shapley_groups(m, F.values, F.values, GROUPS)
    phi.index = SEGS
    SHAP[t] = dict(model=BEST[t], base=float(base.mean()), mean_abs=phi.abs().mean().round(4).to_dict(),
                   per_segment=phi.round(4).to_dict("index"))
    # additivity check
    SHAP[t]["max_additivity_error"] = float(np.max(np.abs(phi.sum(1).values + base - m.predict(F.values))))

# ---------------------------------------------------------------- save
meta.round(4).to_csv(os.path.join(OUT, "segment_scores.csv"))
X.round(5).to_csv(os.path.join(OUT, "segment_indicators.csv"))
Z.round(3).to_csv(os.path.join(OUT, "segment_indicators_normalised.csv"))
XS.round(5).to_csv(os.path.join(OUT, "scenario_indicators.csv"))
sc_tab.round(3).to_csv(os.path.join(OUT, "scenario_scores.csv"))
W.round(5).to_csv(os.path.join(OUT, "weights_indicator.csv")); WD.round(5).to_csv(os.path.join(OUT, "weights_dimension.csv"))
PV.round(4).to_csv(os.path.join(OUT, "predictive_validity_pairs.csv"), index=False)
BT.round(3).to_csv(os.path.join(OUT, "subsampling_dts.csv"), index=False)
summary = dict(n_cases=N, n_segments=len(SEGS), segments_cases=int(meta.n_cases.sum()), cost_per_case=cost_per_case,
               totals=dict(hours_saved_total=float(C.hours_saved.sum()), value_eur_total=float(C.value_eur.sum()),
                           roi_overall=float(C.value_eur.mean() / cost_per_case - 1)),
               indicators={c: dict(dimension=DIM[c], label=LABEL[c], direction=DIRN[c], min=float(LO[c]), max=float(HI[c]))
                           for c in CODES},
               weights_indicator=W.round(4).to_dict("index"), weights_dimension=WD.round(4).to_dict("index"),
               validation=V, ml=ML, shap={t: {k: v for k, v in d.items() if k != "per_segment"} for t, d in SHAP.items()},
               dts_stats=dict(mean=float(meta.DTS.mean()), sd=float(meta.DTS.std()), min=float(meta.DTS.min()),
                              max=float(meta.DTS.max())))
json.dump(summary, open(os.path.join(OUT, "dts_results.json"), "w"), indent=1, default=float)
json.dump({t: d["per_segment"] for t, d in SHAP.items()}, open(os.path.join(OUT, "shap_per_segment.json"), "w"), indent=1)
pd.DataFrame({f"{t}|{m}": p for (t, m), p in PRED.items()}, index=SEGS).round(4).to_csv(os.path.join(OUT, "ml_loocv_predictions.csv"))
print(json.dumps({k: summary[k] for k in ["n_segments", "segments_cases", "totals", "dts_stats"]}, indent=1, default=float))
