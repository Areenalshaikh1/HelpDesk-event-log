"""Task 4 - predictive compliance monitoring (v2).

Same target, prefix features, chronological case-level split and models as
predictive_analysis.py, plus: confusion matrices, feature importance
(standardised logistic-regression coefficients, impurity importance for the tree
models, and permutation importance on the test set for every model), and a
check of how many test violations are already visible inside the 2-event prefix.

Usage:  python predictive_analysis_v2.py events.csv out_dir
events.csv columns: case, activity, resource, timestamp
"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix)

src = sys.argv[1] if len(sys.argv) > 1 else "events.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(OUT, exist_ok=True)

x = pd.read_csv(src, parse_dates=["timestamp"]).sort_values(["case", "timestamp"])
terminal = {"Closed", "RESOLVED", "VERIFIED", "INVALID", "DUPLICATE"}
rows = []
for case, g in x.groupby("case", sort=False):
    acts = g.activity.tolist(); times = g.timestamp.tolist(); res = g.resource.fillna("Unknown").tolist()
    r1 = ("Resolve ticket" in acts and ("Take in charge ticket" not in acts or
                                        acts.index("Take in charge ticket") > acts.index("Resolve ticket")))
    r2 = ("Take in charge ticket" in acts and ("Assign seriousness" not in acts or
                                               acts.index("Assign seriousness") > acts.index("Take in charge ticket")))
    r3 = acts[-1] not in terminal
    y = int(r1 or r2 or r3)
    k = min(2, len(g)); pref = acts[:k]
    # is the violation already observable inside the prefix?
    vis_r1 = "Resolve ticket" in pref and ("Take in charge ticket" not in pref or
                                           pref.index("Take in charge ticket") > pref.index("Resolve ticket"))
    vis_r2 = "Take in charge ticket" in pref and ("Assign seriousness" not in pref or
                                                  pref.index("Assign seriousness") > pref.index("Take in charge ticket"))
    rows.append({"case": case, "start": times[0], "target": y, "r1": int(r1), "r2": int(r2), "r3": int(r3),
                 "visible_in_prefix": int(vis_r1 or vis_r2),
                 "first_activity": pref[0], "second_activity": pref[1] if len(pref) > 1 else "NONE",
                 "current_resource": res[k - 1],
                 "elapsed_h": (times[k - 1] - times[0]).total_seconds() / 3600 if k > 1 else 0,
                 "prefix_events": k, "triage_seen": int("Assign seriousness" in pref),
                 "ownership_seen": int("Take in charge ticket" in pref), "wait_seen": int("Wait" in pref)})
d = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
cut = int(len(d) * .8); train = d.iloc[:cut]; test = d.iloc[cut:]
cat = ["first_activity", "second_activity", "current_resource"]
num = ["elapsed_h", "prefix_events", "triage_seen", "ownership_seen", "wait_seen"]
FEATS = cat + num
pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                         ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num)])
models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced",
                                            random_state=42, n_jobs=-1),
}
try:
    from xgboost import XGBClassifier
    models["XGBoost"] = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=.05, subsample=.9,
                                      colsample_bytree=.9, eval_metric="logloss", random_state=42,
                                      scale_pos_weight=max(1, (train.target == 0).sum() / (train.target == 1).sum()))
except ImportError:
    print("xgboost not installed - XGBoost row kept from the original run (model_results.csv)")

results, perm_rows, fitted = [], [], {}
for name, m in models.items():
    p = Pipeline([("pre", pre), ("m", m)])
    p.fit(train[FEATS], train.target)
    fitted[name] = p
    pred = p.predict(test[FEATS]); prob = p.predict_proba(test[FEATS])[:, 1]
    tn, fp, fn, tp = confusion_matrix(test.target, pred, labels=[0, 1]).ravel()
    results.append([name, accuracy_score(test.target, pred), precision_score(test.target, pred, zero_division=0),
                    recall_score(test.target, pred, zero_division=0), f1_score(test.target, pred, zero_division=0),
                    roc_auc_score(test.target, prob), tn, fp, fn, tp])
    # permutation importance on the raw input columns (drop in F1, 30 repeats)
    pi = permutation_importance(p, test[FEATS], test.target, scoring="f1", n_repeats=30, random_state=42, n_jobs=-1)
    for f, mu, sd in zip(FEATS, pi.importances_mean, pi.importances_std):
        perm_rows.append([name, f, mu, sd])
    # subset check: violations NOT yet visible in the prefix
    sub = test[(test.visible_in_prefix == 0)]
    sp = p.predict(sub[FEATS])
    tn2, fp2, fn2, tp2 = confusion_matrix(sub.target, sp, labels=[0, 1]).ravel()
    results[-1] += [len(sub), int(sub.target.sum()), tp2, fn2, fp2,
                    recall_score(sub.target, sp, zero_division=0), f1_score(sub.target, sp, zero_division=0)]

cols = ["Model", "Accuracy", "Precision", "Recall", "F1", "AUC", "TN", "FP", "FN", "TP",
        "hidden_n", "hidden_pos", "hidden_TP", "hidden_FN", "hidden_FP", "hidden_recall", "hidden_F1"]
out = pd.DataFrame(results, columns=cols)
out.to_csv(f"{OUT}/model_results_v2.csv", index=False)
pd.DataFrame(perm_rows, columns=["Model", "Feature", "F1_drop_mean", "F1_drop_std"]).to_csv(
    f"{OUT}/feature_importance_permutation.csv", index=False)

# logistic-regression coefficients (one-hot levels + standardised numerics)
lr = fitted["Logistic Regression"]
names = lr.named_steps["pre"].get_feature_names_out()
coef = lr.named_steps["m"].coef_[0]
lrc = pd.DataFrame({"term": names, "coef": coef, "odds_ratio": np.exp(coef)}).sort_values("coef", key=abs, ascending=False)
lrc.to_csv(f"{OUT}/feature_importance_lr_coefficients.csv", index=False)

# impurity importance for tree models, aggregated back to the raw columns
imp_rows = []
for name in ("Decision Tree", "Random Forest"):
    p = fitted[name]
    nm = p.named_steps["pre"].get_feature_names_out()
    fi = p.named_steps["m"].feature_importances_
    for t, v in zip(nm, fi):
        raw = t.split("__", 1)[1]
        base = next((c for c in cat if raw.startswith(c + "_")), raw)
        imp_rows.append([name, base, t, v])
pd.DataFrame(imp_rows, columns=["Model", "Feature", "Term", "Importance"]).to_csv(
    f"{OUT}/feature_importance_impurity.csv", index=False)

summary = dict(cases=len(d), train=len(train), test=len(test), train_pos_rate=float(train.target.mean()),
               test_pos=int(test.target.sum()), test_pos_rate=float(test.target.mean()),
               test_visible_in_prefix=int(test.visible_in_prefix.sum()),
               test_pos_visible=int(((test.visible_in_prefix == 1) & (test.target == 1)).sum()),
               test_rule_counts=dict(r1=int(test.r1.sum()), r2=int(test.r2.sum()), r3=int(test.r3.sum())))
json.dump(summary, open(f"{OUT}/predictive_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
print(out.round(4).to_string(index=False))
