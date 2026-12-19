"""Regenerate Tables 1-7 of the report from results/*.csv (Table 8 is qualitative and reuses numbers from Tables 2-7).
Usage: python scripts/tables.py            (all tables)
       python scripts/tables.py --table 3  (one table)
Writes results/tables/table<N>.csv and prints each table."""
import argparse, csv, json, os
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(ROOT, "results"); OUT = os.path.join(RES, "tables")
os.makedirs(OUT, exist_ok=True)
main = pd.read_csv(os.path.join(RES, "per_seed_main.csv"))
PAPER_HEADLINE, PAPER_TL = 89.44, 88.65
FROZEN = "authors' code: lowest val loss, patience 10, max 50 ep"
def acc(model, protocol=None):
    d = main[main.model == model]
    if protocol: d = d[d.protocol == protocol]
    return d.sort_values("seed")
def msd(x): x = np.asarray(x, float); return x.mean(), x.std(ddof=1)
def save(n, df): df.to_csv(os.path.join(OUT, f"table{n}.csv"), index=False); print(f"\nTable {n}\n" + df.to_string(index=False))

def hyper():
    save(1, pd.read_csv(os.path.join(RES, "hyperparameters.csv")))

def table1():
    rows = []
    for label, model, prot, ref in [("LightCDC (frozen) vs headline", "LightCDC (frozen)", FROZEN, PAPER_HEADLINE),
                                    ("LightCDC (frozen) vs paper TL", "LightCDC (frozen)", FROZEN, PAPER_TL),
                                    ("LightCDC (frozen), paper text rule", "LightCDC (frozen)", "paper text: highest val acc, patience 15, max 100 ep", PAPER_HEADLINE),
                                    ("LightCDC (scratch) vs headline", "LightCDC (scratch)", None, PAPER_HEADLINE)]:
        a = acc(model, prot).accuracy.values; m, s = msd(a)
        rows.append([label, ref, f"{m:.2f} +/- {s:.2f}", round(m - ref, 2), round((ref - m) / s, 1), f"{stats.ttest_1samp(a, ref).pvalue:.2g}"])
    save(2, pd.DataFrame(rows, columns=["configuration", "paper", "this work", "gap (pts)", "gap/SD", "one-sample p"]))

def table2():
    cost = pd.read_csv(os.path.join(RES, "cost.csv")).set_index("model")
    ref = acc("LightCDC (frozen)", FROZEN).accuracy.values; rows = []
    for model in ["LightCDC (frozen)", "ShuffleNetV2-0.5 + linear", "EfficientNet-B0 + linear", "MobileNetV2 + linear", "GoogLeNet + linear", "LightCDC (scratch)"]:
        d = acc(model, FROZEN if model == "LightCDC (frozen)" else None)
        m, s = msd(d.accuracy); fm, fs = msd(d.f1)
        p = "" if model == "LightCDC (frozen)" else f"{stats.ttest_ind(ref, d.accuracy.values, equal_var=False).pvalue:.1g}"
        c = cost.loc[model]
        rows.append([model, f"{m:.2f} +/- {s:.2f}", f"{fm:.2f} +/- {fs:.2f}", "" if not p else round(m - ref.mean(), 2), p,
                     int(c.params_total), int(c.params_trainable), round(c.gmacs_256, 3), round(d.best_epoch.mean(), 1)])
    save(3, pd.DataFrame(rows, columns=["method", "accuracy", "F1", "delta vs LightCDC", "Welch p", "params total", "params trainable", "GMACs@256", "mean best epoch"]))

def table3():
    cm = pd.read_csv(os.path.join(RES, "confusion_matrices_6D.csv"))
    paper = pd.read_csv(os.path.join(RES, "confusion_matrices.csv")).iloc[0]
    rows = [["Paper, LightCDC (single run)", (paper.iloc[1] + paper.iloc[4]) / 20, paper.iloc[1] / 10, paper.iloc[4] / 10, paper.iloc[3], paper.iloc[2]]]
    for _, r in cm.iterrows():
        rows.append([f"LightCDC (frozen), seed {r.seed}", (r.iloc[1] + r.iloc[4]) / 20, r.iloc[1] / 10, r.iloc[4] / 10, r.iloc[3], r.iloc[2]])
    df = pd.DataFrame(rows, columns=["run", "accuracy", "recall damaged", "recall non-damaged", "ND->D", "D->ND"])
    mean = df.iloc[1:, 1:].mean(); sd = df.iloc[1:, 1:].std(ddof=1)
    df.loc[len(df)] = ["LightCDC (frozen), mean"] + [round(v, 2) for v in mean]
    df.loc[len(df)] = ["LightCDC (frozen), SD"] + [round(v, 2) for v in sd]
    save(5, df)

def table4():
    cl = pd.read_csv(os.path.join(RES, "cl_interventions.csv")); base = cl[cl.condition == "Baseline (all labels)"].sort_values("seed").accuracy.values; rows = []
    for c in cl.condition.unique():
        a = cl[cl.condition == c].sort_values("seed").accuracy.values; m, s = msd(a)
        if c.startswith("Baseline"): rows.append([c, f"{m:.2f} +/- {s:.2f}", "", ""]); continue
        d = a - base; rows.append([c, f"{m:.2f} +/- {s:.2f}", f"{d.mean():+.2f}", f"{stats.ttest_rel(a, base).pvalue:.2g}"])
    save(6, pd.DataFrame(rows, columns=["condition", "accuracy", "delta vs baseline (paired)", "paired p"]))

def table5():
    au = pd.read_csv(os.path.join(RES, "blind_audit.csv")); rows = []
    for _, r in au.iterrows():
        lo, hi = proportion_confint(r.judged_wrong, r.decided, method="wilson")
        rows.append([r.audit_set, r.group, f"{r.judged_wrong}/{r.decided}", f"{100*r.judged_wrong/r.decided:.1f}", f"{100*lo:.1f}-{100*hi:.1f}", r.fisher_p_two_sided])
    save("7a", pd.DataFrame(rows, columns=["audit set", "group", "judged wrong / decided", "rate %", "Wilson 95% CI", "Fisher p (flagged vs control)"]))
    ta = pd.read_csv(os.path.join(RES, "test_audit_per_seed.csv")); s = json.load(open(os.path.join(RES, "label_noise_summary.json")))
    rate = s["test_flagged_judged_wrong"] / s["test_flagged"]; lo, hi = proportion_confint(s["test_flagged_judged_wrong"], s["test_flagged"], method="wilson")
    m = ta.test_acc.mean(); k = s["test_flagged"] / 2000 * 100
    rows = [["test images flagged by CL", s["test_flagged"]], ["baseline errors per seed (mean)", ta.errors.mean()],
            ["of which on flagged images", ta.errors_on_flagged.mean()], ["share of errors on flagged (%)", round(100 * (ta.errors_on_flagged / ta.errors).mean(), 1)],
            ["official test accuracy (mean)", round(m, 2)], ["flagged-only correction at audit rate", f"{m + rate*k:.2f} ({m + lo*k:.2f}-{m + hi*k:.2f})"],
            ["flagged-only correction, all flags wrong", round(ta.acc_if_all_flagged_wrong.mean(), 2)],
            ["estimated wrong test labels (notebook 7.8)", f"{s['test_estimated_wrong_labels']['estimate']} ({s['test_estimated_wrong_labels']['interval95'][0]}-{s['test_estimated_wrong_labels']['interval95'][1]})"],
            ["estimated wrong train labels (notebook 7.4)", f"{s['train_estimated_wrong_labels']['estimate']} ({s['train_estimated_wrong_labels']['interval95'][0]}-{s['train_estimated_wrong_labels']['interval95'][1]})"]]
    save("7b", pd.DataFrame(rows, columns=["quantity", "value"]))

def sensitivity():
    sv = pd.read_csv(os.path.join(RES, "sensitivity_6F.csv"))
    g = sv.groupby(["learning_rate", "batch_size"]).accuracy.agg(["mean", lambda x: x.std(ddof=1), "count"]).round(2)
    g.columns = ["test acc mean", "SD", "seeds"]
    summ = pd.read_csv(os.path.join(RES, "sensitivity_6F_summary.csv")).set_index(["learning_rate", "batch_size"])
    g = g.join(summ.drop(columns="source_cell"))
    g["check: mean - paper"] = (g["test acc mean"] - g["paper_with_TL"]).round(2)
    g.reset_index().to_csv(os.path.join(OUT, "table4.csv"), index=False); print("\nTable 4 (and Fig. 2 data)\n" + g.to_string())
    lr = g.xs(64, level="batch_size")["test acc mean"]; bs = g.xs(0.001, level="learning_rate")["test acc mean"]
    print(f"spread across learning rates: {lr.max()-lr.min():.2f} pts; across batch sizes: {bs.max()-bs.min():.2f} pts")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--table", default="all"); t = ap.parse_args().table
    fns = {"1": hyper, "2": table1, "3": table2, "4": sensitivity, "5": table3, "6": table4, "7": table5}
    for k, f in fns.items():
        if t in ("all", k): f()
