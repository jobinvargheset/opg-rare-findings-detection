"""Recompute the main numbers of the article from the saved per-detection files. Needs no images, labels or GPU."""
import glob, json, math, os
import numpy as np, pandas as pd
from scipy import stats
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "rerun2_patient_grouped", "results"); R1 = os.path.join(H, "results", "results"); bad = 0
def check(name, got, want, tol=1e-6):
    global bad; ok = abs(got - want) <= tol; bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got:.4f} (expected {want:.4f})")

# Folds: no identified patient in two parts
g = {str(u): f"g{i}" for i, q in enumerate(json.load(open(os.path.join(H, "analysis", "same_patient_groups.json")))) for u in q}; pat = lambda u: g.get(str(u), str(u))
fo = json.load(open(os.path.join(R, "folds.json"))); shared = 0
for r in fo:
    for f in fo[r]:
        a, b, c = ({pat(u) for u in fo[r][f][k]} for k in ("train", "val", "test")); shared += len(a & b) + len(a & c) + len(b & c)
U = {str(u) for f in fo["0"] for u in fo["0"][f]["test"]}
check("second run, patients in more than one part", shared, 0); check("radiographs", len(U), 230); check("patients at most", len({pat(u) for u in U}), 213)
f1 = json.load(open(os.path.join(R1, "folds.json"))); dev = {(r, f): {pat(v) for k in ("train", "val") for v in f1[r][f][k]} for r in f1 for f in f1[r]}
for r, w in (("0", 27), ("1", 29)): check(f"first run, repeat {int(r)+1}, test radiographs of a patient seen in development", sum(pat(u) in dev[r, f] for f in f1[r] for u in f1[r][f]["test"]), w)

# Metrics files against the table, and D-ECE from the detections
d = pd.read_csv(os.path.join(R, "per_run.csv")).set_index("job"); P = {os.path.basename(os.path.dirname(p)): pd.read_csv(p, dtype={"img": str}) for p in glob.glob(os.path.join(R, "runs", "*", "preds_test.csv.gz"))}
check("trained models", len(P), 45)
check("largest mAP difference, metrics files and table", max(abs(json.load(open(os.path.join(R, "runs", j, "metrics.json")))["map50"] - d.map50[j]) for j in P), 0)
def dece(c, t):
    i = np.minimum((c * 10).astype(int), 9); return sum((i == k).mean() * abs(t[i == k].mean() - c[i == k].mean()) for k in range(10) if (i == k).any())
check("largest D-ECE difference, detections and table", max(abs(dece(q[c].values, q.tp.values) - d[k][j]) for j, q in P.items() for c, k in (("conf", "dece_before"), ("conf_T", "dece_after"))), 0)

# Primary tests
d = d.reset_index(); v = lambda a, c: d[d.arm == a].set_index(["rep", "fold"]).sort_index()[c]; p = {}
for k, x, w in (("P1", v("A7", "map50") - v("A2", "map50"), (.005, -.013, .023)), ("P2", v("A7", "rare_ap50") - v("A2", "rare_ap50"), (.017, -.009, .044)), ("P3", v("A2", "dece_after") - v("A2", "dece_before"), (-.0076, -.0223, .0070))):
    q = stats.t.ppf(.975, 9) * x.std(ddof=1) / math.sqrt(10); t = 6e-4 if k != "P3" else 6e-5; p[k] = stats.ttest_1samp(x, 0).pvalue
    for n, a, b in zip(("difference", "lower limit", "upper limit"), (x.mean(), x.mean() - q, x.mean() + q), w): check(f"{k} {n}", a, b, t)
z = pd.concat([pd.read_csv(os.path.join(R, "runs", f"A2_r0_f{f}", "dras.csv")) for f in range(5)]); e = z.dras_eigencam - z.dras_random; p["P4"] = stats.wilcoxon(e).pvalue
check("P4 detections", len(z), 374); check("P4 Eigen-CAM", z.dras_eigencam.mean(), .169, 6e-4); check("P4 random map", z.dras_random.mean(), .289, 6e-4)
run = 0
for i, k in enumerate(sorted(p, key=p.get)): run = max(run, min(1, (4 - i) * p[k])); check(f"{k} Holm-adjusted p", run, dict(P1=.56, P2=.54, P3=.54, P4=0)[k], 6e-3)

# Detections at a confidence of 0.25 (class 3 fractured tooth, class 1 infection)
check("fractured teeth found by any of the 45 models", sum(((q.conf >= .25) & (q.cls == 3) & (q.tp == 1)).sum() for q in P.values()), 0)
tot = lk = 0
for j in d.job[d.arm.isin(["A2", "A7"])]:
    q = pd.read_csv(os.path.join(R1, "runs", j, "preds_test.csv.gz"), dtype={"img": str}); q = q[(q.conf >= .25) & (q.tp == 1) & q.cls.isin([1, 3])]; _, r, f = j.split("_")
    tot += len(q); lk += sum(pat(u) in dev[r[1:], f[1:]] for u in q.img)
check("first run, correct rare detections", tot, 14); check("first run, of these in patients seen in development", lk, 13)
print("All checks passed" if not bad else f"{bad} checks FAILED"); raise SystemExit(bool(bad))
