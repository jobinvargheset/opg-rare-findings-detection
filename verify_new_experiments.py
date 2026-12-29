"""Recompute the main numbers of the partner-swap test, the mosaic experiment and the searches from the saved detections. Needs no images or GPU."""
import collections, glob, hashlib, itertools, json, os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); jl = lambda *p: json.load(open(os.path.join(H, *p), encoding="utf-8")); bad = 0
def check(name, got, want, tol=6e-4):
    global bad; ok = abs(got - want) <= tol; bad += not ok; print(f"{'ok ' if ok else 'BAD'} {name}: {got:.4f} (expected {want:.4f})")
def signflip(v):
    v = np.asarray(v, float); s = np.array(list(itertools.product((1, -1), repeat=len(v)))); return float((np.abs(s @ v) >= abs(v.sum()) - 1e-9).mean())
def boot(v, n=20000):
    v = np.asarray(v, float); return np.percentile(v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].mean(1), [2.5, 97.5])
box = jl("analysis", "boxes_per_class.json")["boxes"]; findings = lambda u: sum(box[u][:5])          # class 5 = healthy teeth, not a finding
grp = {str(u): min(map(int, g)) for g in jl("analysis", "same_patient_groups.json") for u in g}

# The plans and scripts are unchanged since 27 December 2026
for d in ("rerun3_partner_swap", "rerun4_mosaic_pool"):
    for l in open(os.path.join(H, d, "FROZEN_27Dec2026.sha256")):
        if " *" in l: h, f = l.strip().split(" *"); check(f"{d}/{f} has the recorded fingerprint", hashlib.sha256(open(os.path.join(H, d, f), "rb").read()).hexdigest() == h, 1)

# Partner-swap test
B = os.path.join(H, "rerun3_partner_swap", "results", "results"); D = jl("rerun3_partner_swap", "results", "results", "draws.json"); S = collections.defaultdict(list); n = collections.Counter(); ctl = collections.Counter()
for k, a in D.items():
    d, x = k.split("_"); f = {}; assert not set(a["pool"]) & (set(a["index"]) | set(a["control"])); assert all(grp[i] == grp[p] for i, p in zip(a["index"], a["partner"]))
    for c in "PU":
        q = pd.read_csv(os.path.join(B, "runs", f"S_{c}_{d}_{x}", "preds.csv.gz"), dtype={"img": str}); q = q[(q.conf >= .25) & (q.tp == 1) & (q.cls != 5)]
        f[c] = q[q.role == "index"].groupby("img").size(); ctl[c] += int((q.role == "control").sum())
    for u in a["index"]:
        if findings(u): p, w = (int(f[c].get(u, 0)) for c in "PU"); S[grp[u]].append((p - w) / findings(u)); n["P"] += p; n["U"] += w; n["all"] += findings(u)
m = {g: float(np.mean(v)) for g, v in S.items()}; v = list(m.values()); lo, hi = boot(v)
check("partner swap: patients", len(m), 13); check("boxes found, unrelated", n["U"], 249); check("boxes found, partner", n["P"], 546); check("boxes", n["all"], 810)
check("mean difference", np.mean(v), .2926); check("exact p", signflip(v), .0430); check("bootstrap interval, lower", lo, .05, .01); check("bootstrap interval, upper", hi, .53, .01)
w = [y for g, y in m.items() if g not in (68, 70, 73)]; check("without patients 68, 70 and 73", np.mean(w), .1529); check("p without them", signflip(w), .2578)
check("control images, boxes found, unrelated", ctl["U"], 507); check("control images, boxes found, partner", ctl["P"], 498)

# Mosaic experiment
F = collections.defaultdict(list); n = collections.Counter(); ap = collections.defaultdict(list)
T = jl("rerun3_partner_swap", "results", "results", "published_split.json"); M = os.path.join(H, "rerun4_mosaic_pool", "results", "results", "runs"); test = [k for k in jl("rerun4_mosaic_pool", "results", "recheck.json")["images"]]
for t, b in itertools.product(("y26s", "y5m"), range(3)):
    r = {}
    for c in ("ALL", "TRAIN"):
        q = pd.read_csv(os.path.join(M, f"{c}_{t}_b{b}", "preds_best.csv.gz"), dtype={"img": str}); q = q[(q.conf >= .25) & (q.tp == 1) & (q.cls != 5)]; r[c] = q.groupby("img").size()
    for u in test: a, z = (int(r[c].get(u, 0)) for c in ("ALL", "TRAIN")); F[u].append((a - z) / findings(u)); n["ALL"] += a; n["TRAIN"] += z; n["all"] += findings(u)
v = [np.mean(q) for q in F.values()]; lo, hi = boot(v)
check("mosaics: test images with a finding", len(v), 20); check("boxes found with test images", n["ALL"], 247); check("boxes found without", n["TRAIN"], 110); check("boxes", n["all"], 288)
check("mean difference", np.mean(v), .4642); check("exact p below 0.001", signflip(v) < .001, 1); check("bootstrap interval, lower", lo, .32, .01); check("bootstrap interval, upper", hi, .62, .01)

# Searches
R = [r for r in jl("supplied_split_check", "containment.json") if r["set"] == "test"]; check("supplied test radiographs found inside training images", sum(bool(r["hits"]) for r in R), 23)
q = jl("second_dataset_check", "results", "dentex_result.json"); check("DENTEX radiographs", q["n"], 705); check("DENTEX altered copies found", sum(x >= 8 for x in q["control"]), 100)
print("All checks passed" if not bad else f"{bad} checks FAILED"); raise SystemExit(bool(bad))
