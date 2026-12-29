"""Paper 11 rerun 3: partner swap (Part S) and the dataset's own split (Part O). Design: DESIGN_PARTNER_SWAP.md.
--prepare | --worker K --nworkers N | --analyse      XCD_SMOKE=1: one tiny pair of jobs, one epoch."""
import os, sys, json, glob, time, shutil, argparse, traceback, itertools
import numpy as np, pandas as pd
import xcd_base as B

SMOKE = B.SMOKE; OUT = B.OUT; WORK = B.WORK
DRAWS = 1 if SMOKE else 10; EPOCHS = 1 if SMOKE else 100; IMGSZ = 640; BATCH = 16
O_SEEDS = 1 if SMOKE else 3; O_MODELS = {"y26s": "yolo26s.pt", "y5m": "yolov5mu.pt"}
GUARD_H = float(os.environ.get("XCD_GUARD_H", "4.5"))
HEALTHY = 5; RARE = (1, 3); N_CTRL = 24
SEPARATE = {("8", "56"), ("21", "43"), ("27", "31"), ("109", "114")}     # separate exposures; the other 12 groups are copies

def pairs(direction):
    """[(patient key, index image, partner image)]"""
    o = []
    for g in B.PATIENT_GROUPS:
        g = [str(x) for x in g if str(x) != "82"]; a, b = (g[0], g[1]) if direction == 0 else (g[1], g[0]); o.append((B.PATIENT[g[0]], a, b))
    return o

def counts(lab): return np.bincount(lab[:, 0].astype(int), minlength=6) if len(lab) else np.zeros(6, int)

def make_draw(labels, inst, draw, direction):
    rng = np.random.default_rng(1000 * draw + direction)
    st = B.strata_for(sorted(labels), labels, inst)
    singles = [u for u in sorted(labels) if u not in B.PATIENT]
    P = pairs(direction); from scipy.optimize import linear_sum_assignment
    cand = sorted(rng.choice(singles, int(0.75 * len(singles)), replace=False).tolist())     # a random 75% each draw, so draws differ
    W = np.array([1, 1, 1, 1, 1, 0.25])                                                       # healthy teeth count less: they are incompletely labelled
    cost = np.array([[(W * np.abs(counts(labels[u]) - counts(labels[p[2]]))).sum() + 100 * (st[u] != st[p[2]]) for u in cand] for p in P])
    r, c = linear_sum_assignment(cost); assert cost[r, c].max() < 100, "no unrelated image left with the same rarest class"
    unrelated = {P[i][2]: cand[j] for i, j in zip(r, c)}; free = set(singles) - set(unrelated.values())
    rest = sorted(free)
    from sklearn.model_selection import train_test_split
    pool, ctrl = train_test_split(rest, test_size=N_CTRL, random_state=1000 * draw + direction, stratify=B.merge_small([st[u] for u in rest], 2))
    d = {"index": [p[1] for p in P], "partner": [p[2] for p in P], "unrelated": [unrelated[p[2]] for p in P], "pool": sorted(pool), "control": sorted(ctrl)}
    check_draw(d); return d

def check_draw(d):
    tr = {"P": d["pool"] + d["partner"], "U": d["pool"] + d["unrelated"]}; te = d["index"] + d["control"]
    assert len(tr["P"]) == len(set(tr["P"])) == len(tr["U"]) == len(set(tr["U"])), "training sets differ in size or repeat an image"
    for k, t in tr.items(): assert not set(t) & set(te), "a test image is in training"
    pt = lambda x: {B.patient(u) for u in x}
    assert pt(d["index"]) == pt(d["partner"]) and len(pt(d["index"])) == len(d["index"]), "index/partner mismatch"
    assert not pt(tr["U"]) & pt(te), "UNRELATED condition shares a patient with the test images"
    assert not pt(tr["P"]) & pt(d["control"]), "control images share a patient with training"
    assert not {"82", "178"} & set(tr["P"] + tr["U"] + te), "excluded image used"

def job_list():
    j = [f"S_{c}_d{d}_x{x}" for d in range(DRAWS) for x in ((0,) if SMOKE else (0, 1)) for c in "PU"]
    return j + [f"O_{m}_s{s}" for s in range(O_SEEDS) for m in (("y26s",) if SMOKE else O_MODELS)]

def prepare():
    B.LOGF = open(os.path.join(OUT, "log_prepare.txt"), "a")
    files, labels, names, rare, inst = B.prepare_data()
    assert len(files) == 230 and sorted(rare) == [1, 3], (len(files), rare)
    B.jsave({f"d{d}_x{x}": make_draw(labels, inst, d, x) for d in range(DRAWS) for x in (0, 1)}, os.path.join(OUT, "draws.json"))
    aug = [h for h in glob.glob("/kaggle/input/**/Augmented Dataset", recursive=True) if "Object Detection" in h]; assert aug, "published split not found"
    n = {s: len(os.listdir(os.path.join(aug[0], s, "images"))) for s in ("train", "valid", "test")}; assert n == {"train": 558, "valid": 23, "test": 23}, n
    B.jsave({"aug": aug[0], "n": n}, os.path.join(OUT, "published_split.json"))
    # Ultralytics writes a cache beside the labels, so the read-only input is copied once
    dst = os.path.join(WORK, "published")
    if not os.path.exists(dst): shutil.copytree(aug[0], dst)
    B.jsave(job_list(), os.path.join(OUT, "jobs.json")); os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    from ultralytics import YOLO
    for w in O_MODELS.values(): YOLO(w)
    B.log("prepared", len(job_list()), "jobs")

def write_yaml(jd, fn, train, val, names, path=None):
    with open(os.path.join(jd, fn), "w", encoding="utf-8") as fh:
        fh.write(f"path: {json.dumps(path or jd)}\ntrain: {train}\nval: {val}\nnames:\n" + "".join(f"  {i}: {json.dumps(n)}\n" for i, n in enumerate(names)))
    return os.path.join(jd, fn)

def train(weights, data, jd, seed, val):
    from ultralytics import YOLO
    m = YOLO(weights)
    m.train(data=data, epochs=EPOCHS, patience=0 if not SMOKE else 1, imgsz=IMGSZ, batch=BATCH, seed=seed, deterministic=True, val=val, device=0 if B.KAGGLE else "cpu",
            project=jd, name="t", exist_ok=True, plots=False, verbose=False, workers=2, cache=False)
    return os.path.join(jd, "t", "weights")

def run_job(job):
    import torch
    from ultralytics import YOLO
    meta = B.jload(os.path.join(OUT, "dataset_meta.json")); names = meta["names"]; t0 = time.time()
    rd = os.path.join(OUT, "runs", job); os.makedirs(rd, exist_ok=True); jd = os.path.join(WORK, "jobs", job); shutil.rmtree(jd, ignore_errors=True); os.makedirs(jd)
    dev = 0 if B.KAGGLE else "cpu"
    if job[0] == "S":
        _, c, d, x = job.split("_"); D = B.jload(os.path.join(OUT, "draws.json"))[f"{d}_{x}"]; check_draw(D)
        labels = {u: B.read_label(B.lbl_path(u)) for u in meta["files"]}
        tr = D["pool"] + D["partner" if c == "P" else "unrelated"]
        for s in ("images", "labels"): os.makedirs(os.path.join(jd, "train", s))
        for u in tr: B.put(os.path.join(jd, "train"), u, B.img_path(u), labels[u])
        y = write_yaml(jd, "data.yaml", "train/images", "train/images", names)       # val is not used: no selection, final weights
        w = train("yolo26s.pt", y, jd, 1000 * int(d[1:]) + int(x[1:]), False)
        m = YOLO(os.path.join(w, "last.pt")); te = D["index"] + D["control"]
        p = B.predict_split(m, te, labels, dev, conf=0.001); p["role"] = p.img.map(lambda u: "index" if u in D["index"] else "control")
        p.to_csv(os.path.join(rd, "preds.csv.gz"), index=False); met = {"n_train": len(tr), "n_test": len(te)}
    else:
        _, mk, s = job.split("_"); pub = os.path.join(WORK, "published"); met = {}
        y = write_yaml(jd, "data.yaml", "train/images", "valid/images", names, pub); w = train(O_MODELS[mk], y, jd, int(s[1:]), True)
        for sp in ("test", "valid", "train"):
            ys = write_yaml(jd, f"{sp}.yaml", "train/images", f"{sp}/images", names, pub)
            r = YOLO(os.path.join(w, "best.pt")).val(data=ys, imgsz=IMGSZ, batch=BATCH, device=dev, plots=False, verbose=False, workers=2, project=jd, name="v" + sp, exist_ok=True).box
            met[sp] = {"map50": r.map50, "map50_95": r.map, "precision": r.mp, "recall": r.mr, "ap50_by_class": {names[int(k)]: float(v) for k, v in zip(r.ap_class_index, r.ap50)}}
    met.update(job=job, epochs=EPOCHS, seconds=time.time() - t0); B.jsave(met, os.path.join(rd, "metrics.json"))
    shutil.rmtree(jd, ignore_errors=True); torch.cuda.empty_cache() if torch.cuda.is_available() else None

def worker(k, n):
    B.LOGF = open(os.path.join(OUT, f"log_g{k}.txt"), "a"); bad = 0
    J = B.jload(os.path.join(OUT, "jobs.json")); S = [j for j in J if j[0] == "S"]; O = [j for j in J if j[0] == "O"]
    # a PARTNER/UNRELATED pair stays on one GPU
    mine = [j for i, j in enumerate(S) if (i // 2) % n == k] + [j for i, j in enumerate(O) if i % n == k]
    for j in mine:
        if os.path.exists(os.path.join(OUT, "runs", j, "metrics.json")): continue
        if (time.time() - B.T0) / 3600 > GUARD_H: B.log("time guard: not starting", j); continue
        try: B.log("start", j); run_job(j); B.log("done", j)
        except Exception: bad += 1; B.log("FAILED", j, traceback.format_exc())
    if bad: sys.exit(1)

# ---------------------------------------------------------------- analysis
def box_table(labels, draws, preds, conf):
    """One row per reference box on a test image and run: found or not."""
    rows = []
    for job, p in preds.items():
        _, c, d, x = job.split("_"); D = draws[f"{d}_{x}"]; par = dict(zip(D["index"], D["partner"])); q = p[(p.conf >= conf) & (p.tp == 1)]
        n = q.groupby(["img", "cls"]).size().to_dict()
        for u in D["index"] + D["control"]:
            cn = counts(labels[u])
            for k in range(6):
                if cn[k]: rows.append((c, d, x, "index" if u in par else "control", B.patient(u), u, k, int(cn[k]), int(n.get((u, k), 0)), bool(u in par and counts(labels[par[u]])[k])))
    return pd.DataFrame(rows, columns="cond draw dir role patient img cls boxes found same_class_in_partner".split())

def patient_diff(t):
    """Patient means of the paired sensitivity difference (PARTNER - UNRELATED)."""
    g = t.groupby(["patient", "dir", "draw", "cond"])[["boxes", "found"]].sum(); s = (g.found / g.boxes).unstack("cond").dropna()
    return (s.P - s.U).groupby(["patient", "dir"]).mean().groupby("patient").mean()

def sign_flip(d):
    d = np.asarray(d, float); o = abs(d.mean()); S = np.array(list(itertools.product((1, -1), repeat=len(d))), np.int8)
    return float((np.abs(S @ d / len(d)) >= o - 1e-12).mean())

def boot(d, n=20000):
    d = np.asarray(d, float); r = np.random.default_rng(0); return np.percentile(d[r.integers(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5]).tolist()

def ap50(p, labels, imgs):
    out = []
    for k in range(6):
        n = sum(int(counts(labels[u])[k]) for u in imgs)
        if not n: continue
        q = p[p.img.isin(imgs) & (p.cls == k)].sort_values("conf", ascending=False, kind="stable"); tp = q.tp.values.cumsum(); r = tp / n; pr = tp / np.arange(1, len(q) + 1)
        r = np.r_[0, r, 1]; pr = np.r_[1, pr, 0]; pr = np.maximum.accumulate(pr[::-1])[::-1]; out.append(((r[1:] - r[:-1]) * pr[1:]).sum())
    return float(np.mean(out))

def analyse():
    draws = B.jload(os.path.join(OUT, "draws.json")); meta = B.jload(os.path.join(OUT, "dataset_meta.json")); labels = {u: B.read_label(B.lbl_path(u)) for u in meta["files"]}
    ok = {os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(OUT, "runs", "*", "metrics.json"))}
    preds = {j: pd.read_csv(os.path.join(OUT, "runs", j, "preds.csv.gz"), dtype={"img": str}) for j in sorted(ok) if j[0] == "S" and j.replace("_P_", "_U_") in ok and j.replace("_U_", "_P_") in ok}
    res = summarise(labels, draws, preds); res["official"] = {j: B.jload(os.path.join(OUT, "runs", j, "metrics.json")) for j in sorted(ok) if j[0] == "O"}
    B.jsave(res, os.path.join(OUT, "swap_results.json")); print(json.dumps(res, indent=1, default=float)[:6000])

def summarise(labels, draws, preds):
    sep = {B.PATIENT[a] for a, _ in SEPARATE}; res = {"n_runs": len(preds)}
    for conf in (0.25, 0.05, 0.10, 0.50):
        t = box_table(labels, draws, preds, conf); f = t[t.cls != HEALTHY]; ix = f[f.role == "index"]; r = {}
        def one(x):
            if not len(x): return None
            d = patient_diff(x)
            if not len(d): return None
            s = x.groupby("cond")[["boxes", "found"]].sum()
            return {"n_patients": len(d), "mean_diff": d.mean(), "ci": boot(d), "p_sign_flip": sign_flip(d) if len(d) <= 16 else None, "boxes_found": {c: [int(s.found[c]), int(s.boxes[c])] for c in s.index}, "patients": d.round(4).to_dict()}
        r["findings_index"] = one(ix); r["findings_control"] = one(f[f.role == "control"]); r["copies"] = one(ix[~ix.patient.isin(sep)]); r["separate_exposures"] = one(ix[ix.patient.isin(sep)])
        r["same_class_in_partner"] = one(ix[ix.same_class_in_partner]); r["class_not_in_partner"] = one(ix[~ix.same_class_in_partner])
        r["without_crown_root"] = one(ix[ix.cls != 4]); r["by_class"] = {str(k): one(ix[ix.cls == k]) for k in range(5)}
        ra = ix[ix.cls.isin(RARE)]; r["rare_partner_has_it"] = one(ra[ra.same_class_in_partner]); r["rare_partner_lacks_it"] = one(ra[~ra.same_class_in_partner]); r["rare_control"] = one(f[(f.role == "control") & f.cls.isin(RARE)])
        res[f"conf{conf:.2f}"] = r
    a = []
    for j, p in preds.items():
        _, c, d, x = j.split("_"); D = draws[f"{d}_{x}"]
        for ro in ("index", "control"): a.append((c, d, x, ro, ap50(p, labels, D[ro]), ((p.role == ro) & (p.conf >= .25) & (p.tp == 0)).sum() / len(D[ro])))
    a = pd.DataFrame(a, columns="cond draw dir role map50 fp_per_image".split()); res["map_fp"] = {f"{r}_{c}": v for (r, c), v in a.groupby(["role", "cond"])[["map50", "fp_per_image"]].mean().to_dict("index").items()}
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--prepare", action="store_true"); ap.add_argument("--worker", type=int); ap.add_argument("--nworkers", type=int, default=1); ap.add_argument("--analyse", action="store_true"); z = ap.parse_args()
    if z.prepare: prepare()
    elif z.worker is not None: worker(z.worker, z.nworkers)
    elif z.analyse: analyse()
