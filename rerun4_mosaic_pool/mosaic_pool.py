"""Paper 11 rerun 4: training mosaics built from all radiographs (ALL) or from training radiographs only (TRAIN). Design: DESIGN_MOSAIC_POOL.md.
--prepare | --worker K --nworkers N | --analyse      XCD_SMOKE=1: one pair of jobs, one epoch."""
import os, sys, json, glob, time, shutil, argparse, traceback, itertools
import numpy as np, pandas as pd, cv2
import xcd_base as B

SMOKE = B.SMOKE; OUT = B.OUT; WORK = B.WORK
BUILDS = 1 if SMOKE else 3; EPOCHS = 1 if SMOKE else 100; IMGSZ = 640; BATCH = 16
MODELS = {"y26s": "yolo26s.pt"} if SMOKE else {"y26s": "yolo26s.pt", "y5m": "yolov5mu.pt"}
GUARD_H = float(os.environ.get("XCD_GUARD_H", "4.5")); HEALTHY = 5; W = 640; ANGLE = 15; KEEP = 0.25
TEST = "20 53 55 76 77 79 84 104 106 127 143 146 150 157 160 166 202 208 209 217 227 228 241".split()
VALID = "15 41 42 43 52 56 73 91 105 122 130 141 167 184 188 193 194 223 231 234 254 258 260".split()

def plan(train, held, build):
    """The recipe of every mosaic: 4 pictures with angle, mirroring and offsets. ALL and TRAIN differ only in the held-out donors."""
    rng = np.random.default_rng(7000 + build); every = sorted(train + held); out = []
    for u in sorted(train):
        for k in range(2):
            d = rng.choice([x for x in every if x != u], 3, replace=False).tolist(); sub = rng.permutation([x for x in sorted(train) if x != u and x not in d])[:3].tolist()
            t = [s if x in set(held) else x for x, s in zip(d, sub)]; pos = int(rng.integers(4)); a, b = list(d), list(t); a.insert(pos, u); b.insert(pos, u)
            out.append({"name": f"{u}_m{k}", "base": u, "ALL": a, "TRAIN": b, "cx": float(rng.uniform(.35, .65)), "cy": float(rng.uniform(.35, .65)), "angle": rng.uniform(-ANGLE, ANGLE, 4).tolist(),
                        "flip": (rng.random(4) < .5).tolist(), "ox": rng.random(4).tolist(), "oy": rng.random(4).tolist()})
    return out

_C = {}
def pic(u):
    if u not in _C: im = cv2.imread(B.img_path(u)); _C[u] = cv2.resize(im, (W, round(im.shape[0] * W / im.shape[1])), interpolation=cv2.INTER_AREA)
    return _C[u]

def tile(im, lab, w, h, angle, flip, ox, oy):
    """A w x h piece of the mirrored and rotated picture, with its boxes in pixels."""
    H0, W0 = im.shape[:2]; F = np.array([[-1, 0, W0 - 1], [0, 1, 0], [0, 0, 1]], float) if flip else np.eye(3)
    R = np.vstack([cv2.getRotationMatrix2D((W0 / 2, H0 / 2), angle, 1.0), [0, 0, 1]]); T = np.eye(3); T[0, 2] = -ox * max(0, W0 - w); T[1, 2] = -oy * max(0, H0 - h)
    M = T @ R @ F; o = cv2.warpAffine(im, M[:2], (w, h), flags=cv2.INTER_LINEAR); bx = []; src = []
    for i, (c, x, y, bw, bh) in enumerate(lab):
        P = np.array([[(x + sx * bw / 2) * W0, (y + sy * bh / 2) * H0, 1] for sx in (-1, 1) for sy in (-1, 1)]) @ M.T
        x0, y0, x1, y1 = P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max(); a = (x1 - x0) * (y1 - y0); x0, x1 = np.clip([x0, x1], 0, w); y0, y1 = np.clip([y0, y1], 0, h)
        if x1 - x0 >= 4 and y1 - y0 >= 4 and (x1 - x0) * (y1 - y0) >= KEEP * a: bx.append((c, x0, y0, x1, y1)); src.append(i)
    return o, bx, src

def mosaic(m, cond, labels):
    H = pic(m["base"]).shape[0]; cx, cy = round(m["cx"] * W), round(m["cy"] * H); can = np.zeros((H, W, 3), np.uint8); L = []; S = []
    for i, u in enumerate(m[cond]):
        x0, x1 = ((0, cx), (cx, W))[i % 2]; y0, y1 = ((0, cy), (cy, H))[i // 2]
        t, bx, src = tile(pic(u), labels[u], x1 - x0, y1 - y0, m["angle"][i], m["flip"][i], m["ox"][i], m["oy"][i]); can[y0:y1, x0:x1] = t
        L += [(c, (a + c_ + 2 * x0) / 2 / W, (b + d + 2 * y0) / 2 / H, (c_ - a) / W, (d - b) / H) for c, a, b, c_, d in bx]; S += [(u, j) for j in src]
    return can, np.array(L).reshape(-1, 5), S

def put_img(dr, name, im, lab):
    cv2.imwrite(os.path.join(dr, "images", name + ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95]); B.write_label(os.path.join(dr, "labels", name + ".txt"), lab)

def job_list(): return [f"{c}_{m}_b{b}" for b in range(BUILDS) for m in MODELS for c in ("ALL", "TRAIN")]

def prepare():
    B.LOGF = open(os.path.join(OUT, "log_prepare.txt"), "a"); files, labels, names, rare, inst = B.prepare_data()
    held = TEST + VALID; train = sorted(set(files) - set(held)); assert len(files) == 230 and len(train) == 184 and set(held) <= set(files), (len(files), len(train))
    summ = {"train": train}
    for s, ids in (("test", TEST), ("valid", VALID)):
        for q in ("images", "labels"): os.makedirs(os.path.join(WORK, s, q), exist_ok=True)
        for u in ids: put_img(os.path.join(WORK, s), u, pic(u), labels[u])
    for b in range(BUILDS):
        P = plan(train, held, b); B.jsave(P, os.path.join(OUT, f"plan_b{b}.json"))
        for m in P: assert all(x == y or (x in held and y in train) for x, y in zip(m["ALL"], m["TRAIN"])) and len(set(m["TRAIN"])) == 4 and not set(m["TRAIN"]) & set(held)
        for c in ("ALL", "TRAIN"):
            dr = os.path.join(WORK, f"{c}_b{b}"); [os.makedirs(os.path.join(dr, q), exist_ok=True) for q in ("images", "labels")]; seen = {}; nb = []
            for u in train: put_img(dr, u + "_p", pic(u), labels[u])
            for m in P:
                im, lab, src = mosaic(m, c, labels); put_img(dr, m["name"], im, lab); nb.append(len(lab))
                for u, j in src:
                    if u in TEST: seen.setdefault(u, set()).add(int(j))
            n = len(os.listdir(os.path.join(dr, "images"))); assert n == 552, n; assert c == "ALL" or not seen, "a test image is in the TRAIN condition"
            summ[f"{c}_b{b}"] = {"files": n, "boxes_per_mosaic": float(np.mean(nb)), "mosaics_with_test_image": sum(any(x in TEST for x in m[c]) for m in P), "test_images_present": len({x for m in P for x in m[c] if x in TEST}), "copied_boxes": {u: sorted(v) for u, v in seen.items()}, "n_copied": sum(map(len, seen.values()))}
            B.log(c, b, {k: v for k, v in summ[f"{c}_b{b}"].items() if k != "copied_boxes"})
    B.jsave(summ, os.path.join(OUT, "build_summary.json")); B.jsave(job_list(), os.path.join(OUT, "jobs.json")); os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    from ultralytics import YOLO
    for w in MODELS.values(): YOLO(w)

def yaml(jd, fn, tr, va, names):
    p = os.path.join(jd, fn); open(p, "w", encoding="utf-8").write(f"path: {json.dumps(WORK)}\ntrain: {tr}/images\nval: {va}/images\nnames:\n" + "".join(f"  {i}: {json.dumps(n)}\n" for i, n in enumerate(names))); return p

def run_job(job):
    import torch
    from ultralytics import YOLO
    c, mk, b = job.split("_"); meta = B.jload(os.path.join(OUT, "dataset_meta.json")); names = meta["names"]; t0 = time.time(); dev = 0 if B.KAGGLE else "cpu"
    rd = os.path.join(OUT, "runs", job); jd = os.path.join(WORK, "jobs", job); shutil.rmtree(jd, ignore_errors=True); os.makedirs(jd); os.makedirs(rd, exist_ok=True)
    src = f"{c}_{b}_{mk}"; link = os.path.join(WORK, src)                                # own copy per job: Ultralytics writes a cache file beside the labels
    if not os.path.exists(link): shutil.copytree(os.path.join(WORK, f"{c}_{b}"), link)
    m = YOLO(MODELS[mk]); m.train(data=yaml(jd, "data.yaml", src, "valid", names), epochs=EPOCHS, patience=0 if not SMOKE else 1, imgsz=IMGSZ, batch=BATCH, seed=int(b[1:]), deterministic=True, val=True, device=dev, project=jd, name="t", exist_ok=True, plots=False, verbose=False, workers=2, cache=False)
    labels = {u: B.read_label(B.lbl_path(u)) for u in meta["files"]}; met = {"job": job, "epochs": EPOCHS}
    for w in ("best", "last"):
        q = YOLO(os.path.join(jd, "t", "weights", w + ".pt")); r = q.val(data=yaml(jd, w + ".yaml", src, "test", names), imgsz=IMGSZ, batch=BATCH, device=dev, plots=False, verbose=False, workers=2, project=jd, name="v" + w, exist_ok=True).box
        met[w] = {"map50": r.map50, "map50_95": r.map, "ap50_by_class": {names[int(k)]: float(v) for k, v in zip(r.ap_class_index, r.ap50)}}
        B.predict_split(q, TEST, labels, dev, conf=0.001).to_csv(os.path.join(rd, f"preds_{w}.csv.gz"), index=False)
    met["seconds"] = time.time() - t0; B.jsave(met, os.path.join(rd, "metrics.json")); shutil.rmtree(jd, ignore_errors=True); shutil.rmtree(link, ignore_errors=True)
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

def worker(k, n):
    B.LOGF = open(os.path.join(OUT, f"log_g{k}.txt"), "a"); bad = 0; J = B.jload(os.path.join(OUT, "jobs.json"))
    for j in [j for i, j in enumerate(J) if (i // 2) % n == k]:                          # an ALL/TRAIN pair stays on one GPU
        if os.path.exists(os.path.join(OUT, "runs", j, "metrics.json")): continue
        if (time.time() - B.T0) / 3600 > GUARD_H: B.log("time guard: not starting", j); continue
        try: B.log("start", j); run_job(j); B.log("done", j)
        except Exception: bad += 1; B.log("FAILED", j, traceback.format_exc())
    if bad: sys.exit(1)

# ---------------------------------------------------------------- analysis
def table(labels, preds, conf, copied):
    """One row per class, test image and model. Copied and uncopied boxes are matched from the coordinates."""
    rows = []
    for job, p in preds.items():
        c, mk, b = job.split("_"); q = p[(p.conf >= conf) & (p.tp == 1)]
        for u in TEST:
            H, W0 = cv2.imread(B.img_path(u)).shape[:2]
            for i, (k, x, y, w, h) in enumerate(labels[u]):
                g = q[(q.img == u) & (q.cls == k)]; hit = ((g.gx0 - (x - w / 2) * W0).abs() + (g.gy0 - (y - h / 2) * H).abs() + (g.gx1 - (x + w / 2) * W0).abs() + (g.gy1 - (y + h / 2) * H).abs() < 4).any() if len(g) else False
                rows.append((c, mk, b, u, int(k), i, int(hit), i in copied[b].get(u, [])))
    return pd.DataFrame(rows, columns="cond model build img cls box found copied".split())

def diff(t):
    s = t.groupby(["img", "model", "build", "cond"]).found.mean().unstack("cond").dropna(); return (s.ALL - s.TRAIN).groupby("img").mean()

def sign_flip(d):
    d = np.asarray(d, float); o = abs(d.mean()); n = len(d)
    if n <= 20: S = np.array(list(itertools.product((1, -1), repeat=n)), np.int8); return float((np.abs(S @ d / n) >= o - 1e-12).mean())
    S = np.random.default_rng(0).choice([1, -1], (200000, n)); return float((1 + (np.abs(S @ d / n) >= o - 1e-12).sum()) / 200001)

def boot(d, n=20000): d = np.asarray(d, float); r = np.random.default_rng(0); return np.percentile(d[r.integers(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5]).tolist()

def one(t):
    if not len(t): return None
    d = diff(t); s = t.groupby("cond").found.agg(["sum", "count"]); return {"n_images": len(d), "mean_diff": d.mean(), "ci": boot(d), "p_sign_flip": sign_flip(d), "boxes_found": {c: [int(v["sum"]), int(v["count"])] for c, v in s.iterrows()}, "images": d.round(4).to_dict()}

def analyse():
    meta = B.jload(os.path.join(OUT, "dataset_meta.json")); labels = {u: B.read_label(B.lbl_path(u)) for u in meta["files"]}; bs = B.jload(os.path.join(OUT, "build_summary.json")); copied = {f"b{b}": bs[f"ALL_b{b}"]["copied_boxes"] for b in range(BUILDS)}
    ok = [j for j in B.jload(os.path.join(OUT, "jobs.json")) if os.path.exists(os.path.join(OUT, "runs", j, "metrics.json"))]; sw = lambda j: j.replace("ALL", "#").replace("TRAIN", "ALL").replace("#", "TRAIN"); ok = [j for j in ok if sw(j) in ok]; res = {"jobs": ok}
    for w in ("best", "last"):
        pr = {j: pd.read_csv(os.path.join(OUT, "runs", j, f"preds_{w}.csv.gz"), dtype={"img": str}) for j in ok}
        for conf in ((.25, .05, .10, .50) if w == "best" else (.25,)):
            t = table(labels, pr, conf, copied); f = t[t.cls != HEALTHY]
            res[f"{w}_conf{conf:.2f}"] = {"findings": one(f), "healthy": one(t[t.cls == HEALTHY]), "without_79": one(f[f.img != "79"]), "copied": one(f[f.copied]), "not_copied": one(f[~f.copied]), "by_class": {str(k): one(t[t.cls == k]) for k in sorted(t.cls.unique())}, "by_model": {m: one(f[f.model == m]) for m in MODELS}}
    res["metrics"] = {j: B.jload(os.path.join(OUT, "runs", j, "metrics.json")) for j in ok}; B.jsave(res, os.path.join(OUT, "mosaic_results.json")); print(json.dumps(res["best_conf0.25"]["findings"], indent=1, default=float))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--prepare", action="store_true"); ap.add_argument("--worker", type=int); ap.add_argument("--nworkers", type=int, default=1); ap.add_argument("--analyse", action="store_true"); z = ap.parse_args()
    if z.prepare: prepare()
    elif z.worker is not None: worker(z.worker, z.nworkers)
    elif z.analyse: analyse()
