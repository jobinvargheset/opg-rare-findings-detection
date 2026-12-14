"""Paper 11 rerun 2, PATIENT-GROUPED folds: imbalance-aware YOLO26 on panoramic radiographs (design: DESIGN_GROUPED.md).
Same as rerun 1 except: folds are drawn on patients, radiograph 178 (label file missing) is excluded, class names corrected.

Stages (one script, run by the notebook):
  --prepare            copy data, class summary, folds, job list, download weights, resume from an attached earlier output
  --worker K --nworkers N   train/evaluate jobs K, K+N, K+2N, ... (one process per GPU)
  --analyse            tables and pre-specified tests -> results/SUMMARY.md

Environment: XCD_DATA (folder with the 231 original images+labels; found automatically on Kaggle),
XCD_OUT (results), XCD_WORK (scratch), XCD_SMOKE=1 (tiny CPU test), XCD_T0 (session start, epoch seconds).
"""
import os, sys, json, glob, math, time, shutil, random, argparse, traceback
import numpy as np
import pandas as pd

SMOKE = os.environ.get("XCD_SMOKE") == "1"
KAGGLE = os.path.isdir("/kaggle/working")
OUT = os.environ.get("XCD_OUT") or ("/kaggle/working/results" if KAGGLE else os.path.abspath("results"))
WORK = os.environ.get("XCD_WORK") or ("/kaggle/working/work" if KAGGLE else os.path.abspath("work"))
os.makedirs(OUT, exist_ok=True); os.makedirs(WORK, exist_ok=True)

EPOCHS = 2 if SMOKE else 100
PATIENCE = 2 if SMOKE else 20
IMGSZ = 320 if SMOKE else 640
BATCH = 4 if SMOKE else 16
N_SPLITS = 5
INNER_VAL = 0.15
RFS_T = 0.5
GUARD_H = float(os.environ.get("XCD_GUARD_H", "10.5"))   # stop starting new jobs after this many hours
T0 = float(os.environ.get("XCD_T0", time.time()))
DEFAULT_NAMES = ["Caries", "Infection", "Impacted teeth", "Fractured Teeth", "BDC-BDR", "Healthy Teeth"]   # confirmed 12 Dec 2026
EXCLUDE = {"178"}   # its label file is missing from the published dataset, so it is not a true negative
PATIENT_GROUPS = [  # radiographs of the same person (found by image matching, confirmed by eye)
    ["65", "82", "128"], ["67", "130"], ["86", "102"], ["70", "87"], ["68", "85"], ["73", "94"], ["79", "134"], ["139", "229"],
    ["80", "97"], ["71", "90"], ["72", "91"], ["44", "185"], ["109", "114"], ["27", "31"], ["8", "56"], ["21", "43"]]
PATIENT = {u: "p" + g[0] for g in PATIENT_GROUPS for u in g}
def patient(u): return PATIENT.get(u, "p" + u)
ARMS = {  # arm: (weights, imbalance handling)
    "A1": ("yolo26n.pt", ""), "A2": ("yolo26s.pt", ""), "A3": ("yolov8s.pt", ""), "A4": ("yolo11s.pt", ""),
    "A5": ("yolo26s.pt", "rfs"), "A6": ("yolo26s.pt", "cp"), "A7": ("yolo26s.pt", "rfs+cp")}
SALIENCY_ARMS = ("A2", "A7")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
LOGF = None

def log(*a):
    s = time.strftime("%H:%M:%S") + f" [{(time.time() - T0) / 3600:.2f}h] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOGF: LOGF.write(s + "\n"); LOGF.flush()

def jload(p): return json.load(open(p, encoding="utf-8"))
def jsave(o, p): json.dump(o, open(p, "w", encoding="utf-8"), indent=1, default=float)

def md(df, floatfmt=".4f"):
    try: return df.to_markdown(index=False, floatfmt=floatfmt)
    except Exception: return "```\n" + df.to_string(index=False) + "\n```"

# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def find_data():
    env = os.environ.get("XCD_DATA")
    if env: return env
    hits = [h for h in glob.glob("/kaggle/input/**/Original Dataset", recursive=True) if os.path.isdir(h)]
    hits = sorted(hits, key=lambda h: (0 if "Object Detection" in h else 1, len(h)))
    for h in hits:
        if glob.glob(os.path.join(h, "**", "*.txt"), recursive=True): return h
    raise SystemExit("Could not find the 'Original Dataset' folder. Add the Kaggle dataset "
                     "nirmalgaud/dental-opg-x-ray-dataset-updated (or set XCD_DATA).")

def read_label(p):
    """YOLO label file -> array (n,5) cls xc yc w h (normalised). Polygon rows become their bounding box."""
    rows = []
    if p and os.path.exists(p):
        for ln in open(p, encoding="utf-8", errors="ignore"):
            v = ln.split()
            if len(v) < 5: continue
            try: v = [float(x) for x in v]
            except ValueError: continue
            c = int(v[0])
            if len(v) == 5: xc, yc, w, h = v[1:]
            else:
                xs, ys = v[1::2], v[2::2]
                x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys); xc, yc, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
            if w > 0 and h > 0: rows.append([c, xc, yc, w, h])
    return np.array(rows, float).reshape(-1, 5)

def write_label(p, arr):
    with open(p, "w") as f:
        for r in arr: f.write(f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}\n")

def data_dir(): return os.path.join(WORK, "data")
_FILES = {}
def img_path(stem):
    if not _FILES: _FILES.update(jload(os.path.join(OUT, "dataset_meta.json"))["files"])
    return os.path.join(data_dir(), "images", _FILES[stem])
def lbl_path(stem): return os.path.join(data_dir(), "labels", stem + ".txt")

def link_or_copy(src, dst):
    try: os.link(src, dst)
    except Exception: shutil.copy2(src, dst)

def prepare_data():
    import cv2
    src = find_data(); log("data folder:", src)
    imgs = sorted(p for p in glob.glob(os.path.join(src, "**", "*"), recursive=True) if p.lower().endswith(IMG_EXT))
    stems_found = {os.path.splitext(os.path.basename(p))[0] for p in imgs}
    missing = (EXCLUDE | set(PATIENT)) - stems_found
    assert not missing, f"expected radiographs not found: {sorted(missing)}"
    imgs = [p for p in imgs if os.path.splitext(os.path.basename(p))[0] not in EXCLUDE]
    txts = {}
    for p in glob.glob(os.path.join(src, "**", "*.txt"), recursive=True):
        st = os.path.splitext(os.path.basename(p))[0]
        if st.lower() in ("classes", "readme", "notes"): continue
        txts.setdefault(st, p)
    names = list(DEFAULT_NAMES); name_src = "confirmed against the dataset's classification folders"
    for cand in glob.glob(os.path.join(src, "**", "*.yaml"), recursive=True) + glob.glob(os.path.join(os.path.dirname(src), "*.yaml")):
        try:
            import yaml; y = yaml.safe_load(open(cand))
            if isinstance(y, dict) and y.get("names"):
                n = y["names"]; names = [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n); name_src = cand; break
        except Exception: pass
    for cand in glob.glob(os.path.join(src, "**", "classes.txt"), recursive=True):
        names = [l.strip() for l in open(cand) if l.strip()]; name_src = cand; break
    os.makedirs(os.path.join(data_dir(), "images"), exist_ok=True); os.makedirs(os.path.join(data_dir(), "labels"), exist_ok=True)
    files, labels, seen, shapes = {}, {}, set(), {}
    for p in imgs:
        st = os.path.splitext(os.path.basename(p))[0]
        u = st; k = 1
        while u in seen: u = f"{st}_{k}"; k += 1
        seen.add(u)
        ext = os.path.splitext(p)[1].lower()
        dst = os.path.join(data_dir(), "images", u + ext)
        if not os.path.exists(dst):   # long side capped at 1280 px (training is at 640); boxes are normalised, so labels are unchanged
            im = cv2.imread(p)
            if im is not None and max(im.shape[:2]) > 1280:
                s = 1280 / max(im.shape[:2]); im = cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(dst, im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else: shutil.copy2(p, dst)
        lab = read_label(txts.get(st)); write_label(lbl_path(u), lab)
        files[u] = u + ext; labels[u] = lab
        im = cv2.imread(dst); shapes[u] = im.shape[:2] if im is not None else (0, 0)
    bad = [u for u in files if shapes[u] == (0, 0)]
    for u in bad: files.pop(u); labels.pop(u)
    nc = max(len(names), int(max([l[:, 0].max() for l in labels.values() if len(l)] + [-1])) + 1)
    names = names + [f"class_{i}" for i in range(len(names), nc)]
    inst = np.zeros(nc, int); imgc = np.zeros(nc, int)
    for l in labels.values():
        for c in l[:, 0].astype(int): inst[c] += 1
        for c in set(l[:, 0].astype(int)): imgc[c] += 1
    present = [c for c in range(nc) if inst[c] > 0]
    rare = sorted(present, key=lambda c: (inst[c], c))[:2]
    summ = {"source": src, "class_names": names, "class_names_source": name_src, "n_images": len(files),
            "n_unreadable_dropped": len(bad), "n_images_without_boxes": int(sum(len(l) == 0 for l in labels.values())),
            "n_label_files_found": len(txts),
            "instances_per_class": {names[c]: int(inst[c]) for c in range(nc)},
            "images_per_class": {names[c]: int(imgc[c]) for c in range(nc)},
            "rare_classes": [names[c] for c in rare], "rare_class_ids": rare,
            "image_height_median": float(np.median([shapes[u][0] for u in files])),
            "image_width_median": float(np.median([shapes[u][1] for u in files])),
            "box_rel_area_median_per_class": {names[c]: float(np.median([r[3] * r[4] for l in labels.values() for r in l if int(r[0]) == c]))
                                               for c in present}}
    jsave(summ, os.path.join(OUT, "dataset_summary.json"))
    jsave({"files": files, "names": names, "rare": rare, "inst": inst.tolist()}, os.path.join(OUT, "dataset_meta.json"))
    log("images:", len(files), "| instances per class:", summ["instances_per_class"], "| rare:", summ["rare_classes"])
    class_examples(files, labels, names)
    return files, labels, names, rare, inst

def class_examples(files, labels, names, per=6):
    import cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    nc = len(names); fig, ax = plt.subplots(nc, per, figsize=(per * 2, nc * 2.1))
    ax = np.array(ax).reshape(nc, per); rng = np.random.default_rng(0)
    for c in range(nc):
        items = [(u, r) for u, l in labels.items() for r in l if int(r[0]) == c]
        pick = [items[i] for i in rng.permutation(len(items))[:per]] if items else []
        for j in range(per):
            a = ax[c, j]; a.axis("off")
            if j == 0: a.set_title(f"id {c}: {names[c]} (n={len(items)})", fontsize=7, loc="left")
            if j >= len(pick): continue
            u, r = pick[j]; im = cv2.imread(os.path.join(data_dir(), "images", files[u]))
            H, W = im.shape[:2]; x0, y0 = (r[1] - r[3]) * W, (r[2] - r[4]) * H; x1, y1 = (r[1] + r[3]) * W, (r[2] + r[4]) * H
            x0, y0, x1, y1 = [int(max(0, v)) for v in (x0, y0, x1, y1)]
            crop = im[y0:min(H, y1), x0:min(W, x1)]
            if crop.size: a.imshow(crop[..., ::-1])
    fig.suptitle("Box crops per class id (box enlarged 2x) - check that names match the pathology", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "class_examples.png"), dpi=110); plt.close(fig)

def strata_for(stems, labels, inst):
    s = {}
    for u in stems:
        cs = set(labels[u][:, 0].astype(int)) if len(labels[u]) else set()
        s[u] = min(cs, key=lambda c: (inst[c], c)) if cs else -1
    return s

def merge_small(y, k):
    """Merge strata with fewer than k members into the next-smallest stratum until all have >= k."""
    y = np.array(y)
    while True:
        vals, cnt = np.unique(y, return_counts=True)
        if len(vals) <= 1 or cnt.min() >= k: return y
        o = np.argsort(cnt, kind="stable"); y[y == vals[o[0]]] = vals[o[1]]

def make_folds(files, labels, inst):
    """As in rerun 1, but the unit that is stratified and split is the patient; a patient's stratum is the rarest class in any of their images."""
    from sklearn.model_selection import StratifiedKFold, train_test_split
    stems = sorted(files); mem = {}
    for u in stems: mem.setdefault(patient(u), []).append(u)
    pats = sorted(mem)
    st = strata_for(pats, {q: np.concatenate([labels[u] for u in mem[q]]) for q in pats}, inst)
    ex = lambda ps: sorted(u for q in ps for u in mem[q])
    folds = {}
    for rep in (0, 1):
        y = merge_small([st[q] for q in pats], N_SPLITS)
        skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=rep)
        folds[rep] = {}
        for f, (tr, te) in enumerate(skf.split(pats, y)):
            trs = [pats[i] for i in tr]; ytr = merge_small([st[q] for q in trs], 2)
            try: a, b = train_test_split(trs, test_size=INNER_VAL, random_state=100 * rep + f, stratify=ytr)
            except ValueError: a, b = train_test_split(trs, test_size=INNER_VAL, random_state=100 * rep + f)
            folds[rep][f] = {"train": ex(a), "val": ex(b), "test": ex([pats[i] for i in te])}
    check_folds(folds, stems, labels)
    jsave(folds, os.path.join(OUT, "folds.json"))
    return folds

def check_folds(folds, stems, labels):
    """Stop the run if any patient is shared between parts, or if the test folds do not cover every radiograph once."""
    for rep, F in folds.items():
        assert sorted(u for x in F.values() for u in x["test"]) == sorted(stems), f"repeat {rep}: test folds do not cover the data once"
        for f, x in F.items():
            P = {k: {patient(u) for u in x[k]} for k in ("train", "val", "test")}
            assert not (P["train"] & P["test"] or P["val"] & P["test"] or P["train"] & P["val"]), f"patient overlap in repeat {rep} fold {f}"
            assert sorted(x["train"] + x["val"] + x["test"]) == sorted(stems), f"repeat {rep} fold {f}: images lost or repeated"
            cnt = {k: np.bincount(np.concatenate([labels[u][:, 0] for u in x[k]]).astype(int), minlength=6).tolist() for k in x}
            log(f"fold r{rep} f{f}: images", {k: len(x[k]) for k in x}, "boxes per class", cnt)
    log("fold check passed: no patient in more than one part;", len({patient(u) for u in stems}), "patients,", len(stems), "radiographs")

def job_list():
    jobs = []
    for rep in (0, 1):
        for f in range(N_SPLITS):
            for arm in ("A2", "A7"): jobs.append(f"{arm}_r{rep}_f{f}")
    for f in range(N_SPLITS):
        for arm in ("A1", "A3", "A4", "A5", "A6"): jobs.append(f"{arm}_r0_f{f}")
    if SMOKE:
        jobs = [j for j in jobs if (j.startswith(("A2", "A7")) and j.endswith(("f0", "f1"))) or j.endswith("r0_f0")]
    return jobs

def parse_job(j):
    arm, r, f = j.split("_"); return arm, int(r[1:]), int(f[1:])

def resume_from_input():
    n = 0
    for mj in glob.glob("/kaggle/input/**/runs/*/metrics.json", recursive=True):
        fj = os.path.join(os.path.dirname(mj), "..", "..", "folds.json")
        if not os.path.exists(fj) or jload(fj) != jload(os.path.join(OUT, "folds.json")): continue   # different folds: do not reuse
        src = os.path.dirname(mj); dst = os.path.join(OUT, "runs", os.path.basename(src))
        if not os.path.exists(os.path.join(dst, "metrics.json")):
            shutil.copytree(src, dst, dirs_exist_ok=True); n += 1
    if n: log("resumed", n, "finished runs from an attached earlier output")

def prepare():
    global LOGF; LOGF = open(os.path.join(OUT, "log_prepare.txt"), "a")
    files, labels, names, rare, inst = prepare_data()
    make_folds(files, labels, inst)
    jobs = job_list(); jsave(jobs, os.path.join(OUT, "jobs.json"))
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    resume_from_input()
    from ultralytics import YOLO
    for w in sorted({w for w, _ in ARMS.values()}): YOLO(w)   # download once, before the workers start
    done = sum(os.path.exists(os.path.join(OUT, "runs", j, "metrics.json")) for j in jobs)
    log(f"prepared: {len(jobs)} jobs ({done} already done)")

# ----------------------------------------------------------------------------------------------
# One job
# ----------------------------------------------------------------------------------------------
def xywhn_to_xyxy(r, W, H):
    return np.array([(r[1] - r[3] / 2) * W, (r[2] - r[4] / 2) * H, (r[1] + r[3] / 2) * W, (r[2] + r[4] / 2) * H])

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0

def put(split_dir, stem, src_img, lab, new_stem=None):
    ns = new_stem or stem; ext = os.path.splitext(src_img)[1]
    link_or_copy(src_img, os.path.join(split_dir, "images", ns + ext)); write_label(os.path.join(split_dir, "labels", ns + ".txt"), lab)

def rfs_copies(stems, labels, rng):
    N = len(stems); fc = {}
    for u in stems:
        for c in set(labels[u][:, 0].astype(int)): fc[c] = fc.get(c, 0) + 1
    out = {}
    for u in stems:
        cs = set(labels[u][:, 0].astype(int))
        r = max([max(1.0, math.sqrt(RFS_T / (fc[c] / N))) for c in cs] + [1.0])
        k = int(math.floor(r)) + int(rng.random() < r - math.floor(r))
        out[u] = k - 1
    return out

def copy_paste(stems, labels, rare, rng, dst_dir):
    """Paste 1-2 rare-class lesions (from training images only) into each training image; returns count written."""
    import cv2
    bank = [(u, r) for u in stems for r in labels[u] if int(r[0]) in rare]
    if not bank: return 0
    cache = {}
    def load(u):
        if u not in cache:
            if len(cache) > 64: cache.pop(next(iter(cache)))
            cache[u] = cv2.imread(img_path(u))
        return cache[u]
    n = 0
    for u in stems:
        img = load(u).copy(); H, W = img.shape[:2]
        boxes = [xywhn_to_xyxy(r, W, H) for r in labels[u]]
        if boxes:
            b = np.array(boxes); hx0, hy0, hx1, hy1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
        else: hx0, hy0, hx1, hy1 = 0.2 * W, 0.2 * H, 0.8 * W, 0.8 * H
        hx0, hy0, hx1, hy1 = max(3, hx0), max(3, hy0), min(W - 3, hx1), min(H - 3, hy1)
        new = [r.copy() for r in labels[u]]; pasted = 0
        for _ in range(int(rng.integers(1, 3))):
            for _try in range(25):
                su, sr = bank[int(rng.integers(len(bank)))]
                src = load(su); sH, sW = src.shape[:2]
                sb = xywhn_to_xyxy(sr, sW, sH).round().astype(int)
                sb = [max(0, sb[0]), max(0, sb[1]), min(sW, sb[2]), min(sH, sb[3])]
                crop = src[sb[1]:sb[3], sb[0]:sb[2]]
                if crop.shape[0] < 4 or crop.shape[1] < 4: continue
                s = W / sW; cw, ch = max(4, int(round(crop.shape[1] * s))), max(4, int(round(crop.shape[0] * s)))
                if cw + 4 >= hx1 - hx0 or ch + 4 >= hy1 - hy0: continue
                crop = cv2.resize(crop, (cw, ch))
                cx = rng.uniform(hx0 + cw / 2 + 2, hx1 - cw / 2 - 2); cy = rng.uniform(hy0 + ch / 2 + 2, hy1 - ch / 2 - 2)
                nb = np.array([cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2])
                if any(iou(nb, xywhn_to_xyxy(r, W, H)) >= 0.1 for r in new): continue
                mask = np.full(crop.shape[:2], 255, np.uint8)
                try: img = cv2.seamlessClone(crop, img, mask, (int(round(cx)), int(round(cy))), cv2.NORMAL_CLONE)
                except cv2.error: continue
                new.append(np.array([sr[0], cx / W, cy / H, cw / W, ch / H])); pasted += 1; break
        if pasted:
            cv2.imwrite(os.path.join(dst_dir, "images", f"{u}__cp.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            write_label(os.path.join(dst_dir, "labels", f"{u}__cp.txt"), np.array(new)); n += 1
    return n

def build_job_data(job, fold, labels, rare, names, seed, mode):
    jd = os.path.join(WORK, "jobs", job)
    if os.path.exists(jd): shutil.rmtree(jd)
    for sp in ("train", "val", "test"):
        os.makedirs(os.path.join(jd, sp, "images")); os.makedirs(os.path.join(jd, sp, "labels"))
    for sp in ("train", "val", "test"):
        for u in fold[sp]: put(os.path.join(jd, sp), u, img_path(u), labels[u])
    rng = np.random.default_rng(seed); n_extra_rfs = n_cp = 0
    if "rfs" in mode:
        for u, k in rfs_copies(fold["train"], labels, rng).items():
            for i in range(k): put(os.path.join(jd, "train"), u, img_path(u), labels[u], f"{u}__r{i + 1}"); n_extra_rfs += 1
    if "cp" in mode: n_cp = copy_paste(fold["train"], labels, rare, rng, os.path.join(jd, "train"))
    names_y = "".join(f"  {i}: {json.dumps(n)}\n" for i, n in enumerate(names))
    for fn, val in (("data.yaml", "val/images"), ("test.yaml", "test/images")):
        with open(os.path.join(jd, fn), "w", encoding="utf-8") as fh:
            fh.write(f"path: {json.dumps(jd)}\ntrain: train/images\nval: {val}\nnames:\n{names_y}")
    return jd, n_extra_rfs, n_cp

def predict_split(model, stems, labels, device, conf=0.05):
    """Detections at conf>=0.05 with TP flag (same class, IoU>=0.5, greedy by confidence)."""
    rows = []
    paths = [img_path(u) for u in stems]
    for u, r in zip(stems, model.predict(paths, conf=conf, iou=0.7, imgsz=IMGSZ, device=device, verbose=False, stream=True, max_det=300)):
        H, W = r.orig_shape; gt = [(int(g[0]), xywhn_to_xyxy(g, W, H)) for g in labels[u]]
        used = set()
        b = r.boxes; xyxy = b.xyxy.cpu().numpy(); cf = b.conf.cpu().numpy(); cl = b.cls.cpu().numpy().astype(int)
        for i in np.argsort(-cf, kind="stable"):
            best, bj = 0.0, -1
            for j, (gc, gb) in enumerate(gt):
                if j in used or gc != cl[i]: continue
                v = iou(xyxy[i], gb)
                if v > best: best, bj = v, j
            tp = best >= 0.5
            if tp: used.add(bj)
            g = gt[bj][1] if tp else [np.nan] * 4
            rows.append(dict(img=u, cls=int(cl[i]), conf=float(cf[i]), tp=int(tp), iou=float(best),
                             x0=xyxy[i][0], y0=xyxy[i][1], x1=xyxy[i][2], y1=xyxy[i][3], gx0=g[0], gy0=g[1], gx1=g[2], gy1=g[3]))
    return pd.DataFrame(rows, columns=["img", "cls", "conf", "tp", "iou", "x0", "y0", "x1", "y1", "gx0", "gy0", "gx1", "gy1"])

def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def fit_temperature(conf, tp):
    from scipy.optimize import minimize_scalar
    if len(conf) < 5 or tp.min() == tp.max(): return 1.0
    z = logit(conf)
    def nll(lt):
        p = np.clip(1 / (1 + np.exp(-z / np.exp(lt))), 1e-7, 1 - 1e-7)
        return -np.mean(tp * np.log(p) + (1 - tp) * np.log(1 - p))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))

def dece(conf, tp, bins=10):
    if len(conf) == 0: return np.nan
    e = 0.0; idx = np.minimum((conf * bins).astype(int), bins - 1)
    for b in range(bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(tp[m].mean() - conf[m].mean())
    return float(e)

def eigen_cam(net, img, rng):
    """Eigen-CAM on the SPPF output (first principal component, sign fixed) and a random map at the same grid,
    both upsampled identically to image size."""
    import torch, cv2
    mods = list(net.model)
    tgt = [m for m in mods if type(m).__name__ == "SPPF"]
    if not tgt:
        up = [i for i, m in enumerate(mods) if type(m).__name__ == "Upsample"]
        tgt = [mods[up[0] - 1]] if up else [mods[len(mods) // 2]]
    tgt = tgt[0]
    H, W = img.shape[:2]; r = IMGSZ / max(H, W); nh, nw = int(round(H * r)), int(round(W * r))
    ph, pw = int(math.ceil(nh / 32) * 32), int(math.ceil(nw / 32) * 32)
    canvas = np.full((ph, pw, 3), 114, np.uint8); canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
    p0 = next(net.parameters())
    x = torch.from_numpy(canvas[..., ::-1].copy()).permute(2, 0, 1)[None].float().div(255).to(p0.device).to(p0.dtype)
    act = {}
    h = tgt.register_forward_hook(lambda m, i, o: act.__setitem__("a", (o[0] if isinstance(o, (list, tuple)) else o).detach()))
    with torch.no_grad(): net(x)
    h.remove()
    A = act["a"][0].float().cpu().numpy(); C, hh, ww = A.shape
    M = A.reshape(C, -1).T; Mc = M - M.mean(0)
    _, _, vt = np.linalg.svd(Mc, full_matrices=False); proj = Mc @ vt[0]
    if np.corrcoef(proj, M.sum(1))[0, 1] < 0: proj = -proj
    def up(g):
        g = np.maximum(g, 0); g = g / (g.max() + 1e-9)
        return cv2.resize(cv2.resize(g.astype(np.float32), (pw, ph))[:nh, :nw], (W, H))
    return up(proj.reshape(hh, ww)), up(rng.random((hh, ww)))

def dras_one(sal, det, gt, top=0.2):
    H, W = sal.shape; x0, y0, x1, y1 = det; cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    X0, Y0, X1, Y1 = int(max(0, cx - w)), int(max(0, cy - h)), int(min(W, cx + w)), int(min(H, cy + h))
    reg = sal[Y0:Y1, X0:X1]
    if reg.size < 4: return np.nan
    thr = np.quantile(reg, 1 - top); ys, xs = np.nonzero(reg >= thr)
    if len(xs) == 0: return np.nan
    return iou([X0 + xs.min(), Y0 + ys.min(), X0 + xs.max() + 1, Y0 + ys.max() + 1], gt)

def run_dras(model, preds, seed):
    import cv2
    net = model.model.float().eval(); rng = np.random.default_rng(seed); rows = []
    tps = preds[(preds.tp == 1) & (preds.conf >= 0.25)]
    for u, g in tps.groupby("img", sort=True):
        img = cv2.imread(img_path(u)); cam, rnd = eigen_cam(net, img, rng)
        for _, r in g.iterrows():
            det = [r.x0, r.y0, r.x1, r.y1]; gt = [r.gx0, r.gy0, r.gx1, r.gy1]
            rows.append(dict(img=u, cls=int(r.cls), conf=r.conf, dras_eigencam=dras_one(cam, det, gt), dras_random=dras_one(rnd, det, gt)))
    return pd.DataFrame(rows)

def run_job(job, device):
    from ultralytics import YOLO
    rd = os.path.join(OUT, "runs", job)
    if os.path.exists(os.path.join(rd, "metrics.json")): return
    os.makedirs(rd, exist_ok=True)
    arm, rep, f = parse_job(job); weights, mode = ARMS[arm]
    meta = jload(os.path.join(OUT, "dataset_meta.json")); names, rare = meta["names"], meta["rare"]
    fold = jload(os.path.join(OUT, "folds.json"))[str(rep)][str(f)]
    labels = {u: read_label(lbl_path(u)) for u in meta["files"]}
    seed = 1000 * rep + f
    random.seed(seed); np.random.seed(seed)
    t = time.time()
    jd, n_rfs, n_cp = build_job_data(job, fold, labels, rare, names, seed, mode)
    n_base = len(fold["train"]); n_list = n_base + n_rfs + n_cp
    ep = max(1, int(round(EPOCHS * n_base / n_list))); pat = max(1, int(round(PATIENCE * n_base / n_list)))
    log(f"{job}: {weights} mode={mode or 'none'} train={n_base}+{n_rfs} rfs+{n_cp} cp, epochs={ep}, patience={pat}")
    model = YOLO(weights)
    model.train(data=os.path.join(jd, "data.yaml"), epochs=ep, patience=pat, imgsz=IMGSZ, batch=BATCH, seed=seed,
                deterministic=True, project=os.path.join(jd, "runs"), name="train", exist_ok=True, plots=False,
                workers=2 if KAGGLE else 0, device=device, verbose=False)
    tdir = os.path.join(jd, "runs", "train")
    best = os.path.join(tdir, "weights", "best.pt")
    if not os.path.exists(best): best = os.path.join(tdir, "weights", "last.pt")
    if os.path.exists(os.path.join(tdir, "results.csv")): shutil.copy2(os.path.join(tdir, "results.csv"), os.path.join(rd, "train_results.csv"))
    train_s = time.time() - t
    m = YOLO(best)
    v = m.val(data=os.path.join(jd, "test.yaml"), split="val", imgsz=IMGSZ, batch=BATCH, conf=0.001, iou=0.7, plots=False,
              device=device, verbose=False, project=os.path.join(jd, "runs"), name="val_test", exist_ok=True)
    bx = v.box
    ap50 = {names[int(c)]: float(bx.ap50[i]) for i, c in enumerate(bx.ap_class_index)}
    ap = {names[int(c)]: float(bx.ap[i]) for i, c in enumerate(bx.ap_class_index)}
    try:
        vt = m.val(data=os.path.join(jd, "test.yaml"), split="val", imgsz=IMGSZ, batch=BATCH, conf=0.001, iou=0.7, plots=False,
                   device=device, verbose=False, augment=True, project=os.path.join(jd, "runs"), name="val_tta", exist_ok=True)
        tta = float(vt.box.map50)
    except Exception as e:
        log(f"{job}: TTA failed ({type(e).__name__}: {e})"); tta = float("nan")
    pv = predict_split(m, fold["val"], labels, device); pt = predict_split(m, fold["test"], labels, device)
    T = fit_temperature(pv.conf.values, pv.tp.values)
    pt["conf_T"] = 1 / (1 + np.exp(-logit(pt.conf.values) / T)) if len(pt) else []
    pv.assign(split="val").to_csv(os.path.join(rd, "preds_val.csv.gz"), index=False)
    pt.assign(split="test").to_csv(os.path.join(rd, "preds_test.csv.gz"), index=False)
    present = sorted({int(c) for u in fold["test"] for c in labels[u][:, 0]})
    rare_aps = [ap50[names[c]] for c in rare if c in present and names[c] in ap50]
    res = dict(job=job, arm=arm, rep=rep, fold=f, seed=seed, weights=weights, mode=mode or "none", epochs=ep, patience=pat,
               n_train_orig=n_base, n_rfs_extra=n_rfs, n_cp=n_cp, n_val=len(fold["val"]), n_test=len(fold["test"]),
               map50=float(bx.map50), map50_95=float(bx.map), precision=float(bx.mp), recall=float(bx.mr),
               rare_ap50=float(np.mean(rare_aps)) if rare_aps else float("nan"), n_rare_present=len(rare_aps),
               tta_map50=tta, temperature=T,
               dece_before=dece(pt.conf.values, pt.tp.values) if len(pt) else float("nan"),
               dece_after=dece(pt.conf_T.values, pt.tp.values) if len(pt) else float("nan"),
               n_dets_val=len(pv), n_dets_test=len(pt), ap50_per_class=ap50, ap50_95_per_class=ap,
               train_seconds=train_s)
    if arm in SALIENCY_ARMS and rep == 0:
        try:
            d = run_dras(m, pt, seed); d.to_csv(os.path.join(rd, "dras.csv"), index=False)
            res.update(dras_eigencam_mean=float(d.dras_eigencam.mean()) if len(d) else float("nan"),
                       dras_random_mean=float(d.dras_random.mean()) if len(d) else float("nan"), n_dras=len(d))
        except Exception: log(f"{job}: DRAS failed\n" + traceback.format_exc())
        shutil.copy2(best, os.path.join(rd, "best.pt"))
    res["total_seconds"] = time.time() - t
    jsave(res, os.path.join(rd, "metrics.json"))
    shutil.rmtree(jd, ignore_errors=True)
    log(f"{job}: mAP50 {res['map50']:.3f} rare {res['rare_ap50']:.3f} D-ECE {res['dece_before']:.3f}->{res['dece_after']:.3f} "
        f"({res['total_seconds'] / 60:.1f} min)")

def worker(k, n):
    global LOGF; LOGF = open(os.path.join(OUT, f"log_g{k}.txt"), "a")
    import torch
    device = 0 if torch.cuda.is_available() else "cpu"
    jobs = jload(os.path.join(OUT, "jobs.json"))[k::n]
    log(f"worker {k}/{n} on device {device}: {len(jobs)} jobs")
    for j in jobs:
        if os.path.exists(os.path.join(OUT, "runs", j, "metrics.json")): continue
        if (time.time() - T0) / 3600 > GUARD_H:
            log(f"time guard reached ({GUARD_H} h): stopping before {j}. Re-run the notebook with this output attached to resume."); break
        try: run_job(j, device)
        except Exception: log(f"{j}: FAILED\n" + traceback.format_exc())
    log(f"worker {k} finished")

# ----------------------------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------------------------
def paired(a, b, label, unit):
    from scipy import stats
    d = np.asarray(a, float) - np.asarray(b, float); ok = ~np.isnan(d); d = d[ok]; n = len(d)
    out = dict(test=label, unit=unit, n=n, mean_a=float(np.nanmean(np.asarray(a, float)[ok])) if n else np.nan,
               mean_b=float(np.nanmean(np.asarray(b, float)[ok])) if n else np.nan, mean_diff=float(d.mean()) if n else np.nan)
    if n >= 2 and d.std(ddof=1) > 0:
        t = stats.ttest_rel(np.asarray(a, float)[ok], np.asarray(b, float)[ok]); se = d.std(ddof=1) / math.sqrt(n)
        q = stats.t.ppf(0.975, n - 1)
        out.update(ci_low=d.mean() - q * se, ci_high=d.mean() + q * se, p_t=float(t.pvalue))
    else: out.update(ci_low=np.nan, ci_high=np.nan, p_t=np.nan)
    try: out["p_wilcoxon"] = float(stats.wilcoxon(d).pvalue) if n >= 2 and np.any(d != 0) else np.nan
    except Exception: out["p_wilcoxon"] = np.nan
    return out

def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj

def analyse():
    global LOGF; LOGF = open(os.path.join(OUT, "log_analyse.txt"), "a")
    meta = jload(os.path.join(OUT, "dataset_meta.json")); summ = jload(os.path.join(OUT, "dataset_summary.json"))
    names, rare = meta["names"], meta["rare"]
    recs = [jload(p) for p in sorted(glob.glob(os.path.join(OUT, "runs", "*", "metrics.json")))]
    if not recs: log("no finished runs"); return
    df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in recs])
    df.to_csv(os.path.join(OUT, "per_run.csv"), index=False)
    pc = pd.DataFrame([dict(job=r["job"], arm=r["arm"], rep=r["rep"], fold=r["fold"], cls=c, ap50=v, ap50_95=r["ap50_95_per_class"].get(c))
                       for r in recs for c, v in r["ap50_per_class"].items()])
    pc.to_csv(os.path.join(OUT, "per_class.csv"), index=False)
    key = ["rep", "fold"]
    def pair(arm_a, arm_b, col, reps=(0, 1)):
        a = df[(df.arm == arm_a) & df.rep.isin(reps)][key + [col]]; b = df[(df.arm == arm_b) & df.rep.isin(reps)][key + [col]]
        m = a.merge(b, on=key, suffixes=("_a", "_b")); return m[col + "_a"].values, m[col + "_b"].values
    prim = []
    prim.append(dict(id="P1", **paired(*pair("A7", "A2", "map50"), "mAP@0.5: A7 (RFS+CP) - A2 (baseline)", "fold-run")))
    prim.append(dict(id="P2", **paired(*pair("A7", "A2", "rare_ap50"), "rare-class AP@0.5: A7 - A2", "fold-run")))
    a2 = df[df.arm == "A2"]
    prim.append(dict(id="P3", **paired(a2.dece_after.values, a2.dece_before.values, "D-ECE: after - before temperature (A2)", "fold-run")))
    dr = [pd.read_csv(p) for p in glob.glob(os.path.join(OUT, "runs", "A2_r0_f*", "dras.csv")) if os.path.getsize(p) > 5]
    dr = pd.concat(dr) if dr else pd.DataFrame(columns=["img", "dras_eigencam", "dras_random"])
    prim.append(dict(id="P4", **paired(dr.dras_eigencam.values, dr.dras_random.values, "DRAS: Eigen-CAM - random map (A2)", "TP detection")))
    pt = pd.DataFrame(prim)
    pcol = np.where(pt.id == "P4", pt.p_wilcoxon, pt.p_t)
    pt["p_primary"] = pcol
    okp = ~np.isnan(pt.p_primary.values)
    pt["p_holm"] = np.nan
    if okp.any(): pt.loc[okp, "p_holm"] = holm(pt.p_primary.values[okp])
    pt["holm_complete"] = bool(okp.all())
    pt.to_csv(os.path.join(OUT, "primary_tests.csv"), index=False)
    sec = []
    for arm in ("A1", "A3", "A4", "A5", "A6"):
        for col in ("map50", "rare_ap50"):
            sec.append(dict(comparison=f"{arm} - A2 ({col}, repeat 0)", **paired(*pair(arm, "A2", col, reps=(0,)), "", "fold")))
    sec.append(dict(comparison="A7 - A2 (map50_95)", **paired(*pair("A7", "A2", "map50_95"), "", "fold-run")))
    sec.append(dict(comparison="A2: TTA - plain mAP@0.5", **paired(a2.tta_map50.values, a2.map50.values, "", "fold-run")))
    a7 = df[df.arm == "A7"]
    sec.append(dict(comparison="A7: D-ECE after - before", **paired(a7.dece_after.values, a7.dece_before.values, "", "fold-run")))
    if len(dr):
        dimg = dr.groupby("img")[["dras_eigencam", "dras_random"]].mean()
        sec.append(dict(comparison="A2 DRAS Eigen-CAM - random, per-image means", **paired(dimg.dras_eigencam.values, dimg.dras_random.values, "", "image")))
    st = pd.DataFrame(sec).drop(columns=["test"]); st.to_csv(os.path.join(OUT, "secondary_tests.csv"), index=False)
    agg = df.groupby("arm").agg(runs=("job", "count"), map50=("map50", "mean"), map50_sd=("map50", "std"), map50_95=("map50_95", "mean"),
                                rare_ap50=("rare_ap50", "mean"), precision=("precision", "mean"), recall=("recall", "mean"),
                                tta_map50=("tta_map50", "mean"), dece_before=("dece_before", "mean"), dece_after=("dece_after", "mean"),
                                T=("temperature", "median"), train_min=("train_seconds", lambda s: s.mean() / 60)).reset_index()
    cls_tab = pc.groupby(["arm", "cls"]).ap50.mean().unstack("cls").reset_index()
    jobs = jload(os.path.join(OUT, "jobs.json"))
    L = ["# Paper 11 rerun 2 summary (patient-grouped folds)", "", f"Runs finished: {len(df)} of {len(jobs)}" + ("  **(SMOKE TEST - not results)**" if SMOKE else ""), "",
         "## Data", "", f"Images: {summ['n_images']} (without boxes: {summ['n_images_without_boxes']}). Class names from: {summ['class_names_source']}.", "",
         "Instances per class: " + ", ".join(f"{k} {v}" for k, v in summ["instances_per_class"].items()), "",
         f"Rare classes (fewest instances, fixed rule): **{', '.join(summ['rare_classes'])}**. Check `class_examples.png` before writing class names.", "",
         "## Primary tests (Holm over P1-P4)", "", md(pt[["id", "test", "unit", "n", "mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "p_t", "p_wilcoxon", "p_holm"]]), "",
         "P1-P3 use the paired t-test (Wilcoxon also shown); P4 uses Wilcoxon. Fold-runs share data, so p-values are optimistic; report effect sizes with CIs.", "",
         "## Arms (means over finished fold-runs)", "", md(agg), "", "## Per-class AP@0.5 (mean over fold-runs where the class is in the test fold)", "", md(cls_tab, ".3f"), "",
         "## Secondary comparisons (not corrected)", "", md(st[["comparison", "unit", "n", "mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "p_t", "p_wilcoxon"]]), ""]
    open(os.path.join(OUT, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L))
    log("analysis written:", os.path.join(OUT, "SUMMARY.md"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true"); ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--worker", type=int); ap.add_argument("--nworkers", type=int, default=1)
    a = ap.parse_args()
    if a.prepare: prepare()
    if a.worker is not None: worker(a.worker, a.nworkers)
    if a.analyse: analyse()
