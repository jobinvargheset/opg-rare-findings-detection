"""Local test without training: real labels -> make_folds + checks, job data for the RFS arm, and a deliberate leak that must be caught."""
import os, sys, glob, json, tempfile
tmp = tempfile.mkdtemp(); os.environ["XCD_OUT"] = tmp + "/out"; os.environ["XCD_WORK"] = tmp + "/work"
import xcd_dental_grouped as X, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
src = glob.glob(os.path.join(H, "..", "dataset", "unpacked", "*", "*Object Detection*", "Original Dataset"))[0]
st = [os.path.splitext(os.path.basename(p))[0] for p in glob.glob(src + "/*") if p.lower().endswith(X.IMG_EXT)]
assert (X.EXCLUDE | set(X.PATIENT)) <= set(st); st = [u for u in st if u not in X.EXCLUDE]
g = json.load(open(os.path.join(H, "..", "analysis", "same_patient_groups.json")))
assert {frozenset(map(str, q)) for q in g} == {frozenset(q) for q in X.PATIENT_GROUPS}, "groups differ from the analysis"
lab = {u: X.read_label(os.path.join(src, u + ".txt")) for u in st}
inst = np.bincount(np.concatenate([l[:, 0] for l in lab.values()]).astype(int), minlength=6)
print("boxes", dict(zip(X.DEFAULT_NAMES, inst)), "| images without boxes", [u for u in st if not len(lab[u])])
F = X.make_folds({u: u + ".jpg" for u in st}, lab, inst)
old = json.load(open(os.path.join(H, "..", "results", "results", "folds.json")))
for nm, Q in (("old", old), ("new", F)):
    for r in Q:
        print(nm, "rep", r, "test images/boxes of infection, fracture:", [tuple(sum((lab[u][:, 0] == c).any() if k == 0 else (lab[u][:, 0] == c).sum() for u in x["test"] if u in lab) for c in (1, 3) for k in (0, 1)) for x in Q[r].values()])
import copy; B = copy.deepcopy(F); B[0][0]["train"].append("82") if "82" not in B[0][0]["train"] else B[0][0]["test"].append("82")
try: X.check_folds(B, st, lab); print("LEAK NOT CAUGHT")
except AssertionError as e: print("deliberate leak caught:", e)
try: X.check_folds({0: {int(k): v for k, v in old["0"].items()}}, st + ["178"], {**lab, "178": np.zeros((0, 5))}); print("OLD FOLDS NOT CAUGHT")
except AssertionError as e: print("old folds caught:", e)
