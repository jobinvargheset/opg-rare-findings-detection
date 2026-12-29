"""Local checks without training: draws, exclusions, matching, and whether the analysis recovers a planted effect (python test_partner_swap.py)."""
import os, sys, glob, tempfile, itertools
os.environ["XCD_OUT"] = tempfile.mkdtemp(); os.environ["XCD_WORK"] = tempfile.mkdtemp()
import numpy as np, pandas as pd, xcd_base as B, partner_swap as S
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "..", "dataset", "unpacked", "Dental OPG XRAY Dataset", "Dental OPG (Object Detection)", "Original Dataset")
L = {os.path.basename(p)[:-4]: B.read_label(p[:-4] + ".txt") for p in glob.glob(D + "/*.jpg")}; L.pop("178"); assert len(L) == 230
inst = sum(S.counts(l) for l in L.values()); assert inst.tolist() == [194, 37, 196, 14, 97, 651], inst
draws = {f"d{d}_x{x}": S.make_draw(L, inst, d, x) for d in range(10) for x in (0, 1)}
assert draws == {f"d{d}_x{x}": S.make_draw(L, inst, d, x) for d in range(10) for x in (0, 1)}, "draws are not reproducible"
for D_ in draws.values(): assert (len(D_["index"]), len(D_["partner"]), len(D_["unrelated"]), len(D_["control"]), len(D_["pool"])) == (16, 16, 16, 24, 157)
c = lambda us: sum(S.counts(L[u]) for u in us)
print("mean boxes per class, partners ", np.mean([c(d["partner"]) for d in draws.values()], 0).round(1)); print("mean boxes per class, unrelated", np.mean([c(d["unrelated"]) for d in draws.values()], 0).round(1))
print("training boxes per class PARTNER", np.mean([c(d["pool"] + d["partner"]) for d in draws.values()], 0).round(1), "UNRELATED", np.mean([c(d["pool"] + d["unrelated"]) for d in draws.values()], 0).round(1)); print("control rare boxes per draw", [int(c(d["control"])[[1, 3]].sum()) for d in draws.values()])
def fake(pP, pU, pC, seed):
    r = np.random.default_rng(seed); o = {}
    for k, d in draws.items():
        for q in "PU":
            rows = [(u, int(b[0]), .6, int(r.random() < (pC if u in d["control"] else pP if q == "P" else pU)), "control" if u in d["control"] else "index") for u in d["index"] + d["control"] for b in L[u]]
            o[f"S_{q}_{k}"] = pd.DataFrame(rows, columns=["img", "cls", "conf", "tp", "role"])
    return o
a = S.summarise(L, draws, fake(.7, .4, .5, 1))["conf0.25"]; m = a["findings_index"]; print("planted 0.30:", {k: m[k] for k in ("n_patients", "mean_diff", "ci", "p_sign_flip", "boxes_found")}); assert abs(m["mean_diff"] - .3) < .08 and m["p_sign_flip"] < .01
assert abs(a["findings_control"]["mean_diff"]) < .06
n = [S.patient_diff((lambda t: t[(t.role == "index") & (t.cls != 5)])(S.box_table(L, draws, fake(.5, .5, .5, s), .25))) for s in range(2, 32)]; ps = [S.sign_flip(x) for x in n]; print("no effect: share p<0.05 in 30 tries", np.mean(np.array(ps) < .05))
assert np.mean(np.array(ps) < .05) <= .17
assert S.sign_flip([1] * 5) == 2 / 32 and S.sign_flip([1, -1]) == 1
p = pd.DataFrame({"img": ["a"] * 3, "cls": [0] * 3, "conf": [.9, .8, .7], "tp": [1, 0, 1]}); assert abs(S.ap50(p, {"a": np.array([[0, .1, .1, .1, .1], [0, .5, .5, .1, .1]])}, ["a"]) - (0.5 + 0.5 * 2 / 3)) < 1e-9
print("eligible patients:", sorted(n[0].index)); J = S.job_list(); assert len(J) == 46; print("jobs", len(J), "ALL CHECKS PASSED")
