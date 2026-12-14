"""Derive xcd_dental_grouped.py from ../xcd_dental_rerun.py by a few exact replacements, so the diff is auditable."""
import os
H = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(H, "..", "xcd_dental_rerun.py"), encoding="utf-8").read()
def sub(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
sub('"""Paper 11 rerun: imbalance-aware YOLO26 on panoramic radiographs (design: DESIGN.md).\n',
    '"""Paper 11 rerun 2, PATIENT-GROUPED folds: imbalance-aware YOLO26 on panoramic radiographs (design: DESIGN_GROUPED.md).\n'
    'Same as rerun 1 except: folds are drawn on patients, radiograph 178 (label file missing) is excluded, class names corrected.\n')
sub('DEFAULT_NAMES = ["BDC-BDR", "Caries", "Fractured Teeth", "Healthy Teeth", "Impacted teeth", "Infection"]',
    '''DEFAULT_NAMES = ["Caries", "Infection", "Impacted teeth", "Fractured Teeth", "BDC-BDR", "Healthy Teeth"]   # confirmed 12 Dec 2026
EXCLUDE = {"178"}   # its label file is missing from the published dataset, so it is not a true negative
PATIENT_GROUPS = [  # radiographs of the same person (found by image matching, confirmed by eye)
    ["65", "82", "128"], ["67", "130"], ["86", "102"], ["70", "87"], ["68", "85"], ["73", "94"], ["79", "134"], ["139", "229"],
    ["80", "97"], ["71", "90"], ["72", "91"], ["44", "185"], ["109", "114"], ["27", "31"], ["8", "56"], ["21", "43"]]
PATIENT = {u: "p" + g[0] for g in PATIENT_GROUPS for u in g}
def patient(u): return PATIENT.get(u, "p" + u)''')
sub('name_src = "notebook\'s alphabetical guess (unverified)"', 'name_src = "confirmed against the dataset\'s classification folders"')
sub('''if p.lower().endswith(IMG_EXT))
    txts''', '''if p.lower().endswith(IMG_EXT))
    stems_found = {os.path.splitext(os.path.basename(p))[0] for p in imgs}
    missing = (EXCLUDE | set(PATIENT)) - stems_found
    assert not missing, f"expected radiographs not found: {sorted(missing)}"
    imgs = [p for p in imgs if os.path.splitext(os.path.basename(p))[0] not in EXCLUDE]
    txts''')
a, b = s.index("def make_folds("), s.index("def job_list(")
s = s[:a] + '''def make_folds(files, labels, inst):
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

''' + s[b:]
# finished runs of rerun 1 used image-level folds: never resume from them
sub('''        src = os.path.dirname(mj); dst =''', '''        fj = os.path.join(os.path.dirname(mj), "..", "..", "folds.json")
        if not os.path.exists(fj) or jload(fj) != jload(os.path.join(OUT, "folds.json")): continue   # different folds: do not reuse
        src = os.path.dirname(mj); dst =''')
sub('"# Paper 11 rerun summary"', '"# Paper 11 rerun 2 summary (patient-grouped folds)"')
open(os.path.join(H, "xcd_dental_grouped.py"), "w", encoding="utf-8").write(s)
t = open(os.path.join(H, "..", "make_notebook.py"), encoding="utf-8").read().replace("xcd_dental_rerun", "xcd_dental_grouped")
for a, b in (("# Paper 11 rerun: imbalance-aware", "# Paper 11 rerun 2 (patient-grouped folds): imbalance-aware"), ("DESIGN.md", "DESIGN_GROUPED.md"),
             ("!pip install -q -U ultralytics", "!pip install -q ultralytics==8.4.234"), ("(about 4–6 h)", "(about 1.5 h)"), ("results_paper11", "results_paper11_grouped"),
             ("If the names are wrong, stop and fix `DEFAULT_NAMES` in the script cell.", "Names were confirmed against the dataset's classification folders.")):
    assert a in t, a; t = t.replace(a, b)
open(os.path.join(H, "make_notebook.py"), "w", encoding="utf-8").write(t)
