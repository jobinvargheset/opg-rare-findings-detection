# Paper 11 rerun 2: patient-grouped folds (written 12 Dec 2026, before any result of this run)

**Why:** rerun 1 split by image, but 33 of the 231 radiographs show only 16 people (`analysis/same_patient_groups.json`; found by image matching, confirmed by eye by the analyst, not yet by the author). This is a correction made **after** the results of rerun 1 were seen; the paper must say so.

**Everything in `../DESIGN.md` stays the same** (arms, 45 runs, seeds, budgets, evaluation, primary tests P1-P4 with Holm, reading rule), except:
1. The unit that is stratified and split, in the outer folds and the inner validation split, is the **patient**. A patient's stratum is the rarest class in any of their radiographs. The run stops if a patient appears in two parts.
2. Radiograph **178** is excluded (its label file is missing): 230 radiographs, at most 213 patients.
3. Class names are corrected (confirmed against the classification folders). Rare classes by the same rule: Fractured Teeth, Infection.
4. Ultralytics is pinned to 8.4.234, the version used in rerun 1.
5. Finished runs are only reused if they come from identical folds.

**Reporting:** these results replace rerun 1 as the main results, whatever they show. Rerun 1 is reported as the image-split comparison. The Nadeau-Bengio corrected tests used in the paper are applied as before.
**Secondary, fixed now:** P1-P3 rescored with one radiograph per patient (lowest number kept), because copies of one radiograph count twice in a test fold.
**Limits:** repeats the search missed could remain; the two sets of folds differ in more than the grouping, so a difference between reruns is not a clean estimate of leakage.
