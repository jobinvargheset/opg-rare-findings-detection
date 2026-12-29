# Paper 11: the same repeat check on a second public dataset (DENTEX)

Written 27 December 2026 before any image of the second dataset was seen. Descriptive; no hypothesis test.
**Dataset:** DENTEX Challenge 2023, Zenodo 10.5281/zenodo.7812323, CC BY 4.0: the 705 training radiographs with diagnosis boxes (caries, deep caries, periapical lesion, impacted tooth). PanoraDent (Mendeley 2w8ppb94s4) was preferred because it has a fracture class, but its files are behind a bot check and could not be fetched automatically. The choice was not based on any result.
**Already known:** DentUnity (arXiv 2612.03671) reports copies within and between public dental sets. This check is therefore not new in kind; it shows what our own procedure finds elsewhere.

1. **Search.** Same first-pass method and settings as for the main dataset (SIFT at 640 px, up to 500 keypoints, mutual ratio test 0.8, affine RANSAC with 6 px tolerance, plain and mirrored). All pairs compared. Pairs with 8 or more consistent matches are candidates and are looked at one by one. The second pass for separate exposures is not run, so the count is a lower bound for repeated patients.
2. **Sensitivity control.** 100 radiographs drawn at random (seed 0) are altered (crop 2-8% per side, rotation up to 3 degrees, contrast and brightness change, JPEG quality 40-80, half mirrored) and searched for in the same way. Share found with 8 or more matches is reported.
3. **Label agreement.** For each confirmed pair, the same registration and matching of boxes as in `label_agreement.py` (one to one, any class, IoU >= 0.3), then same class / different class / in one copy only.
4. **Reporting.** Whatever is found, including nothing, goes in the paper. No detector is trained on DENTEX.

**Note added 27 December 2026, about 18:15, before any result was seen.** The first run (pushed 13:05) was still unfinished after 5 hours. The likely cause, not confirmed because Kaggle shows no log while it runs, is that the threads in its comparison step block each other. A second copy, `kaggle_push_fast/dentex_check_fast.py`, runs the same calculation with separate processes and one numerical thread each. Images, settings, seeds, thresholds and outputs are unchanged. If both finish, they are compared and any difference is reported.

**Outcome and deviation, 28 December 2026.** The first copy was cut off at Kaggle's 12-hour limit without a result; the fast copy finished (01:16 local). 1,040 comparisons reached 8 matches, far more than expected. Only the 60 pairs with the most matches (11 or more) were viewed, not all candidates as item 1 says. The paper states this. Result: no copies, one repeated patient (train_245, train_87). First viewing by Claude; the author's confirmation is still needed.
