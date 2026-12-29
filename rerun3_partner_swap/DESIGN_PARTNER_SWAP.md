# Paper 11 rerun 3: partner-swap test and the dataset's own split

Written 27 December 2026, before any result of this run. Approved by the author ("Yes, do both", 27 Dec 2026).
**Known when this was written:** reruns 1 and 2 were finished. In rerun 1 (split by image) the two main arms found 13 of 28 rare boxes whose patient had another image with the same kind of rare finding in development, and 1 of 176 others; in rerun 2 (split by patient) they found 0 of 60 rare boxes in the repeated patients. Those runs had different folds, so they do not isolate the effect. This run is confirmatory for the question below but was designed after seeing them. The paper must say so.

**Close earlier work (must be cited; no claim to be first):** Li and Oluwadare, arXiv 2611.28161 (fixed test images, same-patient images added or replaced, brain MRI classification); DentUnity, arXiv 2612.03671 (copies of test radiographs swapped into training, YOLO11n, overall mAP); Tampu et al. 2022 (OCT).

## Part S: partner swap (primary)
**Question:** with the test images fixed, does having another image of the same patient in training raise the detector's sensitivity on that patient's findings?

- **Index and partner.** The 16 repeated patients (author-confirmed list) each give one index image (tested) and one partner image. Direction 0 tests the first listed image, direction 1 the second. In the group with three copies (128, 65, 82) image 82 is used nowhere.
- **Two conditions, same test images, same training-set size, same seed.** PARTNER: common pool + 16 partners. UNRELATED: common pool + 16 images of other patients, matched one to one to the partners from a random 75% of the single-image patients. A match must have the same rarest class; among those, the assignment with the smallest total difference in box counts per class is used (healthy teeth weighted 0.25).
- **Common pool:** the other single-image patients after removing the 16 matched images and 24 control test images.
- **Control test images:** 24 single-image patients, stratified by rarest class, never in training in either condition.
- **Replicates:** 10 random draws x 2 directions x 2 conditions = 40 trainings. The draw is shared by the two conditions.
- **Training:** YOLO26s pretrained weights, 640 px, batch 16, 100 epochs, library defaults (Ultralytics 8.4.234), no early stopping, final weights, no resampling or pasting. Nothing is selected on test images.
- **Match rule:** same class, IoU >= 0.5, confidence >= 0.25, as in reruns 1 and 2.

**Primary outcome (one test):** per patient, sensitivity for findings other than healthy teeth (healthy teeth are incompletely labelled) on the index images, PARTNER minus UNRELATED, averaged over draws and over directions that have at least one such box. The patient is the unit. Two-sided exact sign-flip test on the patient means, alpha 0.05, with a 95% patient-bootstrap interval. Thirteen of the 16 patients have such a box; the other three cannot contribute.

**Secondary, descriptive only (no significance claims):**
1. Rare boxes (fractured tooth, infection), split by whether the partner carries the same rare class. Counts of boxes, images and patients are always given.
2. All findings, split by whether the partner carries a box of the same class.
3. Copies of one radiograph (12 patients) and separate exposures (4 patients) separately.
4. Control images: the same difference. It should be near zero.
5. mAP50 on index images and on control images; false positives per image.
6. The primary comparison without broken-down crown/root boxes, and per class. Reason, fixed now: the partners carry more of these boxes than any matched set can (see the balance table printed by `test_partner_swap.py`), which could favour PARTNER for that class.
7. All of the above again at confidence 0.05, 0.10 and 0.50.

**Reading rule:** if the interval excludes zero and p < 0.05, write that same-patient images in training raised (or lowered) sensitivity in this dataset. Otherwise write "inconclusive". Whatever the result, the rare-finding numbers come from very few patients and stay descriptive.

**Limits known now:** 16 patients; copies dominate; same patient cannot be separated from same film or same photograph session; one detector; one dataset; draws overlap, so they are averaged and never counted as independent.

## Part O: the dataset's own split (descriptive)
**Question:** what does a detector score on the published split (558 augmented training, 23 validation, 23 test images), where two published studies report about 93% mAP50?

- YOLO26s and YOLOv5m (Ultralytics `yolov5mu`, not the original YOLOv5m), 3 seeds each, 640 px, 100 epochs, batch 16, no early stopping, best weights chosen on the published validation set.
- mAP50, mAP50-95, precision and recall on the published **test**, **validation** and **training** images.
- Report the values as they are. If they differ from the published values, say that the difference is unexplained and list what the published reports do not state. Do not say that any other study is wrong.

## Running
Kaggle, 2 x T4. Smoke test first in the same session (stops the session if it fails). Part S jobs first, then Part O. No new job starts after 4.5 h. If jobs are missing, only complete PARTNER/UNRELATED pairs are analysed and the number is reported.
