# Paper 11 rerun: pre-specified design (imbalance-aware YOLO26 on panoramic radiographs)

Fixed on 10 Dec 2026, before any rerun result. Code: `xcd_dental_rerun.py`; notebook `xcd_dental_rerun.ipynb` (GPU T4 × 2).

## Question
Under honest patient-level cross-validation, does imbalance-aware training — repeat-factor sampling (RFS) and copy-paste of rare lesions (CP) — improve detection of the rarest pathologies in panoramic radiographs over plain YOLO26s? Secondary: architecture comparison, calibration of detection confidence, and whether Eigen-CAM saliency points at the lesion more than a random map.

## Data
- Kaggle `nirmalgaud/dental-opg-x-ray-dataset-updated`, folder **`Original Dataset`**: 231 radiographs with YOLO-format boxes, one image per patient. The augmented Roboflow export is **not used** (three copies per patient → leakage).
- Class names: the notebook's alphabetical mapping (0 BDC-BDR, 1 Caries, 2 Fractured Teeth, 3 Healthy Teeth, 4 Impacted teeth, 5 Infection), **flagged as unverified**; the run saves example crops per class id (`class_examples.png`) so the mapping can be checked by eye.
- Images are stored with the long side capped at 1280 px (training resolution is 640; box labels are normalised and unchanged).
- **Rare classes** = the two classes with the fewest box instances in the 231 originals (rule fixed now; identities determined by the data).

## Folds
- 5-fold CV, stratified on each image's rarest present class; **repeat 0** (seed 0) and **repeat 1** (seed 1).
- In each training part, 15 % of images (same stratification) form the inner validation set (best-epoch selection and temperature fitting). The test fold is never used for any choice.

## Arms (Ultralytics, COCO-pretrained weights, imgsz 640, batch 16, default hyper-parameters)
| Arm | Model | Imbalance handling | Runs |
|---|---|---|---|
| A1 | YOLO26n | none | repeat 0 (5) |
| A2 | YOLO26s | none (**baseline**) | repeats 0 + 1 (10) |
| A3 | YOLOv8s | none | repeat 0 (5) |
| A4 | YOLO11s | none | repeat 0 (5) |
| A5 | YOLO26s | RFS | repeat 0 (5) |
| A6 | YOLO26s | CP | repeat 0 (5) |
| A7 | YOLO26s | RFS + CP (**proposed**) | repeats 0 + 1 (10) |

- **Budget:** 100 epochs (patience 20) for the plain arms. RFS/CP arms see more images per epoch, so their epochs (and patience) are scaled by n_base / n_list, giving **the same number of training images seen**.
- **RFS** (LVIS repeat-factor sampling): per image r = max over its classes of max(1, √(t / f_c)), f_c = share of training images containing class c, t = 0.5; stochastic rounding (seeded).
- **CP** (simplified PACPA): a lesion bank of the two rare classes' boxes from the **training part only**; one synthetic image per training image, with 1–2 lesions pasted inside the bounding hull of that image's existing boxes (a proxy for the dental arch), non-overlapping (IoU < 0.1), Poisson-blended (`cv2.seamlessClone`), at original scale. Synthetic images are added to, not substituted for, the originals.
- Not implemented (cannot be done without editing Ultralytics internals, and not claimed): class-weighted loss, "STAL-boost", MC-dropout.

## Evaluation (each run, on its test fold)
- Ultralytics `val` on the test fold (conf 0.001, NMS IoU 0.7): mAP@0.5, mAP@0.5:0.95, precision, recall, per-class AP@0.5 (classes absent from a fold are missing, not zero). TTA (`augment=True`) mAP@0.5 as a secondary.
- **Calibration:** detections at conf ≥ 0.05 labelled TP/FP (same class, IoU ≥ 0.5, greedy). Temperature T on logit(conf) fitted on the inner validation set (BCE); D-ECE (10 bins) on the test fold before and after. (Temperature scaling cannot change AP; it is not credited with accuracy.)
- **Saliency (A2 and A7, repeat 0):** Eigen-CAM on the SPPF output (first principal component, sign fixed). For each TP test detection (conf ≥ 0.25), **DRAS** = IoU between the matched GT box and the bounding box of the top-20 % saliency pixels inside the predicted box enlarged 2× — for Eigen-CAM and for a random map (control: uniform noise at the same feature-map grid, upsampled identically).

## Primary tests (one family, Holm, α = 0.05)
- P1: mAP@0.5, A7 vs A2, paired over the 10 fold-runs (paired t; Wilcoxon reported).
- P2: mean AP@0.5 of the two rare classes, A7 vs A2, paired over fold-runs where at least one rare class is present.
- P3: D-ECE after vs before temperature scaling, A2, paired over the 10 runs.
- P4: DRAS Eigen-CAM vs random map, A2, paired Wilcoxon over TP detections.

Reading rule: the claim "imbalance-aware training improves rare-pathology detection" is supported only if P2 is significant and positive; fold-runs are not independent samples, so effect sizes are reported with this caveat and no Cohen's d on 50 "runs".

## Secondary
Architecture comparison A1–A4 (repeat 0, paired over 5 folds); component ablation A2 → A5 / A6 → A7; per-class AP; TTA; precision/recall; DRAS A7 vs A2; training time.

## Outputs (`results/`)
`dataset_summary.json`, `class_examples.png`, `folds.json`, `runs/<job>/metrics.json`, `runs/<job>/preds_test.csv.gz`, `runs/<job>/dras.csv`, `per_run.csv`, `per_class.csv`, `primary_tests.csv`, `SUMMARY.md`, `log_g0.txt`, `log_g1.txt`.
