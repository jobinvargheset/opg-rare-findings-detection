# Detecting rare findings on photographed panoramic radiographs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25212718.svg)](https://doi.org/10.5281/zenodo.25212718)

Code, study plans, saved model outputs and statistics for the article

> Varghese, J. *Repeat-factor sampling and copy-paste augmentation for detecting rare findings on photographed panoramic radiographs: a cross-validated evaluation.* Unpublished manuscript.

Pretrained one-stage detectors (YOLO26, YOLO11 and YOLOv8) were fine-tuned on a public dataset of panoramic radiographs photographed with a phone. The main question was whether repeat-factor sampling together with copy-paste augmentation improves the detection of the two rarest classes, fractured teeth (14 boxes) and infection (37 boxes).

This is an evaluation of training methods. It is **not** a clinical tool.

## Main results (second run, folds grouped by patient)

| Test | Difference (95% CI) | Holm-adjusted p |
|---|---|---|
| P1 Mean average precision, both remedies minus baseline | 0.005 (−0.013 to 0.023) | 0.56 |
| P2 Average precision of the two rare classes, both remedies minus baseline | 0.017 (−0.009 to 0.044) | 0.54 |
| P3 Calibration error, after minus before temperature scaling | −0.0076 (−0.0223 to 0.0070) | 0.54 |
| P4 Overlap with the reference box, Eigen-CAM minus random map | means 0.169 and 0.289, wrong direction | < 0.001 |

No gain was demonstrated. At a confidence of 0.25, none of the 45 models found a fractured tooth.

## Two runs: use the second

1. **First run** (`DESIGN.md`, `xcd_dental_rerun.py`, `results/results/`). It was split by radiograph. Afterwards, 33 of the 231 radiographs were found to show only 16 patients, so some patients were in both the training and the test part. The class names in its output files are also **wrong**; see `results/results/READ_FIRST_class_names_wrong.md`.
2. **Second run** (`rerun2_patient_grouped/`). The folds are grouped by patient, radiograph 178 (no label file) is left out and the class names are corrected. These are the main results of the article.

`DESIGN.md` was written before the first run. `DESIGN_GROUPED.md` was written before the second run, but after the results of the first were known. Neither was deposited in a public registry. `DESIGN_GROUPED.md` says that the repeated patients had not yet been confirmed by the author; the author confirmed all 16 groups later. "Paper 11" and "rerun" in the files are internal working names.

## Contents

| Path | What it is |
|---|---|
| `DESIGN.md` | Questions, arms, tests and rules |
| `xcd_dental_rerun.py`, `.ipynb` | Code of the first run. The notebook holds the same code (built by `make_notebook.py`). |
| `results/results/` | Output of the first run |
| `analysis/` | Analysis of the first run and the search for repeated patients. `same_patient_groups.json` lists the radiograph numbers that show the same patient. |
| `rerun2_patient_grouped/` | Second run: plan, code, notebook, output (`results/`) and final statistics (`analysis/`) |
| `article_figures/` | Scripts for the figures, the small data files behind them (`figdata/`), the numbered equations (`equations.py`) and the figures that contain no radiographs |
| `verify_results.py` | Quick check of the main numbers |

Each folder in `runs/` is one trained model: arm (A1 to A7), repeat (r) and fold (f). It holds the metrics, every detection on the test and inner validation sets, and, where computed, the saliency scores.

## Not included

- **Radiographs and annotations.** Dental OPG XRAY Dataset, version 4, Rahman et al., Mendeley Data, [doi:10.17632/c4hhrkxytw.4](https://doi.org/10.17632/c4hhrkxytw.4) (CC BY 4.0). The models were trained on the Kaggle copy `nirmalgaud/dental-opg-x-ray-dataset-updated`, in which the number of boxes in each class is the same as in the original.
- **Figures that show radiographs** (Figures 1 to 5, 8 and 10 of the article).
- **Trained weights.** Ultralytics downloads the pretrained weights when the notebooks run.

## Check the main numbers (no images, no GPU)

```
pip install -r requirements.txt
python verify_results.py
```

## Repeat the analysis (dataset needed, no GPU)

Unpack the Mendeley dataset so that this folder exists: `dataset/unpacked/Dental OPG XRAY Dataset/`. Then run

```
python rerun2_patient_grouped/analysis/recompute2.py
```

It overwrites the files in `rerun2_patient_grouped/analysis/`. The scripts in `analysis/` that search for repeated patients (`dup_*.py`) also need OpenCV.

## Redraw the figures

`article_figures/make_result_figs.py` draws Figures 6, 7, 9 and 10 and Supplementary Figures S3 to S5. Figure 10 needs the dataset; the others need only the files here. `check_equations.py` recalculates saved results with Equations 12, 15, 16, 19 and 20 of the article. `make_diagrams.py` (Figures 1, 3, 4, 5 and S2) and `make_image_figures.py` (Figures 2 and 8) need the dataset. `make_maps.py` and `check_head.py` rebuild the saliency maps and detections and also need the trained weights, which are not shared; their results are in `figdata/`.

## Repeat the model runs

Open `rerun2_patient_grouped/xcd_dental_grouped.ipynb` on Kaggle, add the dataset above, choose GPU T4 x2 and turn the internet on. Results can differ slightly between machines and software versions.

## Acknowledgement

Nirmal Gaud (Cognitia Research, Think(AI)) assisted with the Python coding of the Kaggle notebook from which this work was developed.

## Use of AI

Claude (Anthropic) was used under the author's direction to write and check the code and to draft the documents in this repository.

## Licence

MIT for the code written for this study. The dataset keeps its own terms. The notebooks use Ultralytics, which is not included here and is licensed separately (AGPL-3.0 or a commercial licence). `article_figures/net_replica.py` follows the layer structure of Ultralytics YOLO26 and is offered under AGPL-3.0, not MIT.
