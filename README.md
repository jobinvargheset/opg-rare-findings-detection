# Data leakage in a public panoramic radiograph dataset

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25212717.svg)](https://doi.org/10.5281/zenodo.25212717)

Code, study plans, saved model outputs and statistics for the article

> Varghese, J. *Data leakage can mislead deep learning studies on a public panoramic radiograph dataset.* Unpublished manuscript.

The study examines the Dental OPG XRAY Dataset. It asks whether test images are hidden in the supplied training images, how many patients appear more than once, whether copies of one radiograph carry the same labels, and what this does to the scores of detectors. This is **not** a clinical tool. Nothing here says that a published study is wrong.

Version 1.0.0 of this repository belonged to an earlier manuscript, *Repeat-factor sampling and copy-paste augmentation for detecting rare findings on photographed panoramic radiographs: a cross-validated evaluation*. That comparison of training methods is still here; it is now a small part of the article.

## Main results

| Question | Result |
|---|---|
| Are the supplied test images separate from the training images? | No. Parts of all 23 test radiographs lie inside supplied training mosaics; 81 of the 102 test boxes are there with the same class (post hoc). |
| What does this do to the scores? (mosaic experiment, 12 models, 20 test images with a finding) | Sensitivity for findings other than healthy teeth +0.46 (95% CI 0.32 to 0.62; p < 0.001); mAP@0.5 from about 0.4 to above 0.9. The mosaics with test images also held the validation images. |
| Do patients repeat? | 33 of 231 radiographs came from 16 patients; 12 of the 16 are copies of one radiograph. |
| Do copies carry the same labels? | At 20 of 30 places marked with a finding (post hoc). |
| Does another image of the same patient in training matter? (partner-swap test, 40 models, 13 patients) | +0.29 (0.05 to 0.53; p = 0.043). **Borderline:** without the three patients who had suggested the test it is +0.15 (p = 0.26), and p = 0.17 after adjustment for all six primary tests of the study (both post hoc). |
| A second dataset (DENTEX, 705 radiographs) | No copies, at least one repeated patient. Only the 60 closest pairs were viewed, not all as planned. |

## Order of the work

| Date | Plan | Folder | Known when the plan was written |
|---|---|---|---|
| 10 Dec 2026 | `DESIGN.md` | `results/`, `analysis/` | Nothing of these results |
| 12 Dec 2026 | `rerun2_patient_grouped/DESIGN_GROUPED.md` | `rerun2_patient_grouped/` | First run |
| 27 Dec 2026 | `rerun3_partner_swap/DESIGN_PARTNER_SWAP.md` | `rerun3_partner_swap/` | First and second run |
| 27 Dec 2026 | `rerun4_mosaic_pool/DESIGN_MOSAIC_POOL.md` | `rerun4_mosaic_pool/` | All of the above and the search of the supplied files |
| 27 Dec 2026 | `second_dataset_check/DESIGN_SECOND_DATASET.md` | `second_dataset_check/` | No image of the second dataset; notes were added later and are dated in the file |
| none (post hoc) | – | `supplied_split_check/`, `metadata_check/`, `post_hoc_30Dec2026/` | All results |

No plan was deposited in a public registry. The files `FROZEN_27Dec2026.sha256` hold fingerprints of the plans and scripts, taken by the author's own computer before the runs; they are not an independent time stamp. `DESIGN_SECOND_DATASET.md` ends with "the author's confirmation is still needed"; the author agreed with the result later on 28 December 2026. "Paper 11" and "rerun" are internal working names.

## Contents

| Path | What it is |
|---|---|
| `verify_new_experiments.py` | Quick check of the main numbers of the two experiments and the searches |
| `verify_results.py` | Quick check of the two cross-validation runs |
| `rerun3_partner_swap/` | Code and notebook of the partner-swap test. In `results/results/`: `draws.json` (which radiographs were in each training set), `runs/` (every detection of the 40 models on each test image, and the scores of the six models trained on the supplied split), `swap_results.json` (results for each patient). `analysis/`: label agreement between copies, independent recalculation |
| `rerun4_mosaic_pool/` | Code and notebook of the mosaic experiment. In `results/results/`: `plan_b0.json` to `plan_b2.json` (how every mosaic was built), `runs/` (every detection of the 12 models), `mosaic_results.json` (results for each test image) |
| `supplied_split_check/` | Search for the supplied test and validation radiographs inside the supplied training images; `containment.json` lists every match |
| `second_dataset_check/` | The search for repeated patients in DENTEX: plan, both copies of the script, candidate pairs, label comparison |
| `post_hoc_30Dec2026/` | Later calculations: exact intervals, results by place, without the three patients, by draw; repeated by a second program |
| `metadata_check/` | Do file names or embedded data reveal the repeated patients? Only a summary is shared |
| `analysis/` | Search for repeated patients. `same_patient_groups.json` lists the radiograph numbers that show the same patient; `boxes_per_class.json` counts the supplied boxes |
| `xcd_dental_rerun.py`, `.ipynb`, `results/` | First cross-validation run (see the warning below) |
| `rerun2_patient_grouped/` | Second cross-validation run, patients kept in one fold |
| `article_figures/` | Figures of the earlier manuscript; some are used in the supplement of the article |

Classes in the detection files: 0 caries, 1 infection, 2 impacted tooth, 3 fractured tooth, 4 broken-down crown or root, 5 healthy tooth. This does not hold for the names written in the output of the first run.

## Two runs: use the second

1. **First run** (`DESIGN.md`, `xcd_dental_rerun.py`, `results/results/`). It was split by radiograph. Afterwards, 33 of the 231 radiographs were found to show only 16 patients, so some patients were in both the training and the test part. The class names in its output files are also **wrong**; see `results/results/READ_FIRST_class_names_wrong.md`.
2. **Second run** (`rerun2_patient_grouped/`). The folds are grouped by patient, radiograph 178 (no label file) is left out and the class names are corrected. These are the cross-validation results reported in the article.

`DESIGN.md` was written before the first run. `DESIGN_GROUPED.md` was written before the second run, but after the results of the first were known. Neither was deposited in a public registry. `DESIGN_GROUPED.md` says that the repeated patients had not yet been confirmed by the author; the author confirmed all 16 groups later. "Paper 11" and "rerun" in the files are internal working names.

## The original comparison of training methods (second run, folds grouped by patient)

| Test | Difference (95% CI) | Holm-adjusted p |
|---|---|---|
| P1 Mean average precision, both remedies minus baseline | 0.005 (−0.013 to 0.023) | 0.56 |
| P2 Average precision of the two rare classes, both remedies minus baseline | 0.017 (−0.009 to 0.044) | 0.54 |
| P3 Calibration error, after minus before temperature scaling | −0.0076 (−0.0223 to 0.0070) | 0.54 |
| P4 Overlap with the reference box, Eigen-CAM minus random map | means 0.169 and 0.289, wrong direction | < 0.001 |

No gain was demonstrated. At a confidence of 0.25, none of the 45 models found a fractured tooth.

## Not included

- **Radiographs and annotation files.** Dental OPG XRAY Dataset, version 4, Rahman et al., Mendeley Data, [doi:10.17632/c4hhrkxytw.4](https://doi.org/10.17632/c4hhrkxytw.4) (CC BY 4.0), and DENTEX, [doi:10.5281/zenodo.7812323](https://doi.org/10.5281/zenodo.7812323). Some result files repeat positions of boxes from these datasets. The models were trained on the Kaggle copy `nirmalgaud/dental-opg-x-ray-dataset-updated`; it has the same number of boxes in each class, but it was not compared file by file with the original.
- **Figures and contact sheets that show radiographs.**
- **Embedded data of the image files.** 30 of the 231 files carry such data, none of them from a repeated patient.
- **Trained weights** and the long training logs.

## Check the main numbers (no images, no GPU)

```
pip install -r requirements.txt
python verify_new_experiments.py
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

To repeat the two new experiments, open `rerun3_partner_swap/p11-partner-swap.ipynb` or `rerun4_mosaic_pool/p11-mosaic-pool.ipynb` in the same way. The scripts in `post_hoc_30Dec2026/`, `rerun3_partner_swap/analysis/` and `rerun4_mosaic_pool/recheck_mosaic.py` need the dataset in the folder named above, but no GPU.

## Acknowledgement

Nirmal Gaud (Cognitia Research, Think(AI)) assisted with the Python coding of the Kaggle notebook from which this work was developed.

## Use of AI

Claude (Anthropic) was used under the author's direction to write and check the code and to draft the documents in this repository.

## Licence

MIT for the code written for this study. The dataset keeps its own terms. The notebooks use Ultralytics, which is not included here and is licensed separately (AGPL-3.0 or a commercial licence). `article_figures/net_replica.py` follows the layer structure of Ultralytics YOLO26 and is offered under AGPL-3.0, not MIT.
