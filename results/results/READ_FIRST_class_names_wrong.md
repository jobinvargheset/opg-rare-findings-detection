# The class names in this folder are wrong

`SUMMARY.md`, `per_class.csv` and `dataset_meta.json` here use a class order that was assumed before the first run and later shown to be wrong. The numeric ids and all scores are correct. Correct names:

| id | Name used here | Correct name |
|---|---|---|
| 0 | BDC-BDR | Caries |
| 1 | Caries | Infection (rare) |
| 2 | Fractured Teeth | Impacted tooth |
| 3 | Healthy Teeth | Fractured tooth (rare) |
| 4 | Impacted teeth | Broken-down crown or root |
| 5 | Infection | Healthy teeth |

`../../analysis/per_class_corrected.csv` has the corrected names. This run also split the data by radiograph, so repeated patients were in both training and test parts. It is **not** the main result of the article; see `../../rerun2_patient_grouped/`.
