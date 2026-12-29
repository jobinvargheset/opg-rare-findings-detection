# Paper 11, rerun 4: do test images inside the training mosaics raise the scores on the supplied split?
Written 27 December 2026, before any model of this run was trained.

## Why
After the results of rerun 3 were seen (supplied split: mAP50 about 0.9; patients apart: about 0.3), the supplied training files were searched for the supplied test and validation radiographs. This search was NOT planned beforehand. It showed:
- 370 of 555 training files that could be checked are four-picture mosaics; each training radiograph appears once unchanged and in two mosaics;
- the three added pictures come from the whole dataset, including the test and validation radiographs. All 23 test radiographs appear in at least two training files, and 81 of the 102 test boxes appear there with the same class.
So this run is confirmatory for one question, but the question itself came from looking at results.

## Conditions
The supplied recipe is rebuilt from the original radiographs. Base: the 184 supplied training radiographs that have both image and labels (177 has no original image, 178 no label file). Per radiograph: one unchanged copy and two mosaics (552 files). A mosaic holds the radiograph and three added ones; each picture is 640 px wide, mirrored with probability 0.5 and rotated by up to 15 degrees; the common corner lies at 35-65% of width and height.
- ALL: added pictures drawn from all 230 radiographs (184 training + 46 test/validation), as in the supplied files.
- TRAIN: the same mosaics, but every added test/validation radiograph is replaced by a randomly drawn training radiograph. All positions, angles, mirroring and all other pictures are identical.
Three builds (seeds 0-2), two detectors (YOLO26s, YOLOv5mu), so 12 models. Training as in Part O of rerun 3: 100 epochs, 640 px, batch 16, Ultralytics 8.4.234, best epoch on the supplied validation images, same seed in both conditions. Test: the 23 supplied test images.

## One primary test
Per test image with at least one finding other than healthy: sensitivity (confidence >= 0.25, IoU >= 0.5, same class) in ALL minus TRAIN, averaged over builds and detectors. Two-sided sign-flip test over images (exact when 20 images or fewer, otherwise 200,000 random flips); 95% bootstrap interval over images.
Reading rule: interval excludes zero and p < 0.05 -> "test images inside the training mosaics raised (or lowered) sensitivity on the supplied split"; otherwise "inconclusive".

## Descriptive only
mAP50 per detector and condition; by class; healthy teeth; boxes that were / were not copied into training in that build; confidence 0.05, 0.10, 0.50; without test radiograph 79 (its patient's second copy, 134, is in training in both conditions); final epoch instead of best epoch.

## Limits fixed in advance
23 test images; builds share the same test images and are averaged, never treated as independent; the rebuilt mosaics imitate, and do not equal, the supplied files; one dataset. The result says nothing about whether another study's work is wrong: the published reports do not say how the supplied files were checked.
