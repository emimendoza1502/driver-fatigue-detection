# 3. Data preparation

Everything in this note is produced by `python scripts/run_preprocessing.py`
run in the `fatigue-prep` environment (see section 3.4). Split tables go to
`outputs/splits/`, crops and the manifest to `outputs/processed/`, figures
to `outputs/figures/`. Numbers are from the run of 2026-09-07.

The phase does three things, in this order: decide which images are
trustworthy, decide which side of the split each one lands on, and crop
each one to the region the model should see.

## 3.1 Exclusions

| Task  | Reason                  | Images | What it is |
|-------|-------------------------|-------:|------------|
| mouth | `cross_label_identical` | 36 | 27 pairs of frames that are perceptually identical (dHash distance 0) but sit under opposite labels. Most likely yawn-onset frames; their label cannot be trusted. Listed in `outputs/splits/cross_label_identical.csv`. |
| mouth | `no_face`               | 18 | Frames where the landmarker finds no face: profiles, dark sunglasses, wide-open yawns. A mouth crop cannot be produced and the full frame is not an acceptable substitute (section 3.3). |

No eye image is excluded. The final usable set is 1323 eye images and
1394 mouth images (of 1448).

## 3.2 Group-aware split

Groups are the connected components of the perceptual similarity graph
(dHash distance <= `split.similarity_max_distance` = 6), built across both
classes of a task. Every image of a group lands on one side. Groups are
shuffled with `split.seed` = 42 and handed out largest-first to whichever
split is furthest below its 70/15/15 target.

| Task  | Class   | Train | Val | Test | Groups (train/val/test) |
|-------|---------|------:|----:|-----:|------------------------:|
| eyes  | Closed  | 469 (71%) |  92 (14%) |  99 (15%) | 447 / 92 / 99 |
| eyes  | Open    | 457 (69%) | 107 (16%) |  99 (15%) | 437 / 107 / 99 |
| mouth | no_yawn | 491 (70%) | 114 (16%) |  96 (14%) |  61 / 26 / 27 |
| mouth | yawn    | 485 (70%) |  95 (14%) | 113 (16%) |  78 / 31 / 28 |

The class shares per split are within two points of the targets without
being enforced, because groups mix classes only in the mouth task and
those groups are small.

**Leakage check.** Of the 5943 near-duplicate pairs in the mouth task and
43 in the eye task, **zero** straddle two splits
(`outputs/splits/leakage_check.csv`). The script aborts if that number is
ever not zero.

**Effective sample size.** The mouth test set has 209 frames but only 44
distinct groups (the per-class group counts in the table add to more
because a group can span both classes). That, not 209, is the number of
independent observations behind any mouth-task test score. The evaluation
phase must report uncertainty at group level, not frame level.

## 3.3 Cropping

Crops are the padded bounding box (`margin_ratio` = 0.35) of MediaPipe
FaceLandmarker landmarks: the two eye contours for the eye task, the lip
contour for the mouth task. Every output is 224 x 224 RGB JPEG.

Two things can go wrong and the policy differs per task
(`preprocessing.tasks` in `config.yaml`):

| Task  | Region | Min box area | Fallback      |
|-------|--------|-------------:|---------------|
| eyes  | eyes   | 5%           | whole image   |
| mouth | mouth  | 0.3%         | exclude       |

Outcome on the data (figure `crop_status.png`):

| Class   | Cropped | No face | Box too small |
|---------|--------:|--------:|--------------:|
| Closed  |  31 (4.7%) | 625 (94.7%) |  4 (0.6%) |
| Open    |  21 (3.2%) | 602 (90.8%) | 40 (6.0%) |
| no_yawn | 701 (99.4%) |   4 (0.6%) |  0 |
| yawn    | 693 (98.0%) |  14 (2.0%) |  0 |

**Eyes.** The data understanding phase established that the eye images are
already crops. Section 2.2 said "of a single eye"; inspecting the 52
images the landmarker did crop shows that is not quite right: a small
minority are full or partial faces, and for those the landmarker
correctly finds the face and the eye strip is 5% or more of the image.
The Kaggle page explains where they come from: besides CEW, the uploader
merged in a "glasses and not glasses" face dataset, which is why these
faces often wear spectacles (README, Data).
On genuine single-eye crops the landmarker either finds nothing (93%) or
hallucinates a face whose "eyes" are a sliver inside the real eye; the 5%
guard rejects those (44 images). So the guard separates the two cases
and the fallback is the image itself, which is what we want for a crop.
The guard is not perfect: a handful of the 52 cropped images are slivers
that passed it. They are in the manifest (`status = cropped`,
`task = eyes`) and can be reviewed by eye. This is the value the original
comment in `config.yaml` asked to be justified; the justification is the
distribution of box areas, not a prior.

**Mouth.** The 5% guard that suits the eye images would reject 99% of
mouth frames: a mouth is 0.5% to 9% of a 640 x 480 frame (median 1.4%
closed, 3.2% yawning; measured with the guard disabled). With the
threshold at 0.3% every detected mouth box is accepted, and visual
inspection of random and of the smallest boxes confirms they sit on the
mouth, profiles included. When no face is found the frame is excluded
rather than kept whole: section 2.3 showed that a full frame lets the
model classify by driver and scene, and mixing 18 full frames into a set
of mouth crops would be exactly that leak in miniature.

Figure `crop_examples.png` shows random processed images per class with
their status.

> **Note:** this figure is not in the public repository because it shows dataset images of real people. The full version is in the dissertation.

## 3.4 Environment

MediaPipe 0.10.x pins protobuf below 5 and current TensorFlow pins it at
5 or above, so the landmarker and the training framework cannot share an
environment. This phase runs in `fatigue-prep`
(`environment-preprocessing.yml`: Python 3.11, MediaPipe 0.10.21,
protobuf 4.25). Training and evaluation run in the environment from
`environment.yml`. The MediaPipe model file (`face_landmarker.task`,
3.7 MB) is downloaded to `outputs/models/` on first use.

## 3.5 What the next phase consumes

`outputs/processed/manifest.csv`, one row per raw image, with `task`,
`class`, `split`, `group`, `excluded`, `exclusion_reason`, crop `status`,
and `path` (relative to `outputs/processed/`) for the usable ones. The
modelling phase reads only rows with `excluded == False` and must never
re-split: the split is fixed so that the three training seeds are
compared on identical data.
