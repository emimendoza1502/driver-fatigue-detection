# 1. Business understanding

## 1.1 Problem

Driver fatigue is a recognised contributor to road collisions, and it is
observable before it becomes dangerous: eyelids stay shut for longer and
more often, and the driver yawns. A camera pointed at the driver can see
both. The question this dissertation asks is whether a small
convolutional network, trained on publicly available images, can turn
those two cues into a usable fatigue signal, and how far the numbers it
produces can be trusted.

The second half of that question matters as much as the first. Image
classifiers for this task routinely report accuracies near 100%, and the
data understanding phase shows why that is easy to obtain and hard to
believe: the public datasets are cut from short video clips of a few
people, so frames of the same person, seconds apart, land in both the
training and the test set unless the split is built to prevent it.

## 1.2 Objectives

Project objective: a reproducible pipeline that

1. detects eye closure and yawning from single frames of a driver-facing
   camera,
2. combines them over time into a drowsy / alert state,
3. reports its accuracy with an evaluation protocol that does not leak
   between training and test, and states its own limitations.

Data-mining objectives, one per cue:

| Task  | Input | Output | Positive (fatigue) class |
|-------|-------|--------|--------------------------|
| eyes  | crop of one eye | P(eye closed) | Closed |
| mouth | crop of the mouth | P(yawning) | yawn |

## 1.3 Success criteria

- **Accuracy.** Each classifier reaches at least 0.95 accuracy and 0.98
  AUC on a held-out test set built so that no near-duplicate frame
  crosses the split, with confidence intervals computed over independent
  groups of frames rather than over frames.
- **Honesty.** The report shows how much the score depends on the split
  protocol, and every threshold in the configuration is justified by a
  measurement on the data.
- **Deployability.** A frame is processed in well under a second on a
  laptop CPU, the temporal logic withholds a verdict when it has too
  little evidence, and a frame without a detectable face never yields a
  prediction.

The first criterion was met by both tasks (5.2). The second is the
subject of the second iteration (7). The third is met with the caveat
that the eye classifier does not transfer to in-car footage (6.2).

## 1.4 Constraints and resources

- **Data.** A public Kaggle dataset ("YAWDD,CEW,GLASSES", licence listed
  as unknown) assembled from YawDD (yawning videos recorded in cars), CEW
  (Closed Eyes in the Wild) and a "glasses and not glasses" face set,
  redistributed without subject identifiers. No new data was collected
  from people.
- **Ethics.** EthOS 92024, favourable opinion 25/06/2026. The work uses
  existing, publicly redistributed images of consenting participants;
  no images are redistributed with this repository and none are used
  outside the analysis.
- **Compute.** A laptop CPU (Intel i9-11900H). TensorFlow on native
  Windows cannot use the GPU, which bounds the model size and the number
  of training runs (six full runs take about 35 minutes).
- **Software.** MediaPipe for face landmarks and TensorFlow/Keras for the
  classifiers pin incompatible protobuf versions; the project runs in
  two environments (`README.md`, Getting started).
- **Time.** One MSc dissertation. The scope is two binary classifiers,
  one temporal rule set and their evaluation, not a product.

## 1.5 Risks identified up front

| Risk | Why it matters | How the project handles it |
|------|----------------|----------------------------|
| Train/test leakage through near-identical video frames | Inflates every reported score | Group-aware split on perceptual similarity (3.2); leakage check asserted to be zero; strictness ablation (7.2) |
| Model learns the driver or the car instead of the mouth | Fails on new drivers | Crop to the mouth region (3.3); full-frame ablation and Grad-CAM (7.3, 7.4) |
| Eye images already cropped, face detector fails or hallucinates | Wrong crops silently | Area guard with whole-image fallback for eyes, exclusion for mouth (3.3) |
| Inconsistent labels (same frame under both classes) | Noisy test set | 27 identical cross-label pairs excluded (3.1) |
| Domain shift between the eye training images and in-car eyes | Eye branch unreliable in deployment | Measured on the raw sequences (6.2); PERCLOS not allowed to alarm alone |

## 1.6 Plan

CRISP-DM, one phase per commit and one note per phase in `docs/`, then a
second iteration that returns to data understanding with what modelling
revealed. Every number in the notes is produced by a script in
`scripts/` from `config.yaml`, so the whole chain from raw images to the
tables in the dissertation can be re-run.
