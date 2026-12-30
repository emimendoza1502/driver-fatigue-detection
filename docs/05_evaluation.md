# 5. Evaluation

Everything in this note is produced by `python scripts/run_evaluation.py`
in the TensorFlow environment. It loads the six models of the modelling
phase, predicts the test split exactly once, and writes
`test_predictions.csv`, `test_metrics.csv` and `misclassified.csv` to
`outputs/results/` and three figures to `outputs/figures/`. Numbers are
from the run of 2026-09-07.
> **Note:** this figure is not in the public repository because it shows dataset images of real people. The full version is in the dissertation.
## 5.1 Protocol

- **Test split**: fixed in the preparation phase, never used for training
  or checkpoint selection. 198 eye images (198 groups) and 209 mouth
  frames (44 groups).
- **Models**: the three seeds per task, plus an **ensemble** that averages
  their probabilities. Decision threshold 0.5 on P(positive class);
  positive is `Closed` for eyes and `yawn` for mouth. The threshold was
  not tuned.
- **Uncertainty**: 95% confidence intervals from 1000 bootstrap samples
  that resample *groups* with replacement and keep all their frames. For
  the mouth task this is the honest interval; a frame-level bootstrap
  would treat 209 frames of 44 clips as 209 independent draws.

## 5.2 Results

| Task  | Model    | Accuracy | 95% CI (groups) | AUC   | 95% CI (groups) | Precision | Recall | FP | FN |
|-------|----------|---------:|----------------:|------:|----------------:|----------:|-------:|---:|---:|
| eyes  | seed 42  | 0.985 | 0.970 to 1.000 | 0.999 | 0.996 to 1.000 | 0.990 | 0.980 | 1 | 2 |
| eyes  | seed 7   | 0.995 | 0.985 to 1.000 | 0.999 | 0.995 to 1.000 | 0.990 | 1.000 | 1 | 0 |
| eyes  | seed 123 | 0.990 | 0.975 to 1.000 | 0.999 | 0.996 to 1.000 | 0.990 | 0.990 | 1 | 1 |
| eyes  | ensemble | 0.990 | 0.975 to 1.000 | 0.999 | 0.996 to 1.000 | 0.990 | 0.990 | 1 | 1 |
| mouth | seed 42  | 1.000 | 1.000 to 1.000 | 1.000 | 1.000 to 1.000 | 1.000 | 1.000 | 0 | 0 |
| mouth | seed 7   | 1.000 | 1.000 to 1.000 | 1.000 | 1.000 to 1.000 | 1.000 | 1.000 | 0 | 0 |
| mouth | seed 123 | 1.000 | 1.000 to 1.000 | 1.000 | 1.000 to 1.000 | 1.000 | 1.000 | 0 | 0 |
| mouth | ensemble | 1.000 | 1.000 to 1.000 | 1.000 | 1.000 to 1.000 | 1.000 | 1.000 | 0 | 0 |

Figures: `roc_curves.png`, `confusion_matrices.png`.

The eye result is consistent across seeds (accuracy 0.985 to 0.995, one
false positive in every run, the same image) and the ensemble sits in the
middle. The mouth result is perfect for every model.

## 5.3 The two eye errors (`misclassified.png`)

> **Note:** this figure is not in the public repository because it shows dataset images of real people. The full version is in the dissertation.

| File | True | P(Closed) | What it looks like |
|------|------|----------:|--------------------|
| `Open/_193.jpg`   | Open   | 0.95 | A blurred, squinting eye with the iris barely visible. All three seeds call it closed with high confidence. The label is at least debatable. |
| `Closed/_603.jpg` | Closed | 0.41 | A dark, low-contrast closed eye. Two seeds say closed, one says open; the ensemble lands just under the threshold. |

A third image, `Closed/_463.jpg`, is wrong for seeds 42 and 123 at
P(Closed) of 0.46 to 0.48 and right for seed 7; the ensemble gets it
right. That is the whole error budget of the eye task: three borderline
images out of 198, of which the ensemble recovers one.

All errors are on images at the edge of the label definition or of image
quality, not on clear-cut cases. There is no systematic failure mode to
report on the eye task at this sample size.

## 5.4 How much to trust the mouth result

A perfect score on 44 groups deserves scrutiny rather than celebration.
Three observations:

1. **The task is visually easy once the crop is right.** Section 3.3
   crops to the lips with a 35% margin; a yawning mouth and a closed
   mouth differ in shape, aperture and the visibility of teeth and tongue
   at a scale the network sees directly. The previous project's
   difficulty came from feeding full frames, where the scene dominates.
2. **The split blocks near-duplicates, not drivers.** Groups are
   similarity components at dHash distance 6. An audit of the nearest
   *training* image for each *test* image gives a median distance of
   12 for both tasks (random pairs within a task: 27 to 29), and 31% of
   mouth test frames have a training frame within distance 10. Those are
   very likely the same driver in another clip of the same session. The
   same figures hold for the eye task (30% within 10), where images are
   independent stills, so part of that closeness is simply what a
   near-neighbour of a tight crop looks like under an 8 x 8 hash. Still,
   the redistributed dataset has no subject identifiers, so this leakage
   cannot be measured directly or removed, and the mouth score should be
   read as **performance on new clips of mostly seen drivers**, not on
   unseen people. This is the project's main stated limitation.
3. **The eye task has no such caveat** (independent stills, singleton
   groups) and lands at 0.990, which is the more conservative headline.

The second iteration (`docs/07_second_iteration.md`) tests this reading
directly: re-splitting with stricter groups lowers the mouth accuracy
from 1.000 to 0.938, and a full-frame model under the same split scores
0.737. The mouth headline should be quoted as that range.

## 5.5 Headline for the dissertation

| Task  | Test accuracy (ensemble) | 95% CI | Test AUC | Independent units |
|-------|-------------------------:|-------:|---------:|------------------:|
| eyes  | 0.990 | 0.975 to 1.000 | 0.999 | 198 images |
| mouth | 1.000 | 1.000 to 1.000 | 1.000 | 44 clip groups |

With the caveat of section 5.4 attached to the mouth row. The three seeds
agree within one image on eyes and exactly on mouth, so training variance
is not a concern at this scale.

## 5.6 What was not done, and why

- **No threshold tuning.** The eye errors sit at 0.95 and 0.41; no single
  threshold fixes both, and tuning on 199 validation images would be
  fitting noise.
- **No test-time augmentation or larger backbones.** With a ceiling
  already reached, they would not be measurable on this test set.
- **No per-driver evaluation**, for lack of identifiers (section 5.4).
  The honest fix is a dataset with subject ids or a held-out video
  recorded for the deployment test; both are future work.
