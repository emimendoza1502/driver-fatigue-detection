# 7. Second CRISP-DM iteration

The first pass through the six phases ended with a mouth classifier that
scores 100% on its test split and a stated suspicion that the number says
more about the split than about the model (section 5.4). CRISP-DM is a
cycle: this iteration goes back to data understanding and modelling with
one question, *how much of the mouth result is the protocol?*, and adds
the evidence a reader needs to judge the first-iteration numbers.

Everything here is produced by `python scripts/run_iteration2.py` in the
TensorFlow environment (`iteration2_results.csv` in `outputs/results/`,
`split_ablation.png` and `gradcam.png` in `outputs/figures/`). All runs
use one seed (42) and a shorter schedule (10 head + 3 fine-tuning epochs)
than the first iteration; the point is the comparison between rows, not
the absolute level. Models and histories carry a suffix so nothing from
the first iteration is overwritten.
> **Note:** this figure is not in the public repository because it shows dataset images of real people. The full version is in the dissertation.
## 7.1 Business and data understanding, revisited

The first iteration established three facts that shape this one:

- the mouth data is video, three of four consecutive frames are
  near-identical, and the two classes share drivers and scenes (2.3);
- similarity groups at dHash distance 6 block near-duplicates across the
  split but do not block drivers (5.4);
- the crop policy removes the scene from the input (3.3).

Together they predict two things that the first iteration could not test
on its own: the test score should *fall* as the grouping gets stricter,
and a model fed the full frame should learn the scene rather than the
mouth. Both predictions are testable with the assets already built.

## 7.2 Experiment 1: how strict does the split have to be?

The same 1394 usable mouth crops, re-split four ways with the same
70/15/15 ratios and seed, one model per split, each evaluated on its own
test split. The right-hand column is the share of test images that have a
training image within dHash distance 10, a proxy for "the same driver in
a similar frame".

| Split | Test groups | Test accuracy | 95% CI (groups) | AUC | Errors | Nearest train (median) | Within 10 |
|-------|------------:|--------------:|----------------:|----:|-------:|-----------------------:|----------:|
| random (by frame) | 210 | 0.986 | 0.967 to 1.000 | 0.995 |  3 |  1 | 99% |
| groups, distance 6 (iteration 1) | 44 | 1.000 | 1.000 to 1.000 | 1.000 |  0 | 12 | 31% |
| groups, distance 8 | 31 | 0.971 | 0.932 to 0.996 | 0.996 |  6 | 14 | 10% |
| groups, distance 10 | 23 | 0.938 | 0.849 to 1.000 | 0.989 | 13 | 15 |  0% |

Figure: `split_ablation.png`.

Reading it:

- **The score tracks how much of the test set resembles the training
  set.** From threshold 6 to 10 the share of test frames with a
  near-twin in training goes from 31% to 0% and the accuracy from 1.000
  to 0.938, with the confidence interval widening as the number of
  independent groups shrinks (44 to 23). This is the leakage that section
  5.4 could only argue for, now measured.
- **The random split is not the top score here**, at 0.986 rather than
  1.000: it misses three of 210 frames while 99% of its test frames have
  a near-twin in training. That is within one seed's noise of the
  threshold-6 row and does not contradict the trend; what it does show is
  that a random split cannot be told apart from a leak-free one by its
  score alone. Its interval is narrow only because the bootstrap has 210
  "groups" of one frame, which is precisely the over-confidence the group
  bootstrap exists to avoid.
- **The honest headline for the mouth task on this dataset is therefore
  a range, not a point**: about 0.94 to 1.00 depending on how much of
  the driver population is allowed to overlap between training and test.
  The first-iteration value sits at the optimistic end. On a dataset with
  subject identifiers the strict end (threshold 10, no near-twins) is the
  one to report, and even that does not guarantee driver independence.

## 7.3 Experiment 2: does the crop matter?

Same first-iteration split (threshold 6), same recipe, but the model sees
the full 640 x 480 frame resized to 224 x 224 instead of the mouth crop.

| Input | Val accuracy | Test accuracy | 95% CI (groups) | AUC | FP | FN |
|-------|-------------:|--------------:|----------------:|----:|---:|---:|
| mouth crop | 0.995 | 1.000 | 1.000 to 1.000 | 1.000 |  0 |  0 |
| full frame | 0.708 | 0.737 | 0.612 to 0.851 | 0.847 | 37 | 18 |

The full-frame model is barely better than chance on unseen clips,
despite the same drivers appearing in training. At 224 x 224 the mouth
is a few pixels wide, and what remains discriminative is the scene: the
model has to guess from posture, lighting and who is in the seat. The
crop is not a detail of preprocessing; it is what makes the task
solvable with this much data.

## 7.4 Where the models look (Grad-CAM)

Figure `gradcam.png`: heat maps of the evidence for the predicted class
on test images, first-iteration models for the crops (seed 42), the
full-frame model for the frames.
> **Note:** this figure is not in the public repository because it shows dataset images of real people. The full version is in the dissertation.
- **Eyes.** Closed: the eyelid and lash line. Open: the iris and pupil.
  Nothing on the brow, skin or borders.
- **Mouth crop.** yawn: the open mouth cavity and teeth. no_yawn: the
  closed lips. The model uses the region the crop was designed to
  isolate.
- **Mouth full frame.** For the two yawn frames the map covers the face
  and, for one, the shirt; for the two no_yawn frames it covers the
  headrest, roof and window with only a weak response on the face, and
  the predictions are uncertain (0.58 and 0.68 for the negative class).
  That is the scene shortcut of section 2.3 made visible.

## 7.5 What changes as a result

1. **Reporting.** The mouth result in the dissertation is reported as
   the range of section 7.2 with the threshold-6 value labelled as the
   first-iteration protocol, and the eye result (independent stills,
   0.990) as the more conservative headline. `docs/05_evaluation.md`
   points here.
2. **Protocol.** `split.similarity_max_distance` stays at 6 for the main
   pipeline, because it is the strictest value that still leaves the
   largest group below 5% of the task (2.4); but any future comparison
   between models must be run at threshold 10 as well, where the
   near-twin share is zero.
3. **Deployment.** The inference module must crop with the same
   landmarks and margin as training; a full-frame fallback is not
   acceptable (7.3), so a frame without a detected face yields "no
   estimate", not a prediction.
4. **Data.** The strongest remaining limitation is the absence of
   subject identifiers. The only clean fix is data collected with them,
   which is future work outside this dissertation.

## 7.6 Limitations of this iteration

- One seed and a shortened schedule per variant. Differences of one or
  two percentage points between the group rows are within seed noise;
  the trend across four rows and the full-frame gap are not.
- Each split variant has its own test set, so the rows compare protocols,
  not models on identical images.
- The dHash near-twin proxy for "same driver" is coarse (2.6); it under-
  counts same-driver pairs with different lighting and over-counts
  structurally similar crops.
