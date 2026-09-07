# 4. Modelling

Everything in this note is produced by `python scripts/run_training.py` in
the TensorFlow environment (`deeplearning` on the development machine, or
`fatigue` from `environment.yml`). Models go to `outputs/models/`, per-epoch
histories and `training_summary.csv` to `outputs/results/`, learning curves
to `outputs/figures/learning_curves.png`. Numbers are from the run of
2026-09-07 (CPU, Intel i9-11900H; TensorFlow 2.21 does not use the GPU on
native Windows).

## 4.1 Task framing

Two independent binary classifiers on the 224 x 224 crops of the
preparation phase, reading only `outputs/processed/manifest.csv` and never
re-splitting:

| Task  | Input             | Positive class (fatigue) | Train / val images |
|-------|-------------------|--------------------------|-------------------:|
| eyes  | eye crop          | Closed                   | 926 / 199 |
| mouth | mouth crop        | yawn                     | 976 / 209 |

The sigmoid output is P(positive class). Precision and recall below are
for that class.

## 4.2 Architecture and training recipe

MobileNetV2 pretrained on ImageNet, `include_top=False`, then global
average pooling, dropout 0.3 and one sigmoid unit. Augmentation (horizontal
flip, rotation up to 5%, zoom up to 10%, contrast up to 10%) and input
scaling to [-1, 1] are layers of the model, so each saved `.keras` file takes
raw RGB in [0, 255] and is self-contained for the deployment phase.

Two stages, Adam, binary cross-entropy, batch 32:

| Stage      | Trainable                              | Epochs | Learning rate |
|------------|----------------------------------------|-------:|--------------:|
| head       | pooling head only, backbone frozen     | 15 | 1e-3 |
| fine-tune  | + backbone layers 100-154 (54 layers)  |  5 | 1e-5 |

BatchNorm layers of the backbone stay in inference mode in both stages
(`training=False` when the backbone is called), which is the standard
precaution against destroying the pretrained statistics on a small
dataset. The epoch with the lowest validation loss is kept.

**Why 1e-3 for the head.** The previous project used 1e-4 for end-to-end
training. With the backbone frozen that rate leaves the head near chance
for the first epochs: on the eye task, three head-only epochs gave
validation AUC 0.44, 0.60, 0.73 at 1e-4 against 0.983, 0.994, 0.996 at
1e-3 (same seed, same data). The fine-tuning rate stays two orders of
magnitude lower to move the pretrained weights gently.

**Why the validation loss selects the epoch, not the AUC.** On the mouth
task the validation AUC reaches 1.0 by the second epoch and never moves
again, so it cannot rank epochs; a first run that selected on AUC kept
epoch 5 or 6 head-stage models for two of the three mouth seeds, with a
validation loss three times higher than the final epoch. The loss keeps
falling through both stages (figure `learning_curves.png`) and picks
epoch 19 or 20 for every run.

**Seeds.** Three seeds (42, 7, 123) change initialisation of the head,
augmentation and batch order. The split is fixed (`split.seed`), so the
seeds measure training variance only.

## 4.3 Results on the validation split

Best epoch by validation loss, per run:

| Task  | Seed | Best epoch | Val loss | Val accuracy | Val AUC | Precision | Recall | Time |
|-------|-----:|-----------:|---------:|-------------:|--------:|----------:|-------:|-----:|
| eyes  |   7 | 19 (fine-tune) | 0.043 | 0.985 | 0.999 | 0.989 | 0.978 | 249 s |
| eyes  |  42 | 20 (fine-tune) | 0.048 | 0.985 | 0.999 | 0.989 | 0.978 | 250 s |
| eyes  | 123 | 19 (fine-tune) | 0.042 | 0.980 | 0.999 | 0.989 | 0.967 | 248 s |
| mouth |   7 | 20 (fine-tune) | 0.006 | 1.000 | 1.000 | 1.000 | 1.000 | 259 s |
| mouth |  42 | 20 (fine-tune) | 0.006 | 1.000 | 1.000 | 1.000 | 1.000 | 261 s |
| mouth | 123 | 20 (fine-tune) | 0.007 | 1.000 | 1.000 | 1.000 | 1.000 | 257 s |

Across seeds:

| Task  | Val accuracy (mean +/- sd) | Val AUC (mean +/- sd) |
|-------|---------------------------:|----------------------:|
| eyes  | 0.983 +/- 0.003 | 0.999 +/- 0.000 |
| mouth | 1.000 +/- 0.000 | 1.000 +/- 0.000 |

Fine-tuning helps both tasks a little and consistently: it lowers the
best validation loss from about 0.058-0.064 to 0.042-0.048 on eyes and
from 0.014-0.016 to 0.006-0.007 on mouth, without changing accuracy on
eyes. Training accuracy (97.6% to 99.1%) sits *below* validation accuracy
because dropout and augmentation are active only in training; that is
the expected direction and there is no sign of overfitting in the curves.

## 4.4 How to read these numbers

They are validation numbers on a split the models saw at every epoch
through checkpoint selection, and they are close to the ceiling. Three
cautions carry forward to the evaluation phase:

1. **The mouth validation set has 44 distinct groups**, not 209
   independent frames. A perfect score on 44 clip fragments is plausible for an easy
   visual distinction (open mouth vs closed mouth on a tight crop) and
   says little about generalisation to new drivers.
2. **Groups approximate clips, not drivers** (section 2.6). Other clips
   of the same driver can sit in the training set. Whatever the test set
   shows in phase 5 is an upper bound on performance for unseen people.
3. **The eye task is the harder one** and the one with visible headroom:
   about 3 of 199 validation images are wrong for every seed. The
   evaluation phase should look at those images.

The test split has not been touched. Phase 5 loads the six saved models,
predicts the test split once, and reports per-frame and per-group
metrics.

## 4.5 Reproducibility

`keras.utils.set_random_seed` is called per run; the data pipeline
shuffles with the same seed. The full set of six runs was executed twice
on the same machine (once selecting epochs by AUC, once by loss) and the
best-epoch validation metrics of the eye runs agreed to four decimals
between the two passes; the full per-epoch histories were not compared.
Bit-exact determinism across machines is not claimed: TensorFlow's CPU
kernels with oneDNN can reorder floating-point reductions.
