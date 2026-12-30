# Driver Fatigue Detection Using Deep Learning

[![tests](https://github.com/emimendoza1502/driver-fatigue-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/emimendoza1502/driver-fatigue-detection/actions/workflows/tests.yml)

MSc Data Science dissertation 
Manchester Metropolitan University, 2025-26

**Author:** Emiliano Mendoza Nieto
**Supervisor:** Dr Ashley Williams
**Ethics approval:** EthOS 92024, favourable opinion 25/06/2026

Two MobileNetV2 classifiers, one for eye closure and one for yawning,
trained on face crops from a public dataset assembled from YawDD and CEW,
and a temporal monitor that turns their per-frame probabilities into an
alert / drowsy state. On a test split that keeps near-duplicate frames on
one side, the eye classifier reaches 0.990 accuracy on 198 independent
images and the mouth classifier 1.000 on 44 clip groups; a second
iteration shows the mouth figure falls to 0.94 as the split gets stricter
and to 0.74 if the model sees the whole frame instead of the mouth. The
yawn branch transfers to in-car footage; the eye branch, trained on
close-up crops, does not, and the report says so.

## Methodology

The project follows the CRISP-DM process model. Each phase is documented
in `docs/`, and the commit history follows the same order.

**Status:** all six phases and a second iteration are implemented and
documented; every table in `docs/` is reproduced by a script in `scripts/`.

| Phase | Documentation | Code |
|-------|---------------|------|
| 1. Business understanding | `docs/01_business_understanding.md` | -- |
| 2. Data understanding | `docs/02_data_understanding.md` | `src/fatigue/data/profiling.py` |
| 3. Data preparation | `docs/03_data_preparation.md` | `src/fatigue/data/` |
| 4. Modelling | `docs/04_modelling.md` | `src/fatigue/models/` |
| 5. Evaluation | `docs/05_evaluation.md` | `src/fatigue/evaluation/` |
| 6. Deployment | `docs/06_deployment.md` | `src/fatigue/inference/` |
| Second iteration | `docs/07_second_iteration.md` | `src/fatigue/evaluation/ablation.py`, `gradcam.py` |

The second iteration revisits phases 2 to 5 with what the first one
revealed: it measures how much the split protocol and the input crop
matter on the mouth task, and shows where the models look (Grad-CAM).

## Repository layout

    config.yaml          Paths and hyperparameters, kept out of the code
    pyproject.toml       Package metadata; makes `fatigue` importable
    environment*.yml     Conda environments (see Getting started)
    docs/                One note per CRISP-DM phase
    docs/figures/        The figures the notes cite, copied from outputs/figures
    notebooks/           Exploratory analysis
    src/fatigue/         The package
    tests/               Unit tests
    scripts/             Executable entry points
    outputs/             Generated artefacts (not version controlled)

## Getting started

Two environments are needed, because MediaPipe (used to crop faces) and
current TensorFlow pin incompatible protobuf versions. The runtime
environment carries TensorFlow 2.18, the last release that tolerates
MediaPipe's protobuf, so it can run the saved models next to the
landmarker:

    conda env create -f environment-preprocessing.yml   # fatigue-prep: profiling, preprocessing, inference
    conda env create -f environment.yml                 # fatigue: training, evaluation

Activate one and install the package into it:

    conda activate fatigue-prep
    pip install -e ".[dev]"

Edit the paths in `config.yaml` to match your machine, then check that the
configuration loads and create the output directories:

    python -m fatigue.config

Run the unit tests with:

    pytest

Profile the raw dataset (tables in `outputs/results`, figures in
`outputs/figures`; findings in `docs/02_data_understanding.md`):

    python scripts/run_profiling.py

Split and crop (needs `fatigue-prep`; split tables in `outputs/splits`,
crops and manifest in `outputs/processed`; decisions in
`docs/03_data_preparation.md`):

    python scripts/run_preprocessing.py

Train (needs TensorFlow, i.e. the `fatigue` environment; one model per
task and seed in `outputs/models`, histories and `training_summary.csv` in
`outputs/results`; decisions in `docs/04_modelling.md`):

    conda activate fatigue
    pip install -e ".[dev]"
    python scripts/run_training.py

Use `--tasks`, `--seeds`, `--epochs` and `--fine-tune-epochs` for partial
or smoke runs.

Evaluate on the held-out test split, once (`test_metrics.csv`,
`test_predictions.csv` and `misclassified.csv` in `outputs/results`;
findings in `docs/05_evaluation.md`):

    python scripts/run_evaluation.py

Second-iteration ablations and Grad-CAM (`iteration2_results.csv`,
`split_ablation.png`, `gradcam.png`; findings in
`docs/07_second_iteration.md`):

    python scripts/run_iteration2.py

Run the detector over a video or a folder of frames (needs `fatigue-prep`;
per-frame CSV in `outputs/results`, timeline and annotated frames in
`outputs/figures`; design in `docs/06_deployment.md`):

    conda activate fatigue-prep
    python scripts/run_inference.py path/to/video.mp4 --name drive1
    python scripts/run_inference.py path/to/frames_folder --name clip

## Data

The Kaggle dataset "YAWDD,CEW,GLASSES" by user mohvmed11
(https://www.kaggle.com/datasets/mohvmed11/yawdd-cwe-glasses, last
updated 12 December 2023, downloaded as `yawdd-cwe-glasses.zip`), with
four class folders: `Closed` (660 images), `Open` (663), `no_yawn` (725)
and `yawn` (723). Its page lists the licence as **Unknown**, so the images
are used here under the terms of their original sources and are not
redistributed. The uploader describes it as a combination of three
existing sets:

- **YawDD** (Yawning Detection Dataset): videos of drivers recorded with a
  dashboard camera, from which the `yawn` / `no_yawn` frames (640 x 480)
  are cut. Abtahi, S., Omidyeganeh, M., Shirmohammadi, S. and Hariri, B.
  (2014). *YawDD: a yawning detection dataset.* Proc. ACM Multimedia
  Systems, 24-28.
- **CEW** (Closed Eyes in the Wild): close-up eye crops of many subjects,
  from which the `Closed` / `Open` images come. Song, F., Tan, X., Liu,
  X. and Chen, S. (2014). *Eyes closeness detection from still images
  with multi-scale histograms of principal oriented gradients.* Pattern
  Recognition, 47(9), 2825-2838.
- **"Glasses and not glasses"**, a face dataset of people with and without
  spectacles, which the uploader names as the third source. This accounts
  for the minority of full or partial faces, often wearing glasses, found
  among the `Closed` / `Open` images (`docs/03_data_preparation.md`, 3.3).
  The uploader gives no citation for it.

**Limitation carried through every phase.** The redistributed files keep
no subject or clip identifiers. Frames of the same driver can only be
grouped by appearance (`docs/02_data_understanding.md`, 2.4), which
blocks near-duplicates across the split but not the same person in a
different clip (`docs/07_second_iteration.md`). The data is not
redistributed with this repository; `config.yaml` points to a local copy.

## Results

Held-out test split, seed ensemble, 95% confidence intervals from a
bootstrap over independent groups (`docs/05_evaluation.md`):

| Task  | Test accuracy | 95% CI | AUC | Independent units |
|-------|--------------:|-------:|----:|------------------:|
| eyes  | 0.990 | 0.975 to 1.000 | 0.999 | 198 images |
| mouth | 1.000 | 1.000 to 1.000 | 1.000 | 44 clip groups |

The mouth figure depends on how strictly frames of one clip are kept
together (`docs/07_second_iteration.md`):

| Mouth split | Test accuracy | Test frames with a near-twin in training |
|-------------|--------------:|-----------------------------------------:|
| similarity groups, distance 6 (main protocol) | 1.000 | 31% |
| distance 8 | 0.971 | 10% |
| distance 10 | 0.938 | 0% |
| full frame instead of mouth crop, distance 6 | 0.737 | 31% |

Figures for every table are written to `outputs/figures/` by the scripts;
the versions cited in `docs/` are committed under `docs/figures/`, except
those showing dataset images of real people (`crop_examples.png`,
`misclassified.png`, `gradcam.png` and the annotated inference frames),
which are left out of the public repository and appear in full in the
dissertation.

## Known limitations

- **No subject identifiers.** Groups approximate clips, not drivers, so
  the mouth score is a range (0.94 to 1.00), not a point, and even the
  strict end does not guarantee unseen people.
- **Eye classifier domain.** Trained on close-up eye crops (median side
  300 px); in-car eye crops are about 54 px and often behind glasses. On
  the raw driver sequences it scores 30% of non-yawning frames as closed,
  so the deployment logic must not raise a PERCLOS alarm from it alone
  (`docs/06_deployment.md`).
- **Labels.** 27 pairs of perceptually identical mouth frames carry
  opposite labels and were excluded; some remaining labels near yawn
  onset are probably ambiguous.
- **Small test sets.** 198 eye images and 44 mouth groups; the two eye
  errors are borderline images, and differences of one or two points
  between models are not resolvable at this size.
- **No real driving video.** The deployment check replays training
  frames; thresholds and window lengths are set by inspection, not tuned
  on labelled drives.

## Licence

Code released under the MIT Licence (see `LICENSE.md`). The dataset is the
property of its original authors and is not redistributed here.