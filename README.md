# Driver Fatigue Detection Using Deep Learning

MSc Data Science dissertation 
Manchester Metropolitan University, 2025-26

**Author:** Emiliano Mendoza Nieto
**Supervisor:** Dr Ashley Williams
**Ethics approval:** EthOS 92024, favourable opinion 25/06/2026

> TODO: three or four sentences. What the system does, what data it
> learns from, and what it achieves. Write this last, when you know.

## Methodology

The project follows the CRISP-DM process model. Each phase is documented
in `docs/`, and the commit history follows the same order.

**Status:** the pipeline is being written phase by phase. Files listed
below that do not exist yet are planned, not missing.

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

> TODO: exact provenance. Kaggle URL, licence terms, and the two source
> datasets it derives from (YawDD and CEW, with their citations). State
> the limitation that the redistributed files do not preserve subject
> identifiers.

## Results

> TODO: the headline table, once the corrected pipeline has been run.

## Known limitations

> TODO: what the data understanding phase revealed, with figures.

## Licence

Code released under the MIT Licence (see `LICENSE.md`). The dataset is the
property of its original authors and is not redistributed here.