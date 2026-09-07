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

## Repository layout

    config.yaml          Paths and hyperparameters, kept out of the code
    pyproject.toml       Package metadata; makes `fatigue` importable
    docs/                One note per CRISP-DM phase
    notebooks/           Exploratory analysis
    src/fatigue/         The package
    tests/               Unit tests
    scripts/             Executable entry points
    outputs/             Generated artefacts (not version controlled)

## Getting started

    conda env create -f environment.yml
    conda activate fatigue
    pip install -e ".[dev]"

Edit the paths in `config.yaml` to match your machine, then check that the
configuration loads and create the output directories:

    python -m fatigue.config

Run the unit tests with:

    pytest

Profile the raw dataset (tables in `outputs/results`, figures in
`outputs/figures`; the findings are written up in
`docs/02_data_understanding.md`):

    python scripts/run_profiling.py

The remaining entry points are planned and will be added as each CRISP-DM
phase is completed:

    python scripts/run_preprocessing.py
    python scripts/run_training.py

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