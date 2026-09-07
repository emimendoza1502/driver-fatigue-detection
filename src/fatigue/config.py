"""Project configuration.

Loads ``config.yaml`` from the repository root and makes sure the output
directories it declares exist. The raw data directory is never created:
if it is missing, that is an error the user has to fix by hand.
"""

from pathlib import Path

import yaml

# src/fatigue/config.py -> src/fatigue -> src -> repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

RAW_DATA_KEY = "raw_data"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Read the YAML configuration file and return it as a dictionary."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_raw_data(config: dict) -> Path:
    """Return the raw data path, raising if it does not exist."""
    raw_data = Path(config["paths"][RAW_DATA_KEY])
    if not raw_data.exists():
        raise FileNotFoundError(
            f"Raw data path does not exist: {raw_data}. "
            "Please check the paths in config.yaml."
        )
    return raw_data


def ensure_output_dirs(config: dict) -> list[Path]:
    """Create every output directory in ``config['paths']`` except the raw data.

    Returns the list of directories that were ensured.
    """
    created = []
    for name, path in config["paths"].items():
        if name == RAW_DATA_KEY:
            continue
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        created.append(directory)
    return created


if __name__ == "__main__":
    config = load_config()
    check_raw_data(config)
    ensure_output_dirs(config)
    for name, path in config["paths"].items():
        print(f"{name:<10} {path}")
