"""Profile the raw dataset and write the results to ``outputs/results``."""

from pathlib import Path

from fatigue.config import check_raw_data, ensure_output_dirs, load_config
from fatigue.data.profiling import count_images_per_class, task_classes_from_config


def main() -> None:
    config = load_config()
    raw_data = check_raw_data(config)
    ensure_output_dirs(config)

    counts = count_images_per_class(raw_data, task_classes_from_config(config))
    print(counts.to_string(index=False, formatters={"share": "{:.1%}".format}))

    out = Path(config["paths"]["results"]) / "class_counts.csv"
    counts.to_csv(out, index=False)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
