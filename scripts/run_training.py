"""Modelling: train one binary classifier per task and seed.

Reads ``outputs/processed/manifest.csv`` (never re-splits), writes one
``.keras`` model per run to ``outputs/models``, per-epoch histories and a
``training_summary.csv`` to ``outputs/results``, and learning curves to
``outputs/figures``. Needs TensorFlow (the ``deeplearning`` / ``fatigue``
environment).

    python scripts/run_training.py                      # everything in config.yaml
    python scripts/run_training.py --tasks eyes --seeds 42 --epochs 1 --fine-tune-epochs 0
"""

import argparse
from pathlib import Path

import pandas as pd

from fatigue.config import ensure_output_dirs, load_config
from fatigue.models import data, plots, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", default=None, help="subset of tasks (default: all)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="subset of seeds (default: config)")
    parser.add_argument("--epochs", type=int, default=None, help="override training.epochs")
    parser.add_argument("--fine-tune-epochs", type=int, default=None, help="override training.fine_tune_epochs")
    parser.add_argument("--verbose", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    ensure_output_dirs(config)
    paths = {k: Path(v) for k, v in config["paths"].items()}

    manifest = data.load_manifest(paths["processed"])
    tasks = args.tasks or list(config["dataset"]["positive_class"])
    seeds = args.seeds or config["training"]["seeds"]

    rows = []
    for task in tasks:
        for seed in seeds:
            print(f"\n==== {task} / seed {seed} ====")
            row = train.train_task(task, seed, config, manifest, paths["processed"],
                                   paths["models"], paths["results"],
                                   epochs=args.epochs, fine_tune_epochs=args.fine_tune_epochs,
                                   verbose=args.verbose)
            rows.append(row)
            print(f"best epoch {row['best_epoch']} ({row['best_stage']}): "
                  f"val AUC {row['val_auc']:.4f}, val accuracy {row['val_accuracy']:.4f}, "
                  f"{row['train_seconds']:.0f}s")

    summary = pd.DataFrame(rows)
    summary_path = paths["results"] / "training_summary.csv"
    if summary_path.exists() and (args.tasks or args.seeds):
        # Partial run: merge into the existing summary instead of clobbering it.
        previous = pd.read_csv(summary_path)
        keep = ~previous.set_index(["task", "seed"]).index.isin(summary.set_index(["task", "seed"]).index)
        summary = pd.concat([previous[keep], summary], ignore_index=True)
    summary = summary.sort_values(["task", "seed"]).reset_index(drop=True)
    summary.to_csv(summary_path, index=False)

    print("\n== Training summary (best epoch by validation loss) ==")
    print(summary[["task", "seed", "best_epoch", "best_stage", "val_loss", "val_accuracy",
                   "val_auc", "val_precision", "val_recall", "train_seconds"]]
          .to_string(index=False, float_format="{:.4f}".format))
    agg = summary.groupby("task")[["val_accuracy", "val_auc"]].agg(["mean", "std"])
    print("\n== Across seeds ==")
    print(agg.to_string(float_format="{:.4f}".format))

    histories = pd.concat(
        [pd.read_csv(paths["results"] / f"history_{train.run_name(t, s)}.csv")
         for t, s in zip(summary["task"], summary["seed"])], ignore_index=True)
    plots.plot_learning_curves(histories, paths["figures"] / "learning_curves.png")
    print(f"\nSummary saved to {summary_path}")
    print(f"Learning curves saved to {paths['figures'] / 'learning_curves.png'}")


if __name__ == "__main__":
    main()
