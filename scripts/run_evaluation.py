"""Evaluation: predict the test split once with every saved model.

Reads the manifest and ``outputs/models/<task>_seed<seed>.keras``; writes
``test_predictions.csv``, ``test_metrics.csv`` and ``misclassified.csv`` to
``outputs/results`` and three figures to ``outputs/figures``. Needs
TensorFlow.
"""

from pathlib import Path

import pandas as pd

from fatigue.config import ensure_output_dirs, load_config
from fatigue.evaluation import evaluate, plots
from fatigue.models import data, train


def main() -> None:
    config = load_config()
    ensure_output_dirs(config)
    paths = {k: Path(v) for k, v in config["paths"].items()}
    image_size = tuple(config["dataset"]["image_size"])
    batch_size = config["training"]["batch_size"]
    positive = config["dataset"]["positive_class"]
    classes = {"eyes": config["dataset"]["eye_classes"], "mouth": config["dataset"]["mouth_classes"]}
    seeds = config["training"]["seeds"]

    manifest = data.load_manifest(paths["processed"])
    tables = []
    for task in positive:
        frame = data.task_frame(manifest, task, "test", positive[task])
        probs = {}
        for seed in seeds:
            model_path = paths["models"] / f"{train.run_name(task, seed)}.keras"
            if not model_path.exists():
                raise FileNotFoundError(f"Missing model {model_path}; run scripts/run_training.py first")
            print(f"Predicting {task} test split ({len(frame)} images) with seed {seed} ...")
            probs[seed] = evaluate.predict_frame(model_path, frame, paths["processed"], image_size, batch_size)
        tables.append(evaluate.predictions_table(task, frame, probs))
    predictions = pd.concat(tables, ignore_index=True)

    metrics = evaluate.metrics_table(predictions, n_boot=1000, seed=config["split"]["seed"])
    wrong = evaluate.misclassified(predictions)

    predictions.to_csv(paths["results"] / "test_predictions.csv", index=False)
    metrics.to_csv(paths["results"] / "test_metrics.csv", index=False)
    wrong.to_csv(paths["results"] / "misclassified.csv", index=False)

    show = ["task", "model", "n", "n_groups", "accuracy", "accuracy_ci_low", "accuracy_ci_high",
            "auc", "auc_ci_low", "auc_ci_high", "precision", "recall", "specificity", "f1", "fp", "fn"]
    print("\n== Test metrics (95% CI from 1000 group bootstraps) ==")
    print(metrics[show].to_string(index=False, float_format="{:.3f}".format))
    print(f"\n== Misclassified by the ensemble: {len(wrong)} ==")
    if len(wrong):
        print(wrong[["task", "class", "filename", "group", "prob"]].to_string(index=False, float_format="{:.3f}".format))

    plots.plot_roc_curves(evaluate.roc_points(predictions), metrics, paths["figures"] / "roc_curves.png")
    plots.plot_confusion_matrices(metrics, positive, classes, paths["figures"] / "confusion_matrices.png")
    plots.plot_misclassified(wrong, paths["processed"], paths["figures"] / "misclassified.png")
    print(f"\nTables saved to {paths['results']}")
    print(f"Figures saved to {paths['figures']}")


if __name__ == "__main__":
    main()
