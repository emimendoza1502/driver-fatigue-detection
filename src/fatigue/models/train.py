"""Training loop for one (task, seed) pair.

Outputs, all named ``<task>_seed<seed>``:
    outputs/models/<name>.keras        best epoch by validation loss
    outputs/results/history_<name>.csv one row per epoch
and a summary row returned to the caller.
"""

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fatigue.models import build, data


def set_seed(seed: int) -> None:
    import keras

    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def run_name(task: str, seed: int, label: str | None = None) -> str:
    """``<task>_seed<seed>``, with ``_<label>`` appended for experiments
    that must not overwrite the main models."""
    return f"{task}_seed{seed}" + (f"_{label}" if label else "")


def train_task(task: str, seed: int, config: dict, manifest: pd.DataFrame,
               processed_root: Path, models_dir: Path, results_dir: Path,
               epochs: int | None = None, fine_tune_epochs: int | None = None,
               verbose: int = 2, label: str | None = None) -> dict:
    import keras

    cfg = config["training"]
    epochs = cfg["epochs"] if epochs is None else epochs
    fine_tune_epochs = cfg.get("fine_tune_epochs", 0) if fine_tune_epochs is None else fine_tune_epochs
    image_size = tuple(config["dataset"]["image_size"])
    positive = config["dataset"]["positive_class"][task]
    name = run_name(task, seed, label)
    model_path = Path(models_dir) / f"{name}.keras"
    history_path = Path(results_dir) / f"history_{name}.csv"

    set_seed(seed)
    sets = data.datasets_for_task(manifest, task, positive, processed_root, image_size,
                                  cfg["batch_size"], seed)
    model = build.build_model(image_size, cfg["backbone"], cfg["dropout"], cfg["learning_rate"],
                              augment=cfg.get("augmentation", True))

    # Selection by validation loss, not AUC: on the mouth task AUC saturates
    # at 1.0 within a few epochs and can no longer rank epochs, whereas the
    # loss keeps separating well-calibrated models from lucky ones.
    checkpoint = keras.callbacks.ModelCheckpoint(
        str(model_path), monitor="val_loss", mode="min", save_best_only=True, verbose=0)
    started = time.time()
    hist1 = model.fit(sets["train"]["dataset"], validation_data=sets["val"]["dataset"],
                      epochs=epochs, callbacks=[checkpoint], verbose=verbose, shuffle=False)
    history = pd.DataFrame(hist1.history)
    history["stage"] = "head"

    if fine_tune_epochs > 0:
        n_trainable = build.unfreeze_top(model, cfg["fine_tune_from_layer"], cfg["fine_tune_learning_rate"])
        if verbose:
            print(f"Fine-tuning {n_trainable} backbone layers for {fine_tune_epochs} epochs")
        hist2 = model.fit(sets["train"]["dataset"], validation_data=sets["val"]["dataset"],
                          epochs=epochs + fine_tune_epochs, initial_epoch=epochs,
                          callbacks=[checkpoint], verbose=verbose, shuffle=False)
        h2 = pd.DataFrame(hist2.history)
        h2["stage"] = "fine_tune"
        history = pd.concat([history, h2], ignore_index=True)
    elapsed = time.time() - started

    history.insert(0, "epoch", range(1, len(history) + 1))
    history.insert(0, "seed", seed)
    history.insert(0, "task", task)
    history.to_csv(history_path, index=False)

    best_epoch = int(history["val_loss"].idxmin()) + 1
    best = history.iloc[best_epoch - 1]
    return {
        "task": task,
        "seed": seed,
        "label": label or "",
        "backbone": cfg["backbone"],
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_stage": best["stage"],
        **{f"val_{m}": float(best[f"val_{m}"]) for m in build.METRIC_NAMES},
        "train_images": len(sets["train"]["frame"]),
        "val_images": len(sets["val"]["frame"]),
        "train_seconds": round(elapsed, 1),
        "model_path": str(model_path),
    }
