"""Evaluation on the held-out test split.

The test split is predicted exactly once per saved model. Metrics are
reported per frame (the conventional numbers) and with bootstrap confidence
intervals that resample *groups*, not frames, because frames of one clip
are not independent observations (docs/03_data_preparation.md, 3.2).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from fatigue.models import data

THRESHOLD = 0.5
ENSEMBLE = "ensemble"


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict_frame(model_path: Path, frame: pd.DataFrame, processed_root: Path,
                  image_size: tuple[int, int], batch_size: int) -> np.ndarray:
    """P(positive class) for every row of ``frame``, in order."""
    import keras

    model = keras.saving.load_model(model_path)
    paths = [str(Path(processed_root) / p) for p in frame["path"]]
    ds = data.make_dataset(paths, frame["label"].tolist(), image_size, batch_size, shuffle=False, seed=0)
    return model.predict(ds, verbose=0).reshape(-1)


def predictions_table(task: str, frame: pd.DataFrame, probs_by_seed: dict[int, np.ndarray]) -> pd.DataFrame:
    """Long table: one row per (model, image), including the seed ensemble."""
    rows = []
    for seed, probs in probs_by_seed.items():
        rows.append(frame.assign(task=task, model=str(seed), prob=probs))
    ensemble = np.mean(np.stack(list(probs_by_seed.values())), axis=0)
    rows.append(frame.assign(task=task, model=ENSEMBLE, prob=ensemble))
    table = pd.concat(rows, ignore_index=True)
    table["pred"] = (table["prob"] >= THRESHOLD).astype(int)
    return table[["task", "model", "class", "filename", "group", "path", "label", "prob", "pred"]]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def frame_metrics(label: np.ndarray, prob: np.ndarray, threshold: float = THRESHOLD) -> dict:
    """Accuracy, AUC, precision, recall, specificity, F1 and the confusion counts."""
    label = np.asarray(label).astype(int)
    pred = (np.asarray(prob) >= threshold).astype(int)
    tp = int(((pred == 1) & (label == 1)).sum())
    tn = int(((pred == 0) & (label == 0)).sum())
    fp = int(((pred == 1) & (label == 0)).sum())
    fn = int(((pred == 0) & (label == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = roc_auc_score(label, prob) if len(np.unique(label)) == 2 else float("nan")
    return {
        "n": len(label), "accuracy": (tp + tn) / len(label), "auc": auc,
        "precision": precision, "recall": recall, "specificity": specificity, "f1": f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def group_bootstrap(frame: pd.DataFrame, n_boot: int = 1000, seed: int = 0,
                    threshold: float = THRESHOLD) -> dict:
    """95% confidence intervals for accuracy and AUC, resampling groups.

    Each bootstrap sample draws groups with replacement and keeps all their
    frames, so the interval width reflects the number of independent clips
    rather than the number of frames.
    """
    rng = np.random.default_rng(seed)
    groups = frame["group"].to_numpy()
    unique = np.unique(groups)
    label = frame["label"].to_numpy().astype(int)
    prob = frame["prob"].to_numpy()
    index_by_group = {g: np.flatnonzero(groups == g) for g in unique}

    accs, aucs = [], []
    for _ in range(n_boot):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index_by_group[g] for g in chosen])
        y, p = label[idx], prob[idx]
        accs.append(((p >= threshold).astype(int) == y).mean())
        if len(np.unique(y)) == 2:
            aucs.append(roc_auc_score(y, p))
    lo, hi = 2.5, 97.5
    return {
        "n_groups": len(unique),
        "accuracy_ci_low": float(np.percentile(accs, lo)),
        "accuracy_ci_high": float(np.percentile(accs, hi)),
        "auc_ci_low": float(np.percentile(aucs, lo)) if aucs else float("nan"),
        "auc_ci_high": float(np.percentile(aucs, hi)) if aucs else float("nan"),
    }


def metrics_table(predictions: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """One row per (task, model) with frame metrics and group-bootstrap CIs."""
    rows = []
    for (task, model), frame in predictions.groupby(["task", "model"], sort=False):
        row = {"task": task, "model": model}
        row.update(frame_metrics(frame["label"].to_numpy(), frame["prob"].to_numpy()))
        row.update(group_bootstrap(frame, n_boot=n_boot, seed=seed))
        rows.append(row)
    return pd.DataFrame(rows)


def misclassified(predictions: pd.DataFrame, model: str = ENSEMBLE) -> pd.DataFrame:
    """Test images the given model gets wrong, most confident errors first."""
    wrong = predictions[(predictions["model"] == model) & (predictions["pred"] != predictions["label"])].copy()
    wrong["confidence"] = np.abs(wrong["prob"] - THRESHOLD)
    return wrong.sort_values(["task", "confidence"], ascending=[True, False]).reset_index(drop=True)


def roc_points(predictions: pd.DataFrame) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """(fpr, tpr) per (task, model) for plotting."""
    out = {}
    for (task, model), frame in predictions.groupby(["task", "model"], sort=False):
        fpr, tpr, _ = roc_curve(frame["label"], frame["prob"])
        out[(task, model)] = (fpr, tpr)
    return out
