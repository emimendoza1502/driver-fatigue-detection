"""Tests for fatigue.evaluation (pure NumPy/sklearn; no TensorFlow needed)."""

import numpy as np
import pandas as pd
import pytest

from fatigue.evaluation import evaluate


def _frame(n: int = 12) -> pd.DataFrame:
    return pd.DataFrame({
        "class": ["yawn" if i % 2 else "no_yawn" for i in range(n)],
        "filename": [f"{i}.jpg" for i in range(n)],
        "group": [f"g{i // 3}" for i in range(n)],
        "path": [f"mouth/x/{i}.jpg" for i in range(n)],
        "label": [i % 2 for i in range(n)],
    })


def test_frame_metrics_counts():
    label = np.array([1, 1, 1, 0, 0, 0])
    prob = np.array([0.9, 0.8, 0.2, 0.1, 0.6, 0.3])
    m = evaluate.frame_metrics(label, prob)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 2)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert 0 < m["auc"] < 1


def test_frame_metrics_perfect_and_single_class():
    perfect = evaluate.frame_metrics(np.array([0, 1]), np.array([0.1, 0.9]))
    assert perfect["accuracy"] == 1 and perfect["auc"] == 1 and perfect["f1"] == 1
    single = evaluate.frame_metrics(np.array([1, 1]), np.array([0.9, 0.2]))
    assert np.isnan(single["auc"]) and np.isnan(single["specificity"])


def test_predictions_table_adds_ensemble():
    frame = _frame(4)
    table = evaluate.predictions_table("mouth", frame, {1: np.array([0.9, 0.1, 0.8, 0.2]),
                                                       2: np.array([0.7, 0.3, 0.6, 0.4])})
    assert set(table["model"]) == {"1", "2", evaluate.ENSEMBLE}
    ens = table[table["model"] == evaluate.ENSEMBLE]["prob"].tolist()
    assert ens == pytest.approx([0.8, 0.2, 0.7, 0.3])
    assert table["pred"].isin([0, 1]).all()


def test_group_bootstrap_is_deterministic_and_bounded():
    frame = _frame(12)
    rng = np.random.default_rng(1)
    frame["prob"] = np.clip(frame["label"] * 0.6 + rng.normal(0.2, 0.15, len(frame)), 0, 1)
    a = evaluate.group_bootstrap(frame, n_boot=200, seed=3)
    b = evaluate.group_bootstrap(frame, n_boot=200, seed=3)
    assert a == b
    assert a["n_groups"] == 4
    assert 0 <= a["accuracy_ci_low"] <= a["accuracy_ci_high"] <= 1
    assert 0 <= a["auc_ci_low"] <= a["auc_ci_high"] <= 1


def test_metrics_table_and_misclassified():
    frame = _frame(6)
    probs = {7: np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.3])}   # last two wrong
    table = evaluate.predictions_table("mouth", frame, probs)
    metrics = evaluate.metrics_table(table, n_boot=50)
    assert set(metrics["model"]) == {"7", evaluate.ENSEMBLE}
    assert metrics.set_index("model").loc[evaluate.ENSEMBLE, "accuracy"] == pytest.approx(4 / 6)

    wrong = evaluate.misclassified(table)
    assert sorted(wrong["filename"]) == ["4.jpg", "5.jpg"]
    assert wrong["confidence"].is_monotonic_decreasing

    roc = evaluate.roc_points(table)
    fpr, tpr = roc[("mouth", evaluate.ENSEMBLE)]
    assert fpr[0] == 0 and tpr[-1] == 1
