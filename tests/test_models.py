"""Tests for fatigue.models (TensorFlow-dependent tests skip without it)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from fatigue.models import build, data


def _manifest(tmp_path: Path) -> Path:
    rows = []
    for task, classes in {"eyes": ["Closed", "Open"], "mouth": ["no_yawn", "yawn"]}.items():
        for class_name in classes:
            for i, split in enumerate(["train", "train", "val", "test"]):
                rel = f"{task}/{class_name}/{i}.jpg"
                (tmp_path / task / class_name).mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((8, 8, 3), 100 + 20 * i, dtype=np.uint8)).save(tmp_path / rel)
                rows.append({"task": task, "class": class_name, "filename": f"{i}.jpg", "group": f"{task}-{i}",
                             "split": split, "excluded": False, "exclusion_reason": "", "status": "cropped",
                             "saved": True, "path": rel})
    rows.append({"task": "mouth", "class": "yawn", "filename": "x.jpg", "group": "", "split": "",
                 "excluded": True, "exclusion_reason": "no_face", "status": "no_face", "saved": False, "path": ""})
    pd.DataFrame(rows).to_csv(tmp_path / data.MANIFEST_NAME, index=False)
    return tmp_path


def test_load_manifest_drops_excluded(tmp_path):
    root = _manifest(tmp_path)
    manifest = data.load_manifest(root)
    assert len(manifest) == 16
    assert not manifest["excluded"].any()


def test_load_manifest_rejects_missing_split(tmp_path):
    root = _manifest(tmp_path)
    m = pd.read_csv(root / data.MANIFEST_NAME)
    m.loc[0, "split"] = ""
    m.to_csv(root / data.MANIFEST_NAME, index=False)
    with pytest.raises(ValueError):
        data.load_manifest(root)


def test_label_of_and_task_frame(tmp_path):
    manifest = data.load_manifest(_manifest(tmp_path))
    assert data.label_of("Closed", "Closed") == 1
    assert data.label_of("Open", "Closed") == 0
    frame = data.task_frame(manifest, "eyes", "train", "Closed")
    assert len(frame) == 4
    assert frame.groupby("class")["label"].first().to_dict() == {"Closed": 1, "Open": 0}


def test_make_dataset_shapes(tmp_path):
    pytest.importorskip("tensorflow")
    manifest = data.load_manifest(_manifest(tmp_path))
    sets = data.datasets_for_task(manifest, "mouth", "yawn", tmp_path, (8, 8), batch_size=3, seed=0)
    images, labels = next(iter(sets["train"]["dataset"]))
    assert images.shape == (3, 8, 8, 3)
    assert images.dtype.name == "float32"
    assert float(images.numpy().max()) > 1.0        # raw [0, 255], scaling is inside the model
    assert set(labels.numpy().tolist()) <= {0.0, 1.0}


def test_build_model_and_unfreeze():
    pytest.importorskip("tensorflow")
    model = build.build_model((32, 32), "mobilenet_v2", dropout=0.2, learning_rate=1e-3,
                              augment=True, weights=None)
    assert model.output_shape == (None, 1)
    base = build.backbone_of(model)
    assert not base.trainable
    n = build.unfreeze_top(model, from_layer=len(base.layers) - 5, learning_rate=1e-5)
    assert n == 5
    assert base.trainable

    with pytest.raises(ValueError):
        build.build_model((32, 32), "vgg", 0.2, 1e-3)
