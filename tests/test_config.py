"""Tests for fatigue.config."""

from pathlib import Path

import pytest
import yaml

from fatigue import config as cfg


def test_project_root_contains_config_yaml():
    assert cfg.CONFIG_PATH.exists()
    assert cfg.CONFIG_PATH.parent == cfg.PROJECT_ROOT


def test_load_config_has_expected_sections():
    config = cfg.load_config()
    assert set(config) >= {"paths", "dataset", "preprocessing", "split", "training"}
    assert set(config["paths"]) == {
        "raw_data", "processed", "splits", "models", "results", "figures", "processed_fullframe",
    }


def test_ensure_output_dirs_skips_raw_data(tmp_path):
    config = {
        "paths": {
            "raw_data": str(tmp_path / "raw"),
            "processed": str(tmp_path / "out" / "processed"),
            "models": str(tmp_path / "out" / "models"),
        }
    }
    created = cfg.ensure_output_dirs(config)

    assert not (tmp_path / "raw").exists()
    assert (tmp_path / "out" / "processed").is_dir()
    assert (tmp_path / "out" / "models").is_dir()
    assert created == [tmp_path / "out" / "processed", tmp_path / "out" / "models"]


def test_check_raw_data_raises_when_missing(tmp_path):
    config = {"paths": {"raw_data": str(tmp_path / "missing")}}
    with pytest.raises(FileNotFoundError):
        cfg.check_raw_data(config)


def test_load_config_from_custom_path(tmp_path):
    custom = tmp_path / "config.yaml"
    custom.write_text(yaml.safe_dump({"paths": {"raw_data": "x"}}), encoding="utf-8")
    assert cfg.load_config(custom) == {"paths": {"raw_data": "x"}}
