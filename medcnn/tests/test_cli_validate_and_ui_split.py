"""Tests for `medcnn-run validate` pre-flight CLI and modular `medcnn.ui` split."""

import json

from PIL import Image
import pytest
import torch
from torch import nn

from medcnn.catalog import import_dataset, register_model
from medcnn.cli import main as cli_main
import medcnn.ui as ui_pkg
from medcnn.ui import (
    common as ui_common,
    concepts as ui_concepts,
    discovery as ui_discovery,
    experiments as ui_experiments,
    inspector as ui_inspector,
    interactions as ui_interactions,
    patching as ui_patching,
)
import medcnn.workbench_ui as workbench_ui
from medcnn.workbench import FACTORIES, register_factory


class _TinyConvNet(nn.Module):
    def __init__(self, num_classes=2, input_channels=3):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(4, 6, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(6, num_classes)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        return self.fc(self.pool(x).flatten(1))


class _ReusedLayerNet(nn.Module):
    def __init__(self, num_classes=2, input_channels=3):
        super().__init__()
        self.shared = nn.Conv2d(input_channels, input_channels, kernel_size=3, padding=1)
        self.head_conv = nn.Conv2d(input_channels, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, num_classes)

    def forward(self, x):
        x = torch.relu(self.shared(x))
        x = torch.relu(self.shared(x))
        x = torch.relu(self.head_conv(x))
        return self.fc(self.pool(x).flatten(1))


@pytest.fixture()
def validate_fixture(tmp_path, monkeypatch):
    monkeypatch.setitem(FACTORIES, "test_tiny_val_cnn", _TinyConvNet)
    monkeypatch.setitem(FACTORIES, "test_reused_val_cnn", _ReusedLayerNet)
    ws = tmp_path / "registry"

    torch.manual_seed(0)
    model = _TinyConvNet(num_classes=2, input_channels=3)
    ckpt = tmp_path / "tiny.pt"
    torch.save(model.state_dict(), ckpt)
    spec_path = register_model(
        "tiny_val_model",
        "test_tiny_val_cnn",
        ckpt,
        ("neg", "pos"),
        input_size=(16, 16),
        input_channels=3,
        root=ws,
    )

    reused_model = _ReusedLayerNet(num_classes=2, input_channels=3)
    reused_ckpt = tmp_path / "reused.pt"
    torch.save(reused_model.state_dict(), reused_ckpt)
    reused_spec = register_model(
        "reused_val_model",
        "test_reused_val_cnn",
        reused_ckpt,
        ("neg", "pos"),
        input_size=(16, 16),
        input_channels=3,
        root=ws,
    )

    src = tmp_path / "source_imgs"
    for split_idx, (split, per_class) in enumerate((("train", 4), ("val", 2), ("test", 3))):
        for cls_idx, cls_name in enumerate(("neg", "pos")):
            folder = src / split / cls_name
            folder.mkdir(parents=True, exist_ok=True)
            for idx in range(per_class):
                color = (20 + cls_idx * 150, 30 + idx * 20, 40 + split_idx * 60)
                Image.new("RGB", (16, 16), color).save(folder / f"{split}_{cls_name}_{idx}.png")
    manifest = import_dataset(
        "tiny_val_ds", "folder", src, root=ws, split_mode="existing"
    )
    return {
        "tmp": tmp_path,
        "ws": ws,
        "src": src,
        "spec_path": spec_path,
        "reused_spec": reused_spec,
        "manifest": manifest,
    }


def _run_validate(capsys, cfg_path):
    code = cli_main(["validate", "--config", str(cfg_path)])
    captured = capsys.readouterr()
    return code, json.loads(captured.out)


def test_validate_single_experiment_and_sweep_direct_and_registry(validate_fixture, capsys):
    tmp = validate_fixture["tmp"]
    ws = validate_fixture["ws"]

    # 1. Direct-path single experiment
    exp_cfg = tmp / "exp_direct.json"
    exp_cfg.write_text(json.dumps({
        "model_spec": str(validate_fixture["spec_path"]),
        "dataset": str(validate_fixture["manifest"]),
        "kind": "ablation",
        "layer": "conv2",
        "target_class": "pos",
        "baseline_mode": "resample",
        "sample_size": 4,
        "repeats": 2,
        "channel_count": 2,
    }), encoding="utf-8")
    code, payload = _run_validate(capsys, exp_cfg)
    assert code == 0
    assert payload["valid"] is True
    assert payload["mode"] == "experiment"
    assert payload["runs_checked"] == 1
    assert payload["errors"] == []

    # 2. Registry-ID sweep config
    sweep_cfg = tmp / "sweep_registry.json"
    sweep_cfg.write_text(json.dumps({
        "registry_root": str(ws),
        "model_id": "tiny_val_model",
        "dataset_id": "tiny_val_ds",
        "kind": "ablation",
        "layers": ["conv1", "conv2"],
        "baseline_modes": ["zero", "resample"],
        "target_class": 1,
        "sample_size": 4,
        "repeats": 1,
        "channel_count": 1,
    }), encoding="utf-8")
    code, payload = _run_validate(capsys, sweep_cfg)
    assert code == 0
    assert payload["valid"] is True
    assert payload["mode"] == "sweep"
    assert payload["runs_checked"] == 4
    assert payload["errors"] == []

    # Verify ZERO archive directories were created by validate
    assert not (ws / "experiments").exists() or not any((ws / "experiments").iterdir())
    assert not (ws / "sweeps").exists()


def test_validate_rejects_invalid_configs_with_actionable_errors(validate_fixture, capsys):
    tmp = validate_fixture["tmp"]
    base = {
        "model_spec": str(validate_fixture["spec_path"]),
        "dataset": str(validate_fixture["manifest"]),
        "kind": "ablation",
        "layer": "conv2",
        "target_class": "pos",
        "baseline_mode": "zero",
        "sample_size": 4,
        "repeats": 1,
    }

    # Missing layer
    cfg = tmp / "bad_layer.json"
    cfg.write_text(json.dumps({**base, "layer": "nonexistent_layer"}), encoding="utf-8")
    code, payload = _run_validate(capsys, cfg)
    assert code != 0 and payload["valid"] is False
    assert any("nonexistent_layer" in e for e in payload["errors"])

    # Invalid target_class
    cfg = tmp / "bad_target.json"
    cfg.write_text(json.dumps({**base, "target_class": "unknown_class"}), encoding="utf-8")
    code, payload = _run_validate(capsys, cfg)
    assert code != 0 and payload["valid"] is False
    assert any("unknown_class" in e for e in payload["errors"])

    # Bad baseline_mode
    cfg = tmp / "bad_method.json"
    cfg.write_text(json.dumps({**base, "baseline_mode": "gaussian_noise"}), encoding="utf-8")
    code, payload = _run_validate(capsys, cfg)
    assert code != 0 and payload["valid"] is False
    assert any("gaussian_noise" in e for e in payload["errors"])

    # Reused multi-call layer blocked for ablation, allowed with warning for ranking_stability
    cfg = tmp / "reused_ablation.json"
    cfg.write_text(json.dumps({
        **base,
        "model_spec": str(validate_fixture["reused_spec"]),
        "layer": "shared",
    }), encoding="utf-8")
    code, payload = _run_validate(capsys, cfg)
    assert code != 0 and payload["valid"] is False
    assert any("invoked 2 times" in e for e in payload["errors"])

    cfg = tmp / "reused_stability.json"
    cfg.write_text(json.dumps({
        "model_spec": str(validate_fixture["reused_spec"]),
        "dataset": str(validate_fixture["manifest"]),
        "kind": "ranking_stability",
        "layer": "shared",
        "target_class": "pos",
        "k": 2,
        "draws": 2,
        "reference_size": 4,
    }), encoding="utf-8")
    code, payload = _run_validate(capsys, cfg)
    assert code == 0 and payload["valid"] is True
    assert any("invoked 2 times" in w for w in payload["warnings"])

    # Missing checkpoint
    bad_spec = tmp / "missing_ckpt_spec.json"
    spec_data = json.loads(validate_fixture["spec_path"].read_text(encoding="utf-8"))
    spec_data["checkpoint"] = str(tmp / "does_not_exist.pt")
    bad_spec.write_text(json.dumps(spec_data), encoding="utf-8")
    cfg = tmp / "bad_ckpt.json"
    cfg.write_text(json.dumps({**base, "model_spec": str(bad_spec)}), encoding="utf-8")
    code, payload = _run_validate(capsys, cfg)
    assert code != 0 and payload["valid"] is False
    assert any("checkpoint" in e.lower() or "not found" in e.lower() for e in payload["errors"])

    # Invalid JSON syntax
    bad_json = tmp / "malformed.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    code, payload = _run_validate(capsys, bad_json)
    assert code != 0 and payload["valid"] is False
    assert payload["checks"][0]["name"] == "config_json"
    assert payload["checks"][0]["status"] == "error"

    # Deleted source image in dataset
    first_img = next(validate_fixture["src"].rglob("*.png"))
    first_img.unlink()
    cfg = tmp / "missing_ds_img.json"
    cfg.write_text(json.dumps(base), encoding="utf-8")
    code, payload = _run_validate(capsys, cfg)
    assert code != 0 and payload["valid"] is False
    assert any("missing" in e.lower() for e in payload["errors"])


def test_validate_rejects_low_bootstrap_draws_and_unpatchable_multiclass_split(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(FACTORIES, "test_tiny_val_cnn", _TinyConvNet)
    ws = tmp_path / "reg"
    ckpt = tmp_path / "m3.pt"
    torch.save(_TinyConvNet(num_classes=3, input_channels=3).state_dict(), ckpt)
    spec_path = register_model(
        "tiny_3cls", "test_tiny_val_cnn", ckpt, ("a", "b", "c"),
        input_size=(16, 16), input_channels=3, root=ws,
    )
    src = tmp_path / "imgs3"
    # Test split has counts [a: 2, b: 1, c: 1] -> neg total is 2, but NO other class has >=2!
    plan = {
        "train": {"a": 3, "b": 3, "c": 3},
        "val": {"a": 2, "b": 2, "c": 2},
        "test": {"a": 2, "b": 1, "c": 1},
    }
    idx = 0
    for s_i, (split, cls_counts) in enumerate(plan.items()):
        for c_i, (cls, cnt) in enumerate(cls_counts.items()):
            d = src / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for k in range(cnt):
                Image.new("RGB", (16, 16), ((30 + c_i * 80 + k * 11) % 256, (40 + s_i * 70 + idx * 7) % 256, 90)).save(d / f"{idx}.png")
                idx += 1
    manifest = import_dataset("ds3", "folder", src, root=ws, split_mode="existing")

    # 1. bootstrap_draws=50 must be rejected (< 100)
    cfg_low_boot = tmp_path / "low_boot.json"
    cfg_low_boot.write_text(json.dumps({
        "model_spec": str(spec_path),
        "dataset": str(manifest),
        "kind": "ablation",
        "layer": "conv2",
        "target_class": "a",
        "sample_size": 4,
        "repeats": 1,
        "bootstrap_draws": 50,
    }), encoding="utf-8")
    code, payload = _run_validate(capsys, cfg_low_boot)
    assert code != 0 and payload["valid"] is False
    assert any("bootstrap_draws" in e for e in payload["errors"])

    # 2. patching on [2, 1, 1] test split must be rejected
    cfg_patch = tmp_path / "unpatchable.json"
    cfg_patch.write_text(json.dumps({
        "model_spec": str(spec_path),
        "dataset": str(manifest),
        "kind": "patching",
        "layer": "conv2",
        "target_class": "a",
        "channels": [0],
        "sample_size": 4,
        "repeats": 1,
        "bootstrap_draws": 100,
    }), encoding="utf-8")
    code, payload = _run_validate(capsys, cfg_patch)
    assert code != 0 and payload["valid"] is False
    assert any("another single class" in e for e in payload["errors"])


def test_modular_ui_package_and_workbench_facade_exports():
    for module in (
        ui_pkg,
        ui_common,
        ui_inspector,
        ui_discovery,
        ui_patching,
        ui_concepts,
        ui_interactions,
        ui_experiments,
    ):
        assert module is not None

    expected_facade_attrs = (
        "render",
        "load_model",
        "predict_image",
        "extract_bank",
        "example_dataset",
        "_config",
        "_dataset_experiments",
        "_uploaded_items",
        "_select_image",
        "_overlay",
        "_figure_png",
        "_reference_mean",
        "_reused_module_notice",
    )
    for attr in expected_facade_attrs:
        assert hasattr(workbench_ui, attr), f"workbench_ui missing backward-compatible export {attr}"
    assert workbench_ui._dataset_experiments is ui_experiments.render_dataset_experiments
