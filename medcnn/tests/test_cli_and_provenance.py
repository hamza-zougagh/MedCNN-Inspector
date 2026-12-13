"""Tests for Step 3 provenance manifests, ranking-stability archives, and medcnn-run CLI."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
from torch import nn

from medcnn.catalog import DatasetHandle, import_dataset, list_datasets, register_model
from medcnn.cli import main as cli_main
from medcnn.general_experiments import (adjust_experiment_pvalues,
                                        list_saved_experiments,
                                        load_saved_experiment,
                                        run_experiment, run_ranking_stability,
                                        save_experiment, save_ranking_stability)
from medcnn.provenance import (PROVENANCE_SCHEMA_VERSION, build_provenance,
                               compare_provenance, config_fingerprint)
from medcnn.utils import file_hash
from medcnn.workbench import FACTORIES, load_model, read_spec, register_factory


class _CliTwoLayerCNN(nn.Module):
    def __init__(self, classes=3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, 3, padding=1)
        self.conv2 = nn.Conv2d(4, 5, 3, padding=1)
        self.head = nn.Linear(5, classes)

    def forward(self, x):
        h = self.conv1(x).relu()
        h = self.conv2(h).relu()
        return self.head(h.mean((2, 3)))


def _setup_fixture(tmp_path):
    if "cli_test_cnn" not in FACTORIES:
        register_factory("cli_test_cnn", _CliTwoLayerCNN)
    root = tmp_path / "registry"
    weights = tmp_path / "cli_weights.pt"
    torch.manual_seed(13)
    torch.save(_CliTwoLayerCNN(3).state_dict(), weights)
    spec_path = register_model(
        "CLI Test CNN", "cli_test_cnn", weights,
        ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root,
    )
    source = tmp_path / "imgs"
    for split, count, base in (("train", 4, 10), ("val", 2, 70), ("test", 3, 130)):
        for cls_idx, label in enumerate(("a", "b", "c")):
            for idx in range(count):
                val = base + cls_idx * 20 + idx * 2
                arr = np.full((24, 24, 3), val, dtype=np.uint8)
                arr[idx % 24, (idx * 2) % 24] = (255 - val, val, (val + 50) % 256)
                path = source / split / label / f"{idx}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr).save(path)
    manifest = import_dataset("CLI Test Data", "folder", source, root=root, split_mode="existing")
    entry = next(e for e in list_datasets(root) if e["path"] == manifest)
    return root, spec_path, manifest, DatasetHandle(entry)


@pytest.mark.parametrize("kind,method", [
    ("ablation", "zero"),
    ("ablation", "resample"),
    ("patching", "zero"),
    ("concept", "zero"),
])
def test_cli_experiment_matches_library_bit_for_bit(tmp_path, capsys, kind, method):
    root, spec_path, manifest, dataset = _setup_fixture(tmp_path)
    spec = read_spec(spec_path)
    model = load_model(spec)

    lib_raw, lib_report, lib_cfg = run_experiment(
        model, spec, dataset, "conv2", target_class=1,
        kind=kind, sample_size=4, repeats=2, seed=19,
        reference_size=6, channel_count=1,
        channels=[0] if kind == "patching" else None,
        method=method, alpha=0.5, bootstrap_draws=200, cache_dir=None,
    )

    out_dir = tmp_path / f"cli_out_{kind}_{method}"
    cfg_path = tmp_path / f"exp_{kind}_{method}.json"
    cfg_path.write_text(json.dumps({
        "model_spec": str(spec_path),
        "dataset": str(manifest),
        "kind": kind,
        "layer": "conv2",
        "target_class": "b",
        "baseline_mode": method,
        "sample_size": 4,
        "repeats": 2,
        "seed": 19,
        "reference_size": 6,
        "channel_count": 1,
        "channels": [0] if kind == "patching" else None,
        "alpha": 0.5,
        "bootstrap_draws": 200,
        "cache_dir": None,
    }), encoding="utf-8")

    rc = cli_main(["experiment", "--config", str(cfg_path), "--out-dir", str(out_dir)])
    assert rc == 0
    stdout = json.loads(capsys.readouterr().out)
    saved_dir = Path(stdout["saved_dir"])
    loaded = load_saved_experiment(saved_dir)

    assert loaded["summary"] == lib_report
    pd.testing.assert_frame_equal(
        loaded["per_image"],
        pd.read_csv(saved_dir / "per_image.csv"),
    )
    # Compare serialized CSV bit-for-bit AND numerical columns within float64 CSV round-trip precision
    # (pandas 2.2 on Python 3.10 uses a fast C float parser that can differ by 1 float64 ULP ~5.5e-17).
    assert (saved_dir / "per_image.csv").read_bytes() == lib_raw.to_csv(index=False).encode("utf-8")
    for col in ("baseline", "intervened", "effect", "random_effect",
                "baseline_logit", "intervened_logit", "logit_effect"):
        np.testing.assert_allclose(loaded["per_image"][col].to_numpy(),
                                   lib_raw[col].to_numpy(), rtol=0, atol=1e-15)

    prov = loaded["provenance"]
    assert prov is not None
    assert prov["schema_version"] == PROVENANCE_SCHEMA_VERSION
    assert prov["model"]["checkpoint_sha256"] == file_hash(spec.checkpoint)
    assert prov["experiment"]["config_fingerprint"] == config_fingerprint(lib_cfg)
    assert prov["environment"]["python"] and prov["environment"]["torch"]
    assert prov["timestamp_utc"].endswith("Z")


def test_cli_ranking_stability_and_archive_reopening(tmp_path, capsys):
    root, spec_path, manifest, dataset = _setup_fixture(tmp_path)
    spec = read_spec(spec_path)
    model = load_model(spec)

    lib_draws, lib_channels, lib_cfg = run_ranking_stability(
        model, spec, dataset, "conv2", target_class=1,
        k=2, draws=4, seed=21, reference_size=6, cache_dir=None,
    )

    out_dir = tmp_path / "stability_out"
    cfg_path = tmp_path / "stability.json"
    cfg_path.write_text(json.dumps({
        "model_spec": str(spec_path),
        "dataset": str(manifest),
        "kind": "ranking_stability",
        "layer": "conv2",
        "target_class": "b",
        "k": 2,
        "draws": 4,
        "seed": 21,
        "reference_size": 6,
        "cache_dir": None,
    }), encoding="utf-8")

    rc = cli_main(["experiment", "--config", str(cfg_path), "--out-dir", str(out_dir)])
    assert rc == 0
    stdout = json.loads(capsys.readouterr().out)
    saved_dir = Path(stdout["saved_dir"])

    entries = list_saved_experiments(out_dir)
    assert len(entries) == 1
    assert entries[0]["ready"] is True
    assert entries[0]["intervention"] == "ranking_stability"
    assert entries[0]["has_provenance"] is True

    loaded = load_saved_experiment(saved_dir)
    assert loaded["kind"] == "ranking_stability"
    assert loaded["provenance"] is not None
    pd.testing.assert_frame_equal(loaded["channel_stability"], lib_channels)
    pd.testing.assert_frame_equal(loaded["ranking_draws"], lib_draws)


def test_cli_sweep_saves_archives_and_applies_bh_fdr(tmp_path, capsys):
    root, spec_path, manifest, _ = _setup_fixture(tmp_path)
    out_dir = tmp_path / "sweep_out"
    sweep_cfg = tmp_path / "sweep.json"
    sweep_cfg.write_text(json.dumps({
        "model_spec": str(spec_path),
        "dataset": str(manifest),
        "kind": "ablation",
        "layers": ["conv1", "conv2"],
        "baseline_modes": ["zero", "resample"],
        "target_class": "b",
        "channel_count": 1,
        "sample_size": 4,
        "repeats": 1,
        "seed": 7,
        "reference_size": 6,
        "bootstrap_draws": 200,
        "cache_dir": None,
    }), encoding="utf-8")

    rc = cli_main(["sweep", "--config", str(sweep_cfg), "--out-dir", str(out_dir)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_runs"] == 4
    sweep_dir = Path(payload["sweep_dir"])
    assert (sweep_dir / "sweep_summary.json").is_file()
    assert (sweep_dir / "sweep_summary.csv").is_file()

    # Every individual run archive is saved and readable
    saved_entries = list_saved_experiments(out_dir)
    assert len(saved_entries) == 4

    # FDR q-values match adjust_experiment_pvalues directly
    expected = adjust_experiment_pvalues(payload["runs"])
    for got, exp in zip(payload["runs"], expected):
        assert got["fdr_q_value"] == pytest.approx(exp["fdr_q_value"])
        assert Path(got["saved_dir"]).is_dir()


def test_provenance_fingerprint_stability_and_compare_cli(tmp_path, capsys):
    root, spec_path, manifest, dataset = _setup_fixture(tmp_path)
    spec = read_spec(spec_path)
    model = load_model(spec)

    raw, report, cfg = run_experiment(
        model, spec, dataset, "conv2", target_class=0,
        kind="ablation", sample_size=4, repeats=1, seed=5,
        reference_size=6, channel_count=1, bootstrap_draws=200, cache_dir=None,
    )

    # Saving at two different timestamps must produce the exact same directory (fingerprint stable!)
    prov1 = build_provenance(cfg, spec=spec, dataset=dataset, device="cpu",
                             timestamp_utc="2026-01-01T00:00:00Z")
    prov2 = build_provenance(cfg, spec=spec, dataset=dataset, device="cpu",
                             timestamp_utc="2026-12-31T23:59:59Z")
    dir1 = save_experiment(raw, report, cfg, root=tmp_path / "r1", provenance=prov1)
    dir1_again = save_experiment(raw, report, cfg, root=tmp_path / "r1", provenance=prov2)
    assert dir1 == dir1_again

    # Save identical spec in r2 with simulated environment version drift
    prov_drift = json.loads(json.dumps(prov2))
    prov_drift["environment"]["torch"] = "99.0.0"
    dir2 = save_experiment(raw, report, cfg, root=tmp_path / "r2", provenance=prov_drift)
    assert dir1.name == dir2.name  # identical config fingerprint!

    cmp_env = compare_provenance(dir1, dir2)
    assert cmp_env["identical_spec"] is True
    assert cmp_env["spec_differences"] == {}
    assert "environment.torch" in cmp_env["environment_differences"]

    # Save a run with a different seed -> material spec difference
    raw_b, rep_b, cfg_b = run_experiment(
        model, spec, dataset, "conv2", target_class=0,
        kind="ablation", sample_size=4, repeats=1, seed=99,
        reference_size=6, channel_count=1, bootstrap_draws=200, cache_dir=None,
    )
    dir3 = save_experiment(raw_b, rep_b, cfg_b, root=tmp_path / "r3")
    rc = cli_main(["compare", str(dir1), str(dir3)])
    assert rc == 0
    cmp_cli = json.loads(capsys.readouterr().out)
    assert cmp_cli["identical_spec"] is False
    assert "seed" in cmp_cli["spec_differences"]


def test_cli_errors_return_nonzero_with_clear_message(tmp_path, capsys):
    # Missing config file
    rc = cli_main(["experiment", "--config", str(tmp_path / "nope.json")])
    assert rc != 0
    assert "not found" in capsys.readouterr().err.lower()

    # Malformed JSON
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid", encoding="utf-8")
    rc = cli_main(["experiment", "--config", str(bad_json)])
    assert rc != 0
    assert "Error:" in capsys.readouterr().err

    # Unknown experiment kind
    root, spec_path, manifest, _ = _setup_fixture(tmp_path)
    bad_kind = tmp_path / "bad_kind.json"
    bad_kind.write_text(json.dumps({
        "model_spec": str(spec_path),
        "dataset": str(manifest),
        "kind": "nonexistent_kind",
        "layer": "conv2",
        "target_class": "b",
    }), encoding="utf-8")
    rc = cli_main(["experiment", "--config", str(bad_kind)])
    assert rc != 0
    assert "Unknown experiment kind" in capsys.readouterr().err

    # Invalid compare path
    rc = cli_main(["compare", str(tmp_path / "a"), str(tmp_path / "b")])
    assert rc != 0
    assert "Error:" in capsys.readouterr().err
