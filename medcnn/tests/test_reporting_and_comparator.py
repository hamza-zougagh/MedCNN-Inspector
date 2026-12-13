"""Tests for Phase 4 read-only multi-run reporting, vector figures, CLI report, and Saved Comparator UI."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest
import torch
from torch import nn

from medcnn.catalog import DatasetHandle, import_dataset, register_model
from medcnn.cli import main as cli_main
from medcnn.general_experiments import (
    run_experiment,
    run_ranking_stability,
    save_experiment,
    save_ranking_stability,
    summary_png,
)
from medcnn.reporting import (
    METHODOLOGICAL_DISCLAIMER,
    build_comparison,
    export_report_bundle,
    figure_bytes,
    forest_plot_figure,
    layer_baseline_profile_figure,
    render_html_report,
)
from medcnn.stats import benjamini_hochberg
from medcnn.workbench import FACTORIES, load_model, read_spec


class _SmallReportCNN(nn.Module):
    def __init__(self, num_classes=2, input_channels=3):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(4, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, num_classes)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        return self.fc(self.pool(x).flatten(1))


@pytest.fixture()
def report_archives(tmp_path, monkeypatch):
    monkeypatch.setitem(FACTORIES, "test_report_cnn", _SmallReportCNN)
    ws = tmp_path / "ws"
    torch.manual_seed(0)
    model = _SmallReportCNN(num_classes=2, input_channels=3)
    ckpt = tmp_path / "report_model.pt"
    torch.save(model.state_dict(), ckpt)
    spec_path = register_model(
        "report_cnn", "test_report_cnn", ckpt, ("neg", "pos"),
        input_size=(16, 16), input_channels=3, root=ws,
    )
    spec = read_spec(spec_path)
    loaded_model = load_model(spec)

    src = tmp_path / "imgs"
    for s_idx, (split, per_cls) in enumerate((("train", 4), ("val", 2), ("test", 4))):
        for c_idx, cls_name in enumerate(("neg", "pos")):
            folder = src / split / cls_name
            folder.mkdir(parents=True, exist_ok=True)
            for idx in range(per_cls):
                col = ((30 + c_idx * 140 + idx * 15) % 256, (40 + s_idx * 65 + idx * 10) % 256, 80)
                Image.new("RGB", (16, 16), col).save(folder / f"{split}_{cls_name}_{idx}.png")
    manifest = import_dataset("report_ds", "folder", src, root=ws, split_mode="existing")
    entry = json.loads(manifest.read_text(encoding="utf-8"))
    ds = DatasetHandle({
        "id": str(manifest.resolve()),
        "name": entry["name"],
        "classes": entry["classes"],
        "counts": entry["counts"],
        "ready": True,
        "managed": True,
        "path": manifest,
        "group_separated": False,
    })

    saved = {}
    for key, kwargs in (
        ("ablation_zero", dict(kind="ablation", layer_name="conv2", method="zero", channel_count=1)),
        ("ablation_resample", dict(kind="ablation", layer_name="conv2", method="resample", channel_count=1)),
        ("ablation_conv1", dict(kind="ablation", layer_name="conv1", method="zero", channel_count=1)),
        ("patching", dict(kind="patching", layer_name="conv2", channels=[0])),
        ("concept", dict(kind="concept", layer_name="conv2", alpha=0.5)),
        ("interaction", dict(kind="interaction", layer_name="conv2", channels=[0, 1], method="zero")),
    ):
        raw, rep, cfg = run_experiment(
            loaded_model, spec, ds, kwargs.pop("layer_name"), target_class=1,
            sample_size=4, repeats=1, seed=7, reference_size=6,
            bootstrap_draws=100, **kwargs,
        )
        saved[key] = save_experiment(raw, rep, cfg, root=ws, spec=spec, dataset=ds)

    draws_df, ch_df, stab_cfg = run_ranking_stability(
        loaded_model, spec, ds, "conv2", target_class=1, k=2, draws=2, seed=7, reference_size=6
    )
    saved["ranking_stability"] = save_ranking_stability(
        draws_df, ch_df, stab_cfg, root=ws, spec=spec, dataset=ds
    )
    return {
        "tmp": tmp_path,
        "ws": ws,
        "spec_path": spec_path,
        "manifest": manifest,
        "saved": saved,
    }


def _make_legacy_v010_archive(root_dir, *, model_name="legacy_model", layer="conv2"):
    run_dir = Path(root_dir) / "experiments" / "legacyv010run001"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model": model_name,
        "factory": "resnet18",
        "checkpoint_sha256": "deadbeef" * 8,
        "dataset": "legacy_ds",
        "layer": layer,
        "target_class": "pos",
        "kind": "ablation",
        "method": "zero",
        "seed": 42,
    }
    summary = {
        "mean_effect": -0.12,
        "mean_absolute_effect": 0.14,
        "effect_ci_low": -0.20,
        "effect_ci_high": -0.04,
        "mean_random_effect": -0.02,
        "mean_paired_control_difference": -0.10,
        "control_difference_ci_low": -0.18,
        "control_difference_ci_high": -0.02,
        "mean_baseline_control_error": 0.0,
        "between_image_sd": 0.05,
        "unique_test_images": 8,
        "trials": 2,
    }
    per_img = pd.DataFrame([
        {"trial": 0, "image_id": f"t_{i}", "effect": -0.12, "random_effect": -0.02, "control_effect": 0.0}
        for i in range(4)
    ])
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    per_img.to_csv(run_dir / "per_image.csv", index=False)
    (run_dir / "comparison.png").write_bytes(summary_png(summary))
    # Intentionally NO provenance.json, NO logit columns, NO group_id
    return run_dir


def test_mixed_kind_comparison_bh_fdr_and_provenance_audit(report_archives):
    saved = report_archives["saved"]
    ordered = [
        saved["ablation_zero"],
        saved["ablation_resample"],
        saved["ablation_conv1"],
        saved["patching"],
        saved["concept"],
        saved["interaction"],
        saved["ranking_stability"],
    ]
    comp = build_comparison(ordered)
    df = comp["table"]
    compat = comp["compatibility_summary"]

    assert len(df) == 7
    assert compat["same_checkpoint"] is True
    assert compat["same_dataset"] is True
    assert compat["legacy_archives_present"] is False
    assert "baseline_mode" in compat["varying_fields"] or "method" in compat["varying_fields"]
    assert "kind" in compat["varying_fields"]

    # Verify exact BH-FDR match across runs
    expected_q = benjamini_hochberg(df["paired_control_p_value"].tolist())
    expected_logit_q = benjamini_hochberg(df["logit_control_p_value"].tolist())
    np.testing.assert_allclose(
        df["fdr_q_value"].to_numpy(dtype=float), expected_q, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        df["logit_fdr_q_value"].to_numpy(dtype=float), expected_logit_q, atol=1e-12, equal_nan=True
    )

    # Layer + baseline profile renders cleanly across conv1/conv2 and zero/resample
    prof_fig = layer_baseline_profile_figure(df, metric="paired_control", space="logit")
    assert prof_fig is not None
    svg = figure_bytes(prof_fig, fmt="svg", close=True).decode("utf-8")
    assert "<svg" in svg

    # Mixed ranking_stability + ablation report formats n_units cleanly (no 'nan' or '.0')
    from medcnn.reporting import render_markdown_report
    md = render_markdown_report(comp)
    html_out = render_html_report(comp)
    assert "(nan)" not in md and "(nan)" not in html_out
    assert "(4.0)" not in md and "(4.0)" not in html_out
    assert "image_id (4)" in md and "image_id (4)" in html_out
    assert "n/a (n/a)" in md and "n/a (n/a)" in html_out


def test_legacy_archive_compatibility_vector_figures_and_xss_escaping(report_archives):
    tmp = report_archives["tmp"]
    saved = report_archives["saved"]

    # 1. Legacy v0.1.0-beta archive compared with modern archive
    legacy_dir = _make_legacy_v010_archive(tmp / "legacy_ws")
    comp = build_comparison([legacy_dir, saved["ablation_zero"]])
    assert comp["compatibility_summary"]["legacy_archives_present"] is True
    prob_fig = forest_plot_figure(comp["table"], metric="paired_control", space="prob")
    assert prob_fig is not None
    try:
        svg_b = figure_bytes(prob_fig, fmt="svg")
        pdf_b = figure_bytes(prob_fig, fmt="pdf")
        png_b = figure_bytes(prob_fig, fmt="png", dpi=300)
        assert b"<svg" in svg_b
        assert pdf_b.startswith(b"%PDF-")
        assert png_b.startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        plt.close(prob_fig)

    # 2. Ranking-stability-only returns None from forest plot without crashing
    stab_comp = build_comparison([saved["ranking_stability"]])
    assert forest_plot_figure(stab_comp["table"], space="logit") is None
    assert forest_plot_figure(stab_comp["table"], space="prob") is None

    # 3. HTML XSS escaping check
    xss_dir = _make_legacy_v010_archive(
        tmp / "xss_ws",
        model_name='<script>alert("xss")</script>',
        layer='conv<img src=x onerror=1>',
    )
    xss_comp = build_comparison([xss_dir])
    html_text = render_html_report(xss_comp, title='<script>bad()</script>')
    assert "<script>" not in html_text
    assert "&lt;script&gt;" in html_text
    assert METHODOLOGICAL_DISCLAIMER in html_text


def test_cli_report_runs_and_sweep_dir_plus_errors(report_archives, capsys):
    tmp = report_archives["tmp"]
    saved = report_archives["saved"]

    # 1. `medcnn-run report --runs ...`
    bundle_dir = tmp / "bundle_runs"
    rc = cli_main([
        "report",
        "--runs", str(saved["ablation_zero"]), str(saved["ablation_resample"]),
        "--out-dir", str(bundle_dir),
        "--title", "Ablation Baseline Comparison",
        "--formats", "md", "html",
        "--figure-formats", "svg", "pdf", "png",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["n_runs"] == 2
    assert Path(payload["report_md"]).is_file()
    assert Path(payload["report_html"]).is_file()
    assert Path(payload["comparison_csv"]).is_file()
    assert any(p.endswith(".svg") for p in payload["figures"])
    assert any(p.endswith(".pdf") for p in payload["figures"])
    assert any(p.endswith(".png") for p in payload["figures"])
    assert "<svg" in Path(payload["report_html"]).read_text(encoding="utf-8")

    # 2. `medcnn-run sweep` -> `medcnn-run report --sweep-dir ...`
    sweep_cfg = tmp / "sweep_for_report.json"
    sweep_cfg.write_text(json.dumps({
        "model_spec": str(report_archives["spec_path"]),
        "dataset": str(report_archives["manifest"]),
        "kind": "ablation",
        "layers": ["conv1", "conv2"],
        "baseline_modes": ["zero"],
        "target_class": "pos",
        "sample_size": 4,
        "repeats": 1,
        "reference_size": 6,
        "seed": 7,
        "bootstrap_draws": 100,
    }), encoding="utf-8")
    sweep_root = tmp / "sweep_ws"
    rc = cli_main(["sweep", "--config", str(sweep_cfg), "--out-dir", str(sweep_root)])
    sweep_out = json.loads(capsys.readouterr().out)
    assert rc == 0

    sweep_report_dir = tmp / "bundle_sweep"
    rc = cli_main([
        "report", "--sweep-dir", sweep_out["sweep_dir"], "--out-dir", str(sweep_report_dir),
    ])
    sweep_rep_payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert sweep_rep_payload["n_runs"] == 2
    assert Path(sweep_rep_payload["report_html"]).is_file()

    # 3. Invalid / missing args return non-zero
    assert cli_main(["report"]) != 0
    assert cli_main(["report", "--runs", str(tmp / "does_not_exist")]) != 0


def test_saved_experiments_comparator_ui_renders_without_inference(report_archives, monkeypatch):
    ws = report_archives["ws"]
    monkeypatch.setenv("MEDCNN_WORKSPACE_DIR", str(ws.parent))
    # Point catalog_root directly to ws by using workspace_registry name
    reg_dir = report_archives["tmp"] / "ui_ws" / "workspace_registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    # Copy saved experiments into ui_ws/workspace_registry/experiments
    import shutil
    shutil.copytree(ws / "experiments", reg_dir / "experiments")
    monkeypatch.setenv("MEDCNN_WORKSPACE_DIR", str(report_archives["tmp"] / "ui_ws"))

    import medcnn.workbench_ui as workbench_ui

    def _forbid(*_a, **_kw):
        raise AssertionError("Comparator UI must not load models or run inference")

    monkeypatch.setattr(workbench_ui, "load_model", _forbid)
    monkeypatch.setattr(workbench_ui, "predict_image", _forbid)

    app = AppTest.from_string(
        "from medcnn.management_ui import render\nrender()\n",
        default_timeout=30,
    )
    app.run()
    assert not app.exception
    # Switch workspace view to Saved experiments
    ws_radio = next(r for r in app.radio if r.label == "Workspace view")
    ws_radio.set_value("Saved experiments").run()
    assert not app.exception
    # Switch Saved experiments view to Compare saved runs
    saved_radio = next(r for r in app.radio if r.label == "Saved experiments view")
    saved_radio.set_value("Compare saved runs").run()
    assert not app.exception
    assert any("Varying specification fields" in c.value for c in app.caption)
