"""Tests for Step 4 CPU batching equivalence, rerun optimizations, extracted helpers, and diagnostics."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from medcnn.catalog import (DatasetHandle, catalog_root, import_dataset,
                            list_datasets, register_model)
from medcnn.feature_discovery import (activation_overlay_figure,
                                      estimate_training_mean)
from medcnn.general_experiments import run_experiment
from medcnn.interactions import manual_channel_ablation
from medcnn.utils import workspace_path
from medcnn.workbench import (FACTORIES, load_local_factories, load_model,
                              local_factory_errors, preprocess, read_spec,
                              register_factory)


class _EquivCNN(nn.Module):
    def __init__(self, classes=3):
        super().__init__()
        self.conv = nn.Conv2d(3, 5, 3, padding=1)
        self.head = nn.Linear(5, classes)

    def forward(self, x):
        return self.head(self.conv(x).relu().mean((2, 3)))


def _make_fixture(tmp_path):
    if "perf_equiv_cnn" not in FACTORIES:
        register_factory("perf_equiv_cnn", _EquivCNN)
    root = tmp_path / "registry"
    weights = tmp_path / "equiv.pt"
    torch.manual_seed(29)
    torch.save(_EquivCNN(3).state_dict(), weights)
    spec_path = register_model(
        "Equiv CNN", "perf_equiv_cnn", weights,
        ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root,
    )
    source = tmp_path / "images"
    for split, cnt, base in (("train", 4, 10), ("val", 2, 70), ("test", 3, 130)):
        for ci, lbl in enumerate(("a", "b", "c")):
            for i in range(cnt):
                val = base + ci * 20 + i * 2
                arr = np.full((24, 24, 3), val, dtype=np.uint8)
                arr[i % 24, (ci * 5 + i) % 24] = (255 - val, val, (val + 30) % 256)
                p = source / split / lbl / f"{i}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr).save(p)
    manifest = import_dataset("Equiv Data", "folder", source, root=root, split_mode="existing")
    entry = next(e for e in list_datasets(root) if e["path"] == manifest)
    spec = read_spec(spec_path)
    return load_model(spec), spec, DatasetHandle(entry), root, source


@pytest.mark.parametrize("kind,method", [
    ("ablation", "zero"),
    ("ablation", "training_mean"),
    ("ablation", "resample"),
    ("patching", "zero"),
    ("concept", "zero"),
])
def test_batched_vs_unbatched_numerical_equivalence(tmp_path, kind, method):
    model, spec, dataset, _, _ = _make_fixture(tmp_path)
    common = dict(
        kind=kind, sample_size=4 if kind == "patching" else 6, repeats=2, seed=42,
        reference_size=6, channel_count=2, channels=[0, 1] if kind == "patching" else None,
        method=method, alpha=0.5, bootstrap_draws=200, cache_dir=None,
    )
    raw1, rep1, cfg1 = run_experiment(model, spec, dataset, "conv", 1, batch_size=1, **common)
    rawb, repb, cfgb = run_experiment(model, spec, dataset, "conv", 1, batch_size=4, **common)

    assert cfg1 == cfgb
    assert raw1["image_id"].tolist() == rawb["image_id"].tolist()
    assert raw1["donor_id"].tolist() == rawb["donor_id"].tolist()
    assert raw1["random_donor_id"].tolist() == rawb["random_donor_id"].tolist()
    for col in ("baseline", "intervened", "random_control", "baseline_control",
                "effect", "random_effect", "control_effect",
                "baseline_logit", "intervened_logit", "logit_effect"):
        np.testing.assert_allclose(
            rawb[col].to_numpy(), raw1[col].to_numpy(), rtol=1e-5, atol=1e-5
        )
    assert repb["mean_effect"] == pytest.approx(rep1["mean_effect"], abs=1e-5)
    assert repb["mean_logit_effect"] == pytest.approx(rep1["mean_logit_effect"], abs=1e-5)
    assert not any(m._forward_hooks for m in model.modules())


def test_list_datasets_verify_files_fast_vs_strict(tmp_path):
    _, _, _, root, source = _make_fixture(tmp_path)
    fast = [e for e in list_datasets(root, verify_files=False) if e["managed"]]
    strict = [e for e in list_datasets(root, verify_files=True) if e["managed"]]
    assert fast[0]["ready"] is True and strict[0]["ready"] is True

    # Delete a source image -> verify_files=True detects it, verify_files=False stays fast
    (source / "test" / "a" / "0.png").unlink()
    fast_after = [e for e in list_datasets(root, verify_files=False) if e["managed"]]
    strict_after = [e for e in list_datasets(root, verify_files=True) if e["managed"]]
    assert fast_after[0]["ready"] is True
    assert strict_after[0]["ready"] is False


def test_extracted_scientific_helpers(tmp_path):
    model, spec, dataset, _, _ = _make_fixture(tmp_path)
    mean, ref_ids = estimate_training_mean(
        model, spec, "conv", dataset=dataset, max_samples=6, cache_dir=None
    )
    assert mean.shape == (5,) and len(ref_ids) == 6
    assert all(rid.startswith("train:") for rid in ref_ids)

    _, pil_img, _ = dataset.item("test", 0)
    tensor = preprocess(pil_img, spec)
    zero_res = manual_channel_ablation(model, spec, tensor, "conv", [0, 1], method="zero")
    mean_res = manual_channel_ablation(
        model, spec, tensor, "conv", [0, 1], method="training_mean", training_mean=mean
    )
    assert zero_res["baseline"].shape == (3,)
    assert zero_res["baseline_logits"].shape == (3,)
    np.testing.assert_allclose(zero_res["change"], zero_res["intervened"] - zero_res["baseline"])
    np.testing.assert_allclose(mean_res["baseline"], zero_res["baseline"])
    assert not any(m._forward_hooks for m in model.modules())

    act = torch.rand(5, 24, 24)
    fig = activation_overlay_figure(pil_img, act, channel=2, peak={"peak_x": 5, "peak_y": 7})
    assert fig is not None
    plt.close(fig)


def test_fault_tolerant_local_factory_loading(tmp_path, monkeypatch):
    bad_mod = tmp_path / "broken_local_factories_mod.py"
    bad_mod.write_text("def oops(:\n    pass\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("broken_local_factories_mod", None)

    ok = load_local_factories("broken_local_factories_mod")
    assert ok is False
    errors = [e for e in local_factory_errors() if e["module"] == "broken_local_factories_mod"]
    assert len(errors) == 1
    assert errors[0]["error_type"] == "SyntaxError"
    assert errors[0]["line"] == 1
    # Built-in factories remain intact and usable
    assert "resnet18" in FACTORIES
    # Clean up error registry entry
    bad_mod.write_text("# fixed\n", encoding="utf-8")
    assert load_local_factories("broken_local_factories_mod") is True
    assert not [e for e in local_factory_errors() if e["module"] == "broken_local_factories_mod"]


def test_actionable_diagnostics_for_mismatched_checkpoints_and_bad_models(tmp_path):
    root = tmp_path / "reg"

    # 1. Head num_classes shape mismatch
    w2 = tmp_path / "two_class.pt"
    torch.save(_EquivCNN(2).state_dict(), w2)
    with pytest.raises(ValueError, match="Shape mismatch.*class_names"):
        register_model("Wrong Head", "perf_equiv_cnn", w2,
                       ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)

    # 2. Key mismatch (wrong architecture checkpoint)
    wrong_keys = tmp_path / "wrong_keys.pt"
    torch.save({"other_layer.weight": torch.zeros(3, 3)}, wrong_keys)
    with pytest.raises(ValueError, match="Missing keys.*Unexpected keys"):
        register_model("Wrong Keys", "perf_equiv_cnn", wrong_keys,
                       ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)

    # 3. Wrong output rank (3D output instead of 2D N,C)
    class _BadRankModel(nn.Module):
        def __init__(self, classes=2):
            super().__init__()
            self.conv = nn.Conv2d(3, classes, 1)

        def forward(self, x):
            return self.conv(x).mean(dim=3)  # (N, C, H) -> 3D!

    if "bad_rank_test" not in FACTORIES:
        register_factory("bad_rank_test", _BadRankModel)
    w_rank = tmp_path / "bad_rank.pt"
    torch.save(_BadRankModel(2).state_dict(), w_rank)
    with pytest.raises(ValueError, match="Expected 2D"):
        register_model("Bad Rank", "bad_rank_test", w_rank,
                       ["a", "b"], (16, 16), mean=(0, 0, 0), std=(1, 1, 1), root=root)

    # 4. Zero 4D spatial feature-map layers (pure MLP)
    class _No4DModel(nn.Module):
        def __init__(self, classes=2):
            super().__init__()
            self.fc = nn.Linear(3 * 16 * 16, classes)

        def forward(self, x):
            return self.fc(x.flatten(1))

    if "no_4d_test" not in FACTORIES:
        register_factory("no_4d_test", _No4DModel)
    w_no4d = tmp_path / "no_4d.pt"
    torch.save(_No4DModel(2).state_dict(), w_no4d)
    with pytest.raises(ValueError, match="zero 4D"):
        register_model("No 4D", "no_4d_test", w_no4d,
                       ["a", "b"], (16, 16), mean=(0, 0, 0), std=(1, 1, 1), root=root)


def test_workspace_dir_env_override(tmp_path, monkeypatch):
    monkeypatch.delenv("MEDCNN_WORKSPACE_DIR", raising=False)
    assert workspace_path("workspace_registry") == Path("workspace_registry")

    custom = tmp_path / "custom_ws"
    monkeypatch.setenv("MEDCNN_WORKSPACE_DIR", str(custom))
    assert workspace_path("workspace_registry") == custom.resolve() / "workspace_registry"
    resolved_root = catalog_root()
    assert resolved_root == custom.resolve() / "workspace_registry"
    assert (resolved_root / "models").is_dir()


def test_workspace_dir_override_end_to_end(tmp_path, monkeypatch, capsys):
    import json
    from medcnn.cli import main as cli_main
    from medcnn.general_experiments import (list_saved_experiments,
                                            run_ranking_stability,
                                            save_experiment,
                                            save_ranking_stability)

    if "perf_equiv_cnn" not in FACTORIES:
        register_factory("perf_equiv_cnn", _EquivCNN)

    work_cwd = tmp_path / "cwd"
    work_cwd.mkdir()
    ws_dir = tmp_path / "override_ws"
    monkeypatch.chdir(work_cwd)
    monkeypatch.setenv("MEDCNN_WORKSPACE_DIR", str(ws_dir))

    weights = tmp_path / "w.pt"
    torch.manual_seed(5)
    torch.save(_EquivCNN(3).state_dict(), weights)
    spec_path = register_model(
        "WS Model", "perf_equiv_cnn", weights,
        ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1),
    )
    assert ws_dir.resolve() in spec_path.parents

    source = tmp_path / "ws_imgs"
    for split, cnt, base in (("train", 3, 10), ("val", 2, 70), ("test", 2, 130)):
        for ci, lbl in enumerate(("a", "b", "c")):
            for i in range(cnt):
                p = source / split / lbl / f"{i}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((24, 24, 3), base + ci * 20 + i, dtype=np.uint8)).save(p)
    manifest = import_dataset("WS Data", "folder", source, split_mode="existing")
    assert ws_dir.resolve() in manifest.parents

    entry = next(e for e in list_datasets() if e["path"] == manifest)
    spec = read_spec(spec_path)
    model = load_model(spec)
    dataset = DatasetHandle(entry)

    raw, rep, cfg = run_experiment(
        model, spec, dataset, "conv", 1, kind="ablation",
        sample_size=4, repeats=1, seed=7, reference_size=4,
        bootstrap_draws=100, cache_dir=None,
    )
    saved_exp = save_experiment(raw, rep, cfg)
    assert ws_dir.resolve() in saved_exp.parents

    draws_df, ch_df, stab_cfg = run_ranking_stability(
        model, spec, dataset, "conv", 1, k=2, draws=2, seed=7,
        reference_size=4, cache_dir=None,
    )
    saved_stab = save_ranking_stability(draws_df, ch_df, stab_cfg)
    assert ws_dir.resolve() in saved_stab.parents

    # CLI without --out-dir or registry_root also uses MEDCNN_WORKSPACE_DIR
    cli_cfg = tmp_path / "ws_cli.json"
    cli_cfg.write_text(json.dumps({
        "model_id": "WS Model",
        "dataset_id": "WS Data",
        "kind": "ablation",
        "layer": "conv",
        "target_class": "b",
        "sample_size": 4,
        "repeats": 1,
        "seed": 9,
        "reference_size": 4,
        "bootstrap_draws": 100,
        "cache_dir": None,
    }), encoding="utf-8")
    rc = cli_main(["experiment", "--config", str(cli_cfg)])
    assert rc == 0
    cli_saved = Path(json.loads(capsys.readouterr().out)["saved_dir"])
    assert ws_dir.resolve() in cli_saved.parents

    assert len(list_saved_experiments()) == 3
    assert not (work_cwd / "workspace_registry").exists()


def test_feature_discovery_deleted_source_image_shows_clean_error(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    if "perf_equiv_cnn" not in FACTORIES:
        register_factory("perf_equiv_cnn", _EquivCNN)

    root = tmp_path / "workspace_registry"
    weights = tmp_path / "del.pt"
    torch.save(_EquivCNN(3).state_dict(), weights)
    register_model("Del Model", "perf_equiv_cnn", weights,
                   ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)
    source = tmp_path / "del_imgs"
    for split, cnt, base in (("train", 3, 10), ("val", 2, 70), ("test", 3, 130)):
        for ci, lbl in enumerate(("a", "b", "c")):
            for i in range(cnt):
                p = source / split / lbl / f"{i}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((24, 24, 3), base + ci * 20 + i, dtype=np.uint8)).save(p)
    import_dataset("Del Data", "folder", source, root=root, split_mode="existing")

    # Delete a non-zero-index test image so validate_pair() passes, then open Feature Discovery
    (source / "test" / "c" / "2.png").unlink()

    monkeypatch.chdir(tmp_path)
    script = Path(__file__).resolve().parents[2] / "app.py"
    app = AppTest.from_file(script, default_timeout=120).run()
    assert not app.exception
    next(w for w in app.sidebar.radio if w.label == "Analysis").set_value("Feature Discovery").run()
    assert not app.exception
    assert any("Could not read paired test images" in e.value for e in app.error)


def test_batched_control_restoration_assertion_catches_corruption(tmp_path, monkeypatch):
    import medcnn.general_experiments as ge

    model, spec, dataset, _, _ = _make_fixture(tmp_path)

    # Corrupt _patch_batch on the 3rd call (own-map same-image control) -> must raise AssertionError
    orig_patch_batch = ge._patch_batch
    patch_calls = {"n": 0}
    def _corrupt_patch_control(*args, **kwargs):
        patch_calls["n"] += 1
        probs, lgs = orig_patch_batch(*args, **kwargs)
        if patch_calls["n"] == 3:
            probs = [min(1.0, p + 0.25) if p < 0.7 else max(0.0, p - 0.25) for p in probs]
        return probs, lgs

    monkeypatch.setattr(ge, "_patch_batch", _corrupt_patch_control)
    with pytest.raises(AssertionError, match="same-image patch control"):
        run_experiment(model, spec, dataset, "conv", 1, kind="patching",
                       sample_size=4, repeats=1, seed=42, channels=[0],
                       bootstrap_draws=100, cache_dir=None, batch_size=4)
    monkeypatch.setattr(ge, "_patch_batch", orig_patch_batch)

    # Corrupt _concept_shift_batch on zero-shift call (scale == 0.0) -> must raise AssertionError
    orig_concept_batch = ge._concept_shift_batch
    def _corrupt_concept_control(*args, **kwargs):
        probs, lgs = orig_concept_batch(*args, **kwargs)
        scale = args[5] if len(args) > 5 else kwargs.get("scale")
        if scale == 0.0:
            probs = [min(1.0, p + 0.25) if p < 0.7 else max(0.0, p - 0.25) for p in probs]
        return probs, lgs

    monkeypatch.setattr(ge, "_concept_shift_batch", _corrupt_concept_control)
    with pytest.raises(AssertionError, match="zero-shift concept control"):
        run_experiment(model, spec, dataset, "conv", 1, kind="concept",
                       sample_size=4, repeats=1, seed=42, reference_size=4,
                       bootstrap_draws=100, cache_dir=None, batch_size=4)


def test_concurrent_edit_map_on_same_model_instance():
    from concurrent.futures import ThreadPoolExecutor
    from medcnn.workbench import edit_map

    class _SimpleScale(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 2, 1, bias=False)
            with torch.no_grad():
                self.conv.weight.zero_()
                self.conv.weight[0, 0, 0, 0] = 1.0
                self.conv.weight[1, 1, 0, 0] = 1.0

        def forward(self, x):
            return self.conv(x).mean((2, 3))

    shared_model = _SimpleScale().eval()
    x = torch.ones(1, 3, 4, 4)
    base = shared_model(x).clone()

    def _run(scale):
        for _ in range(5):
            with edit_map(shared_model.conv, lambda out, s=scale: out.mul_(s), model=shared_model):
                out = shared_model(x)
                torch.testing.assert_close(out, base * scale, rtol=1e-5, atol=1e-5)
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(_run, [2.0, 3.0, 4.0, 5.0]))
    assert not shared_model.conv._forward_hooks
    torch.testing.assert_close(shared_model(x), base, rtol=0, atol=0)
