"""Clean-CI end-to-end coverage for all 4 built-in backbones and reliability guards."""

from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from medcnn.catalog import DatasetHandle, import_dataset, list_datasets, register_model
from medcnn.concepts import concept_intervention, fit_concept
from medcnn.feature_discovery import (CACHE_SCHEMA_VERSION, _cache_path,
                                      checkpoint_threshold, extract_bank, pca_projection)
from medcnn.general_experiments import run_experiment
from medcnn.interactions import interaction_experiment
from medcnn.utils import save_json
from medcnn.workbench import (FACTORIES, ModelSpec, discover_layer_info, edit_map,
                              load_model, preprocess, read_spec)


def _make_synthetic_dataset(tmp_path, root, size=32):
    source = tmp_path / "synthetic_images"
    for split, count, base in (("train", 3, 10), ("val", 2, 70), ("test", 2, 130)):
        for cls_idx, label in enumerate(("a", "b", "c")):
            for idx in range(count):
                val = base + cls_idx * 25 + idx * 3
                arr = np.full((size, size, 3), val, dtype=np.uint8)
                arr[idx % size, (idx * 3) % size] = (255 - val, val, (val * 2) % 256)
                path = source / split / label / f"{idx}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr).save(path)
    manifest = import_dataset("Synthetic 3-class", "folder", source, root=root,
                              split_mode="existing")
    entry = next(row for row in list_datasets(root) if row["path"] == manifest)
    return DatasetHandle(entry)


def _pick_editable_conv_layer(model, sample):
    info = discover_layer_info(model, sample)
    for name, module in model.named_modules():
        if (isinstance(module, nn.Conv2d) and name in info
                and info[name]["editable"] and info[name]["shape"][1] >= 2):
            return name
    raise AssertionError("No editable Conv2d layer with >=2 channels discovered")


@pytest.mark.parametrize("architecture", ["resnet18", "densenet121", "efficientnet_b0", "vgg16"])
def test_builtin_backbones_e2e_without_trained_checkpoints(architecture, tmp_path):
    torch.manual_seed(17)
    root = tmp_path / "registry"
    dataset = _make_synthetic_dataset(tmp_path, root, size=32)

    weights = tmp_path / f"{architecture}.pt"
    torch.save(FACTORIES[architecture](3).state_dict(), weights)
    spec_path = register_model(
        f"CI {architecture}", architecture, weights,
        ["a", "b", "c"], (32, 32), mean=(0, 0, 0), std=(1, 1, 1), root=root,
    )
    spec = read_spec(spec_path)
    model = load_model(spec)
    sample = preprocess(dataset.item("test", 0)[1], spec)[None]
    layer_name = _pick_editable_conv_layer(model, sample)

    # 1. General dataset experiments: ablation, patching, concept
    for kind in ("ablation", "patching", "concept"):
        raw, report, config = run_experiment(
            model, spec, dataset, layer_name, target_class=1,
            kind=kind, sample_size=4, repeats=1, seed=7,
            reference_size=4, channel_count=1,
            channels=[0] if kind == "patching" else None,
            bootstrap_draws=100, cache_dir=None,
        )
        assert len(raw) == 4
        assert {"trial", "image_id", "baseline", "intervened", "random_control",
                "baseline_control", "effect", "random_effect", "control_effect"} <= set(raw.columns)
        assert np.isfinite(report["mean_effect"])
        assert np.isfinite(report["effect_ci_low"]) and np.isfinite(report["effect_ci_high"])
        assert np.allclose(raw["baseline_control"], raw["baseline"], atol=0, rtol=0)
        assert config["factory"] == architecture
        assert not any(m._forward_hooks for m in model.modules())

    # 2. Concept probe fitting & controlled direction intervention
    def _items(split, label, limit):
        out = []
        for idx in range(dataset.count(split)):
            image_id, img, lbl = dataset.item(split, idx)
            if lbl == label:
                out.append((image_id, preprocess(img, spec)))
                if len(out) == limit:
                    break
        return out

    fitted = fit_concept(
        model, spec, layer_name,
        _items("train", "a", 2), _items("train", "b", 2),
        _items("val", "a", 1), _items("val", "b", 1),
    )
    assert np.isfinite(fitted["evaluation_accuracy"])
    assert np.isfinite(fitted["evaluation_roc_auc"])
    probe_target = preprocess(dataset.item("test", 0)[1], spec)
    interv = concept_intervention(model, spec, probe_target, layer_name,
                                  fitted["direction"], target_class=1, alpha=0.5, seed=9)
    assert interv["zero_control"] == interv["baseline"]
    assert np.isfinite(interv["positive_shift"])

    # 3. Feature interaction experiment (closes vgg16/resnet18/densenet121 gap)
    table = interaction_experiment(model, spec, probe_target, layer_name,
                                   [0, 1], target_class=1, method="zero")
    assert len(table) == 1
    assert table.iloc[0]["nonadditivity"] == pytest.approx(
        table.iloc[0]["pair_effect"] - table.iloc[0]["first_effect"] - table.iloc[0]["second_effect"]
    )
    assert not any(m._forward_hooks for m in model.modules())


def test_atomic_save_json_preserves_existing_file_on_error(tmp_path):
    target = tmp_path / "state.json"
    save_json(target, {"ok": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": 1}

    # Attempting to serialize NaN (allow_nan=False) must fail without corrupting target or leaving temps
    with pytest.raises(ValueError):
        save_json(target, {"bad": float("nan")})
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": 1}
    assert list(tmp_path.glob("*.tmp")) == []


def test_extract_bank_versioned_cache_invalidation_and_atomic_rewrite(tmp_path):
    class _MiniCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 1, bias=False)
            self.head = nn.Linear(3, 2)

        def forward(self, x):
            return self.head(self.conv(x).mean((2, 3)))

    torch.manual_seed(3)
    model = _MiniCNN().eval()
    ckpt = tmp_path / "mini.pt"
    torch.save(model.state_dict(), ckpt)
    spec = ModelSpec("Mini", "resnet18", ckpt, ("a", "b"), (16, 16))
    items = [(f"img_{i}", torch.full((3, 16, 16), 0.1 * (i + 1))) for i in range(3)]
    cache_dir = tmp_path / "cache"

    bank = extract_bank(model, spec, "conv", items, cache_dir=cache_dir)
    cache_file = _cache_path(spec, "conv", items, cache_dir)
    assert cache_file.exists()
    assert list(cache_dir.glob("*.tmp.npz")) == []
    with np.load(cache_file, allow_pickle=False) as archive:
        assert int(archive["schema_version"].item()) == CACHE_SCHEMA_VERSION

    # Write a legacy/mismatched-schema .npz with bogus values -> must invalidate & recompute
    np.savez_compressed(cache_file, schema_version=np.asarray(CACHE_SCHEMA_VERSION + 99),
                        **{k: np.zeros_like(v) if v.dtype != object and not k.startswith("id") else v
                           for k, v in bank.items()})
    recomputed = extract_bank(model, spec, "conv", items, cache_dir=cache_dir)
    np.testing.assert_array_equal(recomputed["mean"], bank["mean"])
    with np.load(cache_file, allow_pickle=False) as archive:
        assert int(archive["schema_version"].item()) == CACHE_SCHEMA_VERSION

    # Corrupt cache file -> must also recover cleanly
    cache_file.write_bytes(b"not a valid npz")
    recovered = extract_bank(model, spec, "conv", items, cache_dir=cache_dir)
    np.testing.assert_array_equal(recovered["mean"], bank["mean"])


def test_pca_projection_guards_small_samples_and_one_channel():
    one_channel = {"mean": np.array([[1.0], [2.0], [3.0]], dtype=np.float32)}
    assert pca_projection(one_channel, n_components=2) is None

    one_sample = {"mean": np.array([[1.0, 2.0, 3.0]], dtype=np.float32)}
    assert pca_projection(one_sample, n_components=2) is None

    valid = {"mean": np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)}
    coords = pca_projection(valid, n_components=2)
    assert coords is not None and coords.shape == (3, 2)


def test_thread_safe_edit_map_concurrent_and_nested():
    class _TwoLayerCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(3, 2, 1, bias=False)
            self.c2 = nn.Conv2d(2, 2, 1, bias=False)
            with torch.no_grad():
                self.c1.weight.zero_()
                self.c1.weight[0, 0, 0, 0] = 1.0
                self.c1.weight[1, 1, 0, 0] = 1.0
                self.c2.weight.zero_()
                self.c2.weight[0, 0, 0, 0] = 1.0
                self.c2.weight[1, 1, 0, 0] = 1.0

        def forward(self, x):
            return self.c2(self.c1(x)).mean((2, 3))

    x = torch.ones(1, 3, 4, 4)

    def _worker(scale):
        model = _TwoLayerCNN().eval()
        base = model(x).clone()
        with edit_map(model.c1, lambda out: out.mul_(scale), model=model):
            with edit_map(model.c2, lambda out: out.mul_(2.0), model=model):
                edited = model(x)
                torch.testing.assert_close(edited, base * (scale * 2.0))
        assert not model.c1._forward_hooks and not model.c2._forward_hooks
        torch.testing.assert_close(model(x), base, rtol=0, atol=0)
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]))
    assert all(results)


def test_checkpoint_threshold_raises_on_corrupt_existing_file(tmp_path):
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"corrupted binary garbage")
    spec = ModelSpec("Corrupt", "resnet18", corrupt, ("a", "b"), (16, 16))
    with pytest.raises(ValueError, match="Could not read checkpoint"):
        checkpoint_threshold(spec)

    missing = tmp_path / "does_not_exist.pt"
    missing_spec = ModelSpec("Missing", "resnet18", missing, ("a", "b"), (16, 16))
    assert checkpoint_threshold(missing_spec) is None
