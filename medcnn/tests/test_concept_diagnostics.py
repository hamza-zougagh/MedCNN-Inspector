"""Tests for Phase 3 concept diagnostics: stability, leak-free C tuning, and orthogonalization."""

import json

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
from torch import nn

from medcnn.catalog import DatasetHandle, import_dataset, register_model
from medcnn.cli import main as cli_main
from medcnn.concepts import (
    concept_direction_stability,
    concept_intervention,
    fit_class_direction_reference,
    fit_concept,
    orthogonalize_direction,
)
from medcnn.general_experiments import run_experiment
from medcnn.provenance import config_fingerprint
from medcnn.workbench import FACTORIES, ModelSpec, load_model, preprocess, read_spec


class _SubspaceCNN(nn.Module):
    """4-channel CNN where ch 0-1 encode class and ch 2-3 encode an orthogonal concept."""

    def __init__(self, num_classes=2, input_channels=3):
        super().__init__()
        self.feat = nn.Conv2d(input_channels, 4, kernel_size=1, bias=False)
        with torch.no_grad():
            self.feat.weight.zero_()
            # ch 0 & 1 read red channel; ch 2 & 3 read blue channel
            self.feat.weight[0, 0, 0, 0] = 1.0
            self.feat.weight[1, 0, 0, 0] = 0.5
            self.feat.weight[2, 2, 0, 0] = 1.0
            self.feat.weight[3, 2, 0, 0] = 0.5
        self.head = nn.Linear(4, num_classes)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
            # Class depends primarily on ch 0-1, plus a non-zero weight on ch 2-3
            # so orthogonal concept shifts produce a measurable logit/prob effect.
            self.head.weight[1, 0] = 2.0
            self.head.weight[1, 1] = 1.0
            self.head.weight[1, 2] = 0.8
            self.head.weight[1, 3] = 0.4

    def forward(self, x):
        h = self.feat(x)
        return self.head(h.mean(dim=(2, 3)))


def _make_subspace_dataset(tmp_path, ws):
    src = tmp_path / "subspace_imgs"
    rows = []
    idx = 0
    for split_i, (split, per_quad) in enumerate((("train", 3), ("val", 2), ("test", 2))):
        for cls_flag, cls_name in ((0, "neg"), (1, "pos")):
            for concept_flag in (0, 1):
                for k in range(per_quad):
                    # Red encodes class, Blue encodes orthogonal concept, Green adds unique jitter
                    r = (190 if cls_flag else 35) + k * 7 + split_i * 3
                    g = 20 + (idx * 17) % 180
                    b = (195 if concept_flag else 30) + k * 5 + split_i * 4
                    rel = f"{split}/{cls_name}/img_{idx}.png"
                    p = src / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (16, 16), (r % 256, g % 256, b % 256)).save(p)
                    rows.append({
                        "image": rel,
                        "label": cls_name,
                        "split": split,
                        "concept": concept_flag,
                    })
                    idx += 1
    meta = pd.DataFrame(rows)
    csv_path = tmp_path / "subspace.csv"
    meta[["image", "label", "split"]].to_csv(csv_path, index=False)
    manifest = import_dataset(
        "subspace_ds", "csv", csv_path, root=ws, image_root=src,
        image_column="image", label_column="label", split_column="split",
        split_mode="existing",
    )
    entry = json.loads(manifest.read_text(encoding="utf-8"))
    handle = DatasetHandle({
        "id": str(manifest.resolve()),
        "name": entry["name"],
        "classes": entry["classes"],
        "counts": entry["counts"],
        "ready": True,
        "managed": True,
        "path": manifest,
        "group_separated": entry["group_separated"],
    })
    return manifest, handle, meta, src


@pytest.fixture()
def concept_env(tmp_path, monkeypatch):
    monkeypatch.setitem(FACTORIES, "test_subspace_cnn", _SubspaceCNN)
    ws = tmp_path / "ws"
    model = _SubspaceCNN(num_classes=2, input_channels=3)
    ckpt = tmp_path / "subspace.pt"
    torch.save(model.state_dict(), ckpt)
    spec_path = register_model(
        "subspace_model",
        "test_subspace_cnn",
        ckpt,
        ("neg", "pos"),
        input_size=(16, 16),
        input_channels=3,
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        root=ws,
    )
    spec = read_spec(spec_path)
    loaded = load_model(spec)
    manifest, handle, meta, src = _make_subspace_dataset(tmp_path, ws)
    return {
        "tmp": tmp_path,
        "ws": ws,
        "spec_path": spec_path,
        "spec": spec,
        "model": loaded,
        "manifest": manifest,
        "handle": handle,
        "meta": meta,
        "src": src,
    }


def _items_from_meta(meta, src, spec, split, col, val):
    sub = meta[(meta["split"] == split) & (meta[col] == val)]
    out = []
    for row in sub.itertuples(index=False):
        with Image.open(src / row.image) as img:
            out.append((row.image, preprocess(img.convert("RGB"), spec)))
    return out


def test_collinearity_and_orthogonalized_projection_control(concept_env):
    model = concept_env["model"]
    spec = concept_env["spec"]
    handle = concept_env["handle"]
    meta = concept_env["meta"]
    src = concept_env["src"]

    # Reference class direction fitted on training split
    class_ref = fit_class_direction_reference(
        model, spec, handle, "feat", target_class=1, reference_size=12, seed=42
    )
    v_class = class_ref["direction"]

    # 1. Exact geometric collinearity & degeneracy handling
    deg = orthogonalize_direction(v_class, v_class)
    assert abs(deg["cosine_similarity"]) > 0.999
    assert deg["orthogonal_defined"] is False
    assert deg["orthogonal_direction"] is None

    # Collinear concept (concept labels == class labels)
    c_pos = _items_from_meta(meta, src, spec, "train", "label", "pos")
    c_neg = _items_from_meta(meta, src, spec, "train", "label", "neg")
    e_pos = _items_from_meta(meta, src, spec, "val", "label", "pos")
    e_neg = _items_from_meta(meta, src, spec, "val", "label", "neg")
    collinear_fit = fit_concept(
        model, spec, "feat", c_pos, c_neg, e_pos, e_neg,
        null_permutations=5, stability_resamples=6, seed=42,
    )
    col_orth = orthogonalize_direction(collinear_fit["direction"], v_class)
    assert col_orth["abs_cosine_similarity"] > 0.95
    assert col_orth["orthogonal_fraction"] < 0.35

    # Degenerate intervention when reference == direction returns None + note
    sample_img = e_pos[0][1]
    deg_int = concept_intervention(
        model, spec, sample_img, "feat", v_class, target_class=1,
        alpha=1.0, seed=42, reference_direction=v_class,
    )
    assert deg_int["orthogonal_defined"] is False
    assert deg_int["orthogonal_shift_prob"] is None
    assert deg_int["orthogonal_note"]

    # 2. Orthogonal concept (blue-channel subspace vs red-channel class subspace)
    o_pos = _items_from_meta(meta, src, spec, "train", "concept", 1)
    o_neg = _items_from_meta(meta, src, spec, "train", "concept", 0)
    oe_pos = _items_from_meta(meta, src, spec, "val", "concept", 1)
    oe_neg = _items_from_meta(meta, src, spec, "val", "concept", 0)
    orth_fit = fit_concept(
        model, spec, "feat", o_pos, o_neg, oe_pos, oe_neg,
        null_permutations=5, stability_resamples=6, seed=42,
    )
    geom = orthogonalize_direction(orth_fit["direction"], v_class)
    assert geom["abs_cosine_similarity"] < 0.25
    assert geom["orthogonal_defined"] is True
    assert abs(float(np.dot(geom["orthogonal_direction"], v_class))) < 1e-6

    orth_int = concept_intervention(
        model, spec, sample_img, "feat", orth_fit["direction"], target_class=1,
        alpha=1.0, seed=42, reference_direction=v_class,
    )
    assert orth_int["orthogonal_defined"] is True
    assert np.isfinite(orth_int["orthogonal_effect"])
    assert abs(orth_int["orthogonal_logit_effect"]) > 0.1


def test_direction_stability_separable_vs_noisy_and_tiny_samples():
    rng = np.random.default_rng(7)
    # Separable features -> high directional stability
    X_sep = np.vstack([
        rng.normal(loc=[3.0, 0.0, 0.0, 0.0], scale=0.3, size=(12, 4)),
        rng.normal(loc=[-3.0, 0.0, 0.0, 0.0], scale=0.3, size=(12, 4)),
    ])
    y_sep = np.r_[np.ones(12), np.zeros(12)]
    s1 = concept_direction_stability(X_sep, y_sep, resamples=10, seed=11)
    s2 = concept_direction_stability(X_sep, y_sep, resamples=10, seed=11)
    assert s1 == s2
    assert s1["stability_available"] is True
    assert s1["direction_stability_mean_cosine"] > 0.9

    # Noisy/random labels -> much lower directional stability
    X_noise = rng.normal(size=(24, 12))
    y_noise = np.r_[np.ones(12), np.zeros(12)]
    s_noise = concept_direction_stability(X_noise, y_noise, resamples=10, seed=11)
    assert s_noise["stability_available"] is True
    assert s_noise["direction_stability_mean_cosine"] < s1["direction_stability_mean_cosine"] - 0.2

    # Tiny sample size (n=2 per class) falls back gracefully without crashing
    X_tiny = np.array([[2.0, 0.1], [2.2, -0.1], [-2.0, 0.2], [-2.1, -0.2]])
    y_tiny = np.array([1, 1, 0, 0])
    s_tiny = concept_direction_stability(X_tiny, y_tiny, resamples=6, seed=3)
    assert s_tiny["stability_resamples"] <= 6
    assert s_tiny["stability_available"] in (True, False)


def test_leak_free_c_tuning_in_fit_concept_and_dataset_experiment(concept_env):
    model = concept_env["model"]
    spec = concept_env["spec"]
    meta = concept_env["meta"]
    src = concept_env["src"]
    handle = concept_env["handle"]

    c_pos = _items_from_meta(meta, src, spec, "train", "concept", 1)
    c_neg = _items_from_meta(meta, src, spec, "train", "concept", 0)
    e_pos = _items_from_meta(meta, src, spec, "val", "concept", 1)
    e_neg = _items_from_meta(meta, src, spec, "val", "concept", 0)

    grid = (0.01, 0.1, 1.0, 10.0)
    res_orig = fit_concept(
        model, spec, "feat", c_pos, c_neg, e_pos, e_neg,
        null_permutations=4, stability_resamples=6, tune_c=True, c_grid=grid, seed=17,
    )
    assert res_orig["c_tuned"] is True
    assert res_orig["selected_c"] in grid
    assert isinstance(res_orig["c_cv_scores"], dict)

    # Flipping eval labels MUST NOT alter selected_c or fitted direction (zero eval leakage!)
    res_flipped = fit_concept(
        model, spec, "feat", c_pos, c_neg, e_neg, e_pos,
        null_permutations=4, stability_resamples=6, tune_c=True, c_grid=grid, seed=17,
    )
    assert res_flipped["selected_c"] == res_orig["selected_c"]
    np.testing.assert_allclose(res_flipped["direction"], res_orig["direction"], atol=1e-12)

    # Dataset experiment with tune_c=True uses train->val only, never test labels
    raw_t, rep_t, cfg_t = run_experiment(
        model, spec, handle, "feat", target_class=1, kind="concept",
        sample_size=4, repeats=1, seed=21, reference_size=12,
        alpha=0.5, bootstrap_draws=100, tune_c=True, c_grid=grid, stability_resamples=6,
    )
    assert rep_t["c_tuned"] is True
    assert rep_t["selected_c"] in grid
    assert "c_validation_scores" in rep_t
    assert rep_t["stability_available"] is True
    assert rep_t["direction_stability_mean_cosine"] is not None
    assert cfg_t["tune_c"] is True


def test_concept_default_compatibility_and_cli_parity(concept_env, capsys):
    tmp = concept_env["tmp"]
    model = concept_env["model"]
    spec = concept_env["spec"]
    handle = concept_env["handle"]

    # Default tune_c=False omits tune_c from config.json to preserve v0.2.0 fingerprints
    _, rep_def, cfg_def = run_experiment(
        model, spec, handle, "feat", target_class=1, kind="concept",
        sample_size=4, repeats=1, seed=9, reference_size=12,
        alpha=0.5, bootstrap_draws=100,
    )
    assert "tune_c" not in cfg_def
    assert rep_def["c_tuned"] is False
    assert rep_def["selected_c"] == 1.0
    assert len(config_fingerprint(cfg_def)) == 16

    # Library vs CLI parity with tune_c=True and stability_resamples=8
    _, rep_lib, _ = run_experiment(
        model, spec, handle, "feat", target_class=1, kind="concept",
        sample_size=4, repeats=1, seed=9, reference_size=12,
        alpha=0.5, bootstrap_draws=100, tune_c=True, stability_resamples=8,
    )
    cli_cfg = tmp / "concept_tuned.json"
    cli_cfg.write_text(json.dumps({
        "model_spec": str(concept_env["spec_path"]),
        "dataset": str(concept_env["manifest"]),
        "kind": "concept",
        "layer": "feat",
        "target_class": "pos",
        "sample_size": 4,
        "repeats": 1,
        "reference_size": 12,
        "alpha": 0.5,
        "seed": 9,
        "bootstrap_draws": 100,
        "tune_c": True,
        "stability_resamples": 8,
    }), encoding="utf-8")

    rc = cli_main(["validate", "--config", str(cli_cfg)])
    val_payload = json.loads(capsys.readouterr().out)
    assert rc == 0 and val_payload["valid"] is True

    cli_out = tmp / "cli_concept_out"
    rc = cli_main(["experiment", "--config", str(cli_cfg), "--out-dir", str(cli_out)])
    exp_payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert exp_payload["summary"]["selected_c"] == rep_lib["selected_c"]
    assert exp_payload["summary"]["direction_stability_mean_cosine"] == pytest.approx(
        rep_lib["direction_stability_mean_cosine"], abs=1e-12
    )
    assert exp_payload["summary"]["mean_effect"] == pytest.approx(
        rep_lib["mean_effect"], abs=1e-12
    )
