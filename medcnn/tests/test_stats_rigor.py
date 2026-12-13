"""Tests for Step 2 statistical rigor, resample ablation, logits, and null probes."""

import csv
import json

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
from torch import nn

from medcnn.catalog import DatasetHandle, import_dataset, list_datasets, register_model
from medcnn.concepts import fit_concept
from medcnn.general_experiments import (adjust_experiment_pvalues,
                                        list_saved_experiments,
                                        load_saved_experiment,
                                        run_experiment, summarize, summary_png)
from medcnn.stats import (benjamini_hochberg, cluster_bootstrap_ci,
                          paired_cohens_dz, paired_sign_flip_pvalue)
from medcnn.workbench import FACTORIES, ModelSpec, load_model, read_spec, register_factory


def test_benjamini_hochberg_reference_ties_nans_and_adjust_helper():
    # Classic BH reference: p = [0.01, 0.04, 0.03, 0.005] -> sorted [0.005, 0.01, 0.03, 0.04]
    # raw m/rank * p = [0.02, 0.02, 0.04, 0.04] -> monotonic [0.02, 0.02, 0.04, 0.04]
    p = [0.01, 0.04, 0.03, 0.005]
    q = benjamini_hochberg(p)
    np.testing.assert_allclose(q, [0.02, 0.04, 0.04, 0.02], atol=1e-12)

    # Ties and NaN/None preservation
    q_mixed = benjamini_hochberg([0.02, None, 0.02, float("nan"), 0.5])
    assert np.isnan(q_mixed[1]) and np.isnan(q_mixed[3])
    # m = 3 valid: sorted [0.02, 0.02, 0.5] -> [0.06, 0.03, 0.5] -> monotonic [0.03, 0.03, 0.5]
    np.testing.assert_allclose(q_mixed[[0, 2, 4]], [0.03, 0.03, 0.5], atol=1e-12)

    # Monotonicity and [0, 1] clamping
    rng = np.random.default_rng(123)
    rand_p = rng.uniform(0.0, 1.0, size=25)
    rand_q = benjamini_hochberg(rand_p)
    order = np.argsort(rand_p)
    assert np.all(np.diff(rand_q[order]) >= -1e-12)
    assert np.all((rand_q >= 0.0) & (rand_q <= 1.0))

    assert len(benjamini_hochberg([])) == 0
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        benjamini_hochberg([0.1, 1.2])

    # adjust_experiment_pvalues attaches fdr_q_value without mutating inputs
    summaries = [
        {"layer": "l1", "paired_control_p_value": 0.005},
        {"layer": "l2", "paired_control_p_value": None},
        {"layer": "l3", "paired_control_p_value": 0.04},
    ]
    adjusted = adjust_experiment_pvalues(summaries)
    assert "fdr_q_value" not in summaries[0]
    assert adjusted[0]["fdr_q_value"] == pytest.approx(0.01)
    assert adjusted[1]["fdr_q_value"] is None
    assert adjusted[2]["fdr_q_value"] == pytest.approx(0.04)


def test_paired_sign_flip_pvalue_and_cohens_dz():
    # Exact enumeration for n=5 all-positive diffs -> only 2 of 32 sign flips match |mean|
    p_exact = paired_sign_flip_pvalue([1.0, 2.0, 3.0, 4.0, 5.0])
    assert p_exact == pytest.approx(2.0 / 32.0)

    # Zero mean -> p = 1.0
    assert paired_sign_flip_pvalue([0.0, 0.0, 0.0]) == 1.0
    assert paired_sign_flip_pvalue([]) is None

    # Monte Carlo (n > 12) is deterministic and small for a strong signal
    strong = np.full(20, 0.5)
    p1 = paired_sign_flip_pvalue(strong, n_permutations=1000, seed=7)
    p2 = paired_sign_flip_pvalue(strong, n_permutations=1000, seed=7)
    assert p1 == p2 and p1 < 0.01

    # Cohen's d_z: mean / sd(ddof=1), None for n < 2 or zero variance
    diffs = np.array([1.0, 2.0, 3.0, 4.0])
    assert paired_cohens_dz(diffs) == pytest.approx(diffs.mean() / diffs.std(ddof=1))
    assert paired_cohens_dz([1.0]) is None
    assert paired_cohens_dz([2.0, 2.0, 2.0]) is None

    # Float32 rounding-noise guard (~2e-6 skewed residuals must not look significant)
    fp32_noise = np.array([-1.9e-6, -1.2e-6, -0.8e-6, -0.5e-6, -1.5e-6, 0.2e-6, -1.1e-6, -0.9e-6])
    assert paired_sign_flip_pvalue(fp32_noise) == 1.0
    assert paired_cohens_dz(fp32_noise) is None
    # Explicit zero_tol=0.0 restores strict zero behavior when requested
    assert paired_sign_flip_pvalue(fp32_noise, zero_tol=0.0) < 0.05
    assert paired_cohens_dz(fp32_noise, zero_tol=0.0) is not None


def test_cluster_bootstrap_and_group_id_summarize(tmp_path):
    # Direct cluster_bootstrap_ci
    values = [1.0, 1.0, 3.0, 3.0, 5.0, 5.0]
    clusters = ["p1", "p1", "p2", "p2", "p3", "p3"]
    c1 = cluster_bootstrap_ci(values, cluster_ids=clusters, seed=9, draws=200)
    c2 = cluster_bootstrap_ci(values, cluster_ids=clusters, seed=9, draws=200)
    assert c1 == c2 and c1[0] >= 1.0 and c1[1] <= 5.0

    # summarize() switches to bootstrap_unit="group_id" when groups span multiple images
    rows = pd.DataFrame([
        {"trial": 0, "image_id": f"img_{g}_{i}", "group_id": f"patient_{g}",
         "effect": 0.1 * (g + 1), "random_effect": 0.0, "control_effect": 0.0,
         "logit_effect": 0.5 * (g + 1), "random_logit_effect": 0.0}
        for g in range(4) for i in range(3)
    ])
    clustered = summarize(rows, seed=5, bootstrap_draws=200)
    assert clustered["bootstrap_unit"] == "group_id"
    assert clustered["n_units"] == 4
    assert clustered["unique_test_images"] == 12
    assert clustered["effect_cohens_dz"] is not None
    assert clustered["paired_control_p_value"] is not None
    assert clustered["mean_logit_effect"] == pytest.approx(1.25)

    # Without group_id (or empty group_id), falls back to image_id
    unclustered = summarize(rows.assign(group_id=""), seed=5, bootstrap_draws=200)
    assert unclustered["bootstrap_unit"] == "image_id"
    assert unclustered["n_units"] == 12


class _SpatialSaturatedCNN(nn.Module):
    """2-class CNN with spatial sensitivity and optional high-gain logit saturation."""

    def __init__(self, classes=2, gain=1.0):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            for c in range(3):
                self.conv.weight[c, c, 1, 1] = 1.0
            self.conv.weight[3, 0, 0, 0] = 1.0
        self.head = nn.Linear(4, classes)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
            self.head.weight[1, 0] = 4.0 * gain
            self.head.weight[1, 1] = 2.0 * gain
            self.head.bias[1] = 8.0 * gain if gain > 1.0 else 0.0

    def forward(self, x):
        h = self.conv(x)
        return self.head(h.mean((2, 3)))


def _make_grouped_dataset(tmp_path, root):
    images = tmp_path / "grouped_imgs"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    # 4 patients in train, 2 in val, 3 in test (2 images per patient -> clustered!)
    plan = [("train", 4, 10), ("val", 2, 70), ("test", 3, 130)]
    for split, n_groups, base in plan:
        for g in range(n_groups):
            for img_i in range(2):
                label = "pos" if (g + img_i) % 2 == 1 else "neg"
                val = base + g * 15 + img_i * 7 + (20 if label == "pos" else 0)
                arr = np.full((16, 16, 3), val, dtype=np.uint8)
                arr[0:4, 0:4, 0] = min(255, val + 40)
                name = f"{split}_g{g}_{img_i}.png"
                Image.fromarray(arr).save(images / name)
                rows.append({"image": name, "label": label, "split": split,
                             "patient": f"{split}_p{g}"})
    csv_path = tmp_path / "grouped.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "label", "split", "patient"])
        writer.writeheader()
        writer.writerows(rows)
    manifest = import_dataset("Grouped Study", "csv", csv_path, root=root,
                              image_root=images, split_column="split",
                              group_column="patient", split_mode="existing")
    entry = next(e for e in list_datasets(root) if e["path"] == manifest)
    return DatasetHandle(entry)


def test_resample_ablation_group_propagation_and_saturated_logits(tmp_path):
    if "spatial_sat_cnn" not in FACTORIES:
        register_factory("spatial_sat_cnn", lambda classes: _SpatialSaturatedCNN(classes, gain=1.0))
    if "high_gain_sat_cnn" not in FACTORIES:
        register_factory("high_gain_sat_cnn", lambda classes: _SpatialSaturatedCNN(classes, gain=2.0))

    root = tmp_path / "registry"
    dataset = _make_grouped_dataset(tmp_path, root)

    # 1. Resample ablation: deterministic, train-only donor, group_id clustering, distinct from zero
    w1 = tmp_path / "spatial.pt"
    torch.save(_SpatialSaturatedCNN(2, gain=1.0).state_dict(), w1)
    spec_path = register_model("Spatial CNN", "spatial_sat_cnn", w1,
                               ["neg", "pos"], (16, 16), mean=(0, 0, 0), std=(1, 1, 1), root=root)
    spec = read_spec(spec_path)
    model = load_model(spec)

    raw_res1, rep_res1, cfg_res1 = run_experiment(
        model, spec, dataset, "conv", target_class=1, kind="ablation",
        sample_size=6, repeats=1, seed=11, reference_size=6,
        channel_count=1, method="resample", bootstrap_draws=200, cache_dir=None,
    )
    raw_res2, rep_res2, cfg_res2 = run_experiment(
        model, spec, dataset, "conv", target_class=1, kind="ablation",
        sample_size=6, repeats=1, seed=11, reference_size=6,
        channel_count=1, method="resample", bootstrap_draws=200, cache_dir=None,
    )
    pd.testing.assert_frame_equal(raw_res1, raw_res2)
    assert rep_res1 == rep_res2 and cfg_res1 == cfg_res2
    assert cfg_res1["method"] == "resample" and cfg_res1["baseline_mode"] == "resample"
    # Resample donors come strictly from training reference IDs
    assert raw_res1["donor_id"].isin(cfg_res1["reference_ids"]).all()
    assert set(raw_res1["donor_id"]).isdisjoint(set(raw_res1["image_id"]))
    # Group-level bootstrap active (3 patients across 6 test images)
    assert rep_res1["bootstrap_unit"] == "group_id"
    assert rep_res1["n_units"] == 3 and rep_res1["unique_test_images"] == 6

    raw_zero, _, _ = run_experiment(
        model, spec, dataset, "conv", target_class=1, kind="ablation",
        sample_size=6, repeats=1, seed=11, reference_size=6,
        channel_count=1, method="zero", bootstrap_draws=200, cache_dir=None,
    )
    assert not np.allclose(raw_res1["intervened"], raw_zero["intervened"])

    # 2. Saturated-probability model: probability delta ~0, logit delta clearly nonzero
    w2 = tmp_path / "sat.pt"
    torch.save(_SpatialSaturatedCNN(2, gain=2.0).state_dict(), w2)
    sat_spec_path = register_model("Saturated CNN", "high_gain_sat_cnn", w2,
                                   ["neg", "pos"], (16, 16), mean=(0, 0, 0), std=(1, 1, 1), root=root)
    sat_spec = read_spec(sat_spec_path)
    sat_model = load_model(sat_spec)
    raw_sat, rep_sat, _ = run_experiment(
        sat_model, sat_spec, dataset, "conv", target_class=1, kind="ablation",
        sample_size=6, repeats=1, seed=11, reference_size=6,
        channel_count=1, method="zero", bootstrap_draws=200, cache_dir=None,
    )
    assert float(raw_sat["effect"].abs().max()) < 1e-3
    assert float(raw_sat["logit_effect"].abs().mean()) > 1.0
    assert abs(rep_sat["mean_logit_effect"]) > 1.0


def test_fit_concept_null_label_permutation_control(tmp_path):
    class _LinearConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, 1, bias=False)
            with torch.no_grad():
                self.conv.weight.zero_()
                for i in range(3):
                    self.conv.weight[i, i, 0, 0] = 1.0
            self.head = nn.Linear(3, 2)

        def forward(self, x):
            return self.head(self.conv(x).mean((2, 3)))

    model = _LinearConv().eval()
    spec = ModelSpec("NullProbe", "resnet18", tmp_path / "unused.pt", ("a", "b"), (8, 8))

    # Separable synthetic concept -> accuracy 1.0, clearly above null mean
    fit_pos = [(f"fp{i}", torch.full((3, 8, 8), 0.85 + 0.01 * i)) for i in range(6)]
    fit_neg = [(f"fn{i}", torch.full((3, 8, 8), 0.10 + 0.01 * i)) for i in range(6)]
    eval_pos = [(f"ep{i}", torch.full((3, 8, 8), 0.75 + 0.01 * i)) for i in range(4)]
    eval_neg = [(f"en{i}", torch.full((3, 8, 8), 0.22 + 0.01 * i)) for i in range(4)]
    sep = fit_concept(model, spec, "conv", fit_pos, fit_neg, eval_pos, eval_neg,
                      null_permutations=20, seed=42)
    sep2 = fit_concept(model, spec, "conv", fit_pos, fit_neg, eval_pos, eval_neg,
                       null_permutations=20, seed=42)
    assert sep["null_eval_accuracy_mean"] == sep2["null_eval_accuracy_mean"]
    assert sep["evaluation_accuracy"] == 1.0
    assert sep["decodability_above_null"] > 0.25
    assert sep["null_eval_auc_mean"] is not None

    # Random/uncorrelated concept -> near chance, low decodability above null
    rng = np.random.default_rng(77)
    def _noise(prefix, n):
        return [(f"{prefix}{i}", torch.from_numpy(rng.normal(size=(3, 8, 8)).astype(np.float32)))
                for i in range(n)]
    rand_res = fit_concept(model, spec, "conv", _noise("rfp", 6), _noise("rfn", 6),
                           _noise("rep", 5), _noise("ren", 5), null_permutations=20, seed=42)
    assert 0.0 <= rand_res["null_eval_accuracy_mean"] <= 1.0
    assert abs(rand_res["decodability_above_null"]) < 0.35


def test_v010_legacy_saved_experiment_still_loads_cleanly(tmp_path):
    """A v0.1.0-beta saved experiment without Step 2 additive fields must still open."""
    run_dir = tmp_path / "workspace_registry" / "experiments" / "legacy010beta"
    run_dir.mkdir(parents=True)
    legacy_summary = {
        "mean_effect": -0.05,
        "mean_absolute_effect": 0.05,
        "effect_ci_low": -0.08,
        "effect_ci_high": -0.02,
        "mean_random_effect": -0.01,
        "mean_paired_control_difference": -0.04,
        "control_difference_ci_low": -0.07,
        "control_difference_ci_high": -0.01,
        "mean_baseline_control_error": 0.0,
        "between_image_sd": 0.02,
        "between_trial_sd": 0.01,
        "image_sign_consistency": 1.0,
        "trial_sign_consistency": 1.0,
        "unique_test_images": 4,
        "trials": 2,
        "evidence_label": "exploratory",
    }
    legacy_config = {
        "model": "Legacy ResNet",
        "dataset": "builtin:pneumoniamnist",
        "layer": "backbone.layer3",
        "kind": "ablation",
        "target_class": "pneumonia",
        "method": "zero",
    }
    legacy_per_image = pd.DataFrame([
        {"trial": 0, "image_id": "test:0", "label": "pneumonia",
         "baseline": 0.8, "intervened": 0.75, "random_control": 0.79,
         "baseline_control": 0.8, "effect": -0.05, "random_effect": -0.01,
         "control_effect": 0.0, "donor_id": "", "random_donor_id": "",
         "channels": "[0]", "random_channels": "[1]"}
    ])
    (run_dir / "config.json").write_text(json.dumps(legacy_config), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(legacy_summary), encoding="utf-8")
    legacy_per_image.to_csv(run_dir / "per_image.csv", index=False)
    (run_dir / "comparison.png").write_bytes(summary_png(legacy_summary))

    entries = list_saved_experiments(tmp_path / "workspace_registry")
    assert len(entries) == 1 and entries[0]["ready"] is True
    loaded = load_saved_experiment(run_dir)
    assert loaded["summary"]["mean_effect"] == pytest.approx(-0.05)
    assert len(loaded["per_image"]) == 1
