"""Comprehensive tests for dataset-level paired feature interactions (`kind='interaction'`)."""

import json

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
from torch import nn

from medcnn.catalog import DatasetHandle, import_dataset, register_model
from medcnn.cli import main as cli_main
from medcnn.general_experiments import (
    list_saved_experiments,
    load_saved_experiment,
    run_experiment,
    save_experiment,
    summarize_interactions,
    summary_png,
)
from medcnn.interactions import interaction_experiment
from medcnn.stats import benjamini_hochberg
from medcnn.workbench import FACTORIES, load_model, preprocess, read_spec


class _LinearAdditiveSaturatedCNN(nn.Module):
    """Logits are strictly additive in feat channels (0 and 1), with large magnitude to saturate softmax."""

    def __init__(self, num_classes=2, input_channels=3):
        super().__init__()
        self.feat = nn.Conv2d(input_channels, 4, kernel_size=1, bias=True)
        with torch.no_grad():
            self.feat.weight.zero_()
            self.feat.bias.zero_()
            # Make channels 0 and 1 positive with large scale, 2 and 3 small
            self.feat.weight[0, 0, 0, 0] = 4.0
            self.feat.bias[0] = 2.0
            self.feat.weight[1, 1, 0, 0] = 4.0
            self.feat.bias[1] = 2.0
            self.feat.weight[2, 2, 0, 0] = 0.5
            self.feat.weight[3, 0, 0, 0] = 0.3

    def forward(self, x):
        h = self.feat(x)  # 4D spatial map (N, 4, H, W), strictly linear downstream
        pooled = h.mean(dim=(2, 3))
        pos_logit = 1.5 * pooled[:, 0] + 1.5 * pooled[:, 1] + 0.1 * pooled[:, 2]
        neg_logit = torch.zeros_like(pos_logit)
        return torch.stack([neg_logit, pos_logit], dim=1)


class _NonlinearGatedCNN(nn.Module):
    """Channels 0 and 1 interact multiplicatively (true nonlinear logit interaction)."""

    def __init__(self, num_classes=2, input_channels=3):
        super().__init__()
        self.feat = nn.Conv2d(input_channels, 4, kernel_size=1, bias=True)
        with torch.no_grad():
            self.feat.weight.zero_()
            self.feat.bias.zero_()
            self.feat.weight[0, 0, 0, 0] = 1.5
            self.feat.bias[0] = 1.2
            self.feat.weight[1, 1, 0, 0] = 1.5
            self.feat.bias[1] = 1.2
            self.feat.weight[2, 2, 0, 0] = 0.4
            self.feat.bias[2] = 0.5
            self.feat.weight[3, 0, 0, 0] = 0.4
            self.feat.bias[3] = 0.5

    def forward(self, x):
        h = self.feat(x)
        pooled = h.mean(dim=(2, 3))
        # Strong multiplicative interaction between ch 0 and ch 1; ch 2 and 3 are purely additive
        pos_logit = 1.5 * (pooled[:, 0] * pooled[:, 1]) + 0.2 * pooled[:, 2] + 0.2 * pooled[:, 3]
        neg_logit = torch.zeros_like(pos_logit)
        return torch.stack([neg_logit, pos_logit], dim=1)


def _make_dataset(tmp_path, ws, name="inter_ds", with_groups=False):
    src = tmp_path / f"{name}_imgs"
    rows = []
    img_counter = 0
    for split_idx, (split, per_class) in enumerate((("train", 4), ("val", 2), ("test", 6))):
        for cls_idx, cls_name in enumerate(("neg", "pos")):
            folder = src / split / cls_name
            folder.mkdir(parents=True, exist_ok=True)
            for idx in range(per_class):
                r = 30 + cls_idx * 110 + idx * 15
                g = 40 + (idx % 4) * 35 + split_idx * 25
                b = 50 + split_idx * 60 + cls_idx * 30
                rel = f"{split}/{cls_name}/img_{img_counter}.png"
                Image.new("RGB", (16, 16), (r % 256, g % 256, b % 256)).save(src / rel)
                group_id = f"{split}_g{idx // 2}" if with_groups else ""
                rows.append({
                    "image": rel,
                    "label": cls_name,
                    "split": split,
                    "group_id": group_id,
                })
                img_counter += 1
    csv_path = tmp_path / f"{name}_meta.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    manifest = import_dataset(
        name,
        "csv",
        csv_path,
        root=ws,
        image_root=src,
        image_column="image",
        label_column="label",
        split_column="split",
        group_column="group_id" if with_groups else None,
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
    return manifest, handle


def _register(tmp_path, ws, name, factory_name, cls):
    model = cls(num_classes=2, input_channels=3)
    ckpt = tmp_path / f"{name}.pt"
    torch.save(model.state_dict(), ckpt)
    spec_path = register_model(
        name,
        factory_name,
        ckpt,
        ("neg", "pos"),
        input_size=(16, 16),
        input_channels=3,
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        root=ws,
    )
    spec = read_spec(spec_path)
    return spec_path, spec, load_model(spec)


@pytest.fixture()
def interaction_env(tmp_path, monkeypatch):
    monkeypatch.setitem(FACTORIES, "test_linear_sat_cnn", _LinearAdditiveSaturatedCNN)
    monkeypatch.setitem(FACTORIES, "test_nonlinear_gated_cnn", _NonlinearGatedCNN)
    ws = tmp_path / "ws"
    lin_spec_path, lin_spec, lin_model = _register(
        tmp_path, ws, "linear_sat", "test_linear_sat_cnn", _LinearAdditiveSaturatedCNN
    )
    nl_spec_path, nl_spec, nl_model = _register(
        tmp_path, ws, "nonlinear_gated", "test_nonlinear_gated_cnn", _NonlinearGatedCNN
    )
    manifest, handle = _make_dataset(tmp_path, ws, name="plain_ds", with_groups=False)
    grp_manifest, grp_handle = _make_dataset(tmp_path, ws, name="grouped_ds", with_groups=True)
    return {
        "tmp": tmp_path,
        "ws": ws,
        "lin_spec_path": lin_spec_path,
        "lin_spec": lin_spec,
        "lin_model": lin_model,
        "nl_spec_path": nl_spec_path,
        "nl_spec": nl_spec,
        "nl_model": nl_model,
        "manifest": manifest,
        "handle": handle,
        "grp_manifest": grp_manifest,
        "grp_handle": grp_handle,
    }


def test_sign_convention_parity_with_single_image_interaction_experiment(interaction_env):
    model = interaction_env["nl_model"]
    spec = interaction_env["nl_spec"]
    dataset = interaction_env["handle"]

    raw, report, cfg = run_experiment(
        model, spec, dataset, "feat", target_class=1,
        kind="interaction", sample_size=4, repeats=1, seed=7,
        channels=[0, 1, 2], method="zero", bootstrap_draws=100,
    )
    assert cfg["kind"] == "interaction"
    assert report["n_pairs_tested"] == 3

    # Verify exact row-level numeric parity with single-image interaction_experiment()
    first_id = raw.iloc[0]["image_id"]
    pos = next(
        i for i in range(dataset.count("test"))
        if dataset.item("test", i)[0] == first_id
    )
    _, pil_img, _ = dataset.item("test", pos)
    single_df = interaction_experiment(
        model, spec, preprocess(pil_img, spec), "feat", [0, 1, 2],
        target_class=1, method="zero",
    )
    for row in single_df.itertuples(index=False):
        matched = raw[
            (raw["image_id"] == first_id)
            & (raw["channel_a"] == row.first)
            & (raw["channel_b"] == row.second)
        ].iloc[0]
        assert np.isclose(matched["single_a_effect"], row.first_effect, atol=1e-6)
        assert np.isclose(matched["single_b_effect"], row.second_effect, atol=1e-6)
        assert np.isclose(matched["joint_effect"], row.pair_effect, atol=1e-6)
        assert np.isclose(matched["nonadditivity"], row.nonadditivity, atol=1e-6)


@pytest.mark.parametrize("method", ("zero", "training_mean", "resample"))
def test_batched_vs_unbatched_interaction_equivalence(interaction_env, method):
    model = interaction_env["nl_model"]
    spec = interaction_env["nl_spec"]
    dataset = interaction_env["handle"]

    # sample_size=5 with batch_size=3 exercises a partial last batch (3 + 2)
    raw_b1, rep_b1, _ = run_experiment(
        model, spec, dataset, "feat", target_class=1,
        kind="interaction", sample_size=5, repeats=2, seed=11,
        reference_size=6, channels=[0, 1, 2], method=method,
        bootstrap_draws=100, batch_size=1,
    )
    raw_b3, rep_b3, _ = run_experiment(
        model, spec, dataset, "feat", target_class=1,
        kind="interaction", sample_size=5, repeats=2, seed=11,
        reference_size=6, channels=[0, 1, 2], method=method,
        bootstrap_draws=100, batch_size=3,
    )
    assert list(raw_b1["image_id"]) == list(raw_b3["image_id"])
    assert list(raw_b1["pair_label"]) == list(raw_b3["pair_label"])
    assert list(raw_b1["random_channel_a"]) == list(raw_b3["random_channel_a"])
    assert list(raw_b1["donor_id"]) == list(raw_b3["donor_id"])
    for col in ("nonadditivity", "logit_nonadditivity", "random_nonadditivity", "random_logit_nonadditivity"):
        max_diff = float(np.max(np.abs(raw_b1[col].to_numpy() - raw_b3[col].to_numpy())))
        assert max_diff < 1e-5, f"{method}/{col} max diff {max_diff}"
    assert np.isclose(rep_b1["mean_logit_effect"], rep_b3["mean_logit_effect"], atol=1e-5)
    assert np.isclose(rep_b1["mean_effect"], rep_b3["mean_effect"], atol=1e-5)


def test_logit_additivity_vs_probability_saturation_and_true_nonlinear_interaction(interaction_env):
    dataset = interaction_env["handle"]

    # 1. Strictly additive in logits, saturated in probabilities
    raw_lin, _, _ = run_experiment(
        interaction_env["lin_model"], interaction_env["lin_spec"], dataset,
        "feat", target_class=1, kind="interaction",
        sample_size=6, repeats=1, seed=42, pairs=[(0, 1)],
        method="zero", bootstrap_draws=100,
    )
    pair_lin, _ = summarize_interactions(raw_lin, seed=42, bootstrap_draws=100)
    row_lin = pair_lin.iloc[0]
    assert abs(row_lin["mean_logit_nonadditivity"]) < 1e-4
    assert abs(row_lin["mean_nonadditivity"]) > 1e-3

    # 2. Genuine nonlinear interaction in channels (0, 1) vs additive channels (2, 3)
    raw_nl, _, _ = run_experiment(
        interaction_env["nl_model"], interaction_env["nl_spec"], dataset,
        "feat", target_class=1, kind="interaction",
        sample_size=6, repeats=1, seed=42, pairs=[(0, 1), (2, 3)],
        method="zero", bootstrap_draws=100,
    )
    pair_nl, rep_nl = summarize_interactions(raw_nl, seed=42, bootstrap_draws=100)
    by_pair = pair_nl.set_index("pair_label")
    assert abs(by_pair.loc["c0+c1", "mean_logit_nonadditivity"]) > 1.0
    assert abs(by_pair.loc["c2+c3", "mean_logit_nonadditivity"]) < 1e-4
    assert rep_nl["strongest_logit_pair"] == "c0+c1"


def test_bh_fdr_group_cluster_bootstrap_and_train_only_selection(interaction_env):
    model = interaction_env["nl_model"]
    spec = interaction_env["nl_spec"]
    grp_ds = interaction_env["grp_handle"]

    # Auto-select top-3 channels strictly on train split, using grouped dataset
    raw, report, cfg = run_experiment(
        model, spec, grp_ds, "feat", target_class=1,
        kind="interaction", sample_size=12, repeats=1, seed=19,
        reference_size=6, channel_count=3, method="zero", bootstrap_draws=100,
    )
    assert len(cfg["channels"]) == 3
    assert len(cfg["pairs"]) == 3
    assert report["bootstrap_unit"] == "group_id"
    assert report["n_units"] < report["unique_test_images"]

    pair_df, _ = summarize_interactions(raw, seed=2019, bootstrap_draws=100)
    expected_q = benjamini_hochberg(pair_df["nonadditivity_p_value"].tolist())
    expected_logit_q = benjamini_hochberg(pair_df["logit_nonadditivity_p_value"].tolist())
    assert np.allclose(pair_df["fdr_q_value"].to_numpy(dtype=float), expected_q, atol=1e-12)
    assert np.allclose(pair_df["logit_fdr_q_value"].to_numpy(dtype=float), expected_logit_q, atol=1e-12)

    # Confirm train-only channel selection does not depend on test split labels
    class _FlippedTestLabelsProxy:
        def __init__(self, inner):
            self._inner = inner
            self.entry = inner.entry
            self.classes = inner.classes

        def count(self, split):
            return self._inner.count(split)

        def labels(self, split):
            lbls = self._inner.labels(split)
            if split == "test":
                return ["pos" if x == "neg" else "neg" for x in lbls]
            return lbls

        def item(self, split, idx):
            return self._inner.item(split, idx)

        def group_id(self, split, idx):
            return self._inner.group_id(split, idx)

    _, _, cfg_flipped = run_experiment(
        model, spec, _FlippedTestLabelsProxy(grp_ds), "feat", target_class=1,
        kind="interaction", sample_size=12, repeats=1, seed=19,
        reference_size=6, channel_count=3, method="zero", bootstrap_draws=100,
    )
    assert cfg_flipped["channels"] == cfg["channels"]
    assert cfg_flipped["pairs"] == cfg["pairs"]


def test_interaction_archive_roundtrip_and_cli_validate_experiment_sweep(interaction_env, capsys):
    tmp = interaction_env["tmp"]
    ws = interaction_env["ws"]
    model = interaction_env["nl_model"]
    spec = interaction_env["nl_spec"]
    dataset = interaction_env["handle"]

    # 1. Library save -> list -> load round-trip
    raw, report, cfg = run_experiment(
        model, spec, dataset, "feat", target_class=1,
        kind="interaction", sample_size=4, repeats=1, seed=5,
        channels=[0, 1, 2], method="zero", bootstrap_draws=100,
    )
    png = summary_png(report)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")

    saved_dir = save_experiment(raw, report, cfg, root=ws, spec=spec, dataset=dataset)
    assert (saved_dir / "pair_summary.csv").is_file()
    assert (saved_dir / "provenance.json").is_file()

    entries = list_saved_experiments(root=ws)
    assert any(e["run_dir"] == saved_dir.name and e["intervention"] == "interaction" and e["ready"] for e in entries)
    loaded = load_saved_experiment(saved_dir)
    assert loaded["kind"] == "interaction"
    assert len(loaded["pair_summary"]) == 3
    assert loaded["provenance"]["experiment"]["kind"] == "interaction"

    # 2. CLI validate -> experiment -> sweep parity
    cli_out = tmp / "cli_out"
    exp_cfg_path = tmp / "inter_cli.json"
    exp_cfg_path.write_text(json.dumps({
        "model_spec": str(interaction_env["nl_spec_path"]),
        "dataset": str(interaction_env["manifest"]),
        "kind": "interaction",
        "layer": "feat",
        "target_class": "pos",
        "channels": [0, 1, 2],
        "baseline_mode": "zero",
        "sample_size": 4,
        "repeats": 1,
        "seed": 5,
        "bootstrap_draws": 100,
    }), encoding="utf-8")

    rc = cli_main(["validate", "--config", str(exp_cfg_path)])
    val_out = json.loads(capsys.readouterr().out)
    assert rc == 0 and val_out["valid"] is True

    rc = cli_main(["experiment", "--config", str(exp_cfg_path), "--out-dir", str(cli_out)])
    exp_out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert np.isclose(exp_out["summary"]["mean_logit_effect"], report["mean_logit_effect"], atol=1e-12)

    sweep_cfg_path = tmp / "inter_sweep.json"
    sweep_cfg_path.write_text(json.dumps({
        "model_spec": str(interaction_env["nl_spec_path"]),
        "dataset": str(interaction_env["manifest"]),
        "kind": "interaction",
        "layers": ["feat"],
        "baseline_modes": ["zero", "resample"],
        "target_class": "pos",
        "pairs": [[0, 1], [2, 3]],
        "sample_size": 4,
        "repeats": 1,
        "reference_size": 6,
        "seed": 5,
        "bootstrap_draws": 100,
    }), encoding="utf-8")

    rc = cli_main(["validate", "--config", str(sweep_cfg_path)])
    assert rc == 0 and json.loads(capsys.readouterr().out)["valid"] is True

    rc = cli_main(["sweep", "--config", str(sweep_cfg_path), "--out-dir", str(cli_out)])
    sweep_out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert sweep_out["n_runs"] == 2
    assert all("fdr_q_value" in r for r in sweep_out["runs"])


def test_multiclass_patching_skips_singleton_rare_class_as_donor(tmp_path, monkeypatch):
    class _Tiny3Class(nn.Module):
        def __init__(self, num_classes=3):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)
            self.fc = nn.Linear(4, num_classes)

        def forward(self, x):
            return self.fc(torch.relu(self.conv(x)).mean(dim=(2, 3)))

    monkeypatch.setitem(FACTORIES, "test_tiny3_patch", _Tiny3Class)
    ws = tmp_path / "ws3"
    ckpt = tmp_path / "m3.pt"
    torch.save(_Tiny3Class(3).state_dict(), ckpt)
    spec_path = register_model(
        "tiny3", "test_tiny3_patch", ckpt, ("a", "b", "rare"),
        input_size=(16, 16), input_channels=3, root=ws,
    )
    spec = read_spec(spec_path)
    model = load_model(spec)

    src = tmp_path / "imgs_rare"
    plan = {
        "train": {"a": 3, "b": 3, "rare": 2},
        "val": {"a": 2, "b": 2, "rare": 2},
        "test": {"a": 3, "b": 3, "rare": 1},
    }
    idx = 0
    for s_i, (split, cls_counts) in enumerate(plan.items()):
        for c_i, (cls, cnt) in enumerate(cls_counts.items()):
            d = src / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for k in range(cnt):
                Image.new("RGB", (16, 16), ((20 + c_i * 80 + k * 15) % 256, (30 + s_i * 75 + idx * 9) % 256, 70)).save(d / f"{cls}_{idx}.png")
                idx += 1
    manifest = import_dataset("ds_rare", "folder", src, root=ws, split_mode="existing")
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
    raw, rep, _ = run_experiment(
        model, spec, ds, "conv", target_class=0, kind="patching",
        sample_size=7, repeats=2, seed=42, channels=[0, 1], bootstrap_draws=100,
    )
    assert len(raw) == 14
    assert rep["unique_test_images"] == 7
    # Singleton 'rare' image must never be selected as a donor (no distinct same-label control exists)
    assert not any("rare" in did for did in raw["donor_id"])
    assert not any("rare" in did for did in raw["random_donor_id"])
