from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
from torch import nn

from medcnn.catalog import DatasetHandle, import_dataset, list_datasets, register_model
from medcnn.general_experiments import (_rank_ablation_channels, bootstrap_ci,
                                        list_saved_experiments, load_saved_experiment,
                                        run_experiment, run_ranking_stability,
                                        save_experiment, sort_per_image_rows,
                                        summarize, summary_png)
from medcnn.workbench import (FACTORIES, load_model, predict_image, preprocess,
                              read_spec, register_factory)


class ThreeClassCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.features = nn.Conv2d(3, 5, 3, padding=1)
        self.classifier = nn.Linear(5, classes)

    def forward(self, x):
        return self.classifier(self.features(x).relu().mean((2, 3)))


def _fixture(tmp_path, duplicate=False):
    if "experiment_test_cnn" not in FACTORIES:
        register_factory("experiment_test_cnn", ThreeClassCNN)
    weights = tmp_path / "weights.pt"
    torch.manual_seed(7)
    torch.save(ThreeClassCNN(3).state_dict(), weights)
    root = tmp_path / "registry"
    spec_path = register_model("Three class CNN", "experiment_test_cnn", weights,
        ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)
    source = tmp_path / "images"
    for split, count in (("train", 9), ("val", 3), ("test", 4)):
        for class_index, label in enumerate(("a", "b", "c")):
            for index in range(count):
                number = {"train": 0, "val": 70, "test": 130}[split]
                image = np.full((24, 24, 3), number + class_index * 20 + index,
                                dtype=np.uint8)
                path = source / split / label / f"{index}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image).save(path)
    manifest = import_dataset("Three class images", "folder", source, root=root,
                              split_mode="existing")
    entry = next(row for row in list_datasets(root) if row["path"] == manifest)
    spec = read_spec(spec_path)
    dataset = DatasetHandle(entry)
    if duplicate:
        # A previously imported index without content hashes still receives
        # experiment-time split protection.
        dataset.frame = dataset.frame.drop(columns=["content_sha256"])
        dataset.by_split = {split: part.drop(columns=["content_sha256"])
                            for split, part in dataset.by_split.items()}
        (source / "test/a/0.png").write_bytes((source / "train/a/0.png").read_bytes())
    return load_model(spec), spec, dataset, root


def test_bootstrap_and_repetition_summary():
    assert bootstrap_ci([2, 2, 2, 2], 9, 200) == (2.0, 2.0)
    assert bootstrap_ci([0, 1, 2, 3], 9, 200) == bootstrap_ci([0, 1, 2, 3], 9, 200)
    rows = pd.DataFrame([{"image_id": image, "trial": trial,
        "effect": image / 10, "random_effect": 0, "control_effect": 0}
        for trial in range(3) for image in range(1, 21)])
    report = summarize(rows, seed=9, bootstrap_draws=200)
    assert report["unique_test_images"] == 20
    assert report["image_sign_consistency"] == 1
    assert report["evidence_label"] == "repeated test-image sensitivity"
    assert report["effect_ci_low"] > 0
    single = summarize(rows[rows.trial == 0], seed=9, bootstrap_draws=200)
    assert single["trial_sign_consistency"] is None
    assert single["between_trial_sd"] is None


@pytest.mark.parametrize("kind", ["ablation", "patching", "concept"])
def test_custom_multiclass_matched_deterministic_experiments(tmp_path, kind):
    model, spec, dataset, root = _fixture(tmp_path)
    initial_parameters = {name: value.detach().clone()
                          for name, value in model.state_dict().items()}
    _, sample_image, _ = dataset.item("test", 0)
    sample_tensor = preprocess(sample_image, spec)
    baseline_before = predict_image(model, sample_tensor, spec)
    arguments = dict(kind=kind, sample_size=4, repeats=2, seed=13,
                     reference_size=6, bootstrap_draws=200, cache_dir=None)
    first = run_experiment(model, spec, dataset, "features", 0, **arguments)
    second = run_experiment(model, spec, dataset, "features", 0, **arguments)
    raw, report, config = first
    pd.testing.assert_frame_equal(raw, second[0])
    assert report == second[1]
    assert config == second[2]
    assert len(raw) == 8 and raw.trial.nunique() == 2
    assert np.allclose(raw.baseline_control, raw.baseline, atol=0, rtol=0)
    assert config["test_ids_by_trial"] and report["unique_test_images"] <= 8
    assert set(config["reference_ids"]).isdisjoint(set(raw.image_id))
    if kind == "concept":
        assert config["probe_validation_ids"]
        assert set(config["probe_validation_ids"]).isdisjoint(set(raw.image_id))
    if kind == "patching":
        assert raw.donor_id.ne("").all() and raw.random_donor_id.ne("").all()
        assert (raw.donor_id != raw.random_donor_id).all()
        assert all(first.split("/")[-2] == second.split("/")[-2]
                   for first, second in zip(raw.donor_id, raw.random_donor_id))
    else:
        assert raw.random_control.notna().all()
    saved = save_experiment(raw, report, config, root)
    assert (saved / "config.json").exists() and (saved / "per_image.csv").exists()
    assert (saved / "comparison.png").read_bytes() == summary_png(report)
    assert save_experiment(raw, report, config, root) == saved
    changed_rows = raw.copy()
    changed_rows.loc[0, "effect"] += .001
    preserved = (saved / "per_image.csv").read_bytes()
    another = save_experiment(changed_rows, report, config, root)
    assert another != saved and (saved / "per_image.csv").read_bytes() == preserved
    assert not model.features._forward_hooks
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, initial_parameters[name], rtol=0, atol=0)
    np.testing.assert_array_equal(predict_image(model, sample_tensor, spec),
                                  baseline_before)


def test_experiment_rejects_cross_split_duplicate_content(tmp_path):
    model, spec, dataset, _ = _fixture(tmp_path, duplicate=True)
    with pytest.raises(ValueError, match="Identical image content crosses"):
        run_experiment(model, spec, dataset, "features", 0, kind="ablation",
                       sample_size=dataset.count("test"), repeats=1,
                       reference_size=18, cache_dir=None, bootstrap_draws=200)


def test_patching_requires_distinct_matched_donors(tmp_path):
    model, spec, dataset, _ = _fixture(tmp_path)
    with pytest.raises(ValueError, match="at least four"):
        run_experiment(model, spec, dataset, "features", 0, kind="patching",
                       sample_size=2, repeats=1, reference_size=4)


@pytest.mark.parametrize("architecture", ["resnet18", "densenet121"])
@pytest.mark.parametrize("kind", ["ablation", "patching", "concept"])
def test_saved_pneumonia_models_general_experiment(architecture, kind):
    project = Path(__file__).resolve().parents[2]
    spec_path = project / "model_specs" / f"pneumonia_{architecture}.json"
    if not spec_path.exists():
        pytest.skip("Example spec unavailable")
    spec = read_spec(spec_path)
    if not spec.checkpoint.exists() or not (project / "cache/data/pneumoniamnist_64.npz").exists():
        pytest.skip("Local example checkpoint or data unavailable")
    model = load_model(spec)
    dataset = DatasetHandle({"id": "builtin:pneumoniamnist", "name": "PneumoniaMNIST 64",
                             "group_separated": False})
    layer = "backbone.layer3" if architecture == "resnet18" else "backbone.features.denseblock3"
    sample_size = 4 if kind == "patching" else 2
    raw, report, config = run_experiment(model, spec, dataset, layer, 1,
        kind=kind, sample_size=sample_size, repeats=1, seed=5,
        reference_size=4, channel_count=1, channels=[0] if kind == "patching" else None,
        bootstrap_draws=200, cache_dir=None)
    assert len(raw) == sample_size and report["unique_test_images"] == sample_size
    assert config["factory"] == f"medical_{architecture}"
    assert not model.get_submodule(layer)._forward_hooks


def test_saved_experiments_listing_loading_sorting_and_resilience(tmp_path):
    model, spec, dataset, root = _fixture(tmp_path)
    raw, report, config = run_experiment(model, spec, dataset, "features", 0,
        kind="ablation", sample_size=4, repeats=2, seed=13,
        reference_size=6, bootstrap_draws=200, cache_dir=None)
    first_dir = save_experiment(raw, report, config, root)
    # Save a distinct second run under same config fingerprint with modified rows
    raw2 = raw.copy()
    raw2.loc[0, "effect"] = -0.25
    raw2.loc[1, "effect"] = 0.10
    second_dir = save_experiment(raw2, report, config, root)
    assert first_dir != second_dir

    # Add an interrupted staging dir and a damaged run dir
    experiments_dir = root / "experiments"
    (experiments_dir / ".interrupted-stage").mkdir()
    damaged_dir = experiments_dir / "damaged-run"
    damaged_dir.mkdir()
    (damaged_dir / "config.json").write_text("{}", encoding="utf-8")

    # Add a run with valid config.json but malformed summary.json ("mean_effect": "invalid")
    malformed_dir = experiments_dir / "malformed-summary"
    malformed_dir.mkdir()
    (malformed_dir / "config.json").write_text((first_dir / "config.json").read_text(), encoding="utf-8")
    (malformed_dir / "summary.json").write_text('{"mean_effect": "invalid"}', encoding="utf-8")
    (malformed_dir / "per_image.csv").write_text((first_dir / "per_image.csv").read_text(), encoding="utf-8")
    (malformed_dir / "comparison.png").write_bytes((first_dir / "comparison.png").read_bytes())

    # Listing must NOT read per_image.csv or comparison.png
    orig_read_csv = pd.read_csv
    orig_read_bytes = Path.read_bytes
    csv_reads, byte_reads = [], []
    try:
        pd.read_csv = lambda *a, **kw: (csv_reads.append(a), orig_read_csv(*a, **kw))[1]
        Path.read_bytes = lambda self, *a, **kw: (byte_reads.append(self.name), orig_read_bytes(self, *a, **kw))[1]
        entries = list_saved_experiments(root)
    finally:
        pd.read_csv = orig_read_csv
        Path.read_bytes = orig_read_bytes
    assert csv_reads == []
    assert byte_reads == []

    healthy = [e for e in entries if e["ready"]]
    damaged = [e for e in entries if not e["ready"]]
    assert len(healthy) == 3  # first_dir, second_dir, malformed_dir (lightweight metadata valid)
    assert len(damaged) == 1 and damaged[0]["run_dir"] == "damaged-run"
    assert len({e["label"] for e in healthy}) == 3

    # Opening the malformed run fails cleanly on demand with a ValueError
    with pytest.raises(ValueError, match="Malformed summary.json"):
        load_saved_experiment(malformed_dir)

    loaded = load_saved_experiment(second_dir)
    import json
    assert loaded["config"] == json.loads(json.dumps(config))
    assert loaded["summary"] == report
    assert loaded["comparison_png"] == (second_dir / "comparison.png").read_bytes()
    sorted_rows = sort_per_image_rows(loaded["per_image"], "abs_effect_desc")
    assert sorted_rows.iloc[0]["effect"] == pytest.approx(-0.25)
    assert np.all(np.diff(sorted_rows["effect"].abs().to_numpy()) <= 1e-12)


def test_ranking_stability_reproducible_train_only_and_ties(tmp_path):
    model, spec, dataset, _ = _fixture(tmp_path)

    # Wrap dataset to assert validation and test splits are never accessed
    class TrainOnlyGuard:
        def __init__(self, inner):
            self._inner = inner
            self.entry = inner.entry
            self.classes = inner.classes

        def count(self, split):
            assert split == "train", f"Unexpected split access: {split}"
            return self._inner.count(split)

        def labels(self, split):
            assert split == "train", f"Unexpected split access: {split}"
            return self._inner.labels(split)

        def item(self, split, index):
            assert split == "train", f"Unexpected split access: {split}"
            return self._inner.item(split, index)

    guarded = TrainOnlyGuard(dataset)
    draws1, channels1, cfg1 = run_ranking_stability(
        model, spec, guarded, "features", 0, k=3, draws=5, seed=11,
        reference_size=12, cache_dir=None,
    )
    draws2, channels2, cfg2 = run_ranking_stability(
        model, spec, guarded, "features", 0, k=3, draws=5, seed=11,
        reference_size=12, cache_dir=None,
    )
    pd.testing.assert_frame_equal(draws1, draws2)
    pd.testing.assert_frame_equal(channels1, channels2)
    assert cfg1 == cfg2
    assert len(draws1) == 5 and cfg1["draws"] == 5 and cfg1["k"] == 3
    assert cfg1["distinct_reference_sets"] <= 5
    assert len(cfg1["reference_ids_by_draw"]) == 5

    # Verify every channel in the 5-channel layer is included (with 0 count if unselected)
    assert len(channels1) == 5
    assert set(channels1["channel"].tolist()) == {0, 1, 2, 3, 4}
    assert int(channels1["selection_count"].sum()) == 3 * 5
    expected_counts = {ch: 0 for ch in range(5)}
    for top_k in cfg1["top_k_by_draw"]:
        assert len(top_k) == 3
        for ch in top_k:
            expected_counts[ch] += 1
    actual_counts = dict(zip(channels1["channel"], channels1["selection_count"]))
    assert actual_counts == expected_counts
    for row in channels1.itertuples():
        assert row.selection_frequency == pytest.approx(row.selection_count / 5)

    # Single draw with k=1 on 5-channel layer -> 1 count of 1 and 4 counts of 0
    _, one_draw_channels, _ = run_ranking_stability(
        model, spec, guarded, "features", 0, k=1, draws=1, seed=11,
        reference_size=12, cache_dir=None,
    )
    assert len(one_draw_channels) == 5
    assert sorted(one_draw_channels["selection_count"].tolist()) == [0, 0, 0, 0, 1]
    assert sorted(one_draw_channels["selection_frequency"].tolist()) == [0.0, 0.0, 0.0, 0.0, 1.0]

    # Deterministic tie-breaking: identical channel values select lowest indices
    tied_values = np.array([
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    selected, _ = _rank_ablation_channels(tied_values, positive_count=2, channel_count=2)
    assert selected == [0, 1]

    # Insufficient training data produces a clear message
    class TinyTrainDataset:
        entry = {"id": "tiny"}
        classes = ("a", "b", "c")
        def labels(self, split):
            assert split == "train"
            return ["a", "b", "c"]
    with pytest.raises(ValueError, match="at least 2"):
        run_ranking_stability(model, spec, TinyTrainDataset(), "features", 0,
                              k=2, draws=3, seed=1, reference_size=4, cache_dir=None)


def test_general_experiment_blocks_reused_module(tmp_path):
    from medcnn.tests.test_workbench import ReusedModuleCNN
    if "reused_exp_cnn" not in FACTORIES:
        register_factory("reused_exp_cnn", ReusedModuleCNN)
    _, _, dataset, root = _fixture(tmp_path)
    weights = tmp_path / "reused.pt"
    torch.manual_seed(3)
    torch.save(ReusedModuleCNN(3).state_dict(), weights)
    spec_path = register_model("Reused Exp CNN", "reused_exp_cnn", weights,
        ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)
    spec = read_spec(spec_path)
    model = load_model(spec)
    with pytest.raises(ValueError, match="reused|invoked 2|multiple times"):
        run_experiment(model, spec, dataset, "shared", 0, kind="ablation",
                       sample_size=4, repeats=1, seed=5, reference_size=6,
                       bootstrap_draws=200, cache_dir=None)
    assert not model.shared._forward_hooks
