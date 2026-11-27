import json

import numpy as np
import pytest
import torch
from torch import nn
from PIL import Image

from medcnn.concepts import concept_intervention, fit_concept
from medcnn.feature_discovery import (annotate_examples, checkpoint_threshold,
                                      cluster_features, extract_bank,
                                      false_positives, predict_classes,
                                      prediction_rule, top_examples)
from medcnn.interactions import interaction_experiment, network_png
from medcnn.patching import patch_activations, sensitivity_scan
from medcnn.workbench import (FACTORIES, discover_layer_info, discover_layers,
                              edit_map, load_model, logits, predict_image,
                              preprocess, probabilities, read_spec, register_factory,
                              get_layer, ModelSpec)


class ToyCNN(nn.Module):
    def __init__(self, classes=3):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(),
                                      nn.Conv2d(4, 5, 3, padding=1), nn.ReLU())
        self.classifier = nn.Linear(5, classes)

    def forward(self, x):
        return self.classifier(self.features(x).mean((2, 3)))


@pytest.fixture
def setup_model(tmp_path):
    torch.manual_seed(7)
    if "toy_cnn_test" not in FACTORIES:
        register_factory("toy_cnn_test", ToyCNN)
    model = ToyCNN().eval()
    torch.save(model.state_dict(), tmp_path / "weights.pt")
    spec_path = tmp_path / "model.json"
    spec_path.write_text(json.dumps({"name": "Toy", "factory": "toy_cnn_test",
        "checkpoint": "weights.pt", "class_names": ["a", "b", "c"],
        "input_size": [32, 32], "input_channels": 3,
        "mean": [0, 0, 0], "std": [1, 1, 1]}))
    spec = read_spec(spec_path)
    return model, load_model(spec), spec, spec_path


def test_safe_registry_multiclass_and_discovery(setup_model, tmp_path):
    original, model, spec, path = setup_model
    x = preprocess(Image.new("RGB", (40, 40), (100, 80, 60)), spec)
    assert x.shape == (3, 32, 32)
    probabilities = predict_image(model, x, spec)
    assert probabilities.shape == (3,)
    assert probabilities.sum() == pytest.approx(1)
    shapes = discover_layers(model, x[None])
    assert shapes["features.0"] == (1, 4, 32, 32)
    assert shapes["features.2"] == (1, 5, 32, 32)
    assert not model.features[0]._forward_hooks
    invalid = json.loads(path.read_text())
    (tmp_path / "missing.json").write_text("{}")
    with pytest.raises(ValueError, match="missing"):
        read_spec(tmp_path / "missing.json")
    invalid["factory"] = "uploaded_python_code"
    (tmp_path / "invalid.json").write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="Unknown model factory"):
        read_spec(tmp_path / "invalid.json")
    torch.save(original, tmp_path / "unsafe.pt")
    invalid["factory"] = "toy_cnn_test"
    invalid["checkpoint"] = "unsafe.pt"
    (tmp_path / "invalid.json").write_text(json.dumps(invalid))
    with pytest.raises(Exception):
        load_model(read_spec(tmp_path / "invalid.json"))


def test_binary_logits_and_probability_validation(tmp_path):
    spec = ModelSpec("Binary", "toy_cnn_test", tmp_path / "unused.pt",
        ("negative", "positive"), (32, 32))
    predicted = probabilities(torch.tensor([[0.0], [2.0]]), spec)
    assert predicted.shape == (2, 2)
    assert predicted[0].tolist() == pytest.approx([.5, .5])
    probability_spec = ModelSpec("Binary", "toy_cnn_test", tmp_path / "unused.pt",
        ("negative", "positive"), (32, 32), output_kind="probabilities")
    with pytest.raises(ValueError):
        probabilities(torch.tensor([[1.5]]), probability_spec)
    with pytest.raises(ValueError, match="NaN or infinity"):
        probabilities(torch.tensor([[float("nan")]]), spec)


def test_feature_bank_patching_and_interactions(setup_model, tmp_path):
    _, model, spec, _ = setup_model
    items = [(str(i), torch.rand(3, 32, 32)) for i in range(6)]
    bank = extract_bank(model, spec, "features.2", items, batch_size=2,
                        cache_dir=tmp_path / "cache")
    assert bank["mean"].shape == (6, 5)
    assert top_examples(bank, 0, count=2)[0]["activation"] >= top_examples(bank, 0, count=2)[1]["activation"]
    assert len(cluster_features(bank, 2)) == 6
    second = extract_bank(model, spec, "features.2", items, cache_dir=tmp_path / "cache")
    np.testing.assert_array_equal(second["mean"], bank["mean"])
    parameters = {key: value.clone() for key, value in model.state_dict().items()}
    patched = patch_activations(model, spec, items[0][1], items[1][1], "features.2",
                                channels=[0, 1], region=(.25, .25, .75, .75))
    np.testing.assert_array_equal(patched["original"], patched["control"])
    scan = sensitivity_scan(model, spec, items[0][1], items[1][1],
                            ["features.0", "features.2"], 1)
    assert len(scan) == 2
    table = interaction_experiment(model, spec, items[0][1], "features.2",
                                   [0, 1, 2], 1)
    assert len(table) == 3
    assert len(network_png(table)) > 100
    assert not model.features[2]._forward_hooks
    with pytest.raises(ValueError, match="Unknown layer"):
        get_layer(model, "features.no_such_layer")
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, parameters[key])


def test_concept_split_and_direction_controls(setup_model):
    _, model, spec, _ = setup_model
    def make(prefix, brightness, count):
        return [(f"{prefix}{i}", torch.full((3, 32, 32), brightness + i * .02))
                for i in range(count)]
    fit_pos, fit_neg = make("fp", .8, 4), make("fn", .1, 4)
    eval_pos, eval_neg = make("ep", .7, 2), make("en", .2, 2)
    result = fit_concept(model, spec, "features.2", fit_pos, fit_neg, eval_pos, eval_neg)
    assert result["train_n"] == 8 and result["eval_n"] == 4
    assert np.isfinite(result["evaluation_roc_auc"])
    changed = concept_intervention(model, spec, eval_pos[0][1], "features.2",
                                   result["direction"], 1, alpha=.5)
    assert changed["baseline"] == changed["zero_control"]
    assert not model.features[2]._forward_hooks
    with pytest.raises(ValueError):
        fit_concept(model, spec, "features.2", fit_pos, fit_neg,
                    fit_pos[:1], eval_neg)


@pytest.mark.parametrize("architecture", ["resnet18", "densenet121",
                                           "efficientnet_b0", "vgg16"])
def test_torchvision_family_has_4d_layers(architecture):
    from medcnn.workbench import FACTORIES
    model = FACTORIES[architecture](3).eval()
    shapes = discover_layers(model, torch.zeros(1, 3, 64, 64))
    assert shapes
    assert all(len(shape) == 4 for shape in shapes.values())


@pytest.mark.parametrize("architecture", ["efficientnet_b0", "vgg16"])
def test_additional_torchvision_families_support_real_hooks(architecture, tmp_path):
    torch.manual_seed(11)
    model = FACTORIES[architecture](3).eval()
    spec = ModelSpec(architecture, architecture, tmp_path / "not_saved.pt",
                     ("a", "b", "c"), (64, 64))
    x, donor = torch.rand(3, 64, 64), torch.rand(3, 64, 64)
    shapes = discover_layers(model, x[None])
    layer_name = next(name for name, module in model.named_modules()
                      if isinstance(module, nn.Conv2d) and name in shapes and shapes[name][1] >= 2)
    layer = get_layer(model, layer_name)
    result = patch_activations(model, spec, x, donor, layer_name, channels=[0])
    np.testing.assert_array_equal(result["original"], result["control"])
    assert np.isfinite(result["patched"]).all()
    assert not layer._forward_hooks
    if architecture == "efficientnet_b0":
        table = interaction_experiment(model, spec, x, layer_name, [0, 1], 1)
        assert len(table) == 1
        assert table.iloc[0].nonadditivity == pytest.approx(
            table.iloc[0].pair_effect - table.iloc[0].first_effect -
            table.iloc[0].second_effect)


class ReusedModuleCNN(nn.Module):
    """Toy CNN calling `shared` twice and `single` once per forward pass."""

    def __init__(self, classes=3):
        super().__init__()
        self.stem = nn.Conv2d(3, 4, 3, padding=1)
        self.shared = nn.Conv2d(4, 4, 3, padding=1)
        self.single = nn.Conv2d(4, 5, 3, padding=1)
        self.classifier = nn.Linear(5, classes)

    def forward(self, x):
        h = self.stem(x).relu()
        h = self.shared(h).relu()
        h = self.shared(h).relu()
        h = self.single(h).relu()
        return self.classifier(h.mean((2, 3)))


def test_reused_module_discovery_and_edit_guard(tmp_path):
    torch.manual_seed(19)
    model = ReusedModuleCNN(3).eval()
    spec = ModelSpec("Reused", "toy_cnn_test", tmp_path / "unused.pt",
                     ("a", "b", "c"), (24, 24), mean=(0, 0, 0), std=(1, 1, 1))
    x = torch.rand(3, 24, 24)
    donor = torch.rand(3, 24, 24)
    baseline = predict_image(model, x, spec)

    # Existing discover_layers API preserved; discover_layer_info exposes counts
    shapes = discover_layers(model, x[None])
    info = discover_layer_info(model, x[None])
    assert shapes["shared"] == info["shared"]["shape"] == (1, 4, 24, 24)
    assert info["shared"]["calls"] == 2 and info["shared"]["editable"] is False
    assert info["single"]["calls"] == 1 and info["single"]["editable"] is True
    assert not model.shared._forward_hooks and not model.single._forward_hooks

    # Direct edit_map on reused module is rejected and cleans up hooks
    with pytest.raises(ValueError, match="multiple times|reused"):
        with edit_map(model.shared, lambda out: out.zero_(), model=model):
            model(x[None])
    assert not model.shared._forward_hooks
    assert not model._forward_hooks and not model._forward_pre_hooks
    np.testing.assert_array_equal(predict_image(model, x, spec), baseline)

    # Two independent forwards in one edit_map context succeed on a single-call layer
    seen_calls = []
    def boost_ch0(out):
        seen_calls.append(1)
        out[:, 0] = 10.0
    with torch.inference_mode():
        orig_x = model(x[None])
        orig_donor = model(donor[None])
        with edit_map(model.single, boost_ch0, model=model):
            edited_x = model(x[None])
            edited_donor = model(donor[None])
        assert len(seen_calls) == 2
        assert not torch.equal(edited_x, orig_x) and not torch.equal(edited_donor, orig_donor)
        assert not model.single._forward_hooks
        assert not model._forward_hooks and not model._forward_pre_hooks
        # Also works via logits() with owning model
        seen_calls.clear()
        with edit_map(model.single, boost_ch0, model=model):
            edited_x2 = logits(model, x[None])
            edited_donor2 = logits(model, donor[None])
        assert len(seen_calls) == 2
        torch.testing.assert_close(edited_x2, edited_x)
        torch.testing.assert_close(edited_donor2, edited_donor)
        assert not model.single._forward_hooks
        torch.testing.assert_close(model(x[None]), orig_x, rtol=0, atol=0)
        torch.testing.assert_close(model(donor[None]), orig_donor, rtol=0, atol=0)

    # Patching, scans, interactions, and concept edits reject reused module
    with pytest.raises(ValueError, match="exactly once|observed 2|reused|multiple times"):
        patch_activations(model, spec, x, donor, "shared", channels=[0])
    assert not model.shared._forward_hooks

    with pytest.raises(ValueError, match="exactly once|observed 2|reused|multiple times"):
        sensitivity_scan(model, spec, x, donor, ["shared"], 0)
    assert not model.shared._forward_hooks

    with pytest.raises(ValueError, match="reused|multiple times|invoked 2"):
        interaction_experiment(model, spec, x, "shared", [0, 1], 0)
    assert not model.shared._forward_hooks

    with pytest.raises(ValueError, match="reused|multiple times|invoked 2"):
        concept_intervention(model, spec, x, "shared", np.ones(4, dtype=np.float32), 0)
    assert not model.shared._forward_hooks
    np.testing.assert_array_equal(predict_image(model, x, spec), baseline)

    # Single-call layer remains fully editable
    patched = patch_activations(model, spec, x, donor, "single", channels=[0])
    np.testing.assert_array_equal(patched["original"], patched["control"])
    table = interaction_experiment(model, spec, x, "single", [0, 1], 0)
    assert len(table) == 1
    assert not model.single._forward_hooks


def test_false_positives_filters_full_bank_outside_top_eight(tmp_path):
    spec = ModelSpec("Multi", "toy_cnn_test", tmp_path / "unused.pt",
                     ("alpha", "beta", "gamma"), (24, 24))
    assert "alpha, beta, gamma" in prediction_rule(spec)
    # 10 images: first 9 have high activation on channel 1 and are true "beta";
    # image 9 (outside top 8) has low activation, true "alpha", but high P(beta)=0.96.
    ids = np.array([f"test:img_{i}" for i in range(10)])
    maximum = np.zeros((10, 3), dtype=np.float32)
    maximum[:9, 1] = np.linspace(10.0, 2.0, 9)
    maximum[9, 1] = 0.5
    mean = maximum * 0.5
    peak_yx = np.zeros((10, 3, 2), dtype=np.int64)
    peak_yx[9, 1] = [7, 11]
    probs = np.tile(np.array([0.1, 0.8, 0.1], dtype=np.float32), (10, 1))
    probs[9] = [0.02, 0.96, 0.02]
    probs[8] = [0.05, 0.85, 0.10]
    bank = {"ids": ids, "mean": mean, "maximum": maximum,
            "peak_yx": peak_yx, "probabilities": probs}
    labels_by_id = {f"test:img_{i}": "beta" for i in range(8)}
    labels_by_id["test:img_8"] = "gamma"
    labels_by_id["test:img_9"] = "alpha"

    # img_9 is outside the top 8 activations
    top8_ids = [row["id"] for row in top_examples(bank, 1, count=8, statistic="maximum")]
    assert "test:img_9" not in top8_ids

    mistakes = false_positives(bank, spec, labels_by_id, target_class=1,
                               channel=1, statistic="maximum")
    assert [row["id"] for row in mistakes] == ["test:img_9", "test:img_8"]
    assert mistakes[0]["true_class"] == "alpha"
    assert mistakes[0]["predicted_class"] == "beta"
    assert mistakes[0]["target_probability"] == pytest.approx(0.96)
    assert mistakes[0]["peak_y"] == 7 and mistakes[0]["peak_x"] == 11
    # Empty result for a class with no false positives
    assert false_positives(bank, spec, labels_by_id, target_class=0,
                           channel=1, statistic="maximum") == []


def test_binary_checkpoint_threshold_decision_rule(tmp_path):
    ckpt = tmp_path / "binary.pt"
    threshold = 0.778
    torch.save({"state_dict": {}, "threshold": threshold}, ckpt)
    spec = ModelSpec("Binary", "toy_cnn_test", ckpt, ("normal", "pneumonia"), (24, 24))
    assert checkpoint_threshold(spec) == pytest.approx(threshold)
    assert "0.778" in prediction_rule(spec)

    # Scores: 0.65 (between 0.5 and threshold -> normal), 0.778 (exact threshold -> pneumonia),
    # 0.90 (above threshold -> pneumonia), 0.20 (below 0.5 -> normal).
    p_pos = np.array([0.65, threshold, 0.90, 0.20], dtype=np.float64)
    probs = np.column_stack([1.0 - p_pos, p_pos])
    preds, resolved = predict_classes(probs, spec)
    assert resolved == pytest.approx(threshold)
    assert preds.tolist() == [0, 1, 1, 0]

    bank = {
        "ids": np.array(["i0", "i1", "i2", "i3"]),
        "mean": np.ones((4, 2), dtype=np.float32),
        "maximum": np.array([[1.0, 4.0], [2.0, 3.0], [3.0, 2.0], [4.0, 1.0]], dtype=np.float32),
        "peak_yx": np.zeros((4, 2, 2), dtype=np.int64),
        "probabilities": probs,
    }
    labels = {"i0": "pneumonia", "i1": "normal", "i2": "pneumonia", "i3": "normal"}

    # Target = "pneumonia": only i1 (score == threshold, true normal) is a false positive;
    # i0 (0.65 < threshold) is predicted normal, NOT pneumonia.
    fp_pneu = false_positives(bank, spec, labels, target_class=1, channel=0)
    assert [row["id"] for row in fp_pneu] == ["i1"]
    assert fp_pneu[0]["predicted_class"] == "pneumonia"

    # Target = "normal": i0 (true pneumonia, P(pneumonia)=0.65 < 0.778 -> predicted normal)
    # is a false positive for "normal".
    fp_norm = false_positives(bank, spec, labels, target_class=0, channel=0)
    assert [row["id"] for row in fp_norm] == ["i0"]
    assert fp_norm[0]["true_class"] == "pneumonia"
    assert fp_norm[0]["predicted_class"] == "normal"

    # Ordinary activation table uses the exact same threshold rule
    annotated = annotate_examples(top_examples(bank, 0, count=4), bank, spec,
                                  labels_by_id=labels, target_class=0)
    by_id = {row["id"]: row["predicted_class"] for row in annotated}
    assert by_id == {"i0": "normal", "i1": "pneumonia", "i2": "pneumonia", "i3": "normal"}


@pytest.mark.parametrize("architecture", ["resnet18", "densenet121"])
def test_saved_pneumonia_predictions_match_checkpoint_threshold_rule(architecture):
    from pathlib import Path
    import pandas as pd

    root = Path(__file__).resolve().parents[2]
    spec_path = root / "model_specs" / f"pneumonia_{architecture}.json"
    pred_path = root / "medcnn_runs" / f"{architecture}_full" / "predictions.csv"
    if not spec_path.exists() or not pred_path.exists():
        pytest.skip("Local pneumonia example artifacts unavailable")
    spec = read_spec(spec_path)
    if not spec.checkpoint.exists():
        pytest.skip("Local pneumonia checkpoint unavailable")
    frame = pd.read_csv(pred_path)
    assert len(frame) == 624
    p_pos = frame["probability"].to_numpy(dtype=np.float64)
    probs = np.column_stack([1.0 - p_pos, p_pos])
    predicted, resolved = predict_classes(probs, spec)
    assert resolved is not None and resolved > 0.5
    np.testing.assert_array_equal(predicted, frame["prediction"].to_numpy(dtype=int))


class _ScaleCNN(nn.Module):
    """Minimal 2-class CNN with deterministic weights for edit_map tests."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 1, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[0, 0, 0, 0] = 1.0
            self.conv.weight[1, 1, 0, 0] = 1.0

    def forward(self, x):
        return self.conv(x).mean((2, 3))


class _NestedOtherModelCNN(nn.Module):
    """Calls shared layer, invokes another model via logits(), then calls shared again."""

    def __init__(self, other_model):
        super().__init__()
        self.shared = nn.Conv2d(3, 3, 1, bias=False)
        with torch.no_grad():
            self.shared.weight.zero_()
            for i in range(3):
                self.shared.weight[i, i, 0, 0] = 1.0
        self._other = other_model

    def forward(self, x):
        h = self.shared(x)
        _ = logits(self._other, x)
        h = self.shared(h)
        return h.mean((2, 3))[:, :2]


class _FailingAfterLayerCNN(nn.Module):
    """Raises after the edited layer when fail_flag is True."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 1, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[0, 0, 0, 0] = 1.0
            self.conv.weight[1, 1, 0, 0] = 1.0
        self.should_fail = False

    def forward(self, x):
        h = self.conv(x)
        if self.should_fail:
            raise RuntimeError("Downstream failure after layer")
        return h.mean((2, 3))


class _ConditionalBranchCNN(nn.Module):
    """Calls self.branch only when input mean > 0.5."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 2, 1, bias=False)
        self.branch = nn.Conv2d(2, 2, 1, bias=False)
        with torch.no_grad():
            self.stem.weight.zero_()
            self.stem.weight[0, 0, 0, 0] = 1.0
            self.stem.weight[1, 1, 0, 0] = 1.0
            self.branch.weight.zero_()
            self.branch.weight[0, 0, 0, 0] = 2.0
            self.branch.weight[1, 1, 0, 0] = 2.0

    def forward(self, x):
        h = self.stem(x)
        if float(x.mean()) > 0.5:
            h = self.branch(h)
        return h.mean((2, 3))


def test_overlapping_edit_map_contexts_cleanup_and_baseline():
    model_a = _ScaleCNN().eval()
    model_b = _ScaleCNN().eval()
    x = torch.ones(1, 3, 4, 4)
    base_a = model_a(x).clone()
    base_b = model_b(x).clone()

    # Normal inner exit before either model runs
    with edit_map(model_a.conv, lambda out: out.mul_(2.0), model=model_a):
        with edit_map(model_b.conv, lambda out: out.mul_(3.0), model=model_b):
            pass
        assert not model_b.conv._forward_hooks
        edited_a = model_a(x)
        torch.testing.assert_close(edited_a, base_a * 2.0)

    assert not model_a.conv._forward_hooks and not model_b.conv._forward_hooks
    assert not model_a._forward_hooks and not model_a._forward_pre_hooks
    assert not model_b._forward_hooks and not model_b._forward_pre_hooks
    torch.testing.assert_close(model_a(x), base_a, rtol=0, atol=0)
    torch.testing.assert_close(model_b(x), base_b, rtol=0, atol=0)

    # Exception in inner context still cleans up both contexts cleanly
    with edit_map(model_a.conv, lambda out: out.mul_(2.0), model=model_a):
        with pytest.raises(RuntimeError, match="inner boom"):
            with edit_map(model_b.conv, lambda out: out.mul_(3.0), model=model_b):
                raise RuntimeError("inner boom")
        assert not model_b.conv._forward_hooks
        torch.testing.assert_close(model_a(x), base_a * 2.0)

    assert not model_a.conv._forward_hooks and not model_b.conv._forward_hooks
    torch.testing.assert_close(model_a(x), base_a, rtol=0, atol=0)
    torch.testing.assert_close(model_b(x), base_b, rtol=0, atol=0)


def test_edit_map_forward_boundaries_other_model_and_exception_retry():
    x = torch.ones(1, 3, 4, 4)

    # Case 1: layer-only edit_map(layer, transform) must either work for two
    # direct model(x) calls or fail explicitly at context entry (never on 2nd call).
    model = _ScaleCNN().eval()
    base = model(x).clone()
    with pytest.raises(ValueError, match="model"):
        with edit_map(model.conv, lambda out: out.mul_(2.0)):
            pass
    assert not model.conv._forward_hooks

    # With owning model, two direct model(x) calls both succeed and receive the edit
    with edit_map(model.conv, lambda out: out.mul_(2.0), model=model):
        torch.testing.assert_close(model(x), base * 2.0)
        torch.testing.assert_close(model(x), base * 2.0)
    assert not model.conv._forward_hooks
    torch.testing.assert_close(model(x), base, rtol=0, atol=0)

    # Case 2: nested logits(other_model, ...) must NOT reset active model's counter
    other = _ScaleCNN().eval()
    nested = _NestedOtherModelCNN(other).eval()
    nested_base = nested(x).clone()
    with pytest.raises(ValueError, match="multiple times|reused"):
        with edit_map(nested.shared, lambda out: out.mul_(2.0), model=nested):
            nested(x)
    assert not nested.shared._forward_hooks
    torch.testing.assert_close(nested(x), nested_base, rtol=0, atol=0)

    # Case 3: exception after edited layer is caught inside context, then retry succeeds
    flaky = _FailingAfterLayerCNN().eval()
    flaky_base = flaky(x).clone()
    with edit_map(flaky.conv, lambda out: out.mul_(2.0), model=flaky):
        flaky.should_fail = True
        with pytest.raises(RuntimeError, match="Downstream failure"):
            flaky(x)
        flaky.should_fail = False
        torch.testing.assert_close(flaky(x), flaky_base * 2.0)
    assert not flaky.conv._forward_hooks
    torch.testing.assert_close(flaky(x), flaky_base, rtol=0, atol=0)


def test_patching_requires_real_activation_from_both_donor_and_recipient(tmp_path):
    model = _ConditionalBranchCNN().eval()
    spec = ModelSpec("Cond", "toy_cnn_test", tmp_path / "unused.pt", ("a", "b"), (4, 4))
    high = torch.full((3, 4, 4), 0.9)  # enters self.branch
    low = torch.full((3, 4, 4), 0.1)   # skips self.branch
    base_high = predict_image(model, high, spec)
    base_low = predict_image(model, low, spec)

    # Donor enters branch, recipient skips branch -> must reject identifying recipient & 0 calls
    with pytest.raises(ValueError, match=r"branch.*recipient.*0|recipient.*branch.*0"):
        patch_activations(model, spec, recipient=low, donor=high, layer_name="branch")
    assert not model.branch._forward_hooks
    np.testing.assert_array_equal(predict_image(model, high, spec), base_high)
    np.testing.assert_array_equal(predict_image(model, low, spec), base_low)

    # Reverse: donor skips branch, recipient enters branch -> must reject identifying donor & 0 calls
    with pytest.raises(ValueError, match=r"branch.*donor.*0|donor.*branch.*0"):
        patch_activations(model, spec, recipient=high, donor=low, layer_name="branch")
    assert not model.branch._forward_hooks
    np.testing.assert_array_equal(predict_image(model, high, spec), base_high)
    np.testing.assert_array_equal(predict_image(model, low, spec), base_low)

    # Both invoke branch once -> succeeds with exact same-image restoration
    high2 = torch.full((3, 4, 4), 0.8)
    result = patch_activations(model, spec, recipient=high, donor=high2, layer_name="branch")
    np.testing.assert_array_equal(result["original"], result["control"])
    assert not model.branch._forward_hooks


def test_checkpoint_threshold_scalar_tensor_absent_and_malformed(tmp_path):
    # Scalar tensor threshold
    tensor_ckpt = tmp_path / "tensor_thresh.pt"
    torch.save({"state_dict": {}, "threshold": torch.tensor(0.8)}, tensor_ckpt)
    spec = ModelSpec("TensorThresh", "toy_cnn_test", tensor_ckpt, ("neg", "pos"), (16, 16))
    resolved = checkpoint_threshold(spec)
    assert resolved == pytest.approx(0.8)
    probs = np.array([[0.35, 0.65], [1.0 - resolved, resolved], [0.1, 0.9]], dtype=np.float64)
    preds, _ = predict_classes(probs, spec)
    assert preds.tolist() == [0, 1, 1]

    # Absent threshold -> None (argmax fallback)
    absent_ckpt = tmp_path / "absent.pt"
    torch.save({"state_dict": {}}, absent_ckpt)
    absent_spec = ModelSpec("Absent", "toy_cnn_test", absent_ckpt, ("neg", "pos"), (16, 16))
    assert checkpoint_threshold(absent_spec) is None
    preds_absent, _ = predict_classes(probs, absent_spec)
    assert preds_absent.tolist() == [1, 1, 1]

    # Malformed thresholds must raise clear ValueError
    for name, bad_value in (
        ("multi_elem", torch.tensor([0.5, 0.7])),
        ("nan_tensor", torch.tensor(float("nan"))),
        ("nan_float", float("nan")),
        ("out_of_range", torch.tensor(1.5)),
        ("negative", -0.1),
        ("bool_val", True),
        ("bool_tensor", torch.tensor(True)),
        ("string_val", "0.5"),
    ):
        bad_ckpt = tmp_path / f"{name}.pt"
        torch.save({"state_dict": {}, "threshold": bad_value}, bad_ckpt)
        bad_spec = ModelSpec(name, "toy_cnn_test", bad_ckpt, ("neg", "pos"), (16, 16))
        with pytest.raises(ValueError, match="threshold"):
            checkpoint_threshold(bad_spec)


class _BufferThresholdCNN(nn.Module):
    """Binary CNN that registers a model buffer literally named `threshold`."""

    def __init__(self, buffer_value):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 1, bias=False)
        self.register_buffer("threshold", torch.as_tensor(buffer_value, dtype=torch.float32))

    def forward(self, x):
        return self.conv(x).mean((2, 3))


class _SharedIdentityCNN(nn.Module):
    """CNN wrapping a caller-supplied shared module."""

    def __init__(self, shared_layer):
        super().__init__()
        self.shared = shared_layer

    def forward(self, x):
        return self.shared(x).mean((2, 3))[:, :2]


def test_bare_state_dict_threshold_buffer_vs_wrapper_metadata(tmp_path):
    probs = np.array([[0.35, 0.65], [0.20, 0.80]], dtype=np.float64)

    # 1. Bare state_dict with vector buffer named 'threshold' -> uses argmax (no error)
    vec_model = _BufferThresholdCNN([0.2, 0.9])
    vec_ckpt = tmp_path / "bare_vector_buffer.pt"
    torch.save(vec_model.state_dict(), vec_ckpt)
    vec_spec = ModelSpec("BareVec", "toy_cnn_test", vec_ckpt, ("neg", "pos"), (16, 16))
    assert checkpoint_threshold(vec_spec) is None
    preds_vec, _ = predict_classes(probs, vec_spec)
    assert preds_vec.tolist() == [1, 1]

    # 2. Bare state_dict with scalar buffer 0.8 -> ignored as model state, uses argmax
    scalar_model = _BufferThresholdCNN(0.8)
    bare_ckpt = tmp_path / "bare_scalar_buffer.pt"
    torch.save(scalar_model.state_dict(), bare_ckpt)
    bare_spec = ModelSpec("BareScalar", "toy_cnn_test", bare_ckpt, ("neg", "pos"), (16, 16))
    assert checkpoint_threshold(bare_spec) is None
    preds_bare, _ = predict_classes(probs, bare_spec)
    assert preds_bare.tolist() == [1, 1]  # 0.65 predicted positive under argmax

    # 3. Wrapped checkpoint with same model state + outer threshold 0.8 -> 0.65 is negative
    wrapped_ckpt = tmp_path / "wrapped_threshold.pt"
    torch.save({"state_dict": scalar_model.state_dict(), "threshold": 0.8}, wrapped_ckpt)
    wrapped_spec = ModelSpec("Wrapped", "toy_cnn_test", wrapped_ckpt, ("neg", "pos"), (16, 16))
    assert checkpoint_threshold(wrapped_spec) == pytest.approx(0.8)
    preds_wrapped, _ = predict_classes(probs, wrapped_spec)
    assert preds_wrapped.tolist() == [0, 1]

    # 4. Wrapped checkpoint with malformed outer threshold still raises ValueError
    bad_wrapped = tmp_path / "bad_wrapped.pt"
    torch.save({"state_dict": scalar_model.state_dict(), "threshold": "bad"}, bad_wrapped)
    bad_spec = ModelSpec("BadWrapped", "toy_cnn_test", bad_wrapped, ("neg", "pos"), (16, 16))
    with pytest.raises(ValueError, match="threshold"):
        checkpoint_threshold(bad_spec)


def test_edit_map_scoped_to_owning_model_active_forward():
    shared = nn.Identity()
    model_a = _SharedIdentityCNN(shared).eval()
    model_b = _SharedIdentityCNN(shared).eval()
    x = torch.ones(1, 3, 4, 4)
    base_a = model_a(x).clone()
    base_b = model_b(x).clone()
    assert torch.allclose(base_a, torch.ones(1, 2))
    assert torch.allclose(base_b, torch.ones(1, 2))

    # Open edit context for A only; run B -> A -> B
    with edit_map(shared, lambda out: out.mul_(2.0), model=model_a):
        out_b1 = model_b(x)
        out_a = model_a(x)
        out_b2 = model_b(x)
    torch.testing.assert_close(out_b1, base_b, rtol=0, atol=0)
    torch.testing.assert_close(out_a, base_a * 2.0, rtol=0, atol=0)
    torch.testing.assert_close(out_b2, base_b, rtol=0, atol=0)

    # After exit, both models reproduce baseline and have no remaining hooks
    assert not shared._forward_hooks
    assert not model_a._forward_hooks and not model_a._forward_pre_hooks
    assert not model_b._forward_hooks and not model_b._forward_pre_hooks
    torch.testing.assert_close(model_a(x), base_a, rtol=0, atol=0)
    torch.testing.assert_close(model_b(x), base_b, rtol=0, atol=0)
