"""Streamlit AppTest checks for the five workbench improvements."""

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from medcnn.catalog import DatasetHandle, import_dataset, list_datasets, register_model
from medcnn.general_experiments import run_experiment, save_experiment
from medcnn.tests.test_workbench import ReusedModuleCNN
from medcnn.workbench import FACTORIES, load_model, read_spec, register_factory


def _widget(widgets, label):
    return next(w for w in widgets if w.label == label)


def _save_solid(path, rgb, peak=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((24, 24, 3), rgb, dtype=np.uint8)
    if peak is not None:
        y, x, color = peak
        arr[y, x] = color
    Image.fromarray(arr).save(path)


class DeterministicMistakeCNN(nn.Module):
    """3-class CNN where bright red channel activates channel 0 strongly,
    while green channel drives class 1 ('b') probability."""

    def __init__(self, classes=3):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 1, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            # channel 0 tracks red (input 0)
            self.conv.weight[0, 0, 0, 0] = 1.0
            # channel 1 tracks green (input 1)
            self.conv.weight[1, 1, 0, 0] = 1.0
            # channel 2 tracks blue (input 2)
            self.conv.weight[2, 2, 0, 0] = 1.0
            # channel 3 tracks red + blue
            self.conv.weight[3, 0, 0, 0] = 0.5
            self.conv.weight[3, 2, 0, 0] = 0.5
        self.classifier = nn.Linear(4, classes)
        with torch.no_grad():
            self.classifier.weight.zero_()
            self.classifier.bias.zero_()
            # class 0 ('a'): low green, low red
            self.classifier.weight[0, 2] = 4.0
            # class 1 ('b'): high green (channel 1)
            self.classifier.weight[1, 1] = 10.0
            # class 2 ('c'): negative bias so never predicted
            self.classifier.bias[2] = -10.0

    def forward(self, x):
        h = self.conv(x)
        return self.classifier(h.mean((2, 3)))


def _app_script():
    root = Path(__file__).resolve().parents[2]
    script = root / "medcnn_app.py"
    return script if script.exists() else root / "app.py"


def test_feature_discovery_confident_mistakes_and_donor_handoff_in_streamlit(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import medcnn.workbench_ui as workbench_ui

    if "mistake_test_cnn" not in FACTORIES:
        register_factory("mistake_test_cnn", DeterministicMistakeCNN)

    root = tmp_path / "workspace_registry"
    weights = tmp_path / "mistake.pt"
    torch.save(DeterministicMistakeCNN(3).state_dict(), weights)
    register_model("Mistake CNN", "mistake_test_cnn", weights,
                   ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)
    register_model("Second CNN", "mistake_test_cnn", weights,
                   ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)

    source = tmp_path / "images"
    # Train and val splits
    for split, base in (("train", 10), ("val", 60)):
        for cls_idx, label in enumerate(("a", "b", "c")):
            for i in range(3):
                _save_solid(source / split / label / f"{i}.png",
                            (base + cls_idx * 15 + i, base + 5 + i, base + 10 + i))
    # Test split: 9 true 'b' images with high red (high ch 0 activation) and moderate green,
    # plus 1 true 'a' image with low red (outside top-8 on ch 0!) and very high green ->
    # confidently misclassified as 'b', with a sharp blue peak at (5, 9) for ch 2!
    for i in range(9):
        _save_solid(source / "test" / "b" / f"b_{i}.png", (200 + i * 5, 160, 20))
    _save_solid(source / "test" / "a" / "mistake.png", (10, 250, 20), peak=(5, 9, (10, 250, 255)))
    _save_solid(source / "test" / "c" / "c_0.png", (15, 20, 220))

    import_dataset("Mistake dataset", "folder", source, root=root, split_mode="existing")

    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(_app_script(), default_timeout=120).run()
    assert not app.exception

    # Go to Feature Discovery (target defaults to 'b', index 1)
    _widget(app.sidebar.radio, "Analysis").set_value("Feature Discovery").run()
    assert not app.exception

    # Extract activations across all 11 test images
    _widget(app.button, "Extract activations").click().run()
    assert not app.exception

    # Spy on extract_bank to verify changing filter reuses cached probabilities
    extract_calls = []
    real_extract = workbench_ui.extract_bank
    def counting_extract(*args, **kwargs):
        extract_calls.append(1)
        return real_extract(*args, **kwargs)
    monkeypatch.setattr(workbench_ui, "extract_bank", counting_extract)

    # Filter to confident false positives for target 'b'
    _widget(app.radio, "Browse examples").set_value("Confident false positives for target").run()
    assert not app.exception
    assert len(extract_calls) == 0, "Filtering should reuse cached probabilities without re-running extract_bank"
    assert any("1 of 11 inspected images" in c.value for c in app.caption)
    chosen_box = _widget(app.selectbox, "Show activation map for")
    assert chosen_box.options == ["test:test/a/mistake.png"]

    # Switch to non-default channel 2 and verify peak coordinates (9, 5)
    _widget(app.number_input, "Channel").set_value(2).run()
    assert not app.exception
    assert any("test:test/a/mistake.png" in c.value and "Peak (9, 5)" in c.value
               for c in app.caption)

    # Empty state when target has no false positives ('c')
    _widget(app.sidebar.selectbox, "Target class").set_value("c").run()
    assert not app.exception
    assert any("No inspected images were misclassified as c." in item.value for item in app.info)

    # Switch back to 'b' and send mistake image + channel 2 into Activation Patching
    _widget(app.sidebar.selectbox, "Target class").set_value("b").run()
    _widget(app.number_input, "Channel").set_value(2).run()
    _widget(app.button, "Use as patch donor").click().run()
    assert not app.exception

    assert _widget(app.sidebar.radio, "Analysis").value == "Activation Patching"
    assert _widget(app.checkbox, "Transfer entire layer").value is False
    assert _widget(app.number_input, "Channel to transfer").value == 2
    assert any("test:test/a/mistake.png" in item.value for item in app.info)

    # Choose a different recipient (index 1) and run the patch
    _widget(app.number_input, "Test image position").set_value(1).run()
    _widget(app.button, "Patch and compare").click().run()
    assert not app.exception
    assert any(
        "Donor: **test:test/a/mistake.png**" in c.value
        and "Channels: [2]" in c.value
        and "Target: **b**" in c.value
        for c in app.caption
    )
    # Verify same-image control reproduces baseline in session state
    _, patch_result = app.session_state["wb_patch"]
    np.testing.assert_array_equal(patch_result["original"], patch_result["control"])

    # Switch model in workspace -> old donor must be invalidated
    model_selector = _widget(app.selectbox, "Model")
    other_index = next(i for i, name in enumerate(model_selector.options) if "Second CNN" in name)
    model_selector.select_index(other_index).run()
    assert not app.exception
    assert "wb_patch_donor_override" not in app.session_state


def test_reused_module_ui_guard_in_streamlit(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    if "reused_ui_cnn" not in FACTORIES:
        register_factory("reused_ui_cnn", ReusedModuleCNN)

    root = tmp_path / "workspace_registry"
    weights = tmp_path / "reused.pt"
    torch.manual_seed(5)
    torch.save(ReusedModuleCNN(3).state_dict(), weights)
    register_model("Reused UI CNN", "reused_ui_cnn", weights,
                   ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)

    source = tmp_path / "images"
    for split, base in (("train", 10), ("val", 70), ("test", 130)):
        for cls_idx, label in enumerate(("a", "b", "c")):
            for i in range(3):
                _save_solid(source / split / label / f"{i}.png",
                            (base + cls_idx * 20 + i, base + 10 + i, base + 5 + i))
    import_dataset("Reused dataset", "folder", source, root=root, split_mode="existing")

    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(_app_script(), default_timeout=120).run()
    assert not app.exception

    # Model Inspector shows calls count in layer table
    layer_df = app.dataframe[0].value
    assert "calls" in layer_df.columns and "editable" in layer_df.columns
    shared_row = layer_df[layer_df["layer"] == "shared"].iloc[0]
    single_row = layer_df[layer_df["layer"] == "single"].iloc[0]
    assert int(shared_row["calls"]) == 2 and bool(shared_row["editable"]) is False
    assert int(single_row["calls"]) == 1 and bool(single_row["editable"]) is True

    # Select reused layer 'shared'
    _widget(app.sidebar.selectbox, "Feature layer").set_value("shared").run()
    _widget(app.sidebar.radio, "Analysis").set_value("Feature Discovery").run()
    assert not app.exception
    assert any("invocation 2 of 2" in item.value for item in app.info)

    # Activation Patching blocks edits on 'shared'
    _widget(app.sidebar.radio, "Analysis").set_value("Activation Patching").run()
    assert not app.exception
    assert any("blocked" in w.value.lower() and "2 times" in w.value for w in app.warning)
    assert _widget(app.button, "Patch and compare").disabled is True


def test_reopen_saved_experiment_after_restart_without_inference(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    import medcnn.management_ui as management_ui
    import medcnn.workbench as wb
    import medcnn.workbench_ui as workbench_ui

    if "saved_ui_cnn" not in FACTORIES:
        register_factory("saved_ui_cnn", DeterministicMistakeCNN)

    # Put BOTH a ready model+dataset pair AND saved runs in the SAME registry!
    fresh_root = tmp_path / "workspace_registry"
    weights = tmp_path / "w.pt"
    torch.save(DeterministicMistakeCNN(3).state_dict(), weights)
    spec_path = register_model("Saved Model", "saved_ui_cnn", weights,
                               ["a", "b", "c"], (24, 24),
                               mean=(0, 0, 0), std=(1, 1, 1), root=fresh_root)
    source = tmp_path / "images"
    for split, base in (("train", 10), ("val", 70), ("test", 130)):
        for cls_idx, label in enumerate(("a", "b", "c")):
            for i in range(3):
                _save_solid(source / split / label / f"{i}.png",
                            (base + cls_idx * 20 + i, base + 10 + i, base + 5 + i))
    manifest = import_dataset("Saved Data", "folder", source, root=fresh_root, split_mode="existing")
    entry = next(row for row in list_datasets(fresh_root) if row["path"] == manifest)
    spec = read_spec(spec_path)
    raw, report, config = run_experiment(
        load_model(spec), spec, DatasetHandle(entry), "conv", 1,
        kind="ablation", sample_size=4, repeats=2, seed=7,
        reference_size=6, bootstrap_draws=200, cache_dir=None,
    )

    saved_dir = save_experiment(raw, report, config, root=fresh_root)
    before_bytes = {
        name: (saved_dir / name).read_bytes()
        for name in ("config.json", "summary.json", "per_image.csv", "comparison.png")
    }
    # Add a malformed run ("mean_effect": "invalid"), a missing-file run, and a staging dir
    malformed_dir = fresh_root / "experiments" / "0000-malformed"
    malformed_dir.mkdir(parents=True)
    (malformed_dir / "config.json").write_bytes(before_bytes["config.json"])
    (malformed_dir / "summary.json").write_text('{"mean_effect": "invalid"}', encoding="utf-8")
    (malformed_dir / "per_image.csv").write_bytes(before_bytes["per_image.csv"])
    (malformed_dir / "comparison.png").write_bytes(before_bytes["comparison.png"])
    (fresh_root / "experiments" / "corrupt-run").mkdir(parents=True)
    (fresh_root / "experiments" / ".interrupted-write").mkdir(parents=True)

    # Instrument the exact functions the UI calls for model loading, dataset init, and inference
    calls = []
    def _forbid(name):
        def _fn(*_args, **_kwargs):
            calls.append(name)
            raise AssertionError(f"{name} must not run when opening saved experiments")
        return _fn

    monkeypatch.setattr(management_ui, "load_model", _forbid("management_ui.load_model"))
    monkeypatch.setattr(management_ui, "DatasetHandle", _forbid("management_ui.DatasetHandle"))
    monkeypatch.setattr(management_ui, "validate_pair", _forbid("management_ui.validate_pair"))
    monkeypatch.setattr(workbench_ui, "load_model", _forbid("workbench_ui.load_model"))
    monkeypatch.setattr(workbench_ui, "predict_image", _forbid("workbench_ui.predict_image"))
    monkeypatch.setattr(wb, "load_model", _forbid("workbench.load_model"))
    monkeypatch.setattr(wb, "logits", _forbid("workbench.logits"))
    monkeypatch.chdir(tmp_path)

    # Enter Saved experiments directly in a fresh session (no live analysis executed!)
    app = AppTest.from_file(_app_script(), default_timeout=120)
    app.query_params["view"] = "saved"
    app.run()
    assert not app.exception
    assert calls == []
    assert any("1 saved experiment folder(s) could not be opened" in w.value for w in app.warning)

    # First option is 0000-malformed: opening it must NOT raise an uncaught exception
    selector = _widget(app.selectbox, "Saved experiment run")
    assert len(selector.options) == 2
    assert selector.value["run_dir"] == "0000-malformed"
    assert any("Malformed summary.json" in e.value for e in app.error)

    # Switch to the healthy run in the same session and toggle sorting
    healthy_index = next(i for i, opt in enumerate(selector.options) if saved_dir.name in opt)
    selector.select_index(healthy_index).run()
    assert not app.exception
    assert calls == []
    summary_df = app.dataframe[0].value
    assert summary_df.iloc[0]["mean_effect"] == pytest.approx(report["mean_effect"])
    per_image_df = app.dataframe[1].value
    assert len(per_image_df) == len(raw)
    assert np.all(np.diff(per_image_df["effect"].abs().to_numpy()) <= 1e-12)

    _widget(app.checkbox, "Sort per-image rows by |effect| (retaining sign)").set_value(False).run()
    assert not app.exception
    assert calls == []

    # Artifacts remain untouched on disk
    for name, expected in before_bytes.items():
        assert (saved_dir / name).read_bytes() == expected


def test_uploaded_discovery_images_handoff_to_patching_with_paired_dataset(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from io import BytesIO
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    if "upload_handoff_cnn" not in FACTORIES:
        register_factory("upload_handoff_cnn", DeterministicMistakeCNN)

    root = tmp_path / "workspace_registry"
    weights = tmp_path / "up.pt"
    torch.save(DeterministicMistakeCNN(3).state_dict(), weights)
    register_model("Upload Model A", "upload_handoff_cnn", weights,
                   ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)
    register_model("Upload Model B", "upload_handoff_cnn", weights,
                   ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)

    source = tmp_path / "images"
    for split, base in (("train", 10), ("val", 70), ("test", 130)):
        for cls_idx, label in enumerate(("a", "b", "c")):
            for i in range(3):
                _save_solid(source / split / label / f"{i}.png",
                            (base + cls_idx * 20 + i, base + 10 + i, base + 5 + i))
    import_dataset("Upload Paired Data", "folder", source, root=root, split_mode="existing")

    class _FakeUpload:
        def __init__(self, name, rgb):
            self.name = name
            buf = BytesIO()
            Image.fromarray(np.full((24, 24, 3), rgb, dtype=np.uint8)).save(buf, format="PNG")
            self._data = buf.getvalue()

        def getvalue(self):
            return self._data

    fake_files = [_FakeUpload("up_low.png", (30, 40, 50)),
                  _FakeUpload("up_high.png", (200, 220, 240))]
    orig_uploader = st.file_uploader
    def _patched_uploader(label, *args, **kwargs):
        if kwargs.get("key") == "wb_feature_files":
            return fake_files
        return orig_uploader(label, *args, **kwargs)
    monkeypatch.setattr(st, "file_uploader", _patched_uploader)
    monkeypatch.chdir(tmp_path)

    app = AppTest.from_file(_app_script(), default_timeout=120).run()
    assert not app.exception
    _widget(app.sidebar.radio, "Analysis").set_value("Feature Discovery").run()
    _widget(app.radio, "Discovery image source").set_value("Uploaded images").run()
    assert not app.exception

    _widget(app.button, "Extract activations").click().run()
    assert not app.exception
    _widget(app.number_input, "Channel").set_value(2).run()
    assert not app.exception

    chosen_upload_id = _widget(app.selectbox, "Show activation map for").value
    assert chosen_upload_id.startswith("upload:up_high.png:")

    _widget(app.button, "Use as patch donor").click().run()
    assert not app.exception
    assert _widget(app.sidebar.radio, "Analysis").value == "Activation Patching"
    assert _widget(app.checkbox, "Transfer entire layer").value is False
    assert _widget(app.number_input, "Channel to transfer").value == 2
    assert any(chosen_upload_id in item.value for item in app.info)

    # Patch a paired dataset recipient with the uploaded donor
    _widget(app.button, "Patch and compare").click().run()
    assert not app.exception
    assert any(
        f"Donor: **{chosen_upload_id}**" in c.value
        and "Channels: [2]" in c.value
        and "Target: **b**" in c.value
        for c in app.caption
    )
    _, patch_result = app.session_state["wb_patch"]
    np.testing.assert_array_equal(patch_result["original"], patch_result["control"])

    # Switching model pair clears the uploaded donor
    model_selector = _widget(app.selectbox, "Model")
    other_idx = next(i for i, name in enumerate(model_selector.options) if "Upload Model B" in name)
    model_selector.select_index(other_idx).run()
    assert not app.exception
    assert "wb_patch_donor_override" not in app.session_state


def test_ranking_stability_in_streamlit(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    if "stability_ui_cnn" not in FACTORIES:
        register_factory("stability_ui_cnn", DeterministicMistakeCNN)

    root = tmp_path / "workspace_registry"
    weights = tmp_path / "stab.pt"
    torch.save(DeterministicMistakeCNN(3).state_dict(), weights)
    register_model("Stability CNN", "stability_ui_cnn", weights,
                   ["a", "b", "c"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)
    source = tmp_path / "images"
    for split, count, base in (("train", 6, 10), ("val", 2, 70), ("test", 2, 130)):
        for cls_idx, label in enumerate(("a", "b", "c")):
            for i in range(count):
                _save_solid(source / split / label / f"{i}.png",
                            (base + cls_idx * 20 + i, base + 10 + i, base + 5 + i))
    import_dataset("Stability Data", "folder", source, root=root, split_mode="existing")

    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(_app_script(), default_timeout=120).run()
    assert not app.exception
    _widget(app.sidebar.radio, "Analysis").set_value("Dataset Experiments").run()
    _widget(app.selectbox, "Experiment type").set_value("ranking_stability").run()
    assert not app.exception
    _widget(app.button, "Run dataset experiment").click().run()
    assert not app.exception
    assert any("Completed 5 training-only draws" in s.value for s in app.success)
    assert len(app.dataframe) >= 2


class _BinaryAtomicCNN(nn.Module):
    """Binary CNN whose positive-class logit is controlled by input intensity."""

    def __init__(self, classes=2):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 1, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[0, 0, 0, 0] = 1.0
            self.conv.weight[1, 1, 0, 0] = 1.0
        self.classifier = nn.Linear(2, classes)
        with torch.no_grad():
            self.classifier.weight.zero_()
            self.classifier.bias.zero_()
            # Produce positive probability ~0.65 for mid-gray images
            self.classifier.bias[1] = 0.62

    def forward(self, x):
        return self.classifier(self.conv(x).mean((2, 3)))


def test_atomic_model_switching_on_malformed_threshold_in_streamlit(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    if "atomic_bin_cnn" not in FACTORIES:
        register_factory("atomic_bin_cnn", _BinaryAtomicCNN)

    root = tmp_path / "workspace_registry"
    state = _BinaryAtomicCNN(2).state_dict()

    # 1. Valid binary model with checkpoint threshold 0.73
    good_ckpt = tmp_path / "good_thresh.pt"
    torch.save({"state_dict": state, "threshold": 0.73}, good_ckpt)
    register_model("01 Valid Threshold", "atomic_bin_cnn", good_ckpt,
                   ["neg", "pos"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)

    # 2. Loadable binary model whose wrapper has malformed threshold "bad"
    bad_ckpt = tmp_path / "bad_thresh.pt"
    torch.save({"state_dict": state, "threshold": "bad"}, bad_ckpt)
    register_model("02 Malformed Threshold", "atomic_bin_cnn", bad_ckpt,
                   ["neg", "pos"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)

    # 3. Valid binary model with no decision metadata (argmax)
    plain_ckpt = tmp_path / "plain_state.pt"
    torch.save(state, plain_ckpt)
    register_model("03 Argmax Plain", "atomic_bin_cnn", plain_ckpt,
                   ["neg", "pos"], (24, 24), mean=(0, 0, 0), std=(1, 1, 1), root=root)

    source = tmp_path / "images"
    for split, base in (("train", 10), ("val", 70), ("test", 130)):
        for cls_idx, label in enumerate(("neg", "pos")):
            for i in range(3):
                _save_solid(source / split / label / f"{i}.png",
                            (base + cls_idx * 20 + i, base + 10 + i, base + 5 + i))
    import_dataset("Atomic Data", "folder", source, root=root, split_mode="existing")

    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(_app_script(), default_timeout=120).run()
    assert not app.exception
    assert app.session_state["wb_threshold"] == pytest.approx(0.73)

    # Switch to malformed-threshold model -> error shown, no analysis rendered
    model_selector = _widget(app.selectbox, "Model")
    bad_idx = next(i for i, name in enumerate(model_selector.options) if "02 Malformed Threshold" in name)
    model_selector.select_index(bad_idx).run()
    assert not app.exception
    assert any("Malformed checkpoint threshold" in e.value for e in app.error)
    assert not any(w.label == "Analysis" for w in app.sidebar.radio)

    # Rerun with malformed model still selected -> error MUST persist, still no analysis
    app.run()
    assert not app.exception
    assert any("Malformed checkpoint threshold" in e.value for e in app.error)
    assert not any(w.label == "Analysis" for w in app.sidebar.radio)

    # Switch back to valid 0.73 model -> threshold and Feature Discovery rule match 0.73
    good_idx = next(i for i, name in enumerate(model_selector.options) if "01 Valid Threshold" in name)
    _widget(app.selectbox, "Model").select_index(good_idx).run()
    assert not app.exception
    assert app.session_state["wb_threshold"] == pytest.approx(0.73)
    _widget(app.sidebar.radio, "Analysis").set_value("Feature Discovery").run()
    _widget(app.button, "Extract activations").click().run()
    assert not app.exception
    assert any("0.730000" in c.value for c in app.caption)
    # P(pos) ~ 0.65 < 0.73 -> all predicted 'neg'
    disc_df = app.dataframe[0].value
    assert set(disc_df["predicted_class"].tolist()) == {"neg"}

    # Switch to valid plain model with no decision metadata -> uses argmax (P(pos) ~ 0.65 -> 'pos')
    plain_idx = next(i for i, name in enumerate(model_selector.options) if "03 Argmax Plain" in name)
    _widget(app.selectbox, "Model").select_index(plain_idx).run()
    assert not app.exception
    assert app.session_state["wb_threshold"] is None
    _widget(app.sidebar.radio, "Analysis").set_value("Feature Discovery").run()
    _widget(app.button, "Extract activations").click().run()
    assert not app.exception
    assert any("argmax" in c.value for c in app.caption)
    plain_df = app.dataframe[0].value
    assert set(plain_df["predicted_class"].tolist()) == {"pos"}
