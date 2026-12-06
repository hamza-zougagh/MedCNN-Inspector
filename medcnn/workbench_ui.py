"""Streamlit workspaces for trusted local 2D CNNs."""

import hashlib
from io import BytesIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch
from torch.utils.data import Subset

from .concepts import concept_intervention, fit_concept
from .catalog import DatasetHandle
from .data import get_dataset
from .feature_discovery import (activation_overlay_figure, annotate_examples,
                                checkpoint_threshold, cluster_features,
                                estimate_training_mean, extract_bank,
                                false_positives, pca_projection,
                                prediction_rule, top_examples)
from .general_experiments import (run_experiment, run_ranking_stability,
                                  save_experiment, save_ranking_stability, summary_png)
from .interactions import interaction_experiment, manual_channel_ablation, network_png
from .patching import patch_activations, sensitivity_scan
from .studio import png_bytes as studio_png, run_studio
from .core import LAYERS
from .pneumoniamnist import loader, stratified_indices
from .utils import file_hash, workspace_path
from .workbench import (capture_map, device_of, discover_layer_info, discover_layers,
                        get_layer, edit_map, load_local_factories, load_model, logits,
                        predict_image, probabilities, preprocess, read_spec)


@st.cache_resource
def example_dataset():
    return get_dataset(download=True)[0]


def _uploaded_items(files, spec):
    items, images = [], {}
    for uploaded in files:
        data = uploaded.getvalue()
        if len(data) > 50_000_000:
            raise ValueError(f"Uploaded image {uploaded.name} exceeds 50 MB")
        name = f"upload:{uploaded.name}:{hashlib.sha256(data).hexdigest()[:12]}"
        with Image.open(BytesIO(data)) as source:
            if source.width * source.height > 25_000_000:
                raise ValueError(f"Uploaded image {uploaded.name} exceeds 25 megapixels")
            image = source.convert("RGB")
        items.append((name, preprocess(image, spec)))
        images[name] = image
    return items, images


def _select_image(spec, key, default_index=0, dataset=None):
    source = "Upload"
    if dataset is not None:
        source = st.radio("Image source", ("Paired dataset test", "Upload"),
                          horizontal=True, key=f"{key}_source")
    if source == "Paired dataset test":
        index = st.number_input("Test image position", 0, dataset.count("test") - 1,
                                min(default_index, dataset.count("test") - 1), key=f"{key}_index")
        image_id, image, _label = dataset.item("test", index)
        return image_id, image, preprocess(image, spec)
    uploaded = st.file_uploader("Upload PNG/JPEG image", type=("png", "jpg", "jpeg"),
                                key=f"{key}_upload")
    if uploaded is None:
        st.info("Upload an image to continue.")
        st.stop()
    try:
        items, images = _uploaded_items([uploaded], spec)
    except Exception as exc:
        st.error(f"Could not preprocess image: {exc}")
        st.stop()
    return items[0][0], next(iter(images.values())), items[0][1]


def _overlay(original, activation, channel, peak=None):
    return activation_overlay_figure(original, activation, channel, peak=peak)


def _figure_png(fig):
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=150, bbox_inches="tight")
    return stream.getvalue()


def _config(spec, dataset_id=None, **kwargs):
    return {"model": spec.name, "factory": spec.factory,
            "checkpoint_sha256": file_hash(spec.checkpoint),
            "paired_dataset": dataset_id,
            "preprocessing": {"input_size": spec.input_size,
                "channels": spec.input_channels, "mean": spec.mean, "std": spec.std},
            **kwargs}


def _reference_mean(model, spec, layer_name, dataset=None):
    cache_dir = workspace_path("workbench_cache/features")
    if dataset is not None:
        bar = st.progress(0, text="Preparing training-only reference mean")
        try:
            with st.spinner("Measuring training activations…"):
                return estimate_training_mean(
                    model, spec, layer_name, dataset=dataset,
                    cache_dir=cache_dir,
                    progress=lambda done, total: bar.progress(done / total),
                )
        except Exception as exc:
            st.error(f"Could not prepare training reference: {exc}")
            return None, []
        finally:
            bar.empty()
    files = st.file_uploader("Training reference images for mean replacement",
        type=("png", "jpg", "jpeg"), accept_multiple_files=True,
        key="wb_training_reference")
    if not files:
        st.info("Supply training-split reference images for mean replacement. Uploaded split provenance cannot be verified.")
        return None, []
    items, _ = _uploaded_items(files, spec)
    return estimate_training_mean(
        model, spec, layer_name, uploaded_items=items, cache_dir=cache_dir
    )


def _reused_module_notice(layer_name, calls):
    st.warning(
        f"Edits to `{layer_name}` are blocked because this module is invoked {calls} times "
        f"per forward pass. Editing a reused module modifies all {calls} invocations "
        "ambiguously. Choose a single-call layer in the sidebar to run interventions."
    )


def _dataset_experiments(model, spec, dataset, layer_name, shape, target_index, identity,
                         layer_calls=1):
    st.subheader("Dataset Experiments")
    st.write("Run matched interventions on held-out test images, or measure training-only channel-ranking stability. Reference statistics use training images; concept probes are evaluated on validation images.")
    kind = st.selectbox("Experiment type",
        ("ablation", "patching", "concept", "ranking_stability"),
        format_func=lambda value: {
            "ablation": "Channel ablation",
            "patching": "Activation patching",
            "concept": "Class-label concept direction",
            "ranking_stability": "Channel-ranking stability (training only)",
        }[value])
    if kind == "ranking_stability":
        st.write("Measures sensitivity of the training-split standardized channel ranking to the training reference sample. This study reads only training images and is separate from test-image intervention effect intervals.")
        if layer_calls > 1:
            st.info(f"Reused module: showing invocation {layer_calls} of {layer_calls} (last activation) for `{layer_name}`.")
        draws = st.slider("Training reference draws", 2, 10, 5)
        k_max = min(16, shape[1])
        k = (1 if k_max == 1 else st.slider("Top-k channels per draw", 1, k_max, min(4, k_max)))
        reference_size = st.slider("Training reference images", 4, 128, 32)
        seed = st.number_input("Dataset experiment seed", 0, 999999, 42)
        stability_key = (identity, layer_name, target_index, draws, k, reference_size, int(seed))
        if st.button("Run dataset experiment", type="primary"):
            try:
                bar = st.progress(0, text="Sampling training references and ranking channels")
                try:
                    draws_df, channel_df, config = run_ranking_stability(
                        model, spec, dataset, layer_name, target_index,
                        k=k, draws=draws, seed=int(seed), reference_size=reference_size,
                        progress=lambda done, total: bar.progress(
                            done / total, text=f"Completed draw {done}/{total}"
                        ),
                    )
                finally:
                    bar.empty()
                saved = save_ranking_stability(
                    draws_df, channel_df, config,
                    spec=spec, dataset=dataset, device=str(device_of(model)),
                )
                st.session_state.wb_ranking_stability = (stability_key, draws_df, channel_df, config, saved)
            except Exception as exc:
                st.error(f"Ranking stability study failed: {exc}")
        if ("wb_ranking_stability" in st.session_state and
            st.session_state.wb_ranking_stability[0] == stability_key):
            _, draws_df, channel_df, config, saved = st.session_state.wb_ranking_stability
            sizes = config["actual_reference_sizes"]
            size_text = str(sizes[0]) if len(set(sizes)) == 1 else ", ".join(map(str, sizes))
            st.success(
                f"Completed {config['draws']} training-only draws (actual reference size: {size_text}; "
                f"distinct reference sets: {config['distinct_reference_sets']} of {config['draws']}). "
                f"Saved locally to {saved}"
            )
            if config["distinct_reference_sets"] < config["draws"]:
                st.warning(
                    f"Only {config['distinct_reference_sets']} of {config['draws']} draws produced "
                    "distinct training reference sets because the available balanced training pool is small."
                )
            st.write("**Channel selection counts and frequencies across draws**")
            st.dataframe(channel_df, hide_index=True, width="stretch")
            st.write("**Top-k channels per training draw**")
            st.dataframe(draws_df, hide_index=True, width="stretch")
            st.download_button("Channel stability CSV", channel_df.to_csv(index=False),
                               "channel_stability.csv")
            st.download_button("Per-draw rankings CSV", draws_df.to_csv(index=False),
                               "ranking_draws.csv")
            st.download_button("Ranking stability config JSON", json.dumps(config, indent=2),
                               "ranking_stability_config.json")
        st.caption("Ranking stability measures sensitivity of channel selection to the training sample; keep it separate from test-image intervention effect intervals.")
        return
    if layer_calls > 1:
        _reused_module_notice(layer_name, layer_calls)
        return
    maximum = min(64, dataset.count("test"))
    minimum = 4 if kind == "patching" else 2
    if maximum < minimum:
        st.error(f"{kind.title()} needs at least {minimum} test images")
        return
    sample_size = (minimum if maximum == minimum else
                   st.slider("Test images per trial", minimum, maximum, min(8, maximum)))
    if maximum == minimum:
        st.caption(f"Test images per trial: {sample_size} (all available)")
    repeats = st.slider("Independent seeded trials", 1, 10, 3)
    seed = st.number_input("Dataset experiment seed", 0, 999999, 42)
    reference_size = (st.slider("Training reference images", 4, 128, 32)
                      if kind != "patching" else 32)
    bootstrap_draws = st.select_slider("Image bootstrap draws", (200, 500, 1000), value=500)
    channel_count, channels, method, alpha = 1, None, "zero", .5
    if kind == "ablation":
        if shape[1] < 2:
            st.error("A matched random-channel control needs a layer with at least two channels")
            return
        channel_count = st.slider("Target-associated channels", 1,
            min(16, shape[1] - 1), min(2, shape[1] - 1))
        method = st.radio("Dataset replacement", ("zero", "training_mean", "resample"), horizontal=True)
        if method == "resample":
            st.caption("Resample replaces selected channels with a training-split reference image's spatial activation map, preserving spatial structure closer to the activation manifold.")
    elif kind == "patching":
        channels = st.multiselect("Patch channels (1–16)", range(shape[1]), default=[0],
            key="dataset_patch_channels")
        st.caption("Each recipient receives an opposite-label donor patch. The random control uses a distinct donor with the same label and the same channels; a same-image patch checks baseline restoration.")
    else:
        alpha = st.number_input("Concept shift magnitude", min_value=.01,
                                 max_value=5.0, value=.5)
        st.warning("The direction is fitted from dataset class labels. It is a label-associated direction, not an automatically identified clinical concept.")
    key = (identity, layer_name, target_index, kind, sample_size, repeats, seed,
           reference_size, channel_count, tuple(channels or ()), method, alpha,
           bootstrap_draws)
    if st.button("Run dataset experiment", type="primary"):
        try:
            if kind == "patching" and not channels:
                raise ValueError("Select at least one channel to patch")
            bar = st.progress(0, text="Running matched test-image conditions")
            try:
                raw, report, config = run_experiment(model, spec, dataset,
                    layer_name, target_index, kind=kind, sample_size=sample_size,
                    repeats=repeats, seed=int(seed), reference_size=reference_size,
                    channel_count=channel_count, channels=channels, method=method,
                    alpha=alpha, bootstrap_draws=bootstrap_draws,
                    progress=lambda done, total: bar.progress(done / total,
                        text=f"Measured {done}/{total} image conditions"))
            finally:
                bar.empty()
            saved = save_experiment(
                raw, report, config,
                spec=spec, dataset=dataset, device=str(device_of(model)),
            )
            st.session_state.wb_dataset_study = (key, raw, report, config, saved)
        except Exception as exc:
            st.error(f"Dataset experiment failed: {exc}")
    if ("wb_dataset_study" in st.session_state and
        st.session_state.wb_dataset_study[0] == key):
        _, raw, report, config, saved = st.session_state.wb_dataset_study
        st.success(f"Measured {report['unique_test_images']} distinct test images across {report['trials']} trials. Saved locally to {saved}")
        st.metric("Mean target probability change", f"{report['mean_effect']:+.4f}",
                  help="Compared with the unchanged baseline on the same images")
        st.write(f"95% image-bootstrap interval: [{report['effect_ci_low']:+.4f}, {report['effect_ci_high']:+.4f}]")
        st.write(f"Intervention minus matched random: {report['mean_paired_control_difference']:+.4f} "
                 f"[{report['control_difference_ci_low']:+.4f}, {report['control_difference_ci_high']:+.4f}]")
        image_consistency = (f"{report['image_sign_consistency']:.0%}"
                             if report['image_sign_consistency'] is not None else "not defined")
        trial_consistency = (f"{report['trial_sign_consistency']:.0%}"
                             if report['trial_sign_consistency'] is not None else "not measurable")
        st.caption(f"{report['evidence_label'].capitalize()}. Image sign consistency {image_consistency}; "
                   f"trial sign consistency {trial_consistency}. "
                   f"Bootstrap unit: `{report.get('bootstrap_unit', 'image_id')}` (n={report.get('n_units', report['unique_test_images'])}).")
        if report.get("paired_control_p_value") is not None:
            dz_text = (f"{report['paired_control_cohens_dz']:+.3f}"
                       if report.get("paired_control_cohens_dz") is not None else "n/a")
            logit_text = (f" · Mean logit shift: {report['mean_logit_effect']:+.4f}"
                          if report.get("mean_logit_effect") is not None else "")
            st.caption(
                f"Paired vs. random sign-flip p={report['paired_control_p_value']:.4f} · "
                f"Paired Cohen's d_z={dz_text}{logit_text}"
            )
        if report["unique_test_images"] < 20:
            st.warning("Fewer than 20 distinct test images: bootstrap intervals and stability estimates may be unstable.")
        st.dataframe(pd.DataFrame([report]), hide_index=True, width="stretch")
        st.dataframe(raw, hide_index=True, width="stretch")
        st.image(summary_png(report), caption="Paired probability effects with image-bootstrap intervals")
        st.download_button("Experiment per-image CSV", raw.to_csv(index=False),
                           "per_image.csv")
        st.download_button("Experiment summary CSV", pd.DataFrame([report]).to_csv(index=False),
                           "summary.csv")
        st.download_button("Experiment comparison PNG", summary_png(report),
                           "comparison.png")
        st.download_button("Experiment configuration JSON", json.dumps(config, indent=2),
                           "config.json")
    st.caption("Repeated test-image sensitivity is still exploratory science. Internal edits can be out of distribution and cannot establish a clinical mechanism.")


def render(spec_path, dataset=None):
    load_local_factories()
    try:
        spec = read_spec(spec_path)
        if not spec.checkpoint.exists():
            st.error(f"Local state_dict checkpoint not found: {spec.checkpoint}")
            st.stop()
    except Exception as exc:
        st.error(f"Model specification error: {exc}")
        st.stop()
    if dataset is None and spec.dataset == "pneumoniamnist":
        try:
            dataset = DatasetHandle({"id": "builtin:pneumoniamnist",
                "name": "PneumoniaMNIST 64", "group_separated": False})
        except Exception as exc:
            st.error(f"Could not load the example dataset: {exc}")
            st.stop()
    device = st.sidebar.selectbox("Inference device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    identity = (str(Path(spec_path).resolve()), file_hash(spec_path),
                file_hash(spec.checkpoint), device,
                dataset.entry["id"] if dataset is not None else None)
    if st.session_state.get("wb_model_identity") != identity:
        try:
            candidate_model = load_model(spec, device)
            candidate_threshold = checkpoint_threshold(spec)
        except Exception as exc:
            st.error(f"Could not load trusted local state_dict: {exc}")
            st.stop()
        st.session_state.wb_model = candidate_model
        st.session_state.wb_threshold = candidate_threshold
        st.session_state.wb_model_identity = identity
        for stale_key in (
            "wb_shapes", "wb_layer_info", "wb_bank", "wb_discovery_sample",
            "wb_pending_handoff", "wb_patch_donor_override",
            "wb_patch", "wb_scan", "wb_channel_scan",
            "wb_concept", "wb_concept_effect",
            "wb_interactions", "wb_manual",
            "wb_dataset_study", "wb_ranking_stability",
        ):
            st.session_state.pop(stale_key, None)
    model = st.session_state.wb_model
    if "wb_layer_info" not in st.session_state:
        if dataset is not None:
            sample = preprocess(dataset.item("test", 0)[1], spec)[None]
        else:
            sample = torch.zeros((1, spec.input_channels, *spec.input_size))
        try:
            layer_info = discover_layer_info(model, sample)
            st.session_state.wb_layer_info = layer_info
            st.session_state.wb_shapes = {name: info["shape"] for name, info in layer_info.items()}
        except Exception as exc:
            st.error(f"Layer discovery failed: {exc}")
            st.stop()
    layer_info = st.session_state.wb_layer_info
    shapes = st.session_state.wb_shapes
    if not shapes:
        st.error("This classifier exposed no compatible 4D feature maps.")
        st.stop()
    pages = ["Model Inspector", "Feature Discovery", "Activation Patching",
             "Concept Explorer", "Feature Interaction Lab", "Dataset Experiments"]
    research_example = spec.factory.startswith("medical_") and dataset is not None and dataset.kind == "pneumoniamnist"
    if research_example:
        pages.append("Controlled Dataset Experiments")

    pending = st.session_state.pop("wb_pending_handoff", None)
    if pending is not None and pending.get("identity") == identity:
        if pending["layer"] in shapes and pending["target"] in spec.class_names:
            st.session_state["wb_layer_name"] = pending["layer"]
            st.session_state["wb_target_class"] = pending["target"]
            st.session_state["wb_analysis_page"] = "Activation Patching"
            st.session_state["wb_patch_all_channels"] = False
            st.session_state["wb_patch_channel"] = int(pending["channel"])
            st.session_state["wb_patch_donor_override"] = pending

    if st.session_state.get("wb_layer_name") not in shapes:
        st.session_state["wb_layer_name"] = (
            "backbone.layer3" if "backbone.layer3" in shapes else list(shapes)[0]
        )
    if st.session_state.get("wb_target_class") not in spec.class_names:
        st.session_state["wb_target_class"] = spec.class_names[min(1, len(spec.class_names) - 1)]
    if st.session_state.get("wb_analysis_page") not in pages:
        st.session_state["wb_analysis_page"] = pages[0]

    st.sidebar.success(f"{len(shapes)} compatible 4D layers")
    layer_name = st.sidebar.selectbox("Feature layer", list(shapes), key="wb_layer_name")
    target = st.sidebar.selectbox("Target class", spec.class_names, key="wb_target_class")
    target_index = spec.class_names.index(target)
    page = st.sidebar.radio("Analysis", pages, key="wb_analysis_page")
    current_calls = int(layer_info[layer_name]["calls"])
    layer_editable = current_calls == 1
    if not layer_editable:
        st.sidebar.warning(
            f"Reused module: `{layer_name}` is invoked {current_calls} times per forward pass. "
            f"Read-only views show invocation {current_calls} of {current_calls} (last); edits are blocked."
        )
    st.sidebar.caption(f"{spec.name} · {device}")
    st.caption("Model → feature maps → controlled interventions → exported evidence")
    st.warning("Internal edits can be out of distribution. Association and prediction sensitivity do not establish clinical meaning or a complete circuit.")

    if page == "Model Inspector":
        st.subheader("Model Inspector")
        st.write(f"**Model:** {spec.name}  |  **Factory:** `{spec.factory}`  |  **Classes:** {', '.join(spec.class_names)}")
        st.write(f"**Input:** {spec.input_channels} × {spec.input_size[0]} × {spec.input_size[1]}  |  **Checkpoint:** `{spec.checkpoint.name}`")
        table = pd.DataFrame([{"layer": name, "channels": info["shape"][1],
                               "height": info["shape"][2], "width": info["shape"][3],
                               "calls": info["calls"],
                               "editable": info["editable"]}
                              for name, info in layer_info.items()])
        st.dataframe(table, hide_index=True, width="stretch")
        if any(not info["editable"] for info in layer_info.values()):
            st.info("Modules with more than 1 call per forward pass are read-only because editing a reused module would modify every invocation ambiguously.")
        with st.expander("Module structure"):
            st.code(str(model))
        image_id, original, image = _select_image(spec, "inspector", dataset=dataset)
        scores = predict_image(model, image, spec)
        st.write(f"Prediction from **{image_id}**")
        st.bar_chart(pd.DataFrame({"probability": scores}, index=spec.class_names))
        st.download_button("Prediction CSV", pd.DataFrame({"class": spec.class_names,
            "probability": scores}).to_csv(index=False), "prediction.csv")

    elif page == "Feature Discovery":
        st.subheader("Feature Discovery")
        if not layer_editable:
            st.info(f"Reused module: showing invocation {current_calls} of {current_calls} (last activation) for `{layer_name}`.")
        labels_by_id = {}
        source = "Uploaded images"
        if dataset is not None:
            source = st.radio(
                "Discovery image source",
                ("Paired dataset test", "Uploaded images"),
                horizontal=True,
                key="wb_discovery_source",
            )
        if source == "Paired dataset test":
            maximum = min(64, dataset.count("test"))
            if maximum < 2:
                st.info("Feature discovery needs at least two paired test images.")
                st.stop()
            count = st.slider("Paired test images to inspect", 2, maximum,
                              min(24, maximum))
            ds_path = dataset.entry.get("path")
            ds_mtime = ds_path.stat().st_mtime_ns if ds_path and Path(ds_path).exists() else 0
            sample_cache_key = (identity, int(count), ds_mtime)
            cached_sample = st.session_state.get("wb_discovery_sample")
            if cached_sample is not None and cached_sample[0] == sample_cache_key:
                items, images, labels_by_id = cached_sample[1]
            else:
                try:
                    positions = np.linspace(0, dataset.count("test") - 1, count, dtype=int)
                    records = [dataset.item("test", int(i)) for i in positions]
                    items = [(image_id, preprocess(image, spec)) for image_id, image, _ in records]
                    images = {image_id: image for image_id, image, _ in records}
                    labels_by_id = {image_id: label for image_id, _image, label in records}
                except Exception as exc:
                    st.error(f"Could not read paired test images: {exc}")
                    st.stop()
                st.session_state.wb_discovery_sample = (
                    sample_cache_key, (items, images, labels_by_id)
                )
        else:
            files = st.file_uploader("Upload an image set", type=("png", "jpg", "jpeg"),
                accept_multiple_files=True, key="wb_feature_files")
            if not files:
                st.info("Upload at least two images for feature discovery.")
                st.stop()
            items, images = _uploaded_items(files, spec)
        if len(items) < 2:
            st.info("Use at least two images.")
            st.stop()
        key = (identity, layer_name, tuple(i for i, _ in items))
        if st.button("Extract activations", type="primary"):
            bar = st.progress(0)
            with st.spinner("Running real inference…"):
                bank = extract_bank(model, spec, layer_name, items,
                    cache_dir=workspace_path("workbench_cache/features"),
                    progress=lambda done, total: bar.progress(done / total))
            bar.empty()
            st.session_state.wb_bank = (key, bank)
        if "wb_bank" in st.session_state and st.session_state.wb_bank[0] == key:
            bank = st.session_state.wb_bank[1]
            decision_threshold = st.session_state.get("wb_threshold")
            st.caption(f"Prediction rule: {prediction_rule(spec, threshold=decision_threshold)}.")
            channel = int(st.number_input("Channel", 0, bank["mean"].shape[1] - 1, 0))
            statistic = st.selectbox("Rank examples by", ("maximum", "mean"))
            if labels_by_id:
                view_mode = st.radio(
                    "Browse examples",
                    ("Top activations", "Confident false positives for target"),
                    horizontal=True,
                    key="wb_discovery_view",
                )
            else:
                view_mode = "Top activations"
                st.caption("Uploaded images are unlabeled; showing activation ranking.")
            if view_mode == "Confident false positives for target":
                rows = false_positives(bank, spec, labels_by_id, target_index, channel,
                                       statistic=statistic, threshold=decision_threshold)
                st.caption(
                    f"Matching confident false positives for **{target}**: "
                    f"{len(rows)} of {len(bank['ids'])} inspected images."
                )
                if not rows:
                    st.info(f"No inspected images were misclassified as {target}.")
                else:
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            else:
                raw_tops = top_examples(bank, channel, count=min(8, len(items)),
                                        statistic=statistic)
                rows = annotate_examples(raw_tops, bank, spec,
                                         labels_by_id=labels_by_id,
                                         target_class=target_index,
                                         threshold=decision_threshold)
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            if rows:
                chosen = st.selectbox("Show activation map for", [row["id"] for row in rows])
                chosen_row = next(row for row in rows if row["id"] == chosen)
                x = next(tensor for image_id, tensor in items if image_id == chosen)
                with torch.inference_mode(), capture_map(get_layer(model, layer_name)) as captured:
                    logits(model, x[None].to(device_of(model)))
                fig = _overlay(images[chosen], captured["map"][0], channel, chosen_row)
                overlay_col, action_col = st.columns([3, 2])
                with overlay_col:
                    st.pyplot(fig)
                with action_col:
                    st.caption(
                        f"Selected image: **{chosen}** · Channel {channel} · "
                        f"Peak ({chosen_row['peak_x']}, {chosen_row['peak_y']})"
                    )
                    if not layer_editable:
                        st.caption(
                            f"Showing invocation {current_calls} of {current_calls} "
                            "(last activation)."
                        )
                    if st.button("Use as patch donor", key="wb_use_as_patch_donor"):
                        st.session_state.wb_pending_handoff = {
                            "identity": identity,
                            "donor_id": chosen,
                            "donor_image": images[chosen],
                            "donor_tensor": x,
                            "layer": layer_name,
                            "channel": channel,
                            "target": target,
                        }
                        st.rerun()
                st.download_button("Activation map PNG", _figure_png(fig), "activation_map.png")
                plt.close(fig)
            clusters = (2 if len(items) == 2 else
                        st.slider("Representation clusters", 2, min(8, len(items)), min(3, len(items))))
            labels = cluster_features(bank, clusters)
            coordinates = pca_projection(bank, n_components=2)
            if coordinates is not None:
                scatter = pd.DataFrame({"PC1": coordinates[:, 0], "PC2": coordinates[:, 1],
                                        "cluster": labels.astype(str), "image_id": bank["ids"]})
                st.scatter_chart(scatter, x="PC1", y="PC2", color="cluster")
            else:
                scatter = pd.DataFrame({"cluster": labels.astype(str), "image_id": bank["ids"]})
                st.info("2D PCA scatter requires at least 2 images and 2 channels in the selected layer.")
            st.download_button("Feature and cluster CSV", scatter.to_csv(index=False), "features.csv")
            st.download_button("Feature config JSON", json.dumps(_config(spec,
                dataset_id=dataset.entry["id"] if dataset is not None else None,
                layer=layer_name, image_ids=bank["ids"].tolist(), channel=channel,
                ranking_statistic=statistic, clusters=clusters, cluster_seed=42), indent=2),
                "feature_config.json")
            if research_example:
                short = layer_name.removeprefix("backbone.")
                rank_path = (spec.checkpoint.parent / "layers" /
                             short.replace(".", "_") / "ranking.csv")
                if rank_path.exists():
                    st.subheader("Training-label associations")
                    st.dataframe(pd.read_csv(rank_path).head(30), hide_index=True,
                                 width="stretch")
                    st.caption("Association with dataset labels is observational and is separate from the activation ranking above.")
            st.caption("Clusters describe similarity in this layer's pooled activations; they are not clinical categories.")

    elif page == "Activation Patching":
        st.subheader("Activation Patching")
        if not layer_editable:
            _reused_module_notice(layer_name, current_calls)
        donor_override = st.session_state.get("wb_patch_donor_override")
        if donor_override is not None and donor_override.get("identity") != identity:
            st.session_state.pop("wb_patch_donor_override", None)
            donor_override = None
        left, right = st.columns(2)
        with left:
            recipient_id, recipient_original, recipient = _select_image(spec, "patch_recipient", dataset=dataset)
            st.image(recipient_original, caption=f"Recipient: {recipient_id}", width=220)
        with right:
            if donor_override is not None:
                donor_id = donor_override["donor_id"]
                donor_original = donor_override["donor_image"]
                donor = donor_override["donor_tensor"]
                st.info(f"Donor from Feature Discovery: **{donor_id}**")
                st.image(donor_original, caption=f"Donor: {donor_id}", width=220)
                if st.button("Choose a different donor", key="wb_clear_donor_override"):
                    st.session_state.pop("wb_patch_donor_override", None)
                    st.rerun()
            else:
                donor_id, donor_original, donor = _select_image(spec, "patch_donor", 1, dataset)
                st.image(donor_original, caption=f"Donor: {donor_id}", width=220)
        if "wb_patch_all_channels" not in st.session_state:
            st.session_state["wb_patch_all_channels"] = True
        all_channels = st.checkbox("Transfer entire layer", key="wb_patch_all_channels")
        max_channel = shapes[layer_name][1] - 1
        if "wb_patch_channel" not in st.session_state or not 0 <= int(st.session_state["wb_patch_channel"]) <= max_channel:
            st.session_state["wb_patch_channel"] = 0
        channel = None if all_channels else int(st.number_input("Channel to transfer", 0, max_channel, key="wb_patch_channel"))
        spatial = st.checkbox("Limit to spatial region")
        region = None
        if spatial:
            x0, x1 = st.slider("Horizontal fraction", 0.0, 1.0, (.25, .75))
            y0, y1 = st.slider("Vertical fraction", 0.0, 1.0, (.25, .75))
            region = (x0, y0, x1, y1)
        patch_key = (identity, layer_name, recipient_id, donor_id, channel, region)
        if st.button("Patch and compare", type="primary", disabled=not layer_editable):
            try:
                result = patch_activations(model, spec, recipient, donor, layer_name,
                    None if channel is None else [channel], region)
                st.session_state.wb_patch = (patch_key, result)
            except Exception as exc:
                st.error(f"Activation patching failed: {exc}")
        if "wb_patch" in st.session_state and st.session_state.wb_patch[0] == patch_key:
            result = st.session_state.wb_patch[1]
            patch_config = _config(spec,
                dataset_id=dataset.entry["id"] if dataset is not None else None,
                layer=result["layer"], channels=result["channels"], region=result["region"],
                recipient=recipient_id, donor=donor_id, target_class=target)
            st.caption(
                f"Recipient: **{recipient_id}** · Donor: **{donor_id}** · "
                f"Layer: `{result['layer']}` · Channels: {result['channels']} · Target: **{target}**"
            )
            comparison = pd.DataFrame({name: result[name] for name in
                ("original", "donor", "control", "patched")}, index=spec.class_names)
            st.dataframe(comparison, width="stretch")
            st.bar_chart(comparison.loc[[target]].T)
            st.metric("Patched target probability change",
                f"{result['patched'][target_index] - result['original'][target_index]:+.5f}")
            st.download_button("Patching CSV", comparison.to_csv(), "patching.csv")
            fig, ax = plt.subplots(figsize=(5, 3))
            comparison.loc[target].plot.bar(ax=ax, color=["#456", "#999", "#8aa", "#c45"])
            ax.set(ylabel=f"P({target})", ylim=(0, 1))
            st.download_button("Patching PNG", _figure_png(fig), "patching.png")
            plt.close(fig)
            st.download_button("Patching config JSON", json.dumps(patch_config, indent=2),
                "patching_config.json")
        editable_layers = [name for name, info in layer_info.items() if info["editable"]]
        default_scan = [layer_name] if layer_editable else editable_layers[:1]
        scan_layers = st.multiselect("Sensitivity comparison layers", editable_layers, default=default_scan)
        scan_key = (identity, tuple(scan_layers), recipient_id, donor_id, region, target_index)
        if st.button("Compare selected layers", disabled=not editable_layers) and scan_layers:
            if len(scan_layers) > 8:
                st.error("Select at most eight layers for a CPU-friendly scan.")
            else:
                try:
                    scan = sensitivity_scan(model, spec, recipient, donor, scan_layers, target_index,
                                            region=region)
                    st.session_state.wb_scan = (scan_key, scan)
                except Exception as exc:
                    st.error(f"Layer sensitivity scan failed: {exc}")
        channel_scan = st.multiselect("Sensitivity comparison channels in current layer",
            range(shapes[layer_name][1]), default=list(range(min(4, shapes[layer_name][1]))))
        channel_scan_key = (identity, layer_name, tuple(channel_scan),
                            recipient_id, donor_id, region, target_index)
        if st.button("Compare selected channels", disabled=not layer_editable) and channel_scan:
            if len(channel_scan) > 8:
                st.error("Select at most eight channels for a CPU-friendly scan.")
            else:
                try:
                    scan = sensitivity_scan(model, spec, recipient, donor, [layer_name],
                        target_index, channels_by_layer={layer_name: channel_scan}, region=region)
                    st.session_state.wb_channel_scan = (channel_scan_key, scan)
                except Exception as exc:
                    st.error(f"Channel sensitivity scan failed: {exc}")
        if "wb_scan" in st.session_state and st.session_state.wb_scan[0] == scan_key:
            st.dataframe(st.session_state.wb_scan[1], hide_index=True, width="stretch")
            st.download_button("Sensitivity CSV", st.session_state.wb_scan[1].to_csv(index=False),
                               "patch_sensitivity.csv")
        if ("wb_channel_scan" in st.session_state and
            st.session_state.wb_channel_scan[0] == channel_scan_key):
            st.dataframe(st.session_state.wb_channel_scan[1], hide_index=True, width="stretch")
            st.download_button("Channel sensitivity CSV",
                st.session_state.wb_channel_scan[1].to_csv(index=False),
                "channel_sensitivity.csv")
        st.caption("The same-image control must reproduce the recipient. Single-image scans (n=1) report descriptive checkpoint sensitivity without inferential p-values or FDR correction; neither proves a biological mechanism.")

    elif page == "Concept Explorer":
        st.subheader("Concept Explorer")
        if not layer_editable:
            st.info(f"Reused module: probe fitting uses invocation {current_calls} of {current_calls} (last activation) for `{layer_name}`; direction interventions are blocked.")
        st.write("Provide disjoint positive and negative examples for fitting and evaluation. Labels are supplied by you; no clinical concept is inferred automatically.")
        groups = {}
        for name in ("fit_positive", "fit_negative", "eval_positive", "eval_negative"):
            files = st.file_uploader(name.replace("_", " ").title(),
                type=("png", "jpg", "jpeg"), accept_multiple_files=True, key=f"wb_{name}")
            groups[name] = _uploaded_items(files, spec)[0] if files else []
        regularization = st.number_input("Probe regularization C", min_value=.001,
                                         max_value=100.0, value=1.0)
        concept_key = (identity, layer_name, regularization,
            tuple((name, tuple(i for i, _ in groups[name])) for name in groups))
        if st.button("Fit and evaluate concept", type="primary"):
            try:
                result = fit_concept(model, spec, layer_name,
                    groups["fit_positive"], groups["fit_negative"],
                    groups["eval_positive"], groups["eval_negative"],
                    regularization, cache_dir=workspace_path("workbench_cache/features"))
                st.session_state.wb_concept = (concept_key, result)
            except Exception as exc:
                st.error(str(exc))
        if "wb_concept" in st.session_state and st.session_state.wb_concept[0] == concept_key:
            result = st.session_state.wb_concept[1]
            a, b = st.columns(2)
            a.metric("Held-out concept accuracy", f"{result['evaluation_accuracy']:.3f}")
            b.metric("Held-out concept ROC-AUC", f"{result['evaluation_roc_auc']:.3f}")
            if result.get("null_eval_accuracy_mean") is not None:
                null_auc = (f" · Null ROC-AUC: {result['null_eval_auc_mean']:.3f}"
                            if result.get("null_eval_auc_mean") is not None else "")
                st.caption(
                    f"Shuffled-label null control ({result['null_permutations']} permutations): "
                    f"accuracy {result['null_eval_accuracy_mean']:.3f} ± {result['null_eval_accuracy_std']:.3f} "
                    f"(above null: {result['decodability_above_null']:+.3f}){null_auc}. "
                    "Linear decodability is distinct from intervention sensitivity and does not establish a clinical concept."
                )
            evaluation = pd.DataFrame({"image_id": result["evaluation_ids"],
                "concept_label": result["evaluation_labels"],
                "concept_probability": result["evaluation_probabilities"]})
            st.dataframe(evaluation, hide_index=True, width="stretch")
            st.download_button("Concept evaluation CSV", evaluation.to_csv(index=False), "concept_evaluation.csv")
            st.download_button("Concept direction CSV", pd.DataFrame({
                "channel": np.arange(len(result["direction"])),
                "direction": result["direction"]}).to_csv(index=False),
                "concept_direction.csv")
            st.download_button("Concept fit config JSON", json.dumps(_config(spec,
                dataset_id=dataset.entry["id"] if dataset is not None else None,
                layer=layer_name, fit_ids=[i for group in ("fit_positive", "fit_negative")
                    for i, _ in groups[group]], eval_ids=result["evaluation_ids"].tolist(),
                regularization_C=regularization), indent=2), "concept_fit_config.json")
            image_id, original, image = _select_image(spec, "concept_target", dataset=dataset)
            alpha = st.number_input("Direction shift magnitude", min_value=.01,
                                     max_value=10.0, value=1.0)
            seed = st.number_input("Random control seed", min_value=0, value=42)
            effect_key = (concept_key, image_id, target_index, alpha, seed)
            if not layer_editable:
                _reused_module_notice(layer_name, current_calls)
            if st.button("Intervene along direction", disabled=not layer_editable):
                try:
                    measured = concept_intervention(model, spec, image, layer_name,
                        result["direction"], target_index, alpha, seed)
                    st.session_state.wb_concept_effect = (effect_key, measured)
                except Exception as exc:
                    st.error(f"Concept intervention failed: {exc}")
            if ("wb_concept_effect" in st.session_state and
                st.session_state.wb_concept_effect[0] == effect_key):
                measured = st.session_state.wb_concept_effect[1]
                effects = pd.DataFrame({"condition": ["baseline", "positive shift",
                    "negative shift", "random control", "zero control"],
                    "target_probability": [measured[k] for k in ("baseline",
                    "positive_shift", "negative_shift", "random_control", "zero_control")]})
                st.dataframe(effects, hide_index=True, width="stretch")
                st.download_button("Concept intervention CSV", effects.to_csv(index=False),
                                   "concept_intervention.csv")
                fig, ax = plt.subplots(figsize=(5, 3))
                ax.bar(effects["condition"], effects["target_probability"])
                ax.set(ylabel=f"P({target})", ylim=(0, 1))
                ax.tick_params(axis="x", rotation=30)
                st.download_button("Concept intervention PNG", _figure_png(fig),
                                   "concept_intervention.png")
                plt.close(fig)
                st.download_button("Concept config JSON", json.dumps(_config(spec,
                    dataset_id=dataset.entry["id"] if dataset is not None else None,
                    layer=layer_name, fit_ids=[i for group in ("fit_positive", "fit_negative")
                        for i, _ in groups[group]], eval_ids=result["evaluation_ids"].tolist(),
                    target_image=image_id, target_class=target,
                    alpha=alpha, seed=seed, regularization_C=regularization), indent=2),
                    "concept_config.json")
            st.caption("A concept probe measures association in supplied examples. Direction shifts are controlled model interventions; neither proves a clinical concept.")

    elif page == "Feature Interaction Lab":
        st.subheader("Feature Interaction Lab")
        if not layer_editable:
            _reused_module_notice(layer_name, current_calls)
        image_id, original, image = _select_image(spec, "interaction_image", dataset=dataset)
        st.image(original, caption=image_id, width=240)
        channels = st.multiselect("Channels (2–8)", range(shapes[layer_name][1]), default=[0, 1])
        method = st.radio("Replacement", ("zero", "training_mean"), horizontal=True)
        training_mean, reference_ids = (_reference_mean(model, spec, layer_name, dataset)
                                        if method == "training_mean" else (None, []))
        interaction_key = (identity, layer_name, image_id, tuple(sorted(channels)),
                           method, target_index, tuple(reference_ids))
        if st.button("Measure individual and paired effects", type="primary",
                     disabled=not layer_editable):
            if method == "training_mean" and training_mean is None:
                st.error("Supply training reference images for mean replacement.")
            else:
                try:
                    table = interaction_experiment(model, spec, image, layer_name,
                        channels, target_index, method, training_mean)
                    st.session_state.wb_interactions = (interaction_key, table)
                except Exception as exc:
                    st.error(str(exc))
        if ("wb_interactions" in st.session_state and
            st.session_state.wb_interactions[0] == interaction_key):
            table = st.session_state.wb_interactions[1]
            st.dataframe(table, hide_index=True, width="stretch")
            st.image(network_png(table), caption="Red: positive nonadditivity; blue: negative. Line strength shows magnitude.")
            st.download_button("Interaction CSV", table.to_csv(index=False), "interactions.csv")
            st.download_button("Interaction network PNG", network_png(table), "interaction_network.png")
            st.download_button("Interaction config JSON", json.dumps(_config(spec,
                dataset_id=dataset.entry["id"] if dataset is not None else None,
                layer=layer_name, channels=channels, method=method,
                target_class=target, image_id=image_id,
                training_reference_ids=reference_ids), indent=2),
                "interaction_config.json")
        st.caption("Nonadditivity is pair effect minus both individual effects. Single-image interaction checks (n=1) are descriptive without inferential p-values, and this small graph does not identify a complete neural circuit.")
        with st.expander("Manual channel ablation"):
            manual = st.multiselect("Channels to replace", range(shapes[layer_name][1]),
                                    key="wb_manual_channels")
            if st.button("Compare manual replacement", disabled=not layer_editable):
                if method == "training_mean" and training_mean is None:
                    st.error("Supply training reference images for mean replacement.")
                else:
                    try:
                        outcome = manual_channel_ablation(
                            model, spec, image, layer_name, manual,
                            method=method, training_mean=training_mean,
                        )
                        st.session_state.wb_manual = ((identity, layer_name, image_id,
                            tuple(manual), method, target_index),
                            outcome["baseline"], outcome["intervened"])
                    except Exception as exc:
                        st.error(f"Manual ablation failed: {exc}")
            manual_key = (identity, layer_name, image_id, tuple(manual), method, target_index)
            if "wb_manual" in st.session_state and st.session_state.wb_manual[0] == manual_key:
                baseline, changed = st.session_state.wb_manual[1:]
                table = pd.DataFrame({"class": spec.class_names,
                    "baseline": baseline, "intervened": changed,
                    "change": changed - baseline})
                st.dataframe(table, hide_index=True, width="stretch")
                st.download_button("Manual ablation CSV", table.to_csv(index=False),
                                   "manual_ablation.csv")

    elif page == "Dataset Experiments":
        if dataset is None:
            st.info("Pair a dataset to run controlled experiments.")
        else:
            _dataset_experiments(model, spec, dataset, layer_name,
                                 shapes[layer_name], target_index, identity,
                                 layer_calls=current_calls)

    else:
        st.subheader("Controlled Dataset Experiments")
        st.write("Compare training-ranked channels with repeated random controls on identical held-out images.")
        stages = LAYERS[model.architecture]
        stage = st.selectbox("Experiment stage", stages,
            index=stages.index(model.layer_name))
        target_dir = spec.checkpoint.parent / "layers" / stage.replace(".", "_")
        if not all((target_dir / name).exists() for name in ("ranking.csv", "training_mean.npy")):
            st.error("Training statistics are missing for this stage. Prepare the saved model's layers first.")
            st.stop()
        ranking = pd.read_csv(target_dir / "ranking.csv")
        mean = np.load(target_dir / "training_mean.npy")
        sample_size = st.slider("Stratified test images", 2, dataset.count("test"),
                                min(64, dataset.count("test")))
        budgets = st.multiselect("Channel budgets", (1, 2, 4, 8, 16), default=(1, 4, 8))
        repeats = st.slider("Random controls per budget", 2, 10, 3)
        seed = st.number_input("Experiment seed", 0, 999999, 42)
        methods = st.multiselect("Replacement methods", ("zero", "training_mean"),
                                 default=("zero", "training_mean"))
        config_key = (identity, stage, sample_size, tuple(budgets), repeats, seed,
                      tuple(methods))
        if st.button("Run controlled experiment", type="primary"):
            if not budgets or not methods:
                st.error("Choose at least one budget and replacement method.")
            else:
                checkpoint = torch.load(spec.checkpoint, map_location="cpu", weights_only=True)
                test_set = dataset.datasets["test"]
                indices = stratified_indices(test_set.labels, sample_size, seed)
                batches = loader(Subset(test_set, indices.tolist()), batch_size=16)
                with st.spinner("Running real interventions on paired test images…"):
                    summary, raw = run_studio(model, batches, stage, ranking,
                        checkpoint["threshold"], mean, budgets, repeats, seed, methods)
                configuration = _config(spec,
                    dataset_id=dataset.entry["id"] if dataset is not None else None,
                    dataset=dataset.entry["name"],
                    split="test", official_ids=test_set.indices[indices].tolist(),
                    layer=stage, budgets=budgets, repeats=repeats, seed=seed,
                    methods=methods, threshold=checkpoint["threshold"])
                st.session_state.wb_studio = (config_key, summary, raw, configuration)
        if "wb_studio" in st.session_state and st.session_state.wb_studio[0] == config_key:
            _, summary, raw, configuration = st.session_state.wb_studio
            st.dataframe(summary, hide_index=True, width="stretch")
            st.image(studio_png(summary))
            st.download_button("Summary CSV", summary.to_csv(index=False), "summary.csv")
            st.download_button("Per-image CSV", raw.to_csv(index=False), "predictions.csv")
            st.download_button("Comparison PNG", studio_png(summary), "comparison.png")
            st.download_button("Configuration JSON", json.dumps(configuration, indent=2),
                               "configuration.json")
        st.caption("The test subset is never used to fit the head or rank channels. Random error bars are SD across channel selections.")
