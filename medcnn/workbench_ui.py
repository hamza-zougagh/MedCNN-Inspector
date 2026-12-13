"""Streamlit workspaces for trusted local 2D CNNs.

This module acts as the thin entrypoint and backward-compatible facade over the
modular page renderers under :mod:`medcnn.ui`.
"""

from pathlib import Path

import streamlit as st
import torch

from .catalog import DatasetHandle
from .feature_discovery import checkpoint_threshold, extract_bank
from .ui import (
    _config,
    _figure_png,
    _overlay,
    _reference_mean,
    _reused_module_notice,
    _select_image,
    _uploaded_items,
    apply_pending_handoff,
    clear_stale_session_state,
    example_dataset,
    render_activation_patching,
    render_concept_explorer,
    render_controlled_experiments,
    render_dataset_experiments,
    render_feature_discovery,
    render_interaction_lab,
    render_model_inspector,
)
from .utils import file_hash
from .workbench import (
    discover_layer_info,
    load_local_factories,
    load_model,
    predict_image,
    preprocess,
    read_spec,
)

_dataset_experiments = render_dataset_experiments

__all__ = [
    "_config",
    "_dataset_experiments",
    "_figure_png",
    "_overlay",
    "_reference_mean",
    "_reused_module_notice",
    "_select_image",
    "_uploaded_items",
    "example_dataset",
    "extract_bank",
    "load_model",
    "predict_image",
    "render",
]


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
            dataset = DatasetHandle({
                "id": "builtin:pneumoniamnist",
                "name": "PneumoniaMNIST 64",
                "group_separated": False,
            })
        except Exception as exc:
            st.error(f"Could not load the example dataset: {exc}")
            st.stop()
    device = st.sidebar.selectbox(
        "Inference device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
    )
    identity = (
        str(Path(spec_path).resolve()),
        file_hash(spec_path),
        file_hash(spec.checkpoint),
        device,
        dataset.entry["id"] if dataset is not None else None,
    )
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
        clear_stale_session_state(st.session_state)
    model = st.session_state.wb_model
    if "wb_layer_info" not in st.session_state:
        if dataset is not None:
            sample = preprocess(dataset.item("test", 0)[1], spec)[None]
        else:
            sample = torch.zeros((1, spec.input_channels, *spec.input_size))
        try:
            layer_info = discover_layer_info(model, sample)
            st.session_state.wb_layer_info = layer_info
            st.session_state.wb_shapes = {
                name: info["shape"] for name, info in layer_info.items()
            }
        except Exception as exc:
            st.error(f"Layer discovery failed: {exc}")
            st.stop()
    layer_info = st.session_state.wb_layer_info
    shapes = st.session_state.wb_shapes
    if not shapes:
        st.error("This classifier exposed no compatible 4D feature maps.")
        st.stop()
    pages = [
        "Model Inspector",
        "Feature Discovery",
        "Activation Patching",
        "Concept Explorer",
        "Feature Interaction Lab",
        "Dataset Experiments",
    ]
    research_example = (
        spec.factory.startswith("medical_")
        and dataset is not None
        and dataset.kind == "pneumoniamnist"
    )
    if research_example:
        pages.append("Controlled Dataset Experiments")

    apply_pending_handoff(st.session_state, identity, shapes, spec.class_names)

    if st.session_state.get("wb_layer_name") not in shapes:
        st.session_state["wb_layer_name"] = (
            "backbone.layer3" if "backbone.layer3" in shapes else list(shapes)[0]
        )
    if st.session_state.get("wb_target_class") not in spec.class_names:
        st.session_state["wb_target_class"] = spec.class_names[
            min(1, len(spec.class_names) - 1)
        ]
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
    st.warning(
        "Internal edits can be out of distribution. Association and prediction sensitivity "
        "do not establish clinical meaning or a complete circuit."
    )

    if page == "Model Inspector":
        render_model_inspector(
            model, spec, dataset, layer_info, predict_image_fn=predict_image
        )
    elif page == "Feature Discovery":
        render_feature_discovery(
            model,
            spec,
            dataset,
            layer_name,
            target,
            target_index,
            identity,
            current_calls,
            layer_editable,
            research_example,
            extract_bank_fn=extract_bank,
        )
    elif page == "Activation Patching":
        render_activation_patching(
            model,
            spec,
            dataset,
            layer_name,
            shapes,
            layer_info,
            target,
            target_index,
            identity,
            current_calls,
            layer_editable,
        )
    elif page == "Concept Explorer":
        render_concept_explorer(
            model,
            spec,
            dataset,
            layer_name,
            target,
            target_index,
            identity,
            current_calls,
            layer_editable,
        )
    elif page == "Feature Interaction Lab":
        render_interaction_lab(
            model,
            spec,
            dataset,
            layer_name,
            shapes,
            target,
            target_index,
            identity,
            current_calls,
            layer_editable,
        )
    elif page == "Dataset Experiments":
        if dataset is None:
            st.info("Pair a dataset to run controlled experiments.")
        else:
            render_dataset_experiments(
                model,
                spec,
                dataset,
                layer_name,
                shapes[layer_name],
                target_index,
                identity,
                layer_calls=current_calls,
            )
    else:
        render_controlled_experiments(model, spec, dataset, identity)
