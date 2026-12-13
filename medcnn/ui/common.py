"""Shared Streamlit UI helpers, image selection, and session-state utilities."""

import hashlib
from io import BytesIO

from PIL import Image
import streamlit as st

from ..data import get_dataset
from ..feature_discovery import activation_overlay_figure, estimate_training_mean
from ..utils import file_hash, workspace_path
from ..workbench import preprocess

STALE_SESSION_KEYS = (
    "wb_shapes",
    "wb_layer_info",
    "wb_bank",
    "wb_discovery_sample",
    "wb_pending_handoff",
    "wb_patch_donor_override",
    "wb_patch",
    "wb_scan",
    "wb_channel_scan",
    "wb_concept",
    "wb_concept_effect",
    "wb_interactions",
    "wb_manual",
    "wb_dataset_study",
    "wb_ranking_stability",
)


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
        source = st.radio(
            "Image source",
            ("Paired dataset test", "Upload"),
            horizontal=True,
            key=f"{key}_source",
        )
    if source == "Paired dataset test":
        index = st.number_input(
            "Test image position",
            0,
            dataset.count("test") - 1,
            min(default_index, dataset.count("test") - 1),
            key=f"{key}_index",
        )
        image_id, image, _label = dataset.item("test", index)
        return image_id, image, preprocess(image, spec)
    uploaded = st.file_uploader(
        "Upload PNG/JPEG image",
        type=("png", "jpg", "jpeg"),
        key=f"{key}_upload",
    )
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
    return {
        "model": spec.name,
        "factory": spec.factory,
        "checkpoint_sha256": file_hash(spec.checkpoint),
        "paired_dataset": dataset_id,
        "preprocessing": {
            "input_size": spec.input_size,
            "channels": spec.input_channels,
            "mean": spec.mean,
            "std": spec.std,
        },
        **kwargs,
    }


def _reference_mean(model, spec, layer_name, dataset=None):
    cache_dir = workspace_path("workbench_cache/features")
    if dataset is not None:
        bar = st.progress(0, text="Preparing training-only reference mean")
        try:
            with st.spinner("Measuring training activations…"):
                return estimate_training_mean(
                    model,
                    spec,
                    layer_name,
                    dataset=dataset,
                    cache_dir=cache_dir,
                    progress=lambda done, total: bar.progress(done / total),
                )
        except Exception as exc:
            st.error(f"Could not prepare training reference: {exc}")
            return None, []
        finally:
            bar.empty()
    files = st.file_uploader(
        "Training reference images for mean replacement",
        type=("png", "jpg", "jpeg"),
        accept_multiple_files=True,
        key="wb_training_reference",
    )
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


def clear_stale_session_state(session_state):
    for stale_key in STALE_SESSION_KEYS:
        session_state.pop(stale_key, None)


def apply_pending_handoff(session_state, identity, shapes, class_names):
    pending = session_state.pop("wb_pending_handoff", None)
    if pending is not None and pending.get("identity") == identity:
        if pending["layer"] in shapes and pending["target"] in class_names:
            session_state["wb_layer_name"] = pending["layer"]
            session_state["wb_target_class"] = pending["target"]
            session_state["wb_analysis_page"] = "Activation Patching"
            session_state["wb_patch_all_channels"] = False
            session_state["wb_patch_channel"] = int(pending["channel"])
            session_state["wb_patch_donor_override"] = pending
