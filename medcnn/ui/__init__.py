"""Modular Streamlit UI pages for MedCNN Inspector."""

from .common import (
    STALE_SESSION_KEYS,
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
)
from .comparator import render_saved_comparator
from .concepts import render_concept_explorer
from .discovery import render_feature_discovery
from .experiments import render_controlled_experiments, render_dataset_experiments
from .inspector import render_model_inspector
from .interactions import render_interaction_lab
from .patching import render_activation_patching

__all__ = [
    "STALE_SESSION_KEYS",
    "_config",
    "_figure_png",
    "_overlay",
    "_reference_mean",
    "_reused_module_notice",
    "_select_image",
    "_uploaded_items",
    "apply_pending_handoff",
    "clear_stale_session_state",
    "example_dataset",
    "render_activation_patching",
    "render_concept_explorer",
    "render_controlled_experiments",
    "render_dataset_experiments",
    "render_feature_discovery",
    "render_interaction_lab",
    "render_model_inspector",
    "render_saved_comparator",
]
