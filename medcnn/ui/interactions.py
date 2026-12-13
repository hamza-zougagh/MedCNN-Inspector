"""Feature Interaction Lab page."""

import json

import pandas as pd
import streamlit as st

from ..interactions import interaction_experiment, manual_channel_ablation, network_png
from .common import _config, _reference_mean, _reused_module_notice, _select_image


def render_interaction_lab(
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
):
    st.subheader("Feature Interaction Lab")
    if not layer_editable:
        _reused_module_notice(layer_name, current_calls)
    image_id, original, image = _select_image(spec, "interaction_image", dataset=dataset)
    st.image(original, caption=image_id, width=240)
    channels = st.multiselect("Channels (2–8)", range(shapes[layer_name][1]), default=[0, 1])
    method = st.radio("Replacement", ("zero", "training_mean"), horizontal=True)
    training_mean, reference_ids = (
        _reference_mean(model, spec, layer_name, dataset)
        if method == "training_mean"
        else (None, [])
    )
    interaction_key = (
        identity,
        layer_name,
        image_id,
        tuple(sorted(channels)),
        method,
        target_index,
        tuple(reference_ids),
    )
    if st.button("Measure individual and paired effects", type="primary", disabled=not layer_editable):
        if method == "training_mean" and training_mean is None:
            st.error("Supply training reference images for mean replacement.")
        else:
            try:
                table = interaction_experiment(
                    model, spec, image, layer_name, channels, target_index, method, training_mean
                )
                st.session_state.wb_interactions = (interaction_key, table)
            except Exception as exc:
                st.error(str(exc))
    if "wb_interactions" in st.session_state and st.session_state.wb_interactions[0] == interaction_key:
        table = st.session_state.wb_interactions[1]
        st.dataframe(table, hide_index=True, width="stretch")
        st.image(
            network_png(table),
            caption="Red: positive nonadditivity; blue: negative. Line strength shows magnitude.",
        )
        st.download_button("Interaction CSV", table.to_csv(index=False), "interactions.csv")
        st.download_button("Interaction network PNG", network_png(table), "interaction_network.png")
        st.download_button(
            "Interaction config JSON",
            json.dumps(
                _config(
                    spec,
                    dataset_id=dataset.entry["id"] if dataset is not None else None,
                    layer=layer_name,
                    channels=channels,
                    method=method,
                    target_class=target,
                    image_id=image_id,
                    training_reference_ids=reference_ids,
                ),
                indent=2,
            ),
            "interaction_config.json",
        )
    st.caption(
        "Nonadditivity is pair effect minus both individual effects. Single-image interaction "
        "checks (n=1) are descriptive without inferential p-values, and this small graph does "
        "not identify a complete neural circuit. For paired held-out nonadditivity bootstrap CIs "
        "and Benjamini–Hochberg FDR across pairs, use **Dataset Experiments → Paired feature interactions**."
    )
    with st.expander("Manual channel ablation"):
        manual = st.multiselect(
            "Channels to replace", range(shapes[layer_name][1]), key="wb_manual_channels"
        )
        if st.button("Compare manual replacement", disabled=not layer_editable):
            if method == "training_mean" and training_mean is None:
                st.error("Supply training reference images for mean replacement.")
            else:
                try:
                    outcome = manual_channel_ablation(
                        model,
                        spec,
                        image,
                        layer_name,
                        manual,
                        method=method,
                        training_mean=training_mean,
                    )
                    st.session_state.wb_manual = (
                        (identity, layer_name, image_id, tuple(manual), method, target_index),
                        outcome["baseline"],
                        outcome["intervened"],
                    )
                except Exception as exc:
                    st.error(f"Manual ablation failed: {exc}")
        manual_key = (identity, layer_name, image_id, tuple(manual), method, target_index)
        if "wb_manual" in st.session_state and st.session_state.wb_manual[0] == manual_key:
            baseline, changed = st.session_state.wb_manual[1:]
            table = pd.DataFrame(
                {
                    "class": spec.class_names,
                    "baseline": baseline,
                    "intervened": changed,
                    "change": changed - baseline,
                }
            )
            st.dataframe(table, hide_index=True, width="stretch")
            st.download_button(
                "Manual ablation CSV", table.to_csv(index=False), "manual_ablation.csv"
            )
