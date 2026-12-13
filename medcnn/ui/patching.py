"""Activation Patching page."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from ..patching import patch_activations, sensitivity_scan
from .common import _config, _figure_png, _reused_module_notice, _select_image


def render_activation_patching(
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
):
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
    channel = (
        None
        if all_channels
        else int(st.number_input("Channel to transfer", 0, max_channel, key="wb_patch_channel"))
    )
    spatial = st.checkbox("Limit to spatial region")
    region = None
    if spatial:
        x0, x1 = st.slider("Horizontal fraction", 0.0, 1.0, (0.25, 0.75))
        y0, y1 = st.slider("Vertical fraction", 0.0, 1.0, (0.25, 0.75))
        region = (x0, y0, x1, y1)
    patch_key = (identity, layer_name, recipient_id, donor_id, channel, region)
    if st.button("Patch and compare", type="primary", disabled=not layer_editable):
        try:
            result = patch_activations(
                model,
                spec,
                recipient,
                donor,
                layer_name,
                None if channel is None else [channel],
                region,
            )
            st.session_state.wb_patch = (patch_key, result)
        except Exception as exc:
            st.error(f"Activation patching failed: {exc}")
    if "wb_patch" in st.session_state and st.session_state.wb_patch[0] == patch_key:
        result = st.session_state.wb_patch[1]
        patch_config = _config(
            spec,
            dataset_id=dataset.entry["id"] if dataset is not None else None,
            layer=result["layer"],
            channels=result["channels"],
            region=result["region"],
            recipient=recipient_id,
            donor=donor_id,
            target_class=target,
        )
        st.caption(
            f"Recipient: **{recipient_id}** · Donor: **{donor_id}** · "
            f"Layer: `{result['layer']}` · Channels: {result['channels']} · Target: **{target}**"
        )
        comparison = pd.DataFrame(
            {name: result[name] for name in ("original", "donor", "control", "patched")},
            index=spec.class_names,
        )
        st.dataframe(comparison, width="stretch")
        st.bar_chart(comparison.loc[[target]].T)
        st.metric(
            "Patched target probability change",
            f"{result['patched'][target_index] - result['original'][target_index]:+.5f}",
        )
        st.download_button("Patching CSV", comparison.to_csv(), "patching.csv")
        fig, ax = plt.subplots(figsize=(5, 3))
        comparison.loc[target].plot.bar(ax=ax, color=["#456", "#999", "#8aa", "#c45"])
        ax.set(ylabel=f"P({target})", ylim=(0, 1))
        st.download_button("Patching PNG", _figure_png(fig), "patching.png")
        plt.close(fig)
        st.download_button(
            "Patching config JSON",
            json.dumps(patch_config, indent=2),
            "patching_config.json",
        )
    editable_layers = [name for name, info in layer_info.items() if info["editable"]]
    default_scan = [layer_name] if layer_editable else editable_layers[:1]
    scan_layers = st.multiselect("Sensitivity comparison layers", editable_layers, default=default_scan)
    scan_key = (identity, tuple(scan_layers), recipient_id, donor_id, region, target_index)
    if st.button("Compare selected layers", disabled=not editable_layers) and scan_layers:
        if len(scan_layers) > 8:
            st.error("Select at most eight layers for a CPU-friendly scan.")
        else:
            try:
                scan = sensitivity_scan(
                    model, spec, recipient, donor, scan_layers, target_index, region=region
                )
                st.session_state.wb_scan = (scan_key, scan)
            except Exception as exc:
                st.error(f"Layer sensitivity scan failed: {exc}")
    channel_scan = st.multiselect(
        "Sensitivity comparison channels in current layer",
        range(shapes[layer_name][1]),
        default=list(range(min(4, shapes[layer_name][1]))),
    )
    channel_scan_key = (
        identity,
        layer_name,
        tuple(channel_scan),
        recipient_id,
        donor_id,
        region,
        target_index,
    )
    if st.button("Compare selected channels", disabled=not layer_editable) and channel_scan:
        if len(channel_scan) > 8:
            st.error("Select at most eight channels for a CPU-friendly scan.")
        else:
            try:
                scan = sensitivity_scan(
                    model,
                    spec,
                    recipient,
                    donor,
                    [layer_name],
                    target_index,
                    channels_by_layer={layer_name: channel_scan},
                    region=region,
                )
                st.session_state.wb_channel_scan = (channel_scan_key, scan)
            except Exception as exc:
                st.error(f"Channel sensitivity scan failed: {exc}")
    if "wb_scan" in st.session_state and st.session_state.wb_scan[0] == scan_key:
        st.dataframe(st.session_state.wb_scan[1], hide_index=True, width="stretch")
        st.download_button(
            "Sensitivity CSV",
            st.session_state.wb_scan[1].to_csv(index=False),
            "patch_sensitivity.csv",
        )
    if "wb_channel_scan" in st.session_state and st.session_state.wb_channel_scan[0] == channel_scan_key:
        st.dataframe(st.session_state.wb_channel_scan[1], hide_index=True, width="stretch")
        st.download_button(
            "Channel sensitivity CSV",
            st.session_state.wb_channel_scan[1].to_csv(index=False),
            "channel_sensitivity.csv",
        )
    st.caption(
        "The same-image control must reproduce the recipient. Single-image scans (n=1) report "
        "descriptive checkpoint sensitivity without inferential p-values or FDR correction; "
        "neither proves a biological mechanism."
    )
