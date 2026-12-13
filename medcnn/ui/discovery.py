"""Feature Discovery page."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from ..feature_discovery import (
    annotate_examples,
    cluster_features,
    extract_bank,
    false_positives,
    pca_projection,
    prediction_rule,
    top_examples,
)
from ..utils import workspace_path
from ..workbench import capture_map, device_of, get_layer, logits, preprocess
from .common import _config, _figure_png, _overlay, _uploaded_items


def render_feature_discovery(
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
):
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
        count = st.slider("Paired test images to inspect", 2, maximum, min(24, maximum))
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
                sample_cache_key,
                (items, images, labels_by_id),
            )
    else:
        files = st.file_uploader(
            "Upload an image set",
            type=("png", "jpg", "jpeg"),
            accept_multiple_files=True,
            key="wb_feature_files",
        )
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
            bank = extract_bank_fn(
                model,
                spec,
                layer_name,
                items,
                cache_dir=workspace_path("workbench_cache/features"),
                progress=lambda done, total: bar.progress(done / total),
            )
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
            rows = false_positives(
                bank,
                spec,
                labels_by_id,
                target_index,
                channel,
                statistic=statistic,
                threshold=decision_threshold,
            )
            st.caption(
                f"Matching confident false positives for **{target}**: "
                f"{len(rows)} of {len(bank['ids'])} inspected images."
            )
            if not rows:
                st.info(f"No inspected images were misclassified as {target}.")
            else:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            raw_tops = top_examples(bank, channel, count=min(8, len(items)), statistic=statistic)
            rows = annotate_examples(
                raw_tops,
                bank,
                spec,
                labels_by_id=labels_by_id,
                target_class=target_index,
                threshold=decision_threshold,
            )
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
        clusters = (
            2
            if len(items) == 2
            else st.slider("Representation clusters", 2, min(8, len(items)), min(3, len(items)))
        )
        labels = cluster_features(bank, clusters)
        coordinates = pca_projection(bank, n_components=2)
        if coordinates is not None:
            scatter = pd.DataFrame(
                {
                    "PC1": coordinates[:, 0],
                    "PC2": coordinates[:, 1],
                    "cluster": labels.astype(str),
                    "image_id": bank["ids"],
                }
            )
            st.scatter_chart(scatter, x="PC1", y="PC2", color="cluster")
        else:
            scatter = pd.DataFrame({"cluster": labels.astype(str), "image_id": bank["ids"]})
            st.info("2D PCA scatter requires at least 2 images and 2 channels in the selected layer.")
        st.download_button("Feature and cluster CSV", scatter.to_csv(index=False), "features.csv")
        st.download_button(
            "Feature config JSON",
            json.dumps(
                _config(
                    spec,
                    dataset_id=dataset.entry["id"] if dataset is not None else None,
                    layer=layer_name,
                    image_ids=bank["ids"].tolist(),
                    channel=channel,
                    ranking_statistic=statistic,
                    clusters=clusters,
                    cluster_seed=42,
                ),
                indent=2,
            ),
            "feature_config.json",
        )
        if research_example:
            short = layer_name.removeprefix("backbone.")
            rank_path = spec.checkpoint.parent / "layers" / short.replace(".", "_") / "ranking.csv"
            if rank_path.exists():
                st.subheader("Training-label associations")
                st.dataframe(pd.read_csv(rank_path).head(30), hide_index=True, width="stretch")
                st.caption("Association with dataset labels is observational and is separate from the activation ranking above.")
        st.caption("Clusters describe similarity in this layer's pooled activations; they are not clinical categories.")
