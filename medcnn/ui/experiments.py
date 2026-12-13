"""Dataset Experiments, Ranking Stability, and Controlled Dataset Experiments pages."""

import json

import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch.utils.data import Subset

from ..core import LAYERS
from ..general_experiments import (
    run_experiment,
    run_ranking_stability,
    save_experiment,
    save_ranking_stability,
    summarize_interactions,
    summary_png,
)
from ..pneumoniamnist import loader, stratified_indices
from ..studio import png_bytes as studio_png, run_studio
from ..workbench import device_of
from .common import _config, _reused_module_notice


def render_dataset_experiments(
    model, spec, dataset, layer_name, shape, target_index, identity, layer_calls=1
):
    st.subheader("Dataset Experiments")
    st.write(
        "Run matched interventions on held-out test images, or measure training-only "
        "channel-ranking stability. Reference statistics use training images; concept probes "
        "are evaluated on validation images."
    )
    kind = st.selectbox(
        "Experiment type",
        ("ablation", "patching", "concept", "interaction", "ranking_stability"),
        format_func=lambda value: {
            "ablation": "Channel ablation",
            "patching": "Activation patching",
            "concept": "Class-label concept direction",
            "interaction": "Paired feature interactions",
            "ranking_stability": "Channel-ranking stability (training only)",
        }[value],
    )
    if kind == "ranking_stability":
        st.write(
            "Measures sensitivity of the training-split standardized channel ranking to the "
            "training reference sample. This study reads only training images and is separate "
            "from test-image intervention effect intervals."
        )
        if layer_calls > 1:
            st.info(
                f"Reused module: showing invocation {layer_calls} of {layer_calls} "
                f"(last activation) for `{layer_name}`."
            )
        draws = st.slider("Training reference draws", 2, 10, 5)
        k_max = min(16, shape[1])
        k = 1 if k_max == 1 else st.slider("Top-k channels per draw", 1, k_max, min(4, k_max))
        reference_size = st.slider("Training reference images", 4, 128, 32)
        seed = st.number_input("Dataset experiment seed", 0, 999999, 42)
        stability_key = (identity, layer_name, target_index, draws, k, reference_size, int(seed))
        if st.button("Run dataset experiment", type="primary"):
            try:
                bar = st.progress(0, text="Sampling training references and ranking channels")
                try:
                    draws_df, channel_df, config = run_ranking_stability(
                        model,
                        spec,
                        dataset,
                        layer_name,
                        target_index,
                        k=k,
                        draws=draws,
                        seed=int(seed),
                        reference_size=reference_size,
                        progress=lambda done, total: bar.progress(
                            done / total, text=f"Completed draw {done}/{total}"
                        ),
                    )
                finally:
                    bar.empty()
                saved = save_ranking_stability(
                    draws_df,
                    channel_df,
                    config,
                    spec=spec,
                    dataset=dataset,
                    device=str(device_of(model)),
                )
                st.session_state.wb_ranking_stability = (
                    stability_key,
                    draws_df,
                    channel_df,
                    config,
                    saved,
                )
            except Exception as exc:
                st.error(f"Ranking stability study failed: {exc}")
        if (
            "wb_ranking_stability" in st.session_state
            and st.session_state.wb_ranking_stability[0] == stability_key
        ):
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
            st.download_button(
                "Channel stability CSV", channel_df.to_csv(index=False), "channel_stability.csv"
            )
            st.download_button(
                "Per-draw rankings CSV", draws_df.to_csv(index=False), "ranking_draws.csv"
            )
            st.download_button(
                "Ranking stability config JSON",
                json.dumps(config, indent=2),
                "ranking_stability_config.json",
            )
        st.caption(
            "Ranking stability measures sensitivity of channel selection to the training sample; "
            "keep it separate from test-image intervention effect intervals."
        )
        return
    if layer_calls > 1:
        _reused_module_notice(layer_name, layer_calls)
        return
    maximum = min(64, dataset.count("test"))
    minimum = 4 if kind == "patching" else 2
    if maximum < minimum:
        st.error(f"{kind.title()} needs at least {minimum} test images")
        return
    sample_size = (
        minimum
        if maximum == minimum
        else st.slider("Test images per trial", minimum, maximum, min(8, maximum))
    )
    if maximum == minimum:
        st.caption(f"Test images per trial: {sample_size} (all available)")
    repeats = st.slider("Independent seeded trials", 1, 10, 3)
    seed = st.number_input("Dataset experiment seed", 0, 999999, 42)
    reference_size = (
        st.slider("Training reference images", 4, 128, 32) if kind != "patching" else 32
    )
    bootstrap_draws = st.select_slider("Image bootstrap draws", (200, 500, 1000), value=500)
    channel_count, channels, method, alpha = 1, None, "zero", 0.5
    tune_c, stability_resamples = False, 10
    if kind == "ablation":
        if shape[1] < 2:
            st.error("A matched random-channel control needs a layer with at least two channels")
            return
        channel_count = st.slider(
            "Target-associated channels", 1, min(16, shape[1] - 1), min(2, shape[1] - 1)
        )
        method = st.radio(
            "Dataset replacement", ("zero", "training_mean", "resample"), horizontal=True
        )
        if method == "resample":
            st.caption(
                "Resample replaces selected channels with a training-split reference image's "
                "spatial activation map, preserving spatial structure closer to the activation manifold."
            )
    elif kind == "patching":
        channels = st.multiselect(
            "Patch channels (1–16)", range(shape[1]), default=[0], key="dataset_patch_channels"
        )
        st.caption(
            "Each recipient receives an opposite-label donor patch. The random control uses a "
            "distinct donor with the same label and the same channels; a same-image patch checks "
            "baseline restoration."
        )
    elif kind == "interaction":
        if shape[1] < 2:
            st.error("Paired feature interactions need a layer with at least two channels")
            return
        max_ch = min(8, shape[1])
        channel_count = st.slider(
            "Top training-ranked channels to pair (k choose 2)",
            2,
            max_ch,
            min(4, max_ch),
        )
        explicit_channels = st.multiselect(
            "Optional explicit channels (2–8; overrides top-k selection)",
            range(shape[1]),
            default=[],
            key="dataset_interaction_channels",
        )
        channels = explicit_channels if explicit_channels else None
        method = st.radio(
            "Dataset replacement", ("zero", "training_mean", "resample"), horizontal=True
        )
        st.caption(
            "Reports both logit-space and probability-space nonadditivity (joint − sum of singles) "
            "with matched random-pair controls and Benjamini–Hochberg FDR across tested pairs. "
            "Probability nonadditivity can arise purely from sigmoid/softmax saturation even when "
            "logit contributions are additive; nonadditive sensitivity does not establish a clinical mechanism."
        )
    else:
        alpha = st.number_input("Concept shift magnitude", min_value=0.01, max_value=5.0, value=0.5)
        tune_c = st.checkbox(
            "Tune regularization C on train→val split", value=False, key="dataset_concept_tune_c"
        )
        stability_resamples = st.slider(
            "Direction stability resamples", 0, 20, 10, key="dataset_concept_stability_resamples"
        )
        st.warning(
            "The direction is fitted from dataset class labels. It is a label-associated "
            "direction, not an automatically identified clinical concept."
        )
    key = (
        identity,
        layer_name,
        target_index,
        kind,
        sample_size,
        repeats,
        seed,
        reference_size,
        channel_count,
        tuple(channels or ()),
        method,
        alpha,
        bootstrap_draws,
        tune_c,
        stability_resamples,
    )
    if st.button("Run dataset experiment", type="primary"):
        try:
            if kind == "patching" and not channels:
                raise ValueError("Select at least one channel to patch")
            if kind == "interaction" and channels is not None and not 2 <= len(channels) <= 8:
                raise ValueError("Choose 2–8 explicit channels, or leave blank for training-ranked top-k")
            bar = st.progress(0, text="Running matched test-image conditions")
            try:
                raw, report, config = run_experiment(
                    model,
                    spec,
                    dataset,
                    layer_name,
                    target_index,
                    kind=kind,
                    sample_size=sample_size,
                    repeats=repeats,
                    seed=int(seed),
                    reference_size=reference_size,
                    channel_count=channel_count,
                    channels=channels,
                    method=method,
                    alpha=alpha,
                    bootstrap_draws=bootstrap_draws,
                    tune_c=tune_c,
                    stability_resamples=stability_resamples,
                    progress=lambda done, total: bar.progress(
                        done / total, text=f"Measured {done}/{total} image conditions"
                    ),
                )
            finally:
                bar.empty()
            pair_summary = None
            if kind == "interaction":
                pair_summary, _ = summarize_interactions(
                    raw,
                    seed=int(seed) + 2000,
                    bootstrap_draws=bootstrap_draws,
                    baseline_mode=method,
                )
            saved = save_experiment(
                raw,
                report,
                config,
                spec=spec,
                dataset=dataset,
                device=str(device_of(model)),
                pair_summary=pair_summary,
            )
            st.session_state.wb_dataset_study = (key, raw, report, config, saved, pair_summary)
        except Exception as exc:
            st.error(f"Dataset experiment failed: {exc}")
    if "wb_dataset_study" in st.session_state and st.session_state.wb_dataset_study[0] == key:
        _, raw, report, config, saved, pair_summary = st.session_state.wb_dataset_study
        if kind == "interaction":
            st.success(
                f"Tested {report['n_pairs_tested']} channel pair(s) across "
                f"{report['unique_test_images']} distinct test images ({report['trials']} trials). "
                f"Saved locally to {saved}"
            )
            c1, c2 = st.columns(2)
            c1.metric(
                f"Strongest logit nonadditivity ({report['strongest_logit_pair']})",
                f"{report['mean_logit_effect']:+.4f}",
            )
            c2.metric(
                f"Pairs with logit BH-FDR < 0.05",
                f"{report['n_pairs_logit_fdr_lt_05']} / {report['n_pairs_tested']}",
            )
            st.caption(
                f"Bootstrap unit: `{report.get('bootstrap_unit', 'image_id')}` "
                f"(n={report.get('n_units', report['unique_test_images'])}) · "
                f"Strongest prob pair: `{report['strongest_prob_pair']}` "
                f"(prob BH-FDR < 0.05: {report['n_pairs_prob_fdr_lt_05']} / {report['n_pairs_tested']})."
            )
            if report["unique_test_images"] < 20:
                st.warning(
                    "Fewer than 20 distinct test images: bootstrap intervals and FDR estimates may be unstable."
                )
            if pair_summary is not None:
                st.write("**Pair-level nonadditivity summary (logit & probability space, BH-FDR)**")
                st.dataframe(pair_summary, hide_index=True, width="stretch")
                st.download_button(
                    "Pair summary CSV", pair_summary.to_csv(index=False), "pair_summary.csv"
                )
            st.image(
                summary_png(report),
                caption="Paired logit & probability nonadditivity with 95% bootstrap CIs and matched random-pair contrasts",
            )
            st.dataframe(raw, hide_index=True, width="stretch")
            st.download_button("Experiment per-image CSV", raw.to_csv(index=False), "per_image.csv")
            st.download_button("Experiment comparison PNG", summary_png(report), "comparison.png")
            st.download_button(
                "Experiment configuration JSON", json.dumps(config, indent=2), "config.json"
            )
        else:
            st.success(
                f"Measured {report['unique_test_images']} distinct test images across "
                f"{report['trials']} trials. Saved locally to {saved}"
            )
            st.metric(
                "Mean target probability change",
                f"{report['mean_effect']:+.4f}",
                help="Compared with the unchanged baseline on the same images",
            )
            st.write(
                f"95% image-bootstrap interval: "
                f"[{report['effect_ci_low']:+.4f}, {report['effect_ci_high']:+.4f}]"
            )
            st.write(
                f"Intervention minus matched random: {report['mean_paired_control_difference']:+.4f} "
                f"[{report['control_difference_ci_low']:+.4f}, {report['control_difference_ci_high']:+.4f}]"
            )
            image_consistency = (
                f"{report['image_sign_consistency']:.0%}"
                if report["image_sign_consistency"] is not None
                else "not defined"
            )
            trial_consistency = (
                f"{report['trial_sign_consistency']:.0%}"
                if report["trial_sign_consistency"] is not None
                else "not measurable"
            )
            st.caption(
                f"{report['evidence_label'].capitalize()}. Image sign consistency {image_consistency}; "
                f"trial sign consistency {trial_consistency}. "
                f"Bootstrap unit: `{report.get('bootstrap_unit', 'image_id')}` "
                f"(n={report.get('n_units', report['unique_test_images'])})."
            )
            if report.get("paired_control_p_value") is not None:
                dz_text = (
                    f"{report['paired_control_cohens_dz']:+.3f}"
                    if report.get("paired_control_cohens_dz") is not None
                    else "n/a"
                )
                logit_text = (
                    f" · Mean logit shift: {report['mean_logit_effect']:+.4f}"
                    if report.get("mean_logit_effect") is not None
                    else ""
                )
                st.caption(
                    f"Paired vs. random sign-flip p={report['paired_control_p_value']:.4f} · "
                    f"Paired Cohen's d_z={dz_text}{logit_text}"
                )
            if report.get("direction_stability_mean_cosine") is not None:
                c_note = (
                    f" · Selected C={report['selected_c']}"
                    if report.get("c_tuned")
                    else ""
                )
                st.caption(
                    f"Concept direction stability ({report.get('stability_resamples', 0)} train resamples): "
                    f"mean pairwise cosine {report['direction_stability_mean_cosine']:.3f} "
                    f"(min {report['direction_stability_min_cosine']:.3f}){c_note}."
                )
            if report["unique_test_images"] < 20:
                st.warning(
                    "Fewer than 20 distinct test images: bootstrap intervals and stability estimates may be unstable."
                )
            st.dataframe(pd.DataFrame([report]), hide_index=True, width="stretch")
            st.dataframe(raw, hide_index=True, width="stretch")
            st.image(summary_png(report), caption="Paired probability effects with image-bootstrap intervals")
            st.download_button("Experiment per-image CSV", raw.to_csv(index=False), "per_image.csv")
            st.download_button(
                "Experiment summary CSV", pd.DataFrame([report]).to_csv(index=False), "summary.csv"
            )
            st.download_button("Experiment comparison PNG", summary_png(report), "comparison.png")
            st.download_button(
                "Experiment configuration JSON", json.dumps(config, indent=2), "config.json"
            )
    st.caption(
        "Repeated test-image sensitivity is still exploratory science. Internal edits can be "
        "out of distribution and cannot establish a clinical mechanism."
    )


def render_controlled_experiments(model, spec, dataset, identity):
    st.subheader("Controlled Dataset Experiments")
    st.write("Compare training-ranked channels with repeated random controls on identical held-out images.")
    stages = LAYERS[model.architecture]
    stage = st.selectbox("Experiment stage", stages, index=stages.index(model.layer_name))
    target_dir = spec.checkpoint.parent / "layers" / stage.replace(".", "_")
    if not all((target_dir / name).exists() for name in ("ranking.csv", "training_mean.npy")):
        st.error("Training statistics are missing for this stage. Prepare the saved model's layers first.")
        st.stop()
    ranking = pd.read_csv(target_dir / "ranking.csv")
    mean = np.load(target_dir / "training_mean.npy")
    sample_size = st.slider(
        "Stratified test images", 2, dataset.count("test"), min(64, dataset.count("test"))
    )
    budgets = st.multiselect("Channel budgets", (1, 2, 4, 8, 16), default=(1, 4, 8))
    repeats = st.slider("Random controls per budget", 2, 10, 3)
    seed = st.number_input("Experiment seed", 0, 999999, 42)
    methods = st.multiselect(
        "Replacement methods", ("zero", "training_mean"), default=("zero", "training_mean")
    )
    config_key = (identity, stage, sample_size, tuple(budgets), repeats, seed, tuple(methods))
    if st.button("Run controlled experiment", type="primary"):
        if not budgets or not methods:
            st.error("Choose at least one budget and replacement method.")
        else:
            checkpoint = torch.load(spec.checkpoint, map_location="cpu", weights_only=True)
            test_set = dataset.datasets["test"]
            indices = stratified_indices(test_set.labels, sample_size, seed)
            batches = loader(Subset(test_set, indices.tolist()), batch_size=16)
            with st.spinner("Running real interventions on paired test images…"):
                summary, raw = run_studio(
                    model,
                    batches,
                    stage,
                    ranking,
                    checkpoint["threshold"],
                    mean,
                    budgets,
                    repeats,
                    seed,
                    methods,
                )
            configuration = _config(
                spec,
                dataset_id=dataset.entry["id"] if dataset is not None else None,
                dataset=dataset.entry["name"],
                split="test",
                official_ids=test_set.indices[indices].tolist(),
                layer=stage,
                budgets=budgets,
                repeats=repeats,
                seed=seed,
                methods=methods,
                threshold=checkpoint["threshold"],
            )
            st.session_state.wb_studio = (config_key, summary, raw, configuration)
    if "wb_studio" in st.session_state and st.session_state.wb_studio[0] == config_key:
        _, summary, raw, configuration = st.session_state.wb_studio
        st.dataframe(summary, hide_index=True, width="stretch")
        st.image(studio_png(summary))
        st.download_button("Summary CSV", summary.to_csv(index=False), "summary.csv")
        st.download_button("Per-image CSV", raw.to_csv(index=False), "predictions.csv")
        st.download_button("Comparison PNG", studio_png(summary), "comparison.png")
        st.download_button(
            "Configuration JSON", json.dumps(configuration, indent=2), "configuration.json"
        )
    st.caption(
        "The test subset is never used to fit the head or rank channels. "
        "Random error bars are SD across channel selections."
    )
