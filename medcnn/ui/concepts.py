"""Concept Explorer page."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ..concepts import (
    _digests,
    concept_intervention,
    fit_class_direction_reference,
    fit_concept,
    orthogonalize_direction,
)
from ..utils import workspace_path
from .common import _config, _figure_png, _reused_module_notice, _select_image, _uploaded_items


def render_concept_explorer(
    model,
    spec,
    dataset,
    layer_name,
    target,
    target_index,
    identity,
    current_calls,
    layer_editable,
):
    st.subheader("Concept Explorer")
    if not layer_editable:
        st.info(
            f"Reused module: probe fitting uses invocation {current_calls} of {current_calls} "
            f"(last activation) for `{layer_name}`; direction interventions are blocked."
        )
    st.write("Provide disjoint positive and negative examples for fitting and evaluation. Labels are supplied by you; no clinical concept is inferred automatically.")
    groups = {}
    for name in ("fit_positive", "fit_negative", "eval_positive", "eval_negative"):
        files = st.file_uploader(
            name.replace("_", " ").title(),
            type=("png", "jpg", "jpeg"),
            accept_multiple_files=True,
            key=f"wb_{name}",
        )
        groups[name] = _uploaded_items(files, spec)[0] if files else []
    regularization = st.number_input("Probe regularization C", min_value=0.001, max_value=100.0, value=1.0)
    tune_c = st.checkbox("Tune regularization C on fit split", value=False, key="wb_concept_tune_c")
    concept_key = (
        identity,
        layer_name,
        regularization,
        tune_c,
        tuple((name, tuple(i for i, _ in groups[name])) for name in groups),
    )
    if st.button("Fit and evaluate concept", type="primary"):
        try:
            result = fit_concept(
                model,
                spec,
                layer_name,
                groups["fit_positive"],
                groups["fit_negative"],
                groups["eval_positive"],
                groups["eval_negative"],
                regularization,
                cache_dir=workspace_path("workbench_cache/features"),
                tune_c=tune_c,
            )
            st.session_state.wb_concept = (concept_key, result)
        except Exception as exc:
            st.error(str(exc))
    if "wb_concept" in st.session_state and st.session_state.wb_concept[0] == concept_key:
        result = st.session_state.wb_concept[1]
        a, b, c_col = st.columns(3)
        a.metric("Held-out concept accuracy", f"{result['evaluation_accuracy']:.3f}")
        b.metric("Held-out concept ROC-AUC", f"{result['evaluation_roc_auc']:.3f}")
        stab_val = (
            f"{result['direction_stability_mean_cosine']:.3f}"
            if result.get("stability_available") and result.get("direction_stability_mean_cosine") is not None
            else "n/a"
        )
        c_col.metric("Direction stability (mean cos)", stab_val)
        if result.get("c_tuned"):
            st.caption(f"Fit-split CV selected regularization C = `{result['selected_c']}`.")
        elif result.get("c_tuning_note"):
            st.caption(result["c_tuning_note"])
        if result.get("stability_available"):
            st.caption(
                f"Training-resample direction stability ({result['stability_resamples']} resamples): "
                f"mean pairwise cosine {result['direction_stability_mean_cosine']:.3f} ± "
                f"{result['direction_stability_std_cosine']:.3f} "
                f"(min {result['direction_stability_min_cosine']:.3f}; "
                f"mean cosine to full fit {result['direction_cosine_to_full_mean']:.3f})."
            )
        if result.get("null_eval_accuracy_mean") is not None:
            null_auc = (
                f" · Null ROC-AUC: {result['null_eval_auc_mean']:.3f}"
                if result.get("null_eval_auc_mean") is not None
                else ""
            )
            st.caption(
                f"Shuffled-label null control ({result['null_permutations']} permutations): "
                f"accuracy {result['null_eval_accuracy_mean']:.3f} ± {result['null_eval_accuracy_std']:.3f} "
                f"(above null: {result['decodability_above_null']:+.3f}){null_auc}. "
                "Linear decodability is distinct from intervention sensitivity and does not establish a clinical concept."
            )
        evaluation = pd.DataFrame(
            {
                "image_id": result["evaluation_ids"],
                "concept_label": result["evaluation_labels"],
                "concept_probability": result["evaluation_probabilities"],
            }
        )
        st.dataframe(evaluation, hide_index=True, width="stretch")
        st.download_button("Concept evaluation CSV", evaluation.to_csv(index=False), "concept_evaluation.csv")
        st.download_button(
            "Concept direction CSV",
            pd.DataFrame(
                {"channel": np.arange(len(result["direction"])), "direction": result["direction"]}
            ).to_csv(index=False),
            "concept_direction.csv",
        )
        st.download_button(
            "Concept fit config JSON",
            json.dumps(
                _config(
                    spec,
                    dataset_id=dataset.entry["id"] if dataset is not None else None,
                    layer=layer_name,
                    fit_ids=[i for group in ("fit_positive", "fit_negative") for i, _ in groups[group]],
                    eval_ids=result["evaluation_ids"].tolist(),
                    regularization_C=regularization,
                ),
                indent=2,
            ),
            "concept_fit_config.json",
        )
        reference_direction = None
        if dataset is not None and len(getattr(dataset, "classes", ())) >= 2:
            try:
                eval_digests = _digests(groups["eval_positive"] + groups["eval_negative"])
                class_ref = fit_class_direction_reference(
                    model,
                    spec,
                    dataset,
                    layer_name,
                    target_index,
                    regularization=result.get("selected_c", regularization),
                    cache_dir=workspace_path("workbench_cache/features"),
                    exclude_digests=eval_digests,
                )
                reference_direction = class_ref["direction"]
                orth = orthogonalize_direction(result["direction"], reference_direction)
                st.write("**Class-direction collinearity & orthogonal control**")
                st.caption(
                    f"Cosine with `{target}` training-class direction: "
                    f"`{orth['cosine_similarity']:+.3f}` (|cos| = `{orth['abs_cosine_similarity']:.3f}`, "
                    f"orthogonal fraction = `{orth['orthogonal_fraction']:.3f}`)."
                )
                if orth["abs_cosine_similarity"] >= 0.7:
                    st.warning(
                        f"Strong overlap (|cos| = {orth['abs_cosine_similarity']:.2f}) with the "
                        f"layer's `{target}` class direction. Use the orthogonalized shift control "
                        "below to separate class-collinear sensitivity from residual concept sensitivity."
                    )
            except Exception as exc:
                st.caption(f"Class-direction collinearity reference unavailable: {exc}")

        image_id, _original, image = _select_image(spec, "concept_target", dataset=dataset)
        alpha = st.number_input("Direction shift magnitude", min_value=0.01, max_value=10.0, value=1.0)
        seed = st.number_input("Random control seed", min_value=0, value=42)
        effect_key = (concept_key, image_id, target_index, alpha, seed, reference_direction is not None)
        if not layer_editable:
            _reused_module_notice(layer_name, current_calls)
        if st.button("Intervene along direction", disabled=not layer_editable):
            try:
                measured = concept_intervention(
                    model,
                    spec,
                    image,
                    layer_name,
                    result["direction"],
                    target_index,
                    alpha,
                    seed,
                    reference_direction=reference_direction,
                )
                st.session_state.wb_concept_effect = (effect_key, measured)
            except Exception as exc:
                st.error(f"Concept intervention failed: {exc}")
        if "wb_concept_effect" in st.session_state and st.session_state.wb_concept_effect[0] == effect_key:
            measured = st.session_state.wb_concept_effect[1]
            conds = [
                ("baseline", "baseline"),
                ("positive shift", "positive_shift"),
                ("negative shift", "negative_shift"),
                ("random control", "random_control"),
                ("zero control", "zero_control"),
            ]
            if measured.get("orthogonal_shift_prob") is not None:
                conds.append(("orthogonal shift", "orthogonal_shift_prob"))
            effects = pd.DataFrame(
                {
                    "condition": [label for label, _ in conds],
                    "target_probability": [measured[k] for _, k in conds],
                }
            )
            st.dataframe(effects, hide_index=True, width="stretch")
            if measured.get("orthogonal_note"):
                st.info(measured["orthogonal_note"])
            st.download_button(
                "Concept intervention CSV",
                effects.to_csv(index=False),
                "concept_intervention.csv",
            )
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.bar(effects["condition"], effects["target_probability"])
            ax.set(ylabel=f"P({target})", ylim=(0, 1))
            ax.tick_params(axis="x", rotation=30)
            st.download_button(
                "Concept intervention PNG",
                _figure_png(fig),
                "concept_intervention.png",
            )
            plt.close(fig)
            st.download_button(
                "Concept config JSON",
                json.dumps(
                    _config(
                        spec,
                        dataset_id=dataset.entry["id"] if dataset is not None else None,
                        layer=layer_name,
                        fit_ids=[i for group in ("fit_positive", "fit_negative") for i, _ in groups[group]],
                        eval_ids=result["evaluation_ids"].tolist(),
                        target_image=image_id,
                        target_class=target,
                        alpha=alpha,
                        seed=seed,
                        regularization_C=regularization,
                    ),
                    indent=2,
                ),
                "concept_config.json",
            )
        st.caption("A concept probe measures association in supplied examples. Direction shifts are controlled model interventions; neither proves a clinical concept.")
