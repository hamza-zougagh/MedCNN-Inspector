"""Small, paired dataset experiments for compatible 2D classifiers.

Reference statistics and concept probes use train/validation only. Every measured
condition in a trial uses the same held-out recipients. Intervals resample unique
recipient images, so repeated trials never pretend to be independent patients.
"""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from PIL import Image
import torch

from .concepts import DEFAULT_C_GRID, concept_intervention, fit_concept
from .feature_discovery import extract_bank
from .patching import patch_activations
from .provenance import build_provenance, compare_provenance, config_fingerprint
from .stats import (adjust_experiment_pvalues, benjamini_hochberg,
                    cluster_bootstrap_ci, paired_cohens_dz,
                    paired_sign_flip_pvalue)
from .utils import file_hash, workspace_path
from .workbench import (assert_single_call_layer, capture_map, device_of, edit_map,
                        get_layer, logits, predict_image, preprocess, probabilities)


def bootstrap_ci(values, seed=42, draws=500, confidence=.95):
    """Percentile CI for a mean, with deterministic image-level resampling."""
    return cluster_bootstrap_ci(values, cluster_ids=None, seed=seed,
                                draws=draws, confidence=confidence)


def summarize(raw, seed=42, bootstrap_draws=500):
    """Summarize paired effects, aggregating repeated recipients before bootstrap.

    When per-image rows contain non-empty `group_id` values spanning multiple
    images (at least two distinct groups and fewer groups than images),
    bootstrap intervals and paired tests resample at the `group_id` cluster
    level (`bootstrap_unit="group_id"`). Otherwise resampling operates at the
    unique `image_id` level (`bootstrap_unit="image_id"`).
    """
    required = {"image_id", "trial", "effect", "random_effect", "control_effect"}
    if raw.empty or not required <= set(raw):
        raise ValueError("Experiment rows are incomplete")
    agg_cols = ["effect", "random_effect", "control_effect"]
    has_logits = {"logit_effect", "random_logit_effect"} <= set(raw.columns)
    if has_logits:
        agg_cols.extend(["logit_effect", "random_logit_effect"])
    per_image = raw.groupby("image_id", sort=True)[agg_cols].mean()

    use_clusters = False
    img_groups = None
    if "group_id" in raw.columns:
        img_groups = raw.groupby("image_id", sort=True)["group_id"].first().fillna("").astype(str).str.strip()
        if img_groups.ne("").all():
            n_groups = int(img_groups.nunique())
            if 2 <= n_groups < len(per_image):
                use_clusters = True

    if use_clusters:
        bootstrap_unit = "group_id"
        per_unit = per_image.assign(_group=img_groups).groupby("_group", sort=True)[agg_cols].mean()
    else:
        bootstrap_unit = "image_id"
        per_unit = per_image

    image_effects = per_image.effect.to_numpy(dtype=float)
    unit_effects = per_unit.effect.to_numpy(dtype=float)
    unit_contrasts = (per_unit.effect - per_unit.random_effect).to_numpy(dtype=float)
    low, high = bootstrap_ci(unit_effects, seed, bootstrap_draws)
    control_low, control_high = bootstrap_ci(unit_contrasts, seed + 1, bootstrap_draws)
    trial_effects = raw.groupby("trial").effect.mean().to_numpy(dtype=float)
    mean = float(unit_effects.mean())
    sign = np.sign(mean)
    consistent = float(np.mean(np.sign(image_effects) == sign)) if sign else None
    stable_trials = (float(np.mean(np.sign(trial_effects) == sign))
                     if sign and len(trial_effects) > 1 else None)
    repeated = (len(trial_effects) >= 3 and len(unit_effects) >= 20 and
                (low > 0 or high < 0) and
                (control_low > 0 or control_high < 0))
    report = {
        "mean_effect": mean,
        "mean_absolute_effect": float(np.abs(unit_effects).mean()),
        "effect_ci_low": low,
        "effect_ci_high": high,
        "mean_random_effect": float(per_unit.random_effect.mean()),
        "mean_paired_control_difference": float(unit_contrasts.mean()),
        "control_difference_ci_low": control_low,
        "control_difference_ci_high": control_high,
        "mean_baseline_control_error": float(per_image.control_effect.abs().mean()),
        "between_image_sd": float(image_effects.std(ddof=1)) if len(image_effects) > 1 else None,
        "between_trial_sd": float(trial_effects.std(ddof=1)) if len(trial_effects) > 1 else None,
        "image_sign_consistency": consistent,
        "trial_sign_consistency": stable_trials,
        "unique_test_images": int(len(per_image)),
        "trials": int(len(trial_effects)),
        "bootstrap_unit": bootstrap_unit,
        "n_units": int(len(per_unit)),
        "effect_cohens_dz": paired_cohens_dz(unit_effects),
        "paired_control_cohens_dz": paired_cohens_dz(unit_contrasts),
        "paired_control_p_value": paired_sign_flip_pvalue(unit_contrasts, seed=seed + 2),
        "evidence_label": "repeated test-image sensitivity" if repeated else "exploratory",
    }
    if has_logits:
        unit_logit_effects = per_unit.logit_effect.to_numpy(dtype=float)
        unit_logit_contrasts = (per_unit.logit_effect - per_unit.random_logit_effect).to_numpy(dtype=float)
        logit_low, logit_high = bootstrap_ci(unit_logit_effects, seed + 3, bootstrap_draws)
        logit_ctrl_low, logit_ctrl_high = bootstrap_ci(unit_logit_contrasts, seed + 4, bootstrap_draws)
        report.update({
            "mean_logit_effect": float(unit_logit_effects.mean()),
            "logit_effect_ci_low": logit_low,
            "logit_effect_ci_high": logit_high,
            "mean_paired_logit_control_difference": float(unit_logit_contrasts.mean()),
            "logit_control_difference_ci_low": logit_ctrl_low,
            "logit_control_difference_ci_high": logit_ctrl_high,
            "logit_control_p_value": paired_sign_flip_pvalue(unit_logit_contrasts, seed=seed + 5),
        })
    return report


def _summarize_unit_series(values, seed, bootstrap_draws):
    arr = np.asarray(values, dtype=float)
    low, high = bootstrap_ci(arr, seed, bootstrap_draws)
    return {
        "mean": float(arr.mean()),
        "ci_low": low,
        "ci_high": high,
        "cohens_dz": paired_cohens_dz(arr),
        "p_value": paired_sign_flip_pvalue(arr, seed=seed + 1),
    }


def summarize_interactions(raw, seed=42, bootstrap_draws=500, baseline_mode=None):
    """Aggregate paired dataset interaction rows into pair-level and run-level summaries.

    Aggregates repeated trials per ``(pair, image_id)`` before resampling. When
    non-empty ``group_id`` values span multiple images (``2 <= n_groups < n_images``),
    bootstrap intervals and sign-flip tests operate at the ``group_id`` cluster level.
    Applies Benjamini-Hochberg FDR across all tested pairs in the run.
    """
    required = {
        "image_id", "trial", "channel_a", "channel_b", "pair_label",
        "single_a_effect", "single_b_effect", "joint_effect",
        "nonadditivity", "random_nonadditivity",
        "paired_nonadditivity_control_difference",
        "abs_nonadditivity", "paired_abs_nonadditivity_control_difference",
        "logit_nonadditivity", "random_logit_nonadditivity",
        "paired_logit_nonadditivity_control_difference",
    }
    if raw.empty or not required <= set(raw.columns):
        raise ValueError("Interaction experiment rows are incomplete")

    agg_cols = [
        "single_a_effect", "single_b_effect", "joint_effect",
        "nonadditivity", "random_nonadditivity",
        "paired_nonadditivity_control_difference",
        "abs_nonadditivity", "paired_abs_nonadditivity_control_difference",
        "logit_nonadditivity", "random_logit_nonadditivity",
        "paired_logit_nonadditivity_control_difference",
    ]
    pair_keys = (
        raw[["channel_a", "channel_b", "pair_label"]]
        .drop_duplicates()
        .sort_values(["channel_a", "channel_b"], kind="stable")
        .itertuples(index=False, name=None)
    )
    pair_rows = []
    bootstrap_unit_overall = "image_id"
    n_units_overall = 0
    unique_images_overall = int(raw["image_id"].nunique())
    n_trials = int(raw["trial"].nunique())

    for idx, (c_a, c_b, pair_label) in enumerate(pair_keys):
        sub = raw[(raw["channel_a"] == c_a) & (raw["channel_b"] == c_b)]
        per_image = sub.groupby("image_id", sort=True)[agg_cols].mean()

        use_clusters = False
        img_groups = None
        if "group_id" in sub.columns:
            img_groups = (
                sub.groupby("image_id", sort=True)["group_id"]
                .first().fillna("").astype(str).str.strip()
            )
            if img_groups.ne("").all():
                n_groups = int(img_groups.nunique())
                if 2 <= n_groups < len(per_image):
                    use_clusters = True

        if use_clusters:
            bootstrap_unit = "group_id"
            per_unit = per_image.assign(_group=img_groups).groupby("_group", sort=True)[agg_cols].mean()
        else:
            bootstrap_unit = "image_id"
            per_unit = per_image

        bootstrap_unit_overall = bootstrap_unit
        n_units_overall = int(len(per_unit))

        base_seed = int(seed) + idx * 10
        prob_na = _summarize_unit_series(per_unit["nonadditivity"], base_seed, bootstrap_draws)
        prob_ctrl = _summarize_unit_series(
            per_unit["paired_nonadditivity_control_difference"], base_seed + 2, bootstrap_draws
        )
        abs_ctrl = _summarize_unit_series(
            per_unit["paired_abs_nonadditivity_control_difference"], base_seed + 4, bootstrap_draws
        )
        logit_na = _summarize_unit_series(
            per_unit["logit_nonadditivity"], base_seed + 6, bootstrap_draws
        )
        logit_ctrl = _summarize_unit_series(
            per_unit["paired_logit_nonadditivity_control_difference"], base_seed + 8, bootstrap_draws
        )

        pair_rows.append({
            "channel_a": int(c_a),
            "channel_b": int(c_b),
            "pair_label": str(pair_label),
            "mean_single_a_effect": float(per_unit["single_a_effect"].mean()),
            "mean_single_b_effect": float(per_unit["single_b_effect"].mean()),
            "mean_joint_effect": float(per_unit["joint_effect"].mean()),
            "mean_nonadditivity": prob_na["mean"],
            "nonadditivity_ci_low": prob_na["ci_low"],
            "nonadditivity_ci_high": prob_na["ci_high"],
            "nonadditivity_cohens_dz": prob_na["cohens_dz"],
            "nonadditivity_p_value": prob_na["p_value"],
            "mean_random_nonadditivity": float(per_unit["random_nonadditivity"].mean()),
            "mean_paired_control_difference": prob_ctrl["mean"],
            "paired_control_ci_low": prob_ctrl["ci_low"],
            "paired_control_ci_high": prob_ctrl["ci_high"],
            "paired_control_p_value": prob_ctrl["p_value"],
            "mean_abs_nonadditivity": float(per_unit["abs_nonadditivity"].mean()),
            "mean_paired_abs_control_difference": abs_ctrl["mean"],
            "paired_abs_control_p_value": abs_ctrl["p_value"],
            "mean_logit_nonadditivity": logit_na["mean"],
            "logit_nonadditivity_ci_low": logit_na["ci_low"],
            "logit_nonadditivity_ci_high": logit_na["ci_high"],
            "logit_nonadditivity_cohens_dz": logit_na["cohens_dz"],
            "logit_nonadditivity_p_value": logit_na["p_value"],
            "mean_random_logit_nonadditivity": float(per_unit["random_logit_nonadditivity"].mean()),
            "mean_paired_logit_control_difference": logit_ctrl["mean"],
            "paired_logit_control_ci_low": logit_ctrl["ci_low"],
            "paired_logit_control_ci_high": logit_ctrl["ci_high"],
            "paired_logit_control_p_value": logit_ctrl["p_value"],
            "unique_test_images": int(len(per_image)),
            "bootstrap_unit": bootstrap_unit,
            "n_units": int(len(per_unit)),
        })

    pair_df = pd.DataFrame(pair_rows)
    for p_col, q_col in (
        ("nonadditivity_p_value", "fdr_q_value"),
        ("paired_control_p_value", "paired_control_fdr_q_value"),
        ("logit_nonadditivity_p_value", "logit_fdr_q_value"),
        ("paired_logit_control_p_value", "paired_logit_control_fdr_q_value"),
    ):
        q_vals = benjamini_hochberg(pair_df[p_col].tolist())
        pair_df[q_col] = [None if np.isnan(q) else float(q) for q in q_vals]

    order = sorted(
        range(len(pair_df)),
        key=lambda i: (
            -abs(float(pair_df.iloc[i]["mean_logit_nonadditivity"])),
            int(pair_df.iloc[i]["channel_a"]),
            int(pair_df.iloc[i]["channel_b"]),
        ),
    )
    pair_df = pair_df.iloc[order].reset_index(drop=True)

    strongest_logit_row = pair_df.iloc[0]
    strongest_prob_idx = int(
        np.argmax(np.abs(pair_df["mean_nonadditivity"].to_numpy(dtype=float)))
    )
    strongest_prob_row = pair_df.iloc[strongest_prob_idx]

    def _json_val(v):
        if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
            return None
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        return v

    top_pairs = [
        {
            "pair_label": str(r["pair_label"]),
            "channel_a": int(r["channel_a"]),
            "channel_b": int(r["channel_b"]),
            "mean_nonadditivity": float(r["mean_nonadditivity"]),
            "nonadditivity_ci_low": float(r["nonadditivity_ci_low"]),
            "nonadditivity_ci_high": float(r["nonadditivity_ci_high"]),
            "mean_paired_control_difference": float(r["mean_paired_control_difference"]),
            "fdr_q_value": _json_val(r["fdr_q_value"]),
            "mean_logit_nonadditivity": float(r["mean_logit_nonadditivity"]),
            "logit_nonadditivity_ci_low": float(r["logit_nonadditivity_ci_low"]),
            "logit_nonadditivity_ci_high": float(r["logit_nonadditivity_ci_high"]),
            "mean_paired_logit_control_difference": float(r["mean_paired_logit_control_difference"]),
            "logit_fdr_q_value": _json_val(r["logit_fdr_q_value"]),
        }
        for _, r in pair_df.head(10).iterrows()
    ]

    n_prob_sig = int(
        sum(1 for v in pair_df["fdr_q_value"] if v is not None and not np.isnan(v) and v < 0.05)
    )
    n_logit_sig = int(
        sum(1 for v in pair_df["logit_fdr_q_value"] if v is not None and not np.isnan(v) and v < 0.05)
    )

    run_summary = {
        "kind": "interaction",
        "n_pairs_tested": int(len(pair_df)),
        "bootstrap_unit": bootstrap_unit_overall,
        "n_units": n_units_overall,
        "unique_test_images": unique_images_overall,
        "trials": n_trials,
        "repeats": n_trials,
        "baseline_mode": baseline_mode,
        "n_pairs_prob_fdr_lt_05": n_prob_sig,
        "n_pairs_logit_fdr_lt_05": n_logit_sig,
        "strongest_logit_pair": str(strongest_logit_row["pair_label"]),
        "strongest_prob_pair": str(strongest_prob_row["pair_label"]),
        "mean_effect": float(strongest_logit_row["mean_nonadditivity"]),
        "effect_ci_low": float(strongest_logit_row["nonadditivity_ci_low"]),
        "effect_ci_high": float(strongest_logit_row["nonadditivity_ci_high"]),
        "mean_paired_control_difference": float(strongest_logit_row["mean_paired_control_difference"]),
        "control_difference_ci_low": float(strongest_logit_row["paired_control_ci_low"]),
        "control_difference_ci_high": float(strongest_logit_row["paired_control_ci_high"]),
        "effect_cohens_dz": _json_val(strongest_logit_row["logit_nonadditivity_cohens_dz"]),
        "paired_control_cohens_dz": _json_val(strongest_logit_row["nonadditivity_cohens_dz"]),
        "paired_control_p_value": _json_val(strongest_logit_row["paired_control_p_value"]),
        "mean_logit_effect": float(strongest_logit_row["mean_logit_nonadditivity"]),
        "logit_effect_ci_low": float(strongest_logit_row["logit_nonadditivity_ci_low"]),
        "logit_effect_ci_high": float(strongest_logit_row["logit_nonadditivity_ci_high"]),
        "mean_paired_logit_control_difference": float(strongest_logit_row["mean_paired_logit_control_difference"]),
        "logit_control_difference_ci_low": float(strongest_logit_row["paired_logit_control_ci_low"]),
        "logit_control_difference_ci_high": float(strongest_logit_row["paired_logit_control_ci_high"]),
        "logit_control_p_value": _json_val(strongest_logit_row["paired_logit_control_p_value"]),
        "evidence_label": (
            "exploratory paired nonadditivity (logit FDR < 0.05)"
            if n_logit_sig > 0 else "exploratory"
        ),
        "top_pairs": top_pairs,
    }
    return pair_df, run_summary


def _digest(image):
    # Byte format (str(rgb.size) + rgb.tobytes()) is persisted in config.json selected_content_sha256;
    # keep unchanged to preserve backward compatibility with saved experiment fingerprints.
    rgb = image.convert("RGB")
    return sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def _choose_balanced(dataset, split, target, count, seed, minimum):
    labels = np.asarray(dataset.labels(split))
    positive = np.flatnonzero(labels == target)
    negative = np.flatnonzero(labels != target)
    if len(positive) < minimum or len(negative) < minimum:
        raise ValueError(f"{split} needs at least {minimum} target and other-class images")
    rng = np.random.default_rng(seed)
    each = min(len(positive), len(negative), max(minimum, count // 2))
    return (rng.choice(positive, each, replace=False).tolist(),
            rng.choice(negative, each, replace=False).tolist())


def _load_items(dataset, spec, split, positions):
    items, digests = [], set()
    for position in positions:
        image_id, image, label = dataset.item(split, int(position))
        items.append((image_id, preprocess(image, spec), label))
        digests.add(_digest(image))
    return items, digests


def _check_disjoint(named_digests):
    names = list(named_digests)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if named_digests[first] & named_digests[second]:
                raise ValueError(f"Identical image content crosses {first} and {second} splits")


def _trial_positions(dataset, kind, target, sample_size, repeats, rng):
    labels = np.asarray(dataset.labels("test"))
    choices = np.arange(len(labels))
    if kind == "patching":
        if sample_size < 4:
            raise ValueError("Patching needs at least four test images per trial for distinct matched donors")
        if int(np.sum(labels == target)) < 2:
            raise ValueError("Patching needs at least two test images of the target class")
        other_labels = [value for value in sorted(set(labels))
                        if value != target and int(np.sum(labels == value)) >= 2]
        if not other_labels:
            raise ValueError("Patching needs at least two test images in another class")
    trials = []
    for _ in range(repeats):
        if kind == "patching":
            second = other_labels[0]
            anchors = rng.choice(choices[labels == target], 2, replace=False).astype(int).tolist()
            anchors += rng.choice(choices[labels == second], 2, replace=False).astype(int).tolist()
            others = rng.choice(choices[~np.isin(choices, anchors)],
                                sample_size - 4, replace=False).astype(int).tolist()
            trials.append(anchors + others)
        else:
            trials.append(rng.choice(choices, sample_size, replace=False).astype(int).tolist())
    return trials


def _rank_ablation_channels(values, positive_count, channel_count):
    """Rank channels by standardized target-versus-rest mean difference (deterministic ties)."""
    values = np.asarray(values, dtype=float)
    positive_values = values[:positive_count]
    negative_values = values[positive_count:]
    scale = np.maximum(values.std(axis=0), 1e-6)
    association = (positive_values.mean(axis=0) -
                   negative_values.mean(axis=0)) / scale
    selected = np.argsort(-association, kind="stable")[:channel_count].astype(int).tolist()
    return selected, association


def _target_logit_value(raw_output, spec, target_class):
    arr = np.asarray(raw_output, dtype=float).reshape(-1)
    if spec.output_kind == "probabilities":
        probs = probabilities(torch.as_tensor(arr[None]), spec)[0].detach().cpu().numpy()
        p = float(np.clip(probs[target_class], 1e-7, 1.0 - 1e-7))
        return float(np.log(p / (1.0 - p)))
    if len(arr) == 1:
        return float(arr[0]) if target_class == 1 else float(-arr[0])
    return float(arr[target_class])


@torch.inference_mode()
def _predict_prob_and_logit(model, spec, image, target_class):
    out = logits(model, image[None].to(device_of(model)))
    prob = float(probabilities(out, spec)[0, target_class].detach().cpu())
    logit = _target_logit_value(out[0].detach().cpu().numpy(), spec, target_class)
    return prob, logit


@torch.inference_mode()
def _ablate(model, spec, image, layer, channels, method, train_mean=None, resample_map=None):
    def replace(output):
        if method == "zero":
            output[:, channels] = 0
        elif method == "training_mean":
            values = torch.as_tensor(train_mean[channels], device=output.device,
                                     dtype=output.dtype)
            output[:, channels] = values[None, :, None, None]
        elif method == "resample":
            if resample_map is None:
                raise ValueError("Resample ablation requires a training-split activation map")
            donor = resample_map[:, channels].to(device=output.device, dtype=output.dtype)
            if donor.shape != output[:, channels].shape:
                raise ValueError("Resample donor activation shape differs from recipient")
            output[:, channels] = donor
        else:
            raise ValueError(f"Unsupported ablation method: {method!r}")
    with edit_map(layer, replace, model=model):
        out = logits(model, image[None].to(device_of(model)))
        probs = probabilities(out, spec)[0].detach().cpu().numpy()
    return probs, out[0].detach().cpu().numpy()


@torch.inference_mode()
def _capture_maps_batched(model, layer, tensors, batch_size=16):
    model.eval()
    device = device_of(model)
    maps = []
    with capture_map(layer) as captured:
        for start in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[start:start + batch_size]).to(device)
            logits(model, batch)
            out_maps = captured["map"].detach().cpu()
            for i in range(out_maps.shape[0]):
                maps.append(out_maps[i:i + 1])
    return maps


@torch.inference_mode()
def _predict_batch_prob_and_logit(model, spec, tensors, target_class, batch_size=16):
    model.eval()
    device = device_of(model)
    probs_out, logits_out = [], []
    for start in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[start:start + batch_size]).to(device)
        out = logits(model, batch)
        batch_probs = probabilities(out, spec)[:, target_class].detach().cpu().numpy()
        raw_np = out.detach().cpu().numpy()
        for i in range(raw_np.shape[0]):
            probs_out.append(float(batch_probs[i]))
            logits_out.append(_target_logit_value(raw_np[i], spec, target_class))
    return probs_out, logits_out


@torch.inference_mode()
def _ablate_batch(model, spec, batch_tensors, layer, channels, method,
                  target_class, train_mean=None, resample_maps=None):
    model.eval()
    device = device_of(model)
    batch = torch.stack(batch_tensors).to(device)
    donor_batch = (
        torch.cat(resample_maps, dim=0)[:, channels] if method == "resample" else None
    )

    def replace(output):
        if method == "zero":
            output[:, channels] = 0
        elif method == "training_mean":
            values = torch.as_tensor(train_mean[channels], device=output.device,
                                     dtype=output.dtype)
            output[:, channels] = values[None, :, None, None]
        elif method == "resample":
            donor = donor_batch.to(device=output.device, dtype=output.dtype)
            if donor.shape != output[:, channels].shape:
                raise ValueError("Resample donor activation shape differs from recipient")
            output[:, channels] = donor
        else:
            raise ValueError(f"Unsupported ablation method: {method!r}")

    with edit_map(layer, replace, model=model):
        out = logits(model, batch)
        batch_probs = probabilities(out, spec)[:, target_class].detach().cpu().numpy()
        raw_np = out.detach().cpu().numpy()
    return (
        [float(batch_probs[i]) for i in range(raw_np.shape[0])],
        [_target_logit_value(raw_np[i], spec, target_class) for i in range(raw_np.shape[0])],
    )


@torch.inference_mode()
def _patch_batch(model, spec, batch_tensors, layer, channels, donor_maps, target_class):
    model.eval()
    device = device_of(model)
    batch = torch.stack(batch_tensors).to(device)
    donor_batch = torch.cat(donor_maps, dim=0)[:, channels]

    def replace(output):
        donor = donor_batch.to(device=output.device, dtype=output.dtype)
        if donor.shape != output[:, channels].shape:
            raise ValueError("Donor and recipient activation shapes differ")
        output[:, channels] = donor

    with edit_map(layer, replace, model=model):
        out = logits(model, batch)
        batch_probs = probabilities(out, spec)[:, target_class].detach().cpu().numpy()
        raw_np = out.detach().cpu().numpy()
    return (
        [float(batch_probs[i]) for i in range(raw_np.shape[0])],
        [_target_logit_value(raw_np[i], spec, target_class) for i in range(raw_np.shape[0])],
    )


@torch.inference_mode()
def _concept_shift_batch(model, spec, batch_tensors, layer, vector, scale, target_class):
    model.eval()
    device = device_of(model)
    batch = torch.stack(batch_tensors).to(device)
    vec = np.asarray(vector, dtype=np.float32)

    def edit(output):
        if len(vec) != output.shape[1]:
            raise ValueError("Concept direction width differs from layer")
        values = torch.as_tensor(vec, device=output.device, dtype=output.dtype)
        output += scale * values[None, :, None, None]

    with edit_map(layer, edit, model=model):
        out = logits(model, batch)
        batch_probs = probabilities(out, spec)[:, target_class].detach().cpu().numpy()
        raw_np = out.detach().cpu().numpy()
    return (
        [float(batch_probs[i]) for i in range(raw_np.shape[0])],
        [_target_logit_value(raw_np[i], spec, target_class) for i in range(raw_np.shape[0])],
    )


@torch.inference_mode()
def _ablate_positions_batched(model, spec, tensors, layer, channels, method,
                              target_class, train_mean=None, resample_maps=None,
                              batch_size=16):
    probs_out, logits_out = [], []
    for start in range(0, len(tensors), batch_size):
        chunk_tensors = tensors[start:start + batch_size]
        chunk_res = (
            resample_maps[start:start + batch_size]
            if resample_maps is not None else None
        )
        p, lg = _ablate_batch(
            model, spec, chunk_tensors, layer, channels, method,
            target_class, train_mean=train_mean, resample_maps=chunk_res,
        )
        probs_out.extend(p)
        logits_out.extend(lg)
    return probs_out, logits_out


def _resolve_interaction_pairs(width, channels=None, pairs=None, channel_count=None,
                               train_values=None, positive_count=None):
    if width < 2:
        raise ValueError("Interaction experiments require a layer with at least 2 channels")
    if pairs is not None:
        resolved = []
        seen = set()
        for entry in pairs:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError("Each entry in pairs must be a 2-element (channel_a, channel_b) pair")
            a, b = int(entry[0]), int(entry[1])
            if a == b or not (0 <= a < width and 0 <= b < width):
                raise ValueError(f"Invalid channel pair ({a}, {b}) for layer width {width}")
            norm = (min(a, b), max(a, b))
            if norm not in seen:
                seen.add(norm)
                resolved.append(norm)
        if not 1 <= len(resolved) <= 28:
            raise ValueError("Provide between 1 and 28 distinct channel pairs")
        selected = sorted({c for pair in resolved for c in pair})
        return selected, resolved

    if channels is not None:
        selected = sorted(set(int(c) for c in channels))
        if not 2 <= len(selected) <= 8 or selected[0] < 0 or selected[-1] >= width:
            raise ValueError(f"Choose 2–8 valid channels within layer width {width}")
        resolved = [
            (selected[i], selected[j])
            for i in range(len(selected))
            for j in range(i + 1, len(selected))
        ]
        return selected, resolved

    k = min(4, width) if channel_count is None else int(channel_count)
    if not 2 <= k <= min(8, width):
        raise ValueError(f"Interaction channel_count must be between 2 and {min(8, width)}")
    if train_values is None or positive_count is None:
        raise ValueError("Training-split activations are required for automatic channel selection")
    ranked, _ = _rank_ablation_channels(train_values, positive_count, k)
    selected = sorted(int(c) for c in ranked)
    resolved = [
        (selected[i], selected[j])
        for i in range(len(selected))
        for j in range(i + 1, len(selected))
    ]
    return selected, resolved


def run_experiment(model, spec, dataset, layer_name, target_class,
                   kind="ablation", sample_size=8, repeats=2, seed=42,
                   reference_size=32, channel_count=None, channels=None,
                   method="zero", alpha=.5, bootstrap_draws=500,
                   cache_dir="workbench_cache/features", progress=None,
                   batch_size=16, pairs=None, tune_c=False,
                   c_grid=DEFAULT_C_GRID, stability_resamples=10):
    """Return image rows, reliability summary, and a reproducible configuration."""
    if kind not in ("ablation", "patching", "concept", "interaction"):
        raise ValueError("Choose ablation, patching, concept, or interaction")
    if channel_count is None:
        channel_count = 4 if kind == "interaction" else 1
    if not 0 <= target_class < len(spec.class_names) or repeats < 1 or repeats > 20:
        raise ValueError("Invalid target class or trial count")
    if not 2 <= sample_size <= dataset.count("test") or not 4 <= reference_size <= 256:
        raise ValueError("Sample size or training-reference count is outside limits")
    if method not in ("zero", "training_mean", "resample") or alpha <= 0:
        raise ValueError("Invalid replacement or concept shift")
    batch_size = max(1, int(batch_size))
    if cache_dir == "workbench_cache/features":
        cache_dir = workspace_path("workbench_cache/features")
    model.eval()
    layer = get_layer(model, layer_name)
    target = spec.class_names[target_class]
    rng = np.random.default_rng(seed)
    test_positions = _trial_positions(dataset, kind, target, sample_size, repeats, rng)
    unique_test = sorted(set(position for trial in test_positions for position in trial))
    test_items, test_digests = _load_items(dataset, spec, "test", unique_test)
    probe_map = assert_single_call_layer(model, layer, test_items[0][1][None])
    width = int(probe_map.shape[1])
    lookup = dict(zip(unique_test, test_items))
    group_lookup = {
        pos: (dataset.group_id("test", int(pos)) if hasattr(dataset, "group_id") else "")
        for pos in unique_test
    }
    named_digests = {"test": test_digests}
    reference_ids, probe_ids = [], []
    reference = []
    resample_maps = None
    direction = train_mean = None
    selected = []
    resolved_pairs = None
    probe_metrics = None
    needs_train_ref = (
        kind in ("ablation", "concept")
        or (kind == "interaction" and (
            method in ("training_mean", "resample")
            or (channels is None and pairs is None)
        ))
    )
    if needs_train_ref:
        positive, negative = _choose_balanced(dataset, "train", target,
                                               reference_size, seed + 17, 2)
        reference, train_digests = _load_items(dataset, spec, "train", positive + negative)
        reference_ids = [row[0] for row in reference]
        named_digests["train"] = train_digests
        if kind == "ablation":
            bank = extract_bank(model, spec, layer_name,
                [(row[0], row[1]) for row in reference], cache_dir=cache_dir)
            values = bank["mean"]
            width = values.shape[1]
            if not 1 <= channel_count < width:
                raise ValueError("Random-channel control needs at least one unselected channel")
            train_mean = values.mean(axis=0)
            selected, _ = _rank_ablation_channels(values, len(positive), channel_count)
            if method == "resample":
                resample_maps = _capture_maps_batched(
                    model, layer, [row[1] for row in reference], batch_size=batch_size
                )
        elif kind == "interaction":
            train_values = None
            if method == "training_mean" or (channels is None and pairs is None):
                bank = extract_bank(model, spec, layer_name,
                    [(row[0], row[1]) for row in reference], cache_dir=cache_dir)
                train_values = bank["mean"]
                width = int(train_values.shape[1])
                train_mean = train_values.mean(axis=0)
            selected, resolved_pairs = _resolve_interaction_pairs(
                width, channels=channels, pairs=pairs, channel_count=channel_count,
                train_values=train_values, positive_count=len(positive),
            )
            if method == "resample":
                resample_maps = _capture_maps_batched(
                    model, layer, [row[1] for row in reference], batch_size=batch_size
                )
        else:
            val_positive, val_negative = _choose_balanced(
                dataset, "val", target, min(reference_size, 16), seed + 19, 1)
            validation, val_digests = _load_items(
                dataset, spec, "val", val_positive + val_negative)
            named_digests["val"] = val_digests
            probe_ids = [row[0] for row in validation]
            _check_disjoint(named_digests)
            train_pos = [(row[0], row[1]) for row in reference[:len(positive)]]
            train_neg = [(row[0], row[1]) for row in reference[len(positive):]]
            val_pos = [(row[0], row[1]) for row in validation[:len(val_positive)]]
            val_neg = [(row[0], row[1]) for row in validation[len(val_positive):]]
            selected_c = 1.0
            c_val_scores = None
            if tune_c:
                grid = sorted(set(float(c) for c in c_grid))
                if not grid or any(c <= 0 or not np.isfinite(c) for c in grid):
                    raise ValueError("c_grid must contain positive finite floats")
                c_val_scores = {}
                best_key = None
                for c_val in grid:
                    cand = fit_concept(
                        model, spec, layer_name,
                        train_pos, train_neg, val_pos, val_neg,
                        regularization=c_val, cache_dir=cache_dir,
                        null_permutations=0, seed=seed + 23,
                        stability_resamples=0, tune_c=False,
                    )
                    auc = float(cand["evaluation_roc_auc"])
                    acc = float(cand["evaluation_accuracy"])
                    c_val_scores[str(c_val)] = auc
                    cand_key = (round(auc, 12), round(acc, 12), -c_val)
                    if best_key is None or cand_key > best_key:
                        best_key = cand_key
                        selected_c = c_val
            fitted = fit_concept(
                model, spec, layer_name,
                train_pos, train_neg, val_pos, val_neg,
                regularization=selected_c, cache_dir=cache_dir,
                seed=seed + 23, stability_resamples=int(stability_resamples),
                tune_c=False,
            )
            direction = fitted["direction"]
            probe_metrics = {
                "validation_accuracy": fitted["evaluation_accuracy"],
                "validation_roc_auc": fitted["evaluation_roc_auc"],
                "null_validation_accuracy_mean": fitted["null_eval_accuracy_mean"],
                "null_validation_auc_mean": fitted["null_eval_auc_mean"],
                "selected_c": float(selected_c),
                "c_tuned": bool(tune_c),
                "stability_available": bool(fitted["stability_available"]),
                "stability_resamples": int(fitted["stability_resamples"]),
                "direction_stability_mean_cosine": fitted["direction_stability_mean_cosine"],
                "direction_stability_std_cosine": fitted["direction_stability_std_cosine"],
                "direction_stability_min_cosine": fitted["direction_stability_min_cosine"],
                "direction_cosine_to_full_mean": fitted["direction_cosine_to_full_mean"],
            }
            if c_val_scores is not None:
                probe_metrics["c_validation_scores"] = c_val_scores
    elif kind == "interaction":
        selected, resolved_pairs = _resolve_interaction_pairs(
            width, channels=channels, pairs=pairs, channel_count=channel_count,
        )
    if kind == "patching":
        selected = list(range(width)) if channels is None else sorted(set(map(int, channels)))
        if not selected or selected[0] < 0 or selected[-1] >= width or len(selected) > 16:
            raise ValueError("Choose 1–16 valid patch channels")
    _check_disjoint(named_digests)

    # Precompute baseline probs/logits once per unique test image (batched)
    unique_tensors = [lookup[pos][1] for pos in unique_test]
    base_probs, base_logits = _predict_batch_prob_and_logit(
        model, spec, unique_tensors, target_class, batch_size=batch_size
    )
    baseline_cache = dict(zip(unique_test, zip(base_probs, base_logits)))

    if kind == "interaction":
        rows = []
        total = repeats * len(resolved_pairs) * sample_size
        done = 0
        for trial, positions in enumerate(test_positions):
            trial_tensors = [lookup[pos][1] for pos in positions]
            trial_donor_ids = [""] * len(positions)
            trial_res_maps = None
            if method == "resample":
                resample_rng = np.random.default_rng(seed + 3000 + trial)
                ref_indices = [int(resample_rng.integers(0, len(reference))) for _ in positions]
                trial_donor_ids = [reference[idx][0] for idx in ref_indices]
                trial_res_maps = [resample_maps[idx] for idx in ref_indices]

            random_pairs = []
            for pair_idx, _pair in enumerate(resolved_pairs):
                pair_rng = np.random.default_rng(seed + 4000 + trial * 1000 + pair_idx)
                ra, rb = sorted(pair_rng.choice(width, 2, replace=False).astype(int).tolist())
                random_pairs.append((ra, rb))

            needed_singles = sorted(
                {c for pair in resolved_pairs for c in pair}
                | {c for pair in random_pairs for c in pair}
            )
            single_cache = {}
            for ch in needed_singles:
                single_cache[ch] = _ablate_positions_batched(
                    model, spec, trial_tensors, layer, [ch], method, target_class,
                    train_mean=train_mean, resample_maps=trial_res_maps, batch_size=batch_size,
                )

            joint_cache = {}
            for pair in sorted(set(resolved_pairs) | set(random_pairs)):
                joint_cache[pair] = _ablate_positions_batched(
                    model, spec, trial_tensors, layer, list(pair), method, target_class,
                    train_mean=train_mean, resample_maps=trial_res_maps, batch_size=batch_size,
                )

            for pair_idx, (c_a, c_b) in enumerate(resolved_pairs):
                r_a, r_b = random_pairs[pair_idx]
                pair_label = f"c{c_a}+c{c_b}"
                pa_list, la_list = single_cache[c_a]
                pb_list, lb_list = single_cache[c_b]
                pab_list, lab_list = joint_cache[(c_a, c_b)]
                rpa_list, rla_list = single_cache[r_a]
                rpb_list, rlb_list = single_cache[r_b]
                rpab_list, rlab_list = joint_cache[(r_a, r_b)]

                for i, position in enumerate(positions):
                    image_id, _img, label = lookup[position]
                    b_prob, b_logit = baseline_cache[position]
                    sa_eff = float(pa_list[i] - b_prob)
                    sb_eff = float(pb_list[i] - b_prob)
                    j_eff = float(pab_list[i] - b_prob)
                    na_prob = float(j_eff - (sa_eff + sb_eff))

                    rsa_eff = float(rpa_list[i] - b_prob)
                    rsb_eff = float(rpb_list[i] - b_prob)
                    rj_eff = float(rpab_list[i] - b_prob)
                    r_na_prob = float(rj_eff - (rsa_eff + rsb_eff))

                    sa_leff = float(la_list[i] - b_logit)
                    sb_leff = float(lb_list[i] - b_logit)
                    j_leff = float(lab_list[i] - b_logit)
                    na_logit = float(j_leff - (sa_leff + sb_leff))

                    rsa_leff = float(rla_list[i] - b_logit)
                    rsb_leff = float(rlb_list[i] - b_logit)
                    rj_leff = float(rlab_list[i] - b_logit)
                    r_na_logit = float(rj_leff - (rsa_leff + rsb_leff))

                    rows.append({
                        "trial": trial,
                        "image_id": image_id,
                        "group_id": group_lookup[position],
                        "label": label,
                        "channel_a": int(c_a),
                        "channel_b": int(c_b),
                        "pair_label": pair_label,
                        "random_channel_a": int(r_a),
                        "random_channel_b": int(r_b),
                        "donor_id": trial_donor_ids[i],
                        "baseline_prob": float(b_prob),
                        "single_a_prob": float(pa_list[i]),
                        "single_b_prob": float(pb_list[i]),
                        "joint_prob": float(pab_list[i]),
                        "single_a_effect": sa_eff,
                        "single_b_effect": sb_eff,
                        "joint_effect": j_eff,
                        "nonadditivity": na_prob,
                        "effect": na_prob,
                        "random_nonadditivity": r_na_prob,
                        "paired_nonadditivity_control_difference": float(na_prob - r_na_prob),
                        "abs_nonadditivity": float(abs(na_prob)),
                        "paired_abs_nonadditivity_control_difference": float(abs(na_prob) - abs(r_na_prob)),
                        "baseline_logit": float(b_logit),
                        "single_a_logit": float(la_list[i]),
                        "single_b_logit": float(lb_list[i]),
                        "joint_logit": float(lab_list[i]),
                        "single_a_logit_effect": sa_leff,
                        "single_b_logit_effect": sb_leff,
                        "joint_logit_effect": j_leff,
                        "logit_nonadditivity": na_logit,
                        "random_logit_nonadditivity": r_na_logit,
                        "paired_logit_nonadditivity_control_difference": float(na_logit - r_na_logit),
                    })
                    done += 1
                    if progress:
                        progress(done, total)

        raw = pd.DataFrame(rows)
        _pair_df, report = summarize_interactions(
            raw, seed=seed + 2000, bootstrap_draws=bootstrap_draws, baseline_mode=method
        )
        configuration = {
            "model": spec.name, "factory": spec.factory,
            "checkpoint_sha256": file_hash(spec.checkpoint), "dataset": dataset.entry["id"],
            "layer": layer_name, "target_class": target, "kind": "interaction",
            "sample_size": sample_size, "repeats": repeats, "seed": seed,
            "reference_size": reference_size if needs_train_ref else None,
            "reference_ids": reference_ids, "probe_validation_ids": [],
            "selected_content_sha256": {name: sha256("".join(sorted(digests)).encode()).hexdigest()
                                        for name, digests in named_digests.items()},
            "test_ids_by_trial": [[lookup[p][0] for p in trial] for trial in test_positions],
            "channels": selected, "channel_count": len(selected),
            "pairs": [[int(a), int(b)] for a, b in resolved_pairs],
            "method": method, "baseline_mode": method,
            "alpha": None,
            "bootstrap_draws": bootstrap_draws,
            "preprocessing": {"input_size": spec.input_size, "channels": spec.input_channels,
                              "mean": spec.mean, "std": spec.std},
        }
        return raw, report, configuration
    test_map_cache = None
    if kind == "patching":
        captured_maps = _capture_maps_batched(model, layer, unique_tensors, batch_size=batch_size)
        test_map_cache = dict(zip(unique_test, captured_maps))

    rows = []
    labels = np.asarray(dataset.labels("test"))
    total = repeats * sample_size
    done = 0
    for trial, positions in enumerate(test_positions):
        random_channels = None
        resample_rng = None
        if kind == "ablation":
            random_channels = np.random.default_rng(seed + 1000 + trial).choice(
                width, len(selected), replace=False).astype(int).tolist()
            if method == "resample":
                resample_rng = np.random.default_rng(seed + 3000 + trial)

        # Draw per-recipient donor/control indices in exact deterministic order
        trial_plan = []
        for position in positions:
            image_id, image, label = lookup[position]
            donor_id = random_donor_id = ""
            donor_pos = random_pos = ref_idx = None
            if kind == "ablation" and method == "resample":
                ref_idx = int(resample_rng.integers(0, len(reference)))
                donor_id = reference[ref_idx][0]
                random_donor_id = donor_id
            elif kind == "patching":
                alternatives = [p for p in positions if p != position]
                alt_counts = {}
                for p in alternatives:
                    lbl = labels[p]
                    alt_counts[lbl] = alt_counts.get(lbl, 0) + 1
                opposite = [
                    p for p in alternatives
                    if labels[p] != label and alt_counts[labels[p]] >= 2
                ]
                if not opposite:
                    raise ValueError("Each patch recipient needs an opposite-label donor with a same-label matched control in its trial")
                donor_pos = int(rng.choice(opposite))
                random_pool = [p for p in alternatives
                               if p != donor_pos and labels[p] == labels[donor_pos]]
                if not random_pool:
                    raise ValueError("No distinct donor with the same label is available")
                random_pos = int(rng.choice(random_pool))
                donor_id = lookup[donor_pos][0]
                random_donor_id = lookup[random_pos][0]
            trial_plan.append((position, image_id, image, label, donor_id,
                               random_donor_id, donor_pos, random_pos, ref_idx))

        random_dir = None
        if kind == "concept":
            random_dir = np.random.default_rng(seed + 1000 + trial).normal(
                size=direction.shape
            ).astype(np.float32)
            random_dir /= max(float(np.linalg.norm(random_dir)), 1e-12)

        for start in range(0, len(trial_plan), batch_size):
            chunk = trial_plan[start:start + batch_size]
            chunk_tensors = [item[2] for item in chunk]
            if kind == "ablation":
                chunk_res_maps = (
                    [resample_maps[item[8]] for item in chunk]
                    if method == "resample" else None
                )
                meas_probs, meas_logits = _ablate_batch(
                    model, spec, chunk_tensors, layer, selected, method,
                    target_class, train_mean=train_mean, resample_maps=chunk_res_maps,
                )
                rand_probs, rand_logits = _ablate_batch(
                    model, spec, chunk_tensors, layer, random_channels, method,
                    target_class, train_mean=train_mean, resample_maps=chunk_res_maps,
                )
                ctrl_probs = [baseline_cache[item[0]][0] for item in chunk]
                ctrl_logits = [baseline_cache[item[0]][1] for item in chunk]
            elif kind == "patching":
                prim_maps = [test_map_cache[item[6]] for item in chunk]
                rand_maps = [test_map_cache[item[7]] for item in chunk]
                own_maps = [test_map_cache[item[0]] for item in chunk]
                meas_probs, meas_logits = _patch_batch(
                    model, spec, chunk_tensors, layer, selected, prim_maps, target_class
                )
                rand_probs, rand_logits = _patch_batch(
                    model, spec, chunk_tensors, layer, selected, rand_maps, target_class
                )
                ctrl_probs, ctrl_logits = _patch_batch(
                    model, spec, chunk_tensors, layer, selected, own_maps, target_class
                )
                expected_base_probs = [baseline_cache[item[0]][0] for item in chunk]
                if not np.allclose(ctrl_probs, expected_base_probs, rtol=1e-5, atol=1e-5):
                    raise AssertionError("Batched same-image patch control failed to restore baseline")
            else:
                meas_probs, meas_logits = _concept_shift_batch(
                    model, spec, chunk_tensors, layer, direction, alpha, target_class
                )
                rand_probs, rand_logits = _concept_shift_batch(
                    model, spec, chunk_tensors, layer, random_dir, alpha, target_class
                )
                ctrl_probs, ctrl_logits = _concept_shift_batch(
                    model, spec, chunk_tensors, layer, direction, 0.0, target_class
                )
                expected_base_probs = [baseline_cache[item[0]][0] for item in chunk]
                if not np.allclose(ctrl_probs, expected_base_probs, rtol=1e-5, atol=1e-5):
                    raise AssertionError("Batched zero-shift concept control failed to restore baseline")

            for i, item in enumerate(chunk):
                position, image_id, _img, label, donor_id, random_donor_id = item[:6]
                baseline, baseline_logit = baseline_cache[position]
                measured, measured_logit = meas_probs[i], meas_logits[i]
                random_score, random_logit = rand_probs[i], rand_logits[i]
                control, control_logit = ctrl_probs[i], ctrl_logits[i]
                logit_eff = float(measured_logit - baseline_logit)
                rand_logit_eff = float(random_logit - baseline_logit)
                rows.append({
                    "trial": trial, "image_id": image_id,
                    "group_id": group_lookup[position], "label": label,
                    "baseline": float(baseline), "intervened": float(measured),
                    "random_control": float(random_score),
                    "baseline_control": float(control),
                    "effect": float(measured - baseline),
                    "random_effect": float(random_score - baseline),
                    "control_effect": float(control - baseline),
                    "baseline_logit": float(baseline_logit),
                    "intervened_logit": float(measured_logit),
                    "random_control_logit": float(random_logit),
                    "baseline_control_logit": float(control_logit),
                    "logit_effect": logit_eff,
                    "random_logit_effect": rand_logit_eff,
                    "paired_logit_control_difference": float(logit_eff - rand_logit_eff),
                    "donor_id": donor_id, "random_donor_id": random_donor_id,
                    "channels": json.dumps(selected),
                    "random_channels": json.dumps(random_channels) if random_channels else "",
                })
                done += 1
                if progress:
                    progress(done, total)
    raw = pd.DataFrame(rows)
    report = summarize(raw, seed + 2000, bootstrap_draws)
    if probe_metrics:
        report.update(probe_metrics)
    configuration = {"model": spec.name, "factory": spec.factory,
        "checkpoint_sha256": file_hash(spec.checkpoint), "dataset": dataset.entry["id"],
        "layer": layer_name, "target_class": target, "kind": kind,
        "sample_size": sample_size, "repeats": repeats, "seed": seed,
        "reference_size": reference_size if kind != "patching" else None,
        "reference_ids": reference_ids, "probe_validation_ids": probe_ids,
        "selected_content_sha256": {name: sha256("".join(sorted(digests)).encode()).hexdigest()
                                    for name, digests in named_digests.items()},
        "test_ids_by_trial": [[lookup[p][0] for p in trial] for trial in test_positions],
        "channels": selected, "channel_count": len(selected),
        "method": method, "baseline_mode": method,
        "alpha": alpha if kind == "concept" else None,
        "bootstrap_draws": bootstrap_draws,
        "preprocessing": {"input_size": spec.input_size, "channels": spec.input_channels,
                          "mean": spec.mean, "std": spec.std}}
    if kind == "concept" and (tune_c or int(stability_resamples) != 10):
        configuration["tune_c"] = bool(tune_c)
        if tune_c:
            configuration["c_grid"] = [float(c) for c in sorted(set(c_grid))]
        configuration["stability_resamples"] = int(stability_resamples)
    return raw, report, configuration


def summary_png(report):
    """Small exportable figure showing the estimate and both bootstrap intervals."""
    if report.get("kind") == "interaction" and report.get("top_pairs"):
        pairs = list(reversed(report["top_pairs"][:10]))
        y = np.arange(len(pairs))
        labels = [p["pair_label"] for p in pairs]
        fig_height = max(3.2, 0.45 * len(pairs) + 1.4)
        fig, (ax_logit, ax_prob) = plt.subplots(1, 2, figsize=(9.2, fig_height), sharey=True)

        logit_means = np.array([p["mean_logit_nonadditivity"] for p in pairs], dtype=float)
        logit_lows = np.array([p["logit_nonadditivity_ci_low"] for p in pairs], dtype=float)
        logit_highs = np.array([p["logit_nonadditivity_ci_high"] for p in pairs], dtype=float)
        logit_rand = logit_means - np.array(
            [p["mean_paired_logit_control_difference"] for p in pairs], dtype=float
        )
        ax_logit.errorbar(
            logit_means, y,
            xerr=[np.maximum(0.0, logit_means - logit_lows),
                  np.maximum(0.0, logit_highs - logit_means)],
            fmt="o", color="#176a84", capsize=3, label="Selected pair (95% CI)",
        )
        ax_logit.scatter(logit_rand, y, marker="x", color="#999999", s=36, label="Matched random pair")
        ax_logit.axvline(0, color="#777", linewidth=1)
        ax_logit.set(yticks=y, yticklabels=labels, xlabel="Logit nonadditivity (95% CI)")
        ax_logit.legend(loc="best", fontsize=8)

        prob_means = np.array([p["mean_nonadditivity"] for p in pairs], dtype=float)
        prob_lows = np.array([p["nonadditivity_ci_low"] for p in pairs], dtype=float)
        prob_highs = np.array([p["nonadditivity_ci_high"] for p in pairs], dtype=float)
        prob_rand = prob_means - np.array(
            [p["mean_paired_control_difference"] for p in pairs], dtype=float
        )
        ax_prob.errorbar(
            prob_means, y,
            xerr=[np.maximum(0.0, prob_means - prob_lows),
                  np.maximum(0.0, prob_highs - prob_means)],
            fmt="o", color="#b84a39", capsize=3, label="Selected pair (95% CI)",
        )
        ax_prob.scatter(prob_rand, y, marker="x", color="#999999", s=36, label="Matched random pair")
        ax_prob.axvline(0, color="#777", linewidth=1)
        ax_prob.set(xlabel="Probability nonadditivity (95% CI)")
        ax_prob.legend(loc="best", fontsize=8)

        fig.suptitle(
            f"Paired feature nonadditivity ({report.get('bootstrap_unit', 'image_id')} bootstrap)",
            fontsize=10,
        )
        fig.tight_layout()
        stream = BytesIO()
        fig.savefig(stream, format="png", dpi=150)
        plt.close(fig)
        return stream.getvalue()

    fig, ax = plt.subplots(figsize=(6, 3.4))
    estimates = [report["mean_effect"], report["mean_paired_control_difference"]]
    lows = [report["effect_ci_low"], report["control_difference_ci_low"]]
    highs = [report["effect_ci_high"], report["control_difference_ci_high"]]
    ax.errorbar(estimates, [1, 0], xerr=[np.asarray(estimates) - lows,
                np.asarray(highs) - estimates], fmt="o", color="#176a84", capsize=4)
    ax.axvline(0, color="#777", linewidth=1)
    ax.set(yticks=[0, 1], yticklabels=["Intervention − random", "Intervention − baseline"],
           xlabel="Target-class probability change (image bootstrap 95% CI)")
    fig.tight_layout()
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=150)
    plt.close(fig)
    return stream.getvalue()


def _save_archive(configuration, deterministic_payloads, provenance_dict,
                  root=None):
    """Atomically write an experiment archive using deterministic config fingerprinting.

    `provenance.json` is written alongside the deterministic artifacts but is
    excluded from both the directory fingerprint and byte-equality reuse checks
    so identical reruns at different timestamps reuse the same directory.
    """
    fingerprint = config_fingerprint(configuration)
    base_root = workspace_path("workspace_registry") if root is None else Path(root)
    experiments = base_root.resolve() / "experiments"
    experiments.mkdir(parents=True, exist_ok=True)
    prov_bytes = json.dumps(provenance_dict, indent=2).encode("utf-8")
    for number in range(1, 10_000):
        name = fingerprint if number == 1 else f"{fingerprint}-{number}"
        target = experiments / name
        if target.exists():
            if all((target / filename).is_file() and
                   (target / filename).read_bytes() == content
                   for filename, content in deterministic_payloads.items()):
                return target
            continue
        stage = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=experiments)).resolve()
        try:
            for filename, content in deterministic_payloads.items():
                (stage / filename).write_bytes(content)
            (stage / "provenance.json").write_bytes(prov_bytes)
            try:
                stage.rename(target)
            except FileExistsError:
                continue
            return target
        finally:
            if stage.exists():
                if stage.parent != experiments:
                    raise RuntimeError("Experiment staging directory escaped the registry")
                shutil.rmtree(stage)
    raise RuntimeError("Too many saved runs share this configuration")


def save_experiment(raw, report, configuration, root=None,
                    provenance=None, spec=None, dataset=None, device="cpu",
                    pair_summary=None):
    """Keep completed results without overwriting a prior run."""
    payloads = {
        "per_image.csv": raw.to_csv(index=False).encode("utf-8"),
        "summary.json": json.dumps(report, indent=2).encode("utf-8"),
        "comparison.png": summary_png(report),
        "config.json": json.dumps(configuration, indent=2).encode("utf-8"),
    }
    if configuration.get("kind") == "interaction" or report.get("kind") == "interaction":
        if pair_summary is None:
            pair_summary, _ = summarize_interactions(
                raw,
                seed=int(configuration.get("seed", 42)) + 2000,
                bootstrap_draws=int(configuration.get("bootstrap_draws", 500)),
                baseline_mode=configuration.get("baseline_mode", configuration.get("method")),
            )
        payloads["pair_summary.csv"] = pair_summary.to_csv(index=False).encode("utf-8")
    prov = provenance if provenance is not None else build_provenance(
        configuration, spec=spec, dataset=dataset, device=device
    )
    return _save_archive(configuration, payloads, prov, root=root)


def save_ranking_stability(draws_df, channel_df, configuration,
                           root=None, provenance=None,
                           spec=None, dataset=None, device="cpu"):
    """Persist a training-only channel-ranking stability study in the saved archive."""
    cfg = dict(configuration)
    cfg.setdefault("kind", "ranking_stability")
    top_row = channel_df.iloc[0] if not channel_df.empty else None
    summary = {
        "study": cfg.get("study", "channel_ranking_stability"),
        "draws": int(cfg["draws"]),
        "k": int(cfg["k"]),
        "distinct_reference_sets": int(cfg["distinct_reference_sets"]),
        "requested_reference_size": int(cfg["requested_reference_size"]),
        "actual_reference_sizes": list(cfg["actual_reference_sizes"]),
        "num_channels": int(len(channel_df)),
        "top_channel": int(top_row["channel"]) if top_row is not None else None,
        "top_channel_frequency": float(top_row["selection_frequency"]) if top_row is not None else None,
    }
    payloads = {
        "config.json": json.dumps(cfg, indent=2).encode("utf-8"),
        "summary.json": json.dumps(summary, indent=2).encode("utf-8"),
        "channel_stability.csv": channel_df.to_csv(index=False).encode("utf-8"),
        "ranking_draws.csv": draws_df.to_csv(index=False).encode("utf-8"),
    }
    prov = provenance if provenance is not None else build_provenance(
        cfg, spec=spec, dataset=dataset, device=device
    )
    return _save_archive(cfg, payloads, prov, root=root)


_SAVED_FILES = ("config.json", "summary.json", "per_image.csv", "comparison.png")
_INTERACTION_FILES = ("config.json", "summary.json", "pair_summary.csv", "per_image.csv", "comparison.png")
_STABILITY_FILES = ("config.json", "summary.json", "channel_stability.csv", "ranking_draws.csv")
_PNG_HEADER = b"\x89PNG\r\n\x1a\n"
_SUMMARY_NUMERIC_FIELDS = (
    "mean_effect", "mean_absolute_effect", "effect_ci_low", "effect_ci_high",
    "mean_random_effect", "mean_paired_control_difference",
    "control_difference_ci_low", "control_difference_ci_high",
    "mean_baseline_control_error", "between_image_sd",
    "unique_test_images", "trials",
)
_SUMMARY_OPTIONAL_NUMERIC_FIELDS = (
    "between_trial_sd", "image_sign_consistency", "trial_sign_consistency",
    "validation_accuracy", "validation_roc_auc",
    "null_validation_accuracy_mean", "null_validation_auc_mean",
    "n_units", "effect_cohens_dz", "paired_control_cohens_dz",
    "paired_control_p_value", "fdr_q_value",
    "mean_logit_effect", "logit_effect_ci_low", "logit_effect_ci_high",
    "mean_paired_logit_control_difference",
    "logit_control_difference_ci_low", "logit_control_difference_ci_high",
    "logit_control_p_value",
    "n_pairs_tested", "repeats", "n_pairs_prob_fdr_lt_05", "n_pairs_logit_fdr_lt_05",
    "selected_c", "stability_resamples",
    "direction_stability_mean_cosine", "direction_stability_std_cosine",
    "direction_stability_min_cosine", "direction_cosine_to_full_mean",
)


def _is_finite_number(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, bool) and np.isfinite(value))


def _validate_summary(summary):
    if not isinstance(summary, dict):
        raise ValueError("summary.json must be a JSON object")
    for field in _SUMMARY_NUMERIC_FIELDS:
        if field in summary and not _is_finite_number(summary[field]):
            raise ValueError(f"Malformed summary.json: {field!r} must be a finite number")
    for field in _SUMMARY_OPTIONAL_NUMERIC_FIELDS:
        if field in summary and summary[field] is not None and not _is_finite_number(summary[field]):
            raise ValueError(f"Malformed summary.json: {field!r} must be a finite number or null")


def _is_ranking_stability_config(config):
    return (config.get("kind") == "ranking_stability"
            or config.get("study") == "channel_ranking_stability")


def _read_optional_provenance(path):
    prov_path = path / "provenance.json"
    if not prov_path.is_file():
        return None
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    if not isinstance(prov, dict):
        raise ValueError("provenance.json must be a JSON object")
    return prov


def _read_saved_run(path):
    path = Path(path).resolve()
    config_path = path / "config.json"
    if not config_path.is_file():
        raise ValueError("Missing required experiment files: config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config.json must be a JSON object")
    provenance = _read_optional_provenance(path)
    if _is_ranking_stability_config(config):
        missing = [name for name in _STABILITY_FILES if not (path / name).is_file()]
        if missing:
            raise ValueError(f"Missing required experiment files: {', '.join(missing)}")
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        if not isinstance(summary, dict):
            raise ValueError("summary.json must be a JSON object")
        for field in ("draws", "k", "distinct_reference_sets"):
            if field in summary and not _is_finite_number(summary[field]):
                raise ValueError(f"Malformed summary.json: {field!r} must be a finite number")
        channel_df = pd.read_csv(path / "channel_stability.csv")
        draws_df = pd.read_csv(path / "ranking_draws.csv")
        if not {"channel", "selection_count", "selection_frequency"} <= set(channel_df.columns):
            raise ValueError("channel_stability.csv is missing required columns")
        return {
            "run_dir": path.name,
            "path": path,
            "kind": "ranking_stability",
            "config": config,
            "summary": summary,
            "channel_stability": channel_df,
            "ranking_draws": draws_df,
            "provenance": provenance,
        }
    is_interaction = config.get("kind") == "interaction"
    required_files = _INTERACTION_FILES if is_interaction else _SAVED_FILES
    missing = [name for name in required_files if not (path / name).is_file()]
    if missing:
        raise ValueError(f"Missing required experiment files: {', '.join(missing)}")
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    _validate_summary(summary)
    per_image = pd.read_csv(path / "per_image.csv")
    if "effect" not in per_image.columns:
        if "nonadditivity" in per_image.columns:
            per_image["effect"] = per_image["nonadditivity"]
        else:
            raise ValueError("per_image.csv is missing the effect column")
    try:
        effects = pd.to_numeric(per_image["effect"], errors="raise")
    except Exception as exc:
        raise ValueError(f"per_image.csv has non-numeric effect values: {exc}") from exc
    if not np.isfinite(effects.to_numpy(dtype=float)).all():
        raise ValueError("per_image.csv contains non-finite effect values")
    per_image["effect"] = effects.astype(float)
    pair_summary = None
    if is_interaction:
        pair_summary = pd.read_csv(path / "pair_summary.csv")
        req_pair_cols = {
            "channel_a", "channel_b", "pair_label",
            "mean_nonadditivity", "mean_logit_nonadditivity",
            "fdr_q_value", "logit_fdr_q_value",
        }
        if not req_pair_cols <= set(pair_summary.columns):
            raise ValueError("pair_summary.csv is missing required columns")
    png_bytes = (path / "comparison.png").read_bytes()
    if not png_bytes.startswith(_PNG_HEADER):
        raise ValueError("comparison.png is missing or not a valid PNG")
    try:
        with Image.open(BytesIO(png_bytes)) as img:
            img.verify()
    except Exception as exc:
        raise ValueError(f"comparison.png is corrupted: {exc}") from exc
    loaded = {
        "run_dir": path.name,
        "path": path,
        "kind": str(config.get("kind", "ablation")),
        "config": config,
        "summary": summary,
        "per_image": per_image,
        "comparison_png": png_bytes,
        "provenance": provenance,
    }
    if pair_summary is not None:
        loaded["pair_summary"] = pair_summary
    return loaded


def list_saved_experiments(root=None):
    """List saved experiment runs from lightweight metadata (config.json only)."""
    base_root = workspace_path("workspace_registry") if root is None else Path(root)
    experiments = base_root.resolve() / "experiments"
    if not experiments.is_dir():
        return []
    entries = []
    for path in sorted(experiments.iterdir()):
        if not path.is_dir() or path.name.startswith("."):
            continue
        try:
            config_path = path / "config.json"
            if not config_path.is_file():
                raise ValueError("Missing required experiment files: config.json")
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("config.json must be a JSON object")
            if _is_ranking_stability_config(config):
                required = _STABILITY_FILES
            elif config.get("kind") == "interaction":
                required = _INTERACTION_FILES
            else:
                required = _SAVED_FILES
            missing = [name for name in required if not (path / name).is_file()]
            if missing:
                raise ValueError(f"Missing required experiment files: {', '.join(missing)}")
            model = str(config.get("model", "unknown"))
            dataset = str(config.get("dataset", "unknown"))
            layer = str(config.get("layer", "unknown"))
            intervention = (
                "ranking_stability" if _is_ranking_stability_config(config)
                else str(config.get("kind", "unknown"))
            )
            target_class = str(config.get("target_class", ""))
            entries.append({
                "run_dir": path.name,
                "path": path,
                "ready": True,
                "model": model,
                "dataset": dataset,
                "layer": layer,
                "intervention": intervention,
                "target_class": target_class,
                "has_provenance": (path / "provenance.json").is_file(),
                "label": f"{model} | {dataset} | {layer} | {intervention} ({path.name})",
                "error": None,
            })
        except Exception as exc:
            entries.append({
                "run_dir": path.name,
                "path": path,
                "ready": False,
                "model": "",
                "dataset": "",
                "layer": "",
                "intervention": "",
                "target_class": "",
                "has_provenance": False,
                "label": f"Damaged run ({path.name})",
                "error": str(exc),
            })
    return entries


def load_saved_experiment(run_path):
    """Load a saved experiment run from disk without loading models or running inference."""
    return _read_saved_run(run_path)


def sort_per_image_rows(per_image, sort_by="abs_effect_desc"):
    """Sort per-image experiment rows while retaining signed effect values."""
    if sort_by == "original":
        return per_image.copy()
    if sort_by == "abs_effect_desc":
        order = np.argsort(-per_image["effect"].abs().to_numpy(dtype=float), kind="stable")
        return per_image.iloc[order].reset_index(drop=True)
    raise ValueError("Choose abs_effect_desc or original")


def run_ranking_stability(model, spec, dataset, layer_name, target_class,
                          k=4, draws=5, seed=42, reference_size=32,
                          cache_dir="workbench_cache/features", progress=None):
    """Measure sensitivity of training-split channel ranking across reference draws.

    Reads only training-split images. Reuses the ablation study's balanced
    target-versus-rest sampler and standardized channel ranking.
    """
    if not 0 <= target_class < len(spec.class_names):
        raise ValueError("Invalid target class")
    if not 1 <= draws <= 20:
        raise ValueError("Number of reference draws must be between 1 and 20")
    if not 4 <= reference_size <= 256:
        raise ValueError("Training-reference count must be between 4 and 256")
    if k < 1:
        raise ValueError("k must be at least 1")
    if cache_dir == "workbench_cache/features":
        cache_dir = workspace_path("workbench_cache/features")
    get_layer(model, layer_name)
    target = spec.class_names[target_class]
    seed_rng = np.random.default_rng(int(seed))
    draw_seeds = [int(v) for v in seed_rng.integers(0, 2**31 - 1, size=draws)]

    train_cache = {}
    draw_rows = []
    reference_sets = set()
    counts = {}
    width = None

    for draw_index, draw_seed in enumerate(draw_seeds):
        positive, negative = _choose_balanced(
            dataset, "train", target, reference_size, draw_seed, 2
        )
        positions = positive + negative
        reference = []
        for position in positions:
            pos = int(position)
            if pos not in train_cache:
                image_id, image, label = dataset.item("train", pos)
                train_cache[pos] = (image_id, preprocess(image, spec), label)
            reference.append(train_cache[pos])
        bank = extract_bank(
            model, spec, layer_name,
            [(row[0], row[1]) for row in reference],
            cache_dir=cache_dir,
        )
        values = bank["mean"]
        width = int(values.shape[1])
        if k > width:
            raise ValueError(f"k ({k}) exceeds layer channel count ({width})")
        selected, _ = _rank_ablation_channels(values, len(positive), k)
        ref_ids = [row[0] for row in reference]
        reference_sets.add(frozenset(ref_ids))
        for channel in selected:
            counts[channel] = counts.get(channel, 0) + 1
        draw_rows.append({
            "draw": draw_index,
            "seed": draw_seed,
            "reference_size": len(reference),
            "target_count": len(positive),
            "other_count": len(negative),
            "top_k_channels": json.dumps(selected),
            "reference_ids": json.dumps(ref_ids),
        })
        if progress:
            progress(draw_index + 1, draws)

    draws_df = pd.DataFrame(draw_rows)
    channel_rows = [
        {
            "channel": int(ch),
            "selection_count": int(counts.get(ch, 0)),
            "selection_frequency": float(counts.get(ch, 0) / draws),
        }
        for ch in range(width)
    ]
    channel_rows.sort(key=lambda row: (-row["selection_count"], row["channel"]))
    channel_df = pd.DataFrame(channel_rows, columns=["channel", "selection_count", "selection_frequency"])
    configuration = {
        "study": "channel_ranking_stability",
        "description": (
            "Sensitivity of training-split standardized channel ranking to the "
            "training reference sample. Training-only; separate from test-image "
            "intervention effect intervals."
        ),
        "model": spec.name,
        "factory": spec.factory,
        "checkpoint_sha256": file_hash(spec.checkpoint),
        "dataset": dataset.entry["id"],
        "layer": layer_name,
        "target_class": target,
        "k": int(k),
        "draws": int(draws),
        "seed": int(seed),
        "draw_seeds": draw_seeds,
        "requested_reference_size": int(reference_size),
        "actual_reference_sizes": [int(row["reference_size"]) for row in draw_rows],
        "distinct_reference_sets": len(reference_sets),
        "top_k_by_draw": [json.loads(row["top_k_channels"]) for row in draw_rows],
        "reference_ids_by_draw": [json.loads(row["reference_ids"]) for row in draw_rows],
    }
    return draws_df, channel_df, configuration
