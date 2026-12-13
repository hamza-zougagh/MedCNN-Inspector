"""User-defined concept probes, stability diagnostics, and controlled direction interventions."""

import hashlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from .feature_discovery import extract_bank
from .workbench import device_of, edit_map, get_layer, logits, preprocess, probabilities

DEFAULT_C_GRID = (0.01, 0.1, 1.0, 10.0)


def _digests(items):
    return {hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest() for _, x in items}


def _target_logit_from_output(output, spec, target_class):
    if spec.output_kind == "probabilities":
        p = float(probabilities(output, spec)[0, target_class])
        p = min(max(p, 1e-7), 1.0 - 1e-7)
        return float(np.log(p / (1.0 - p)))
    if output.shape[1] == 1:
        raw = float(output[0, 0])
        return raw if target_class == 1 else -raw
    return float(output[0, target_class])


def _fit_probe_direction(X, y, c_value):
    estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=float(c_value), max_iter=1000),
    )
    estimator.fit(X, y)
    scaler, classifier = estimator.steps[0][1], estimator.steps[1][1]
    direction = classifier.coef_[0] / scaler.scale_
    norm = float(np.linalg.norm(direction))
    return estimator, direction, norm


def concept_direction_stability(
    X_fit,
    y_fit,
    *,
    c_value=1.0,
    resamples=10,
    subsample_fraction=0.8,
    seed=0,
    full_direction=None,
):
    """Measure directional stability of a linear concept probe across fit-split resamples.

    Operates strictly on ``(X_fit, y_fit)`` in the same standardized feature space as
    :func:`fit_concept`. Never reads evaluation or test examples.
    """
    if resamples < 0:
        raise ValueError("resamples must be non-negative")
    if not 0.0 < float(subsample_fraction) <= 1.0:
        raise ValueError("subsample_fraction must lie in (0, 1]")
    empty = {
        "stability_available": False,
        "stability_resamples": 0,
        "direction_stability_mean_cosine": None,
        "direction_stability_std_cosine": None,
        "direction_stability_min_cosine": None,
        "direction_cosine_to_full_mean": None,
    }
    if resamples == 0:
        return empty

    X = np.asarray(X_fit, dtype=float)
    y = np.asarray(y_fit, dtype=int)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return empty

    n_pos = int(round(len(pos_idx) * float(subsample_fraction)))
    n_neg = int(round(len(neg_idx) * float(subsample_fraction)))
    # Fall back to stratified bootstrap within X_fit when class counts are too tiny
    # for strict without-replacement subsampling.
    use_bootstrap = (
        n_pos < 2
        or n_neg < 2
        or (n_pos >= len(pos_idx) and n_neg >= len(neg_idx))
    )
    draw_pos = len(pos_idx) if use_bootstrap else max(2, min(n_pos, len(pos_idx)))
    draw_neg = len(neg_idx) if use_bootstrap else max(2, min(n_neg, len(neg_idx)))

    rng = np.random.default_rng(int(seed))
    directions = []
    for _ in range(int(resamples)):
        sub_pos = rng.choice(pos_idx, size=draw_pos, replace=use_bootstrap)
        sub_neg = rng.choice(neg_idx, size=draw_neg, replace=use_bootstrap)
        sub_idx = np.concatenate([sub_pos, sub_neg])
        _, raw_dir, norm = _fit_probe_direction(X[sub_idx], y[sub_idx], c_value)
        if norm > 1e-12 and np.isfinite(raw_dir).all():
            directions.append(raw_dir / norm)

    if len(directions) < 2:
        return {**empty, "stability_resamples": len(directions)}

    mat = np.stack(directions, axis=0)
    sim = np.clip(mat @ mat.T, -1.0, 1.0)
    tri_i, tri_j = np.triu_indices(len(directions), k=1)
    pairwise = sim[tri_i, tri_j]

    if full_direction is None:
        _, full_raw, full_norm = _fit_probe_direction(X, y, c_value)
        full_dir = (full_raw / full_norm) if full_norm > 1e-12 else None
    else:
        f_arr = np.asarray(full_direction, dtype=float)
        f_norm = float(np.linalg.norm(f_arr))
        full_dir = (f_arr / f_norm) if f_norm > 1e-12 else None

    cos_to_full = (
        float(np.mean(np.clip(mat @ full_dir, -1.0, 1.0)))
        if full_dir is not None
        else None
    )
    return {
        "stability_available": True,
        "stability_resamples": int(len(directions)),
        "direction_stability_mean_cosine": float(np.mean(pairwise)),
        "direction_stability_std_cosine": float(np.std(pairwise, ddof=1)) if len(pairwise) > 1 else 0.0,
        "direction_stability_min_cosine": float(np.min(pairwise)),
        "direction_cosine_to_full_mean": cos_to_full,
    }


def _select_c_cv(X_fit, y_fit, c_grid, default_c, seed=42):
    """Select regularization C strictly via stratified K-fold CV inside (X_fit, y_fit)."""
    grid = sorted(set(float(c) for c in c_grid))
    if not grid or any(c <= 0 or not np.isfinite(c) for c in grid):
        raise ValueError("c_grid must contain positive finite floats")
    y = np.asarray(y_fit, dtype=int)
    min_class = min(int(np.sum(y == 1)), int(np.sum(y == 0)))
    if min_class < 2:
        return (
            float(default_c),
            False,
            None,
            "Skipped C tuning: fewer than 2 fit examples in a class.",
        )
    n_splits = min(5, min_class)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    folds = list(splitter.split(X_fit, y))

    scores = {}
    best_key = None
    best_c = grid[0]
    for c_val in grid:
        fold_aucs, fold_accs = [], []
        for tr_idx, va_idx in folds:
            est, _, _ = _fit_probe_direction(X_fit[tr_idx], y[tr_idx], c_val)
            probs = est.predict_proba(X_fit[va_idx])[:, 1]
            fold_accs.append(float(accuracy_score(y[va_idx], probs >= 0.5)))
            if len(np.unique(y[va_idx])) == 2:
                fold_aucs.append(float(roc_auc_score(y[va_idx], probs)))
        mean_auc = float(np.mean(fold_aucs)) if fold_aucs else float(np.mean(fold_accs))
        mean_acc = float(np.mean(fold_accs))
        scores[str(c_val)] = mean_auc
        # Deterministic tie-breaking favoring smaller (more regularized) C
        candidate_key = (round(mean_auc, 12), round(mean_acc, 12), -c_val)
        if best_key is None or candidate_key > best_key:
            best_key = candidate_key
            best_c = c_val
    return float(best_c), True, scores, None


def orthogonalize_direction(concept_direction, reference_direction, *, min_norm=1e-6):
    """Project out the component of ``concept_direction`` parallel to ``reference_direction``."""
    v_c = np.asarray(concept_direction, dtype=float).reshape(-1)
    v_ref = np.asarray(reference_direction, dtype=float).reshape(-1)
    if v_c.shape != v_ref.shape:
        raise ValueError(
            f"Direction shapes do not match: {v_c.shape} vs {v_ref.shape}"
        )
    norm_c = float(np.linalg.norm(v_c))
    norm_ref = float(np.linalg.norm(v_ref))
    if norm_c <= 1e-12 or norm_ref <= 1e-12:
        raise ValueError("Concept and reference directions must have non-zero norm")
    u_c = v_c / norm_c
    u_ref = v_ref / norm_ref
    cos = float(np.clip(np.dot(u_c, u_ref), -1.0, 1.0))
    v_orth = u_c - cos * u_ref
    orth_fraction = float(np.linalg.norm(v_orth))
    if orth_fraction < float(min_norm):
        return {
            "cosine_similarity": cos,
            "abs_cosine_similarity": abs(cos),
            "orthogonal_fraction": orth_fraction,
            "orthogonal_defined": False,
            "orthogonal_direction": None,
        }
    return {
        "cosine_similarity": cos,
        "abs_cosine_similarity": abs(cos),
        "orthogonal_fraction": orth_fraction,
        "orthogonal_defined": True,
        "orthogonal_direction": (v_orth / orth_fraction).astype(np.float32),
    }


def fit_class_direction_reference(
    model,
    spec,
    dataset,
    layer_name,
    target_class,
    *,
    reference_size=32,
    regularization=1.0,
    seed=42,
    cache_dir=None,
    exclude_digests=None,
):
    """Fit a training-split linear direction for ``target_class`` vs. rest on ``layer_name``.

    Used as a collinearity / orthogonalization reference for user-defined concepts
    in Concept Explorer. Uses training-split images only and excludes any image
    matching ``exclude_digests``.
    """
    if not 0 <= target_class < len(spec.class_names):
        raise ValueError("Invalid target class")
    target = spec.class_names[target_class]
    labels = np.asarray(dataset.labels("train"))
    pos_idx = np.flatnonzero(labels == target)
    neg_idx = np.flatnonzero(labels != target)
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        raise ValueError("Training split needs at least 2 target and 2 other-class images for class-direction reference")

    rng = np.random.default_rng(int(seed))
    pos_order = rng.permutation(pos_idx).tolist()
    neg_order = rng.permutation(neg_idx).tolist()
    each = max(2, int(reference_size) // 2)
    excluded = set(exclude_digests or ())

    def _collect(order):
        picked = []
        for idx in order:
            if len(picked) >= each:
                break
            image_id, image, _ = dataset.item("train", int(idx))
            tensor = preprocess(image, spec)
            digest = hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
            if digest in excluded:
                continue
            picked.append((image_id, tensor))
        return picked

    pos_items = _collect(pos_order)
    neg_items = _collect(neg_order)
    if len(pos_items) < 2 or len(neg_items) < 2:
        raise ValueError("Not enough disjoint training images to fit class-direction reference")
    all_items = pos_items + neg_items
    bank = extract_bank(model, spec, layer_name, all_items, cache_dir=cache_dir)
    y = np.r_[np.ones(len(pos_items)), np.zeros(len(neg_items))]
    _, raw_dir, norm = _fit_probe_direction(bank["mean"], y, regularization)
    if norm <= 1e-12:
        raise ValueError("Class-direction reference is degenerate")
    return {
        "direction": (raw_dir / norm).astype(np.float32),
        "target_class": target,
        "train_n": len(all_items),
        "regularization_C": float(regularization),
        "layer": layer_name,
    }


def fit_concept(
    model,
    spec,
    layer_name,
    train_positive,
    train_negative,
    eval_positive,
    eval_negative,
    regularization=1.0,
    cache_dir=None,
    null_permutations=20,
    seed=42,
    stability_resamples=10,
    tune_c=False,
    c_grid=DEFAULT_C_GRID,
):
    """Fit on concept-training examples only; evaluate on disjoint examples.

    Also fits a deterministic shuffled-label null control on the exact same
    disjoint train/eval split (`null_permutations` shuffles of training labels)
    and a fit-split-only directional stability check (`stability_resamples`).
    When `tune_c=True`, selects `C` via stratified K-fold CV strictly inside
    the fit split (never reading evaluation examples). Decodability and
    stability do not imply causal intervention sensitivity or clinical validity.
    """
    groups = (train_positive, train_negative, eval_positive, eval_negative)
    if any(len(group) < (2 if i < 2 else 1) for i, group in enumerate(groups)):
        raise ValueError("Need >=2 training and >=1 evaluation image per concept class")
    if regularization <= 0:
        raise ValueError("Regularization C must be positive")
    if null_permutations < 0:
        raise ValueError("null_permutations must be non-negative")
    if stability_resamples < 0:
        raise ValueError("stability_resamples must be non-negative")
    train_items = train_positive + train_negative
    eval_items = eval_positive + eval_negative
    if (_digests(train_positive) & _digests(train_negative) or
        _digests(eval_positive) & _digests(eval_negative)):
        raise ValueError("The same image cannot have both concept labels")
    if (set(item[0] for item in train_items) & set(item[0] for item in eval_items) or
        _digests(train_items) & _digests(eval_items)):
        raise ValueError("Concept fit and evaluation images must be disjoint")
    train_bank = extract_bank(model, spec, layer_name, train_items, cache_dir=cache_dir)
    eval_bank = extract_bank(model, spec, layer_name, eval_items, cache_dir=cache_dir)
    y_train = np.r_[np.ones(len(train_positive)), np.zeros(len(train_negative))]
    y_eval = np.r_[np.ones(len(eval_positive)), np.zeros(len(eval_negative))]

    if tune_c:
        selected_c, c_tuned, c_cv_scores, c_tuning_note = _select_c_cv(
            train_bank["mean"], y_train, c_grid, regularization, seed=int(seed)
        )
    else:
        selected_c = float(regularization)
        c_tuned = False
        c_cv_scores = None
        c_tuning_note = None

    estimator, direction, norm = _fit_probe_direction(train_bank["mean"], y_train, selected_c)
    score = estimator.predict_proba(eval_bank["mean"])[:, 1]
    if norm <= 1e-12:
        raise ValueError("Fitted concept direction is degenerate")
    direction = direction / norm
    eval_accuracy = float(accuracy_score(y_eval, score >= .5))
    eval_auc = float(roc_auc_score(y_eval, score))

    stability = concept_direction_stability(
        train_bank["mean"],
        y_train,
        c_value=selected_c,
        resamples=int(stability_resamples),
        seed=int(seed) + 101,
        full_direction=direction,
    )

    null_acc_mean = null_acc_std = null_auc_mean = null_auc_std = decodability_above_null = None
    if null_permutations > 0:
        rng = np.random.default_rng(int(seed))
        null_accs, null_aucs = [], []
        both_eval_classes = len(np.unique(y_eval)) == 2
        for _ in range(int(null_permutations)):
            y_perm = rng.permutation(y_train)
            null_est, _, _ = _fit_probe_direction(train_bank["mean"], y_perm, selected_c)
            null_score = null_est.predict_proba(eval_bank["mean"])[:, 1]
            null_accs.append(float(accuracy_score(y_eval, null_score >= .5)))
            if both_eval_classes:
                null_aucs.append(float(roc_auc_score(y_eval, null_score)))
        null_acc_mean = float(np.mean(null_accs))
        null_acc_std = float(np.std(null_accs, ddof=1)) if len(null_accs) > 1 else 0.0
        if null_aucs:
            null_auc_mean = float(np.mean(null_aucs))
            null_auc_std = float(np.std(null_aucs, ddof=1)) if len(null_aucs) > 1 else 0.0
        decodability_above_null = float(eval_accuracy - null_acc_mean)

    return {
        "direction": direction.astype(np.float32),
        "evaluation_accuracy": eval_accuracy,
        "evaluation_roc_auc": eval_auc,
        "evaluation_probabilities": score,
        "evaluation_labels": y_eval.astype(int),
        "evaluation_ids": eval_bank["ids"],
        "null_eval_accuracy_mean": null_acc_mean,
        "null_eval_accuracy_std": null_acc_std,
        "null_eval_auc_mean": null_auc_mean,
        "null_eval_auc_std": null_auc_std,
        "decodability_above_null": decodability_above_null,
        "null_permutations": int(null_permutations),
        "null_seed": int(seed),
        "train_n": len(train_items),
        "eval_n": len(eval_items),
        "regularization_C": selected_c,
        "selected_c": selected_c,
        "c_tuned": c_tuned,
        "c_cv_scores": c_cv_scores,
        "c_tuning_note": c_tuning_note,
        **stability,
        "layer": layer_name,
    }


@torch.inference_mode()
def concept_intervention(
    model,
    spec,
    image,
    layer_name,
    direction,
    target_class,
    alpha=1.0,
    seed=42,
    reference_direction=None,
):
    """Compare signed concept shifts with matched-norm random and optional orthogonal controls."""
    if alpha <= 0 or not 0 <= target_class < len(spec.class_names):
        raise ValueError("Choose positive alpha and a valid target class")
    layer = get_layer(model, layer_name)
    x = image[None].to(device_of(model))
    direction = np.asarray(direction, dtype=np.float32)
    random = np.random.default_rng(seed).normal(size=direction.shape).astype(np.float32)
    random /= max(float(np.linalg.norm(random)), 1e-12)

    def score(vector=None, scale=0):
        if vector is None:
            out = logits(model, x)
            return (
                float(probabilities(out, spec)[0, target_class]),
                _target_logit_from_output(out, spec, target_class),
            )

        def edit(output):
            if len(vector) != output.shape[1]:
                raise ValueError("Concept direction width differs from layer")
            values = torch.as_tensor(vector, device=output.device, dtype=output.dtype)
            output += scale * values[None, :, None, None]

        with edit_map(layer, edit, model=model):
            out = logits(model, x)
            return (
                float(probabilities(out, spec)[0, target_class]),
                _target_logit_from_output(out, spec, target_class),
            )

    baseline, baseline_logit = score()
    (positive, positive_logit), (negative, negative_logit) = (
        score(direction, alpha),
        score(direction, -alpha),
    )
    (random_control, random_control_logit), (zero_control, zero_control_logit) = (
        score(random, alpha),
        score(direction, 0),
    )
    if zero_control != baseline or layer._forward_hooks:
        raise AssertionError("Zero-shift control failed or hook leaked")

    result = {
        "baseline": baseline,
        "positive_shift": positive,
        "negative_shift": negative,
        "random_control": random_control,
        "zero_control": zero_control,
        "baseline_logit": baseline_logit,
        "positive_shift_logit": positive_logit,
        "negative_shift_logit": negative_logit,
        "random_control_logit": random_control_logit,
        "zero_control_logit": zero_control_logit,
        "directional_sensitivity": (positive - negative) / (2 * alpha),
        "target_class": spec.class_names[target_class],
        "alpha": alpha,
        "seed": seed,
        "layer": layer_name,
    }
    if reference_direction is not None:
        orth = orthogonalize_direction(direction, reference_direction)
        result.update({
            "class_direction_cosine": orth["cosine_similarity"],
            "class_direction_abs_cosine": orth["abs_cosine_similarity"],
            "orthogonal_fraction": orth["orthogonal_fraction"],
            "orthogonal_defined": orth["orthogonal_defined"],
        })
        if orth["orthogonal_defined"]:
            orth_prob, orth_logit = score(orth["orthogonal_direction"], alpha)
            result.update({
                "orthogonal_shift_prob": orth_prob,
                "orthogonal_shift_logit": orth_logit,
                "orthogonal_effect": float(orth_prob - baseline),
                "orthogonal_logit_effect": float(orth_logit - baseline_logit),
                "orthogonal_note": None,
            })
        else:
            result.update({
                "orthogonal_shift_prob": None,
                "orthogonal_shift_logit": None,
                "orthogonal_effect": None,
                "orthogonal_logit_effect": None,
                "orthogonal_note": (
                    "Concept direction is nearly collinear with the reference class "
                    "direction; orthogonalized shift is undefined."
                ),
            })
    return result
