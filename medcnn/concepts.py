"""User-defined concept probes and controlled direction interventions."""

import hashlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from .feature_discovery import extract_bank
from .workbench import device_of, edit_map, get_layer, logits, probabilities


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


def fit_concept(model, spec, layer_name, train_positive, train_negative,
                eval_positive, eval_negative, regularization=1.0,
                cache_dir=None, null_permutations=20, seed=42):
    """Fit on concept-training examples only; evaluate on disjoint examples.

    Also fits a deterministic shuffled-label null control on the exact same
    disjoint train/eval split (`null_permutations` shuffles of training labels)
    to contextualize linear decodability against chance. Decodability does not
    imply causal intervention sensitivity or clinical validity.
    """
    groups = (train_positive, train_negative, eval_positive, eval_negative)
    if any(len(group) < (2 if i < 2 else 1) for i, group in enumerate(groups)):
        raise ValueError("Need >=2 training and >=1 evaluation image per concept class")
    if regularization <= 0:
        raise ValueError("Regularization C must be positive")
    if null_permutations < 0:
        raise ValueError("null_permutations must be non-negative")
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
    estimator = make_pipeline(StandardScaler(),
                              LogisticRegression(C=regularization, max_iter=1000))
    estimator.fit(train_bank["mean"], y_train)
    score = estimator.predict_proba(eval_bank["mean"])[:, 1]
    scaler, classifier = estimator.steps[0][1], estimator.steps[1][1]
    direction = classifier.coef_[0] / scaler.scale_
    norm = np.linalg.norm(direction)
    if norm <= 1e-12:
        raise ValueError("Fitted concept direction is degenerate")
    direction = direction / norm
    eval_accuracy = float(accuracy_score(y_eval, score >= .5))
    eval_auc = float(roc_auc_score(y_eval, score))

    null_acc_mean = null_acc_std = null_auc_mean = null_auc_std = decodability_above_null = None
    if null_permutations > 0:
        rng = np.random.default_rng(int(seed))
        null_accs, null_aucs = [], []
        both_eval_classes = len(np.unique(y_eval)) == 2
        for _ in range(int(null_permutations)):
            y_perm = rng.permutation(y_train)
            null_est = make_pipeline(StandardScaler(),
                                     LogisticRegression(C=regularization, max_iter=1000))
            null_est.fit(train_bank["mean"], y_perm)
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

    return {"direction": direction.astype(np.float32),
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
            "train_n": len(train_items), "eval_n": len(eval_items),
            "regularization_C": regularization, "layer": layer_name}


@torch.inference_mode()
def concept_intervention(model, spec, image, layer_name, direction,
                         target_class, alpha=1.0, seed=42):
    """Compare signed concept shifts with a seeded matched-norm random control."""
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
            return (float(probabilities(out, spec)[0, target_class]),
                    _target_logit_from_output(out, spec, target_class))
        def edit(output):
            if len(vector) != output.shape[1]:
                raise ValueError("Concept direction width differs from layer")
            values = torch.as_tensor(vector, device=output.device, dtype=output.dtype)
            output += scale * values[None, :, None, None]
        with edit_map(layer, edit, model=model):
            out = logits(model, x)
            return (float(probabilities(out, spec)[0, target_class]),
                    _target_logit_from_output(out, spec, target_class))
    baseline, baseline_logit = score()
    (positive, positive_logit), (negative, negative_logit) = (
        score(direction, alpha), score(direction, -alpha)
    )
    (random_control, random_control_logit), (zero_control, zero_control_logit) = (
        score(random, alpha), score(direction, 0)
    )
    if zero_control != baseline or layer._forward_hooks:
        raise AssertionError("Zero-shift control failed or hook leaked")
    return {"baseline": baseline, "positive_shift": positive,
            "negative_shift": negative, "random_control": random_control,
            "zero_control": zero_control,
            "baseline_logit": baseline_logit,
            "positive_shift_logit": positive_logit,
            "negative_shift_logit": negative_logit,
            "random_control_logit": random_control_logit,
            "zero_control_logit": zero_control_logit,
            "directional_sensitivity": (positive - negative) / (2 * alpha),
            "target_class": spec.class_names[target_class], "alpha": alpha,
            "seed": seed, "layer": layer_name}
