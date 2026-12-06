"""Dataset-level feature extraction, rankings, spatial maxima, and clustering."""

import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch

from .utils import file_hash, workspace_path
from .workbench import capture_map, device_of, get_layer, logits, probabilities


CACHE_SCHEMA_VERSION = 1
_BANK_KEYS = ("ids", "mean", "maximum", "peak_yx", "probabilities")


def _cache_path(spec, layer_name, items, cache_dir):
    digest = hashlib.sha256()
    digest.update(f"schema_v{CACHE_SCHEMA_VERSION}".encode())
    digest.update(str(spec.checkpoint.resolve()).encode())
    digest.update(file_hash(spec.checkpoint).encode())
    digest.update(layer_name.encode())
    digest.update(json.dumps([item[0] for item in items]).encode())
    for _id, tensor in items:
        digest.update(tensor.contiguous().numpy().tobytes())
    return Path(cache_dir) / f"{digest.hexdigest()[:24]}.npz"


def _load_cached_bank(cache):
    try:
        with np.load(cache, allow_pickle=False) as data:
            files = set(data.files)
            if "schema_version" not in files or not set(_BANK_KEYS) <= files:
                return None
            if int(np.asarray(data["schema_version"]).item()) != CACHE_SCHEMA_VERSION:
                return None
            return {name: data[name] for name in _BANK_KEYS}
    except Exception:
        return None


def _save_cached_bank(cache, result):
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.parent / f".{cache.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz"
    try:
        np.savez_compressed(
            tmp,
            schema_version=np.asarray(CACHE_SCHEMA_VERSION, dtype=np.int64),
            **result,
        )
        os.replace(tmp, cache)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


@torch.inference_mode()
def extract_bank(model, spec, layer_name, items, batch_size=8, cache_dir=None, progress=None):
    """Extract real 4D maps and compact descriptors from ordered image tensors."""
    if not items:
        raise ValueError("Add at least one image")
    if len({item[0] for item in items}) != len(items):
        raise ValueError("Image IDs must be unique")
    cache = _cache_path(spec, layer_name, items, cache_dir) if cache_dir else None
    if cache and cache.exists():
        cached = _load_cached_bank(cache)
        if cached is not None:
            return cached
    layer = get_layer(model, layer_name)
    means, maxima, positions, scores = [], [], [], []
    with capture_map(layer) as captured:
        for start in range(0, len(items), batch_size):
            batch = torch.stack([x for _id, x in items[start:start + batch_size]])
            output = logits(model, batch.to(device_of(model)))
            maps = captured["map"].cpu()
            n, c, h, w = maps.shape
            flat = maps.flatten(2)
            peak, offset = flat.max(2)
            means.append(maps.mean((2, 3)).numpy())
            maxima.append(peak.numpy())
            positions.append(torch.stack((offset // w, offset % w), -1).numpy())
            scores.append(probabilities(output, spec).cpu().numpy())
            if progress:
                progress(min(start + batch_size, len(items)), len(items))
    result = {"ids": np.asarray([str(item[0]) for item in items]),
              "mean": np.concatenate(means), "maximum": np.concatenate(maxima),
              "peak_yx": np.concatenate(positions), "probabilities": np.concatenate(scores)}
    if cache:
        _save_cached_bank(cache, result)
    return result


def top_examples(bank, channel, count=8, statistic="maximum"):
    if statistic not in ("maximum", "mean"):
        raise ValueError("Choose maximum or mean")
    values = bank[statistic][:, channel]
    order = np.argsort(-values, kind="stable")[:count]
    return [{"id": str(bank["ids"][i]), "activation": float(values[i]),
             "peak_y": int(bank["peak_yx"][i, channel, 0]),
             "peak_x": int(bank["peak_yx"][i, channel, 1])} for i in order]


_AUTO = object()


def checkpoint_threshold(spec):
    """Return a binary positive-class decision threshold stored in the checkpoint, if any."""
    if len(spec.class_names) != 2 or not spec.checkpoint:
        return None
    path = Path(spec.checkpoint)
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"Could not read checkpoint {path.name!r} to check threshold metadata: {exc}"
        ) from exc
    if not (isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict)):
        return None
    if "threshold" not in payload:
        return None
    raw = payload["threshold"]
    if raw is None:
        return None
    if isinstance(raw, torch.Tensor):
        if raw.dtype == torch.bool or raw.ndim != 0 or raw.numel() != 1:
            raise ValueError(
                "Malformed checkpoint threshold: tensor threshold must be a scalar numeric value in [0, 1]"
            )
        value = float(raw.item())
    elif isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(raw, bool):
        value = float(raw)
    else:
        raise ValueError(
            f"Malformed checkpoint threshold: expected a numeric scalar in [0, 1], got {type(raw).__name__}"
        )
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(
            f"Malformed checkpoint threshold: {value!r} must be finite and in [0, 1]"
        )
    return value


def predict_classes(probs, spec, threshold=_AUTO):
    """Assign predicted class indices using checkpoint threshold (if binary) or argmax."""
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 2 or probs.shape[1] != len(spec.class_names):
        raise ValueError("Cached probabilities do not match model-spec class order")
    resolved = checkpoint_threshold(spec) if threshold is _AUTO else threshold
    if resolved is not None:
        if len(spec.class_names) != 2:
            raise ValueError("Decision threshold is only valid for binary models")
        resolved = float(resolved)
        if not np.isfinite(resolved) or not 0.0 <= resolved <= 1.0:
            raise ValueError("Decision threshold must be a finite number in [0, 1]")
        predicted = (probs[:, 1] >= resolved).astype(int)
        return predicted, resolved
    return np.argmax(probs, axis=1).astype(int), None


def prediction_rule(spec, threshold=_AUTO):
    """Describe the prediction rule used to map cached probabilities to class names."""
    resolved = checkpoint_threshold(spec) if threshold is _AUTO else threshold
    if resolved is not None and len(spec.class_names) == 2:
        return (f"predicted {spec.class_names[1]} when "
                f"P({spec.class_names[1]}) >= {float(resolved):.6f} "
                f"(checkpoint threshold), else {spec.class_names[0]}")
    classes = ", ".join(spec.class_names)
    return (f"argmax over cached model probabilities in model-spec class order "
            f"({classes})")


def false_positives(bank, spec, labels_by_id, target_class, channel,
                    statistic="maximum", threshold=_AUTO):
    """Filter the full feature bank to confident false positives for target_class.

    Joins ground-truth labels by image ID, interprets cached probabilities using
    spec.class_names order and the model's decision rule, filters to images
    predicted as target_class whose true label differs, and sorts by descending
    target probability.
    """
    if statistic not in ("maximum", "mean"):
        raise ValueError("Choose maximum or mean")
    if isinstance(target_class, str):
        if target_class not in spec.class_names:
            raise ValueError(f"Unknown target class: {target_class}")
        target_index = spec.class_names.index(target_class)
    else:
        target_index = int(target_class)
        if not 0 <= target_index < len(spec.class_names):
            raise ValueError("Invalid target class index")
    target_name = spec.class_names[target_index]
    probs = np.asarray(bank["probabilities"], dtype=float)
    predicted_indices, _ = predict_classes(probs, spec, threshold=threshold)
    values = bank[statistic][:, channel]
    rows = []
    for i, raw_id in enumerate(bank["ids"]):
        image_id = str(raw_id)
        true_class = labels_by_id.get(image_id)
        if true_class is None:
            continue
        predicted_class = spec.class_names[int(predicted_indices[i])]
        if predicted_class == target_name and true_class != target_name:
            rows.append({
                "id": image_id,
                "true_class": str(true_class),
                "predicted_class": predicted_class,
                "target_probability": float(probs[i, target_index]),
                "activation": float(values[i]),
                "peak_y": int(bank["peak_yx"][i, channel, 0]),
                "peak_x": int(bank["peak_yx"][i, channel, 1]),
            })
    rows.sort(key=lambda row: (-row["target_probability"], -row["activation"], row["id"]))
    return rows


def annotate_examples(rows, bank, spec, labels_by_id=None, target_class=0,
                      threshold=_AUTO):
    """Attach predicted class, target probability, and optional true class to bank rows."""
    if isinstance(target_class, str):
        target_index = spec.class_names.index(target_class)
    else:
        target_index = int(target_class)
    probs = np.asarray(bank["probabilities"], dtype=float)
    id_to_index = {str(raw_id): idx for idx, raw_id in enumerate(bank["ids"])}
    predicted_indices, _ = predict_classes(probs, spec, threshold=threshold)
    labels_by_id = labels_by_id or {}
    annotated = []
    for row in rows:
        idx = id_to_index[row["id"]]
        entry = {"id": row["id"]}
        if labels_by_id:
            entry["true_class"] = str(labels_by_id.get(row["id"], ""))
        entry["predicted_class"] = spec.class_names[int(predicted_indices[idx])]
        entry["target_probability"] = float(probs[idx, target_index])
        entry["activation"] = row["activation"]
        entry["peak_y"] = row["peak_y"]
        entry["peak_x"] = row["peak_x"]
        annotated.append(entry)
    return annotated


def cluster_features(bank, clusters=3, seed=42):
    if not 2 <= clusters <= len(bank["ids"]):
        raise ValueError("Cluster count must be between 2 and image count")
    normalized = StandardScaler().fit_transform(bank["mean"])
    assignment = KMeans(n_clusters=clusters, random_state=seed, n_init=10).fit_predict(normalized)
    return assignment


def pca_projection(bank, n_components=2):
    """Project pooled layer activations into 2D PCA coordinates, or return None if rank < n_components."""
    values = np.asarray(bank["mean"], dtype=float)
    if values.ndim != 2 or min(values.shape[0], values.shape[1]) < n_components:
        return None
    return PCA(n_components=n_components).fit_transform(values)


def estimate_training_mean(model, spec, layer_name, dataset=None,
                           uploaded_items=None, max_samples=32,
                           cache_dir="workbench_cache/features", progress=None):
    """Estimate training-split channel means without touching validation or test images."""
    from .workbench import preprocess

    if cache_dir == "workbench_cache/features":
        cache_dir = workspace_path("workbench_cache/features")

    if (dataset is not None and getattr(dataset, "kind", None) == "pneumoniamnist"
            and spec.factory.startswith("medical_") and layer_name.startswith("backbone.")):
        short = layer_name.removeprefix("backbone.").replace(".", "_")
        run = spec.checkpoint.parent
        path = run / "layers" / short / "training_mean.npy"
        provenance = run / "layers" / short / "provenance.json"
        if path.exists() and provenance.exists():
            info = json.loads(provenance.read_text(encoding="utf-8"))
            if (info.get("checkpoint_sha256") == file_hash(spec.checkpoint)
                    and info.get("dataset") == "pneumoniamnist"):
                return np.load(path), [f"saved_train_mean:{path.name}"]
    if dataset is not None:
        count = min(int(max_samples), dataset.count("train"))
        if count < 2:
            raise ValueError("Training-mean replacement needs at least two training images")
        positions = np.linspace(0, dataset.count("train") - 1, count, dtype=int)
        items = [
            (image_id, preprocess(image, spec))
            for image_id, image, _ in (dataset.item("train", int(index)) for index in positions)
        ]
        bank = extract_bank(
            model, spec, layer_name, items, cache_dir=cache_dir, progress=progress
        )
        return bank["mean"].mean(0), [item[0] for item in items]
    if not uploaded_items:
        raise ValueError("Supply training reference images for mean replacement")
    bank = extract_bank(
        model, spec, layer_name, uploaded_items, cache_dir=cache_dir, progress=progress
    )
    return bank["mean"].mean(0), [item[0] for item in uploaded_items]


def activation_overlay_figure(original, activation, channel, peak=None, size=(256, 256)):
    """Interpolate a single channel activation map and blend it over the original image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = activation[channel].detach().cpu()[None, None]
    up = torch.nn.functional.interpolate(
        values, size=size, mode="bilinear", align_corners=False
    )[0, 0].numpy()
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(original.resize((size[1], size[0])), cmap="gray")
    view = ax.imshow(up, cmap="magma", alpha=0.55)
    if peak is not None:
        height, width = values.shape[-2:]
        ax.scatter(
            [(peak["peak_x"] + 0.5) * size[1] / width],
            [(peak["peak_y"] + 0.5) * size[0] / height],
            marker="x", s=80, color="cyan", linewidths=2,
        )
    ax.axis("off")
    fig.colorbar(view, ax=ax, fraction=0.046)
    return fig
