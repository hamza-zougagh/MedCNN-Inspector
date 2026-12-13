"""Reproducible multi-backbone and multiclass MedCNN Inspector benchmark runner.

Supports three modes:
  1. ``--suite pneumonia``: 4-backbone PneumoniaMNIST benchmark (``resnet18``,
     ``densenet121``, ``efficientnet_b0``, ``vgg16``) with real-inference
     interpretability sweeps (``ablation`` across ``zero``/``training_mean``/``resample``,
     ``interaction``, and ``concept`` with ``stability_resamples=10``).
  2. ``--suite multiclass``: Multiclass MedMNIST benchmark (``dermamnist``,
     ``bloodmnist``, or ``organamnist``) imported through ``medcnn.catalog``,
     trained on CPU, evaluated with macro ROC-AUC (OVR) & accuracy, and swept
     across ``ablation``, ``patching``, ``concept``, and ``interaction``.
  3. ``--smoke-test``: Fast offline end-to-end smoke check exercising both binary
     and multiclass paths on tiny synthetic datasets with zero network access.

All outputs (checkpoints, registries, archives, and report bundles) are written
strictly under ``--out-dir`` so tracked repository directories stay clean.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Allow running directly as `python examples/benchmarks/run_benchmarks.py`
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from medcnn.catalog import DatasetHandle, import_dataset, register_model
from medcnn.general_experiments import run_experiment, save_experiment
from medcnn.reporting import export_report_bundle
from medcnn.utils import save_json
from medcnn.workbench import (
    FACTORIES,
    discover_layer_info,
    load_model,
    preprocess,
    probabilities,
    read_spec,
)

FINAL_LAYER_DEFAULTS = {
    "medical_resnet18": "backbone.layer4",
    "medical_densenet121": "backbone.features.denseblock4",
    "resnet18": "layer4",
    "densenet121": "features.denseblock4",
    "efficientnet_b0": "features.8",
    "vgg16": "features.28",
}


class _SmokeTinyCNN(nn.Module):
    """Fast 2-conv CNN used exclusively by `--smoke-test` for sub-15s offline CI verification."""

    def __init__(self, num_classes=2, input_channels=3):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 6, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(6, 6, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(6, num_classes)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        return self.fc(self.pool(x).flatten(1))


def _ensure_smoke_factory():
    if "benchmark_smoke_cnn" not in FACTORIES:
        FACTORIES["benchmark_smoke_cnn"] = lambda classes: _SmokeTinyCNN(classes, 3)


def _select_final_editable_layer(model, spec, preferred=None):
    sample = torch.zeros((1, spec.input_channels, *spec.input_size))
    info = discover_layer_info(model, sample)
    if preferred and preferred in info and info[preferred]["editable"]:
        return preferred
    editable = [name for name, meta in info.items() if meta["editable"] and meta["shape"][1] >= 4]
    if not editable:
        editable = [name for name, meta in info.items() if meta["editable"]]
    if not editable:
        raise ValueError(f"Model {spec.name} exposed no editable 4D layers")
    return editable[-1]


def _build_trainable_model(architecture, num_classes, pretrained=False, train_scope="head_and_last_block"):
    if architecture == "benchmark_smoke_cnn":
        return _SmokeTinyCNN(num_classes=num_classes, input_channels=3)
    from torchvision import models

    weights = "DEFAULT" if pretrained else None
    model = getattr(models, architecture)(weights=weights)
    if architecture == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head_params = list(model.fc.parameters())
        last_block_params = list(model.layer4.parameters())
    elif architecture == "densenet121":
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        head_params = list(model.classifier.parameters())
        last_block_params = list(model.features.denseblock4.parameters()) + list(model.features.norm5.parameters())
    elif architecture == "efficientnet_b0":
        in_f = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_f, num_classes)
        head_params = list(model.classifier.parameters())
        last_block_params = list(model.features[7].parameters()) + list(model.features[8].parameters())
    elif architecture == "vgg16":
        in_f = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_f, num_classes)
        head_params = list(model.classifier.parameters())
        last_block_params = list(model.features[24:].parameters())
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    if train_scope == "full":
        for p in model.parameters():
            p.requires_grad = True
    elif train_scope == "head":
        for p in model.parameters():
            p.requires_grad = False
        for p in head_params:
            p.requires_grad = True
    elif train_scope == "head_and_last_block":
        for p in model.parameters():
            p.requires_grad = False
        for p in head_params + last_block_params:
            p.requires_grad = True
    else:
        raise ValueError(f"Unsupported train_scope: {train_scope}")
    return model


def _dataset_to_tensors(dataset, spec, split, max_samples=None, seed=42):
    total = dataset.count(split)
    indices = np.arange(total)
    if max_samples is not None and max_samples < total:
        rng = np.random.default_rng(seed)
        labels_all = np.asarray(dataset.labels(split))
        chosen = []
        classes = sorted(set(labels_all.tolist()))
        per_class = max(1, max_samples // len(classes))
        for cls in classes:
            cls_idx = np.flatnonzero(labels_all == cls)
            take = min(len(cls_idx), per_class)
            chosen.extend(rng.choice(cls_idx, take, replace=False).tolist())
        indices = np.array(sorted(chosen), dtype=int)

    xs, ys = [], []
    class_to_idx = {name: i for i, name in enumerate(spec.class_names)}
    for pos in indices:
        _, pil_img, label = dataset.item(split, int(pos))
        xs.append(preprocess(pil_img, spec))
        ys.append(class_to_idx[label])
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


def _train_and_evaluate(
    architecture,
    dataset,
    class_names,
    input_size,
    *,
    epochs=3,
    batch_size=32,
    lr=1e-3,
    seed=42,
    pretrained=False,
    train_scope="head_and_last_block",
    max_train=None,
    max_val=None,
    checkpoint_path,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    from medcnn.workbench import ModelSpec

    dummy_spec = ModelSpec(
        name=architecture,
        factory=architecture,
        checkpoint=Path(checkpoint_path),
        class_names=tuple(class_names),
        input_size=tuple(input_size),
        input_channels=3,
    )
    X_train, y_train = _dataset_to_tensors(dataset, dummy_spec, "train", max_samples=max_train, seed=seed)
    X_val, y_val = _dataset_to_tensors(dataset, dummy_spec, "val", max_samples=max_val, seed=seed + 1)
    X_test, y_test = _dataset_to_tensors(dataset, dummy_spec, "test", max_samples=None, seed=seed + 2)

    model = _build_trainable_model(
        architecture, len(class_names), pretrained=pretrained, train_scope=train_scope
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    best_val_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for _epoch in range(int(epochs)):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

        val_metrics = _evaluate_tensors(model, dummy_spec, X_val, y_val, batch_size=batch_size)
        score = val_metrics["roc_auc"] if val_metrics["roc_auc"] is not None else val_metrics["accuracy"]
        if score >= best_val_score:
            best_val_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    test_metrics = _evaluate_tensors(model, dummy_spec, X_test, y_test, batch_size=batch_size)
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, checkpoint_path)
    elapsed = time.perf_counter() - t0
    return {
        "train_seconds": round(elapsed, 2),
        "epochs": int(epochs),
        "train_scope": train_scope,
        "pretrained": bool(pretrained),
        "n_trainable_params": int(n_trainable),
        "n_total_params": int(n_total),
        "train_n": int(len(y_train)),
        "val_n": int(len(y_val)),
        "test_n": int(len(y_test)),
        "test_metrics": test_metrics,
    }


@torch.inference_mode()
def _evaluate_tensors(model, spec, X, y, batch_size=32):
    model.eval()
    probs_list = []
    for start in range(0, len(X), batch_size):
        out = model(X[start:start + batch_size])
        probs_list.append(probabilities(out, spec).detach().cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)
    y_np = y.numpy()
    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_np, preds))
    bal_acc = float(balanced_accuracy_score(y_np, preds))
    roc_auc = None
    try:
        if len(spec.class_names) == 2:
            roc_auc = float(roc_auc_score(y_np, probs[:, 1]))
        else:
            roc_auc = float(roc_auc_score(y_np, probs, multi_class="ovr", average="macro"))
    except ValueError:
        roc_auc = None
    return {
        "n": int(len(y_np)),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "roc_auc": roc_auc,
    }


def _make_synthetic_dataset(root_dir, ws, name, class_names, per_split_counts=(6, 3, 6), img_size=16):
    src = Path(root_dir) / f"{name}_src"
    rows = []
    idx = 0
    for s_idx, (split, count) in enumerate(zip(("train", "val", "test"), per_split_counts)):
        for c_idx, cls in enumerate(class_names):
            folder = src / split / cls
            folder.mkdir(parents=True, exist_ok=True)
            for k in range(count):
                r = (30 + c_idx * 70 + k * 9 + s_idx * 5) % 256
                g = (40 + s_idx * 65 + k * 13 + c_idx * 25) % 256
                b = (50 + c_idx * 45 + k * 17 + s_idx * 20) % 256
                rel = f"{split}/{cls}/img_{idx}.png"
                Image.new("RGB", (img_size, img_size), (r, g, b)).save(src / rel)
                rows.append({"image": rel, "label": cls, "split": split})
                idx += 1
    csv_path = Path(root_dir) / f"{name}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    manifest = import_dataset(
        name, "csv", csv_path, root=ws, image_root=src,
        image_column="image", label_column="label", split_column="split",
        split_mode="existing",
    )
    entry = json.loads(manifest.read_text(encoding="utf-8"))
    return DatasetHandle({
        "id": str(manifest.resolve()),
        "name": entry["name"],
        "classes": entry["classes"],
        "counts": entry["counts"],
        "ready": True,
        "managed": True,
        "path": manifest,
        "group_separated": entry["group_separated"],
    })


def _import_medmnist_multiclass(dataset_key, work_dir, ws, size=64, max_per_split=None, seed=42):
    import medmnist
    from medmnist import INFO

    if dataset_key not in INFO:
        raise ValueError(f"Unknown medmnist dataset: {dataset_key}")
    info = INFO[dataset_key]
    cls_obj = getattr(medmnist, info["python_class"])
    data_cache = Path(work_dir) / "medmnist_cache"
    data_cache.mkdir(parents=True, exist_ok=True)

    label_map = {int(k): f"c{int(k)}_{v.split(',')[0].strip().lower().replace(' ', '_')[:18]}"
                 for k, v in info["label"].items()}
    src = Path(work_dir) / f"{dataset_key}_imgs"
    rows = []
    seen_hashes = set()
    rng = np.random.default_rng(seed)

    for split in ("train", "val", "test"):
        ds_obj = cls_obj(split=split, download=True, root=str(data_cache), size=size)
        imgs = ds_obj.imgs
        labels = ds_obj.labels.reshape(-1).astype(int)
        indices = np.arange(len(labels))
        limit = max_per_split.get(split) if max_per_split else None
        if limit is not None and limit < len(indices):
            chosen = []
            classes = sorted(label_map.keys())
            per_cls = max(2, limit // len(classes))
            for c in classes:
                c_idx = np.flatnonzero(labels == c)
                take = min(len(c_idx), per_cls)
                if take > 0:
                    chosen.extend(rng.choice(c_idx, take, replace=False).tolist())
            indices = np.array(sorted(chosen), dtype=int)

        split_hashes = set()
        for idx in indices:
            arr = imgs[int(idx)]
            pil_img = Image.fromarray(arr).convert("RGB")
            digest = hash((pil_img.size, pil_img.tobytes()))
            # Skip exact pixel duplicates across splits so strict split-disjointness holds
            if digest in seen_hashes:
                continue
            split_hashes.add(digest)
            cls_name = label_map[int(labels[int(idx)])]
            rel = f"{split}/{cls_name}/{split}_{int(idx)}.png"
            out_p = src / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            pil_img.save(out_p)
            rows.append({"image": rel, "label": cls_name, "split": split})
        seen_hashes.update(split_hashes)

    csv_path = Path(work_dir) / f"{dataset_key}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    manifest = import_dataset(
        f"medmnist_{dataset_key}_{size}",
        "csv",
        csv_path,
        root=ws,
        image_root=src,
        image_column="image",
        label_column="label",
        split_column="split",
        split_mode="existing",
    )
    entry = json.loads(manifest.read_text(encoding="utf-8"))
    return DatasetHandle({
        "id": str(manifest.resolve()),
        "name": entry["name"],
        "classes": entry["classes"],
        "counts": entry["counts"],
        "ready": True,
        "managed": True,
        "path": manifest,
        "group_separated": entry["group_separated"],
    })


def _run_model_sweeps(
    model,
    spec,
    dataset,
    layer_name,
    target_class,
    ws,
    *,
    include_patching=False,
    sample_size=24,
    repeats=2,
    reference_size=32,
    bootstrap_draws=200,
    seed=42,
    stability_resamples=10,
):
    saved_dirs = []
    summaries = {}
    cache_dir = Path(ws) / "feature_cache"

    for method in ("zero", "training_mean", "resample"):
        raw, rep, cfg = run_experiment(
            model, spec, dataset, layer_name, target_class,
            kind="ablation", sample_size=sample_size, repeats=repeats, seed=seed,
            reference_size=reference_size, channel_count=2, method=method,
            bootstrap_draws=bootstrap_draws, cache_dir=cache_dir,
        )
        d = save_experiment(raw, rep, cfg, root=ws, spec=spec, dataset=dataset)
        saved_dirs.append(d)
        summaries[f"ablation_{method}"] = rep

    if include_patching:
        raw, rep, cfg = run_experiment(
            model, spec, dataset, layer_name, target_class,
            kind="patching", sample_size=max(4, sample_size), repeats=repeats, seed=seed,
            channels=[0, 1], bootstrap_draws=bootstrap_draws, cache_dir=cache_dir,
        )
        d = save_experiment(raw, rep, cfg, root=ws, spec=spec, dataset=dataset)
        saved_dirs.append(d)
        summaries["patching"] = rep

    raw, rep, cfg = run_experiment(
        model, spec, dataset, layer_name, target_class,
        kind="interaction", sample_size=sample_size, repeats=repeats, seed=seed,
        reference_size=reference_size, channel_count=4, method="resample",
        bootstrap_draws=bootstrap_draws, cache_dir=cache_dir,
    )
    d = save_experiment(raw, rep, cfg, root=ws, spec=spec, dataset=dataset)
    saved_dirs.append(d)
    summaries["interaction_resample"] = rep

    raw, rep, cfg = run_experiment(
        model, spec, dataset, layer_name, target_class,
        kind="concept", sample_size=sample_size, repeats=repeats, seed=seed,
        reference_size=reference_size, alpha=0.5, bootstrap_draws=bootstrap_draws,
        cache_dir=cache_dir, stability_resamples=stability_resamples,
    )
    d = save_experiment(raw, rep, cfg, root=ws, spec=spec, dataset=dataset)
    saved_dirs.append(d)
    summaries["concept"] = rep

    return saved_dirs, summaries


def run_pneumonia_suite(args, out_dir):
    ws = out_dir / "pneumonia_ws"
    ws.mkdir(parents=True, exist_ok=True)
    if args.smoke_test:
        _ensure_smoke_factory()
        dataset = _make_synthetic_dataset(
            out_dir / "smoke_data", ws, "smoke_binary", ("normal", "pneumonia"),
            per_split_counts=(6, 4, 6), img_size=16,
        )
        archs = ["benchmark_smoke_cnn"]
        input_size = (16, 16)
    else:
        dataset = DatasetHandle({
            "id": "builtin:pneumoniamnist",
            "name": "PneumoniaMNIST 64",
            "group_separated": False,
        })
        archs = list(args.architectures)
        input_size = (64, 64)

    all_saved = []
    backbone_records = []
    for arch in archs:
        reused = False
        existing_ckpt = REPO_ROOT / "medcnn_runs" / f"{arch}_full" / "model.pt"
        existing_metrics = REPO_ROOT / "medcnn_runs" / f"{arch}_full" / "test_metrics.json"
        if (
            not args.smoke_test
            and args.reuse_existing
            and arch in ("resnet18", "densenet121")
            and existing_ckpt.is_file()
        ):
            factory = f"medical_{arch}"
            spec_path = register_model(
                f"pneumonia_{arch}", factory, existing_ckpt,
                ("normal", "pneumonia"), input_size=input_size, input_channels=3,
                root=ws, copy_checkpoint=False,
            )
            spec = read_spec(spec_path)
            model = load_model(spec)
            test_m = json.loads(existing_metrics.read_text(encoding="utf-8")) if existing_metrics.is_file() else {}
            train_info = {
                "train_seconds": 0.0,
                "epochs": 0,
                "train_scope": "frozen_imagenet_linear_head (reused existing checkpoint)",
                "pretrained": True,
                "test_metrics": {
                    "n": test_m.get("n", 624),
                    "accuracy": test_m.get("accuracy"),
                    "balanced_accuracy": test_m.get("balanced_accuracy"),
                    "roc_auc": test_m.get("roc_auc"),
                },
            }
            reused = True
        else:
            ckpt_path = ws / "checkpoints" / f"pneumonia_{arch}.pt"
            train_info = _train_and_evaluate(
                arch, dataset, ("normal", "pneumonia"), input_size,
                epochs=1 if args.smoke_test else args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                pretrained=False if args.smoke_test else args.pretrained,
                train_scope="full" if args.smoke_test else args.train_scope,
                max_train=None if args.smoke_test else args.max_train,
                max_val=None if args.smoke_test else args.max_val,
                checkpoint_path=ckpt_path,
            )
            spec_path = register_model(
                f"pneumonia_{arch}", arch, ckpt_path,
                ("normal", "pneumonia"), input_size=input_size, input_channels=3,
                root=ws, copy_checkpoint=False,
            )
            spec = read_spec(spec_path)
            model = load_model(spec)

        layer_name = _select_final_editable_layer(
            model, spec, preferred=FINAL_LAYER_DEFAULTS.get(spec.factory)
        )
        t_sweep = time.perf_counter()
        saved_dirs, summaries = _run_model_sweeps(
            model, spec, dataset, layer_name, target_class=1, ws=ws,
            include_patching=False,
            sample_size=4 if args.smoke_test else args.sample_size,
            repeats=1 if args.smoke_test else args.repeats,
            reference_size=6 if args.smoke_test else args.reference_size,
            bootstrap_draws=100 if args.smoke_test else args.bootstrap_draws,
            seed=args.seed,
            stability_resamples=4 if args.smoke_test else 10,
        )
        sweep_sec = round(time.perf_counter() - t_sweep, 2)
        all_saved.extend(saved_dirs)
        backbone_records.append({
            "architecture": arch,
            "factory": spec.factory,
            "layer": layer_name,
            "reused_checkpoint": reused,
            "sweep_seconds": sweep_sec,
            **train_info,
            "sweep_summaries": summaries,
        })

    report_manifest = export_report_bundle(
        all_saved,
        out_dir / "pneumonia_report",
        title="MedCNN Inspector — PneumoniaMNIST 4-Backbone Interpretability Benchmark",
        formats=("md", "html"),
        figure_formats=("svg", "png"),
    )
    payload = {
        "suite": "pneumonia",
        "smoke_test": bool(args.smoke_test),
        "seed": int(args.seed),
        "backbones": backbone_records,
        "report_bundle": report_manifest,
    }
    save_json(out_dir / "pneumonia_benchmark_summary.json", payload)
    return payload


def run_multiclass_suite(args, out_dir):
    ws = out_dir / "multiclass_ws"
    ws.mkdir(parents=True, exist_ok=True)
    if args.smoke_test:
        _ensure_smoke_factory()
        class_names = ("cls_a", "cls_b", "cls_c")
        dataset = _make_synthetic_dataset(
            out_dir / "smoke_data", ws, "smoke_multiclass", class_names,
            per_split_counts=(4, 2, 4), img_size=16,
        )
        arch = "benchmark_smoke_cnn"
        input_size = (16, 16)
        ds_label = "synthetic_3class_smoke"
    else:
        dataset = _import_medmnist_multiclass(
            args.dataset,
            out_dir / "multiclass_raw",
            ws,
            size=64,
            max_per_split={"train": args.max_train, "val": args.max_val, "test": args.max_test}
            if (args.max_train or args.max_val or args.max_test) else None,
            seed=args.seed,
        )
        class_names = tuple(dataset.classes)
        arch = args.multiclass_arch
        input_size = (64, 64)
        ds_label = f"{args.dataset}_64"

    ckpt_path = ws / "checkpoints" / f"multiclass_{arch}.pt"
    train_info = _train_and_evaluate(
        arch, dataset, class_names, input_size,
        epochs=1 if args.smoke_test else args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        pretrained=False if args.smoke_test else args.pretrained,
        train_scope="full" if args.smoke_test else args.train_scope,
        max_train=None,
        max_val=None,
        checkpoint_path=ckpt_path,
    )
    spec_path = register_model(
        f"{ds_label}_{arch}", arch, ckpt_path,
        class_names, input_size=input_size, input_channels=3,
        root=ws, copy_checkpoint=False,
    )
    spec = read_spec(spec_path)
    model = load_model(spec)
    layer_name = _select_final_editable_layer(
        model, spec, preferred=FINAL_LAYER_DEFAULTS.get(spec.factory)
    )
    t_sweep = time.perf_counter()
    saved_dirs, summaries = _run_model_sweeps(
        model, spec, dataset, layer_name, target_class=1, ws=ws,
        include_patching=True,
        sample_size=4 if args.smoke_test else args.sample_size,
        repeats=1 if args.smoke_test else args.repeats,
        reference_size=6 if args.smoke_test else args.reference_size,
        bootstrap_draws=100 if args.smoke_test else args.bootstrap_draws,
        seed=args.seed,
        stability_resamples=4 if args.smoke_test else 10,
    )
    sweep_sec = round(time.perf_counter() - t_sweep, 2)

    report_manifest = export_report_bundle(
        saved_dirs,
        out_dir / "multiclass_report",
        title=f"MedCNN Inspector — Multiclass ({ds_label}) Interpretability Benchmark",
        formats=("md", "html"),
        figure_formats=("svg", "png"),
    )
    payload = {
        "suite": "multiclass",
        "dataset": ds_label,
        "num_classes": len(class_names),
        "split_counts": {s: dataset.count(s) for s in ("train", "val", "test")},
        "architecture": arch,
        "layer": layer_name,
        "smoke_test": bool(args.smoke_test),
        "seed": int(args.seed),
        "sweep_seconds": sweep_sec,
        **train_info,
        "sweep_summaries": summaries,
        "report_bundle": report_manifest,
    }
    save_json(out_dir / "multiclass_benchmark_summary.json", payload)
    return payload


def build_parser():
    parser = argparse.ArgumentParser(
        description="Reproducible multi-backbone and multiclass benchmark runner for MedCNN Inspector."
    )
    parser.add_argument(
        "--suite", choices=("pneumonia", "multiclass", "all"), default="all",
        help="Benchmark suite to run (default: all).",
    )
    parser.add_argument(
        "--architectures", nargs="+",
        default=["resnet18", "densenet121", "efficientnet_b0", "vgg16"],
        help="Backbones for the pneumonia suite.",
    )
    parser.add_argument(
        "--dataset", choices=("dermamnist", "bloodmnist", "organamnist"), default="dermamnist",
        help="MedMNIST multiclass dataset for --suite multiclass.",
    )
    parser.add_argument(
        "--multiclass-arch", default="resnet18",
        choices=("resnet18", "densenet121", "efficientnet_b0", "vgg16"),
        help="Backbone for the multiclass suite.",
    )
    parser.add_argument(
        "--out-dir", default="medcnn_runs/benchmarks_v030",
        help="Output directory for checkpoints, registries, and report bundles.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-size", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--reference-size", type=int, default=32)
    parser.add_argument("--bootstrap-draws", type=int, default=200)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument(
        "--train-scope", choices=("head", "head_and_last_block", "full"),
        default="head_and_last_block",
    )
    parser.add_argument("--pretrained", action="store_true", default=False)
    parser.add_argument("--no-reuse-existing", dest="reuse_existing", action="store_false", default=True)
    parser.add_argument(
        "--smoke-test", action="store_true", default=False,
        help="Run fast offline synthetic binary + multiclass smoke verification (<15s, zero network).",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    if args.smoke_test or args.suite in ("pneumonia", "all"):
        results["pneumonia"] = run_pneumonia_suite(args, out_dir)
    if args.smoke_test or args.suite in ("multiclass", "all"):
        results["multiclass"] = run_multiclass_suite(args, out_dir)
    print(json.dumps({
        k: {
            "report_md": v["report_bundle"]["report_md"],
            "report_html": v["report_bundle"]["report_html"],
            "comparison_csv": v["report_bundle"]["comparison_csv"],
            "n_runs": v["report_bundle"]["n_runs"],
        }
        for k, v in results.items()
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
