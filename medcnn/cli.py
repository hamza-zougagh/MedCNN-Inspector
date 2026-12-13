"""Headless CLI runner for MedCNN Inspector (`medcnn-run` / `python -m medcnn.cli`).

Executes the exact same model-loading, pair-validation, experiment, stability,
provenance, and FDR functions as the Streamlit workbench with zero duplicated
scientific logic.
"""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import pandas as pd
import torch

from .catalog import DatasetHandle, list_datasets, list_models, validate_pair
from .concepts import DEFAULT_C_GRID
from .general_experiments import (adjust_experiment_pvalues, run_experiment,
                                  run_ranking_stability, save_experiment,
                                  save_ranking_stability)
from .provenance import compare_provenance, config_fingerprint
from .reporting import export_report_bundle, resolve_sweep_runs
from .utils import save_json, workspace_path
from .workbench import (discover_layer_info, load_local_factories, load_model,
                        read_spec)


def _resolve_model_spec(cfg, base_dir, registry_root):
    if "model_spec" in cfg and cfg["model_spec"]:
        raw_path = Path(cfg["model_spec"])
        path = raw_path if raw_path.is_absolute() else (base_dir / raw_path)
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Model spec file not found: {path}")
        return read_spec(path)
    if "model_id" in cfg and cfg["model_id"]:
        target = str(cfg["model_id"])
        for entry in list_models(registry_root):
            if (entry["id"] == target or entry["name"] == target
                    or entry["path"].stem == target or str(entry["path"]) == target):
                if not entry["ready"]:
                    raise ValueError(f"Registered model {target!r} is not ready: {entry.get('error', 'missing checkpoint')}")
                return read_spec(entry["path"])
        raise FileNotFoundError(f"Registered model not found: {target!r}")
    raise ValueError("Config must provide either 'model_spec' or 'model_id'")


def _resolve_dataset(cfg, base_dir, registry_root):
    if "dataset" in cfg and cfg["dataset"]:
        raw = str(cfg["dataset"])
        if raw == "builtin:pneumoniamnist":
            return DatasetHandle({"id": "builtin:pneumoniamnist",
                                  "name": "PneumoniaMNIST 64",
                                  "group_separated": False})
        raw_path = Path(raw)
        path = raw_path if raw_path.is_absolute() else (base_dir / raw_path)
        path = path.resolve()
        if path.is_dir():
            path = path / "manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        return DatasetHandle({
            "id": str(path),
            "name": manifest["name"],
            "classes": manifest["classes"],
            "counts": manifest["counts"],
            "ready": True,
            "managed": True,
            "path": path,
            "group_separated": manifest.get("group_separated", False),
        })
    if "dataset_id" in cfg and cfg["dataset_id"]:
        target = str(cfg["dataset_id"])
        for entry in list_datasets(registry_root):
            if (entry["id"] == target or entry["name"] == target
                    or (entry["path"] is not None and entry["path"].parent.name == target)):
                if not entry["ready"]:
                    raise ValueError(f"Registered dataset {target!r} is not ready: {entry.get('error', 'missing files')}")
                return DatasetHandle(entry)
        raise FileNotFoundError(f"Registered dataset not found: {target!r}")
    raise ValueError("Config must provide either 'dataset' or 'dataset_id'")


def _resolve_target_class(target_value, spec):
    if isinstance(target_value, int) and not isinstance(target_value, bool):
        if not 0 <= target_value < len(spec.class_names):
            raise ValueError(f"target_class index {target_value} out of range for {spec.class_names}")
        return target_value
    if isinstance(target_value, str):
        if target_value not in spec.class_names:
            raise ValueError(f"target_class {target_value!r} not in model classes {list(spec.class_names)}")
        return spec.class_names.index(target_value)
    raise ValueError("target_class must be a class index or class name string")


def _load_json_config(path):
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("CLI config file must contain a JSON object")
    return config_path.parent, data


def _execute_single(cfg, model, spec, dataset, device, out_root):
    kind = str(cfg.get("kind", "ablation"))
    layer = cfg.get("layer")
    if not layer:
        raise ValueError("Config is missing required field 'layer'")
    target_class = _resolve_target_class(cfg.get("target_class", 0), spec)
    seed = int(cfg.get("seed", 42))
    cache_dir = cfg.get("cache_dir", "workbench_cache/features")
    if cache_dir == "workbench_cache/features":
        cache_dir = workspace_path("workbench_cache/features")

    if kind == "ranking_stability":
        draws_df, channel_df, exp_cfg = run_ranking_stability(
            model, spec, dataset, layer, target_class,
            k=int(cfg.get("k", 4)),
            draws=int(cfg.get("draws", 5)),
            seed=seed,
            reference_size=int(cfg.get("reference_size", 32)),
            cache_dir=cache_dir,
        )
        saved_dir = save_ranking_stability(
            draws_df, channel_df, exp_cfg,
            root=out_root, spec=spec, dataset=dataset, device=device,
        )
        summary = json.loads((saved_dir / "summary.json").read_text(encoding="utf-8"))
        return {
            "kind": "ranking_stability",
            "layer": layer,
            "target_class": spec.class_names[target_class],
            "config_fingerprint": config_fingerprint(exp_cfg),
            "saved_dir": str(saved_dir),
            "summary": summary,
        }

    if kind not in ("ablation", "patching", "concept", "interaction"):
        raise ValueError(
            f"Unknown experiment kind {kind!r}; choose ablation, patching, concept, interaction, or ranking_stability"
        )
    method = str(cfg.get("baseline_mode", cfg.get("method", "zero")))
    raw_channel_count = cfg.get("channel_count")
    channel_count = None if raw_channel_count is None else int(raw_channel_count)
    c_grid = tuple(cfg["c_grid"]) if cfg.get("c_grid") is not None else DEFAULT_C_GRID
    raw, report, exp_cfg = run_experiment(
        model, spec, dataset, layer, target_class,
        kind=kind,
        sample_size=int(cfg.get("sample_size", 8)),
        repeats=int(cfg.get("repeats", 2)),
        seed=seed,
        reference_size=int(cfg.get("reference_size", 32)),
        channel_count=channel_count,
        channels=cfg.get("channels"),
        pairs=cfg.get("pairs"),
        method=method,
        alpha=float(cfg.get("alpha", 0.5)),
        bootstrap_draws=int(cfg.get("bootstrap_draws", 500)),
        cache_dir=cache_dir,
        tune_c=bool(cfg.get("tune_c", False)),
        c_grid=c_grid,
        stability_resamples=int(cfg.get("stability_resamples", 10)),
    )
    saved_dir = save_experiment(
        raw, report, exp_cfg,
        root=out_root, spec=spec, dataset=dataset, device=device,
    )
    return {
        "kind": kind,
        "layer": layer,
        "target_class": spec.class_names[target_class],
        "baseline_mode": method,
        "config_fingerprint": config_fingerprint(exp_cfg),
        "saved_dir": str(saved_dir),
        "summary": report,
    }


def _cmd_experiment(args):
    load_local_factories()
    base_dir, cfg = _load_json_config(args.config)
    registry_root = (
        Path(cfg["registry_root"]) if cfg.get("registry_root")
        else workspace_path("workspace_registry")
    ).resolve()
    out_root = Path(args.out_dir).resolve() if args.out_dir else registry_root
    device = str(cfg.get("device", "cpu"))
    spec = _resolve_model_spec(cfg, base_dir, registry_root)
    model = load_model(spec, device=device)
    dataset = _resolve_dataset(cfg, base_dir, registry_root)
    validate_pair(spec, dataset, model)
    result = _execute_single(cfg, model, spec, dataset, device, out_root)
    print(json.dumps(result, indent=2))
    return 0


def _expand_sweep_runs(cfg):
    if "runs" in cfg:
        if not isinstance(cfg["runs"], list) or not cfg["runs"]:
            raise ValueError("Sweep 'runs' must be a non-empty list")
        expanded = []
        base = {k: v for k, v in cfg.items() if k != "runs"}
        for override in cfg["runs"]:
            if not isinstance(override, dict):
                raise ValueError("Each entry in sweep 'runs' must be a JSON object")
            merged = dict(base)
            merged.update(override)
            expanded.append(merged)
        return expanded

    layers = cfg.get("layers") or ([cfg["layer"]] if cfg.get("layer") else None)
    if not layers:
        raise ValueError("Sweep config needs 'runs' or 'layers'")
    methods = cfg.get("baseline_modes") or cfg.get("methods") or [cfg.get("baseline_mode", cfg.get("method", "zero"))]
    channels_list = cfg.get("channels_list") or [cfg.get("channels")]
    channel_counts = cfg.get("channel_counts") or [cfg.get("channel_count")]

    expanded = []
    for layer, method, channels, ch_count in product(layers, methods, channels_list, channel_counts):
        item = dict(cfg)
        item["layer"] = layer
        item["baseline_mode"] = method
        item["method"] = method
        if channels is not None:
            item["channels"] = channels
        if ch_count is not None:
            item["channel_count"] = ch_count
        expanded.append(item)
    return expanded


def _cmd_sweep(args):
    load_local_factories()
    base_dir, cfg = _load_json_config(args.config)
    registry_root = (
        Path(cfg["registry_root"]) if cfg.get("registry_root")
        else workspace_path("workspace_registry")
    ).resolve()
    out_root = Path(args.out_dir).resolve() if args.out_dir else registry_root
    device = str(cfg.get("device", "cpu"))
    spec = _resolve_model_spec(cfg, base_dir, registry_root)
    model = load_model(spec, device=device)
    dataset = _resolve_dataset(cfg, base_dir, registry_root)
    validate_pair(spec, dataset, model)

    run_specs = _expand_sweep_runs(cfg)
    raw_results = []
    for run_cfg in run_specs:
        raw_results.append(_execute_single(run_cfg, model, spec, dataset, device, out_root))

    summary_rows = []
    for item in raw_results:
        summary = item["summary"]
        row = {
            "kind": item["kind"],
            "layer": item["layer"],
            "target_class": item["target_class"],
            "baseline_mode": item.get("baseline_mode"),
            "config_fingerprint": item["config_fingerprint"],
            "saved_dir": item["saved_dir"],
            "mean_effect": summary.get("mean_effect"),
            "mean_paired_control_difference": summary.get("mean_paired_control_difference"),
            "effect_cohens_dz": summary.get("effect_cohens_dz"),
            "paired_control_cohens_dz": summary.get("paired_control_cohens_dz"),
            "paired_control_p_value": summary.get("paired_control_p_value"),
            "mean_logit_effect": summary.get("mean_logit_effect"),
            "mean_paired_logit_control_difference": summary.get("mean_paired_logit_control_difference"),
            "logit_control_p_value": summary.get("logit_control_p_value"),
            "bootstrap_unit": summary.get("bootstrap_unit"),
            "n_units": summary.get("n_units"),
            "unique_test_images": summary.get("unique_test_images"),
        }
        summary_rows.append(row)

    adjusted_rows = adjust_experiment_pvalues(
        summary_rows, p_key="paired_control_p_value", q_key="fdr_q_value"
    )
    sweep_fp = config_fingerprint(cfg)
    sweep_dir = out_root / "sweeps" / sweep_fp
    sweep_dir.mkdir(parents=True, exist_ok=True)
    sweep_payload = {
        "sweep_fingerprint": sweep_fp,
        "n_runs": len(adjusted_rows),
        "fdr_method": "benjamini_hochberg",
        "runs": adjusted_rows,
    }
    save_json(sweep_dir / "sweep_summary.json", sweep_payload)
    pd.DataFrame(adjusted_rows).to_csv(sweep_dir / "sweep_summary.csv", index=False)
    print(json.dumps({"sweep_dir": str(sweep_dir), **sweep_payload}, indent=2))
    return 0


def _cmd_compare(args):
    report = compare_provenance(args.run_dir_a, args.run_dir_b)
    print(json.dumps(report, indent=2))
    return 0


def _cmd_report(args):
    if bool(args.runs) == bool(args.sweep_dir):
        raise ValueError("Provide either --runs <dir...> OR --sweep-dir <dir> (mutually exclusive)")
    run_dirs = resolve_sweep_runs(args.sweep_dir) if args.sweep_dir else list(args.runs)
    if args.out_dir:
        out_dir = Path(args.out_dir).resolve()
    else:
        tag = config_fingerprint({"runs": [str(Path(p).resolve()) for p in run_dirs]})
        out_dir = (workspace_path("workspace_registry") / "reports" / tag).resolve()
    manifest = export_report_bundle(
        run_dirs,
        out_dir,
        title=args.title,
        formats=tuple(args.formats),
        figure_formats=tuple(args.figure_formats),
    )
    print(json.dumps(manifest, indent=2))
    return 0


def _detect_config_mode(cfg):
    if any(k in cfg for k in ("runs", "layers", "baseline_modes", "methods", "channels_list", "channel_counts")):
        return "sweep"
    return "experiment"


def _int_bound(cfg, key, default, minimum, maximum=None, prefix=""):
    raw = cfg.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(f"{prefix}'{key}' must be an integer, got boolean")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{prefix}'{key}' must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{prefix}'{key}' must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{prefix}'{key}' must be <= {maximum}, got {value}")
    return value


def _validate_run_entry(run_cfg, spec, dataset, layer_info, prefix=""):
    errors = []
    warnings = []
    kind = str(run_cfg.get("kind", "ablation"))
    valid_kinds = ("ablation", "patching", "concept", "interaction", "ranking_stability")
    if kind not in valid_kinds:
        errors.append(
            f"{prefix}Unknown experiment kind {kind!r}; choose one of {', '.join(valid_kinds)}"
        )
        return errors, warnings

    layer = run_cfg.get("layer")
    if not layer:
        errors.append(f"{prefix}Missing required field 'layer'")
        width = None
    elif layer not in layer_info:
        available = ", ".join(list(layer_info)[:8])
        suffix = "..." if len(layer_info) > 8 else ""
        errors.append(
            f"{prefix}Layer {layer!r} is not a valid 4D spatial feature-map layer "
            f"(available: {available}{suffix})"
        )
        width = None
    else:
        info = layer_info[layer]
        width = int(info["shape"][1])
        if kind != "ranking_stability" and not info["editable"]:
            errors.append(
                f"{prefix}Layer {layer!r} is invoked {info['calls']} times per forward pass "
                "and cannot be edited"
            )
        elif kind == "ranking_stability" and not info["editable"]:
            warnings.append(
                f"{prefix}Layer {layer!r} is invoked {info['calls']} times per forward pass; "
                "read-only ranking stability uses the last invocation."
            )

    target_index = None
    try:
        target_index = _resolve_target_class(run_cfg.get("target_class", 0), spec)
    except ValueError as exc:
        errors.append(f"{prefix}{exc}")

    if "baseline_mode" in run_cfg or "method" in run_cfg or kind in ("ablation", "interaction"):
        method = str(run_cfg.get("baseline_mode", run_cfg.get("method", "zero")))
        if method not in ("zero", "training_mean", "resample"):
            errors.append(
                f"{prefix}Invalid baseline_mode/method {method!r}; "
                "choose 'zero', 'training_mean', or 'resample'"
            )

    def _split_class_counts(split_name):
        labels = dataset.labels(split_name)
        target_name = spec.class_names[target_index]
        pos = sum(1 for lbl in labels if lbl == target_name)
        neg = len(labels) - pos
        return pos, neg

    if kind == "ranking_stability":
        try:
            k = _int_bound(run_cfg, "k", 4, 1, width, prefix=prefix)
            if width is not None and k > width:
                errors.append(f"{prefix}'k' ({k}) exceeds layer channel width ({width})")
        except ValueError as exc:
            errors.append(str(exc))
        for key, default, lo, hi in (("draws", 5, 1, 20), ("reference_size", 32, 4, 256)):
            try:
                _int_bound(run_cfg, key, default, lo, hi, prefix=prefix)
            except ValueError as exc:
                errors.append(str(exc))
        if target_index is not None:
            pos, neg = _split_class_counts("train")
            if pos < 2 or neg < 2:
                errors.append(
                    f"{prefix}Training split needs at least 2 target-class and 2 other-class "
                    f"images for ranking_stability (found {pos} target, {neg} other)"
                )
        return errors, warnings

    min_samples = 4 if kind == "patching" else 2
    try:
        sample_size = _int_bound(run_cfg, "sample_size", 8, min_samples, prefix=prefix)
        test_count = dataset.count("test")
        if sample_size > test_count:
            errors.append(
                f"{prefix}'sample_size' ({sample_size}) exceeds available test split size ({test_count})"
            )
    except ValueError as exc:
        errors.append(str(exc))

    for key, default, lo, hi in (("repeats", 2, 1, 20), ("bootstrap_draws", 500, 100, None)):
        try:
            _int_bound(run_cfg, key, default, lo, hi, prefix=prefix)
        except ValueError as exc:
            errors.append(str(exc))

    if kind in ("ablation", "concept", "interaction"):
        try:
            _int_bound(run_cfg, "reference_size", 32, 4, 256, prefix=prefix)
        except ValueError as exc:
            errors.append(str(exc))

    if kind == "interaction":
        method = str(run_cfg.get("baseline_mode", run_cfg.get("method", "zero")))
        pairs = run_cfg.get("pairs")
        channels = run_cfg.get("channels")
        if width is not None and width < 2:
            errors.append(
                f"{prefix}Layer {layer!r} has {width} channel(s); interaction requires at least 2 channels"
            )
        elif pairs is not None:
            if not isinstance(pairs, list) or not 1 <= len(pairs) <= 28:
                errors.append(f"{prefix}'pairs' must be a list of 1–28 [channel_a, channel_b] pairs")
            elif width is not None:
                for entry in pairs:
                    if (
                        not isinstance(entry, (list, tuple))
                        or len(entry) != 2
                        or any(isinstance(v, bool) or not isinstance(v, int) for v in entry)
                        or entry[0] == entry[1]
                        or not (0 <= entry[0] < width and 0 <= entry[1] < width)
                    ):
                        errors.append(
                            f"{prefix}Invalid pair {entry!r} for layer width {width}"
                        )
                        break
        elif channels is not None:
            if not isinstance(channels, list) or not 2 <= len(channels) <= 8:
                errors.append(f"{prefix}'channels' must contain 2–8 channel indices for interaction")
            elif width is not None:
                bad = [
                    c for c in channels
                    if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c < width
                ]
                if bad or len(set(channels)) < 2:
                    errors.append(
                        f"{prefix}Invalid channel list {channels!r} for layer width {width}"
                    )
        elif width is not None:
            try:
                _int_bound(
                    run_cfg, "channel_count", min(4, width), 2, min(8, width), prefix=prefix
                )
            except ValueError as exc:
                errors.append(str(exc))
        needs_train = method in ("training_mean", "resample") or (
            pairs is None and channels is None
        )
        if needs_train and target_index is not None:
            pos, neg = _split_class_counts("train")
            if pos < 2 or neg < 2:
                errors.append(
                    f"{prefix}Training split needs at least 2 target-class and 2 other-class "
                    f"images for interaction (found {pos} target, {neg} other)"
                )
    elif kind == "ablation":
        if width is not None:
            if width < 2:
                errors.append(
                    f"{prefix}Layer {layer!r} has {width} channel(s); ablation requires at least 2 "
                    "for a matched random-channel control"
                )
            else:
                try:
                    _int_bound(run_cfg, "channel_count", 1, 1, width - 1, prefix=prefix)
                except ValueError as exc:
                    errors.append(str(exc))
        if target_index is not None:
            pos, neg = _split_class_counts("train")
            if pos < 2 or neg < 2:
                errors.append(
                    f"{prefix}Training split needs at least 2 target-class and 2 other-class "
                    f"images for ablation (found {pos} target, {neg} other)"
                )
    elif kind == "patching":
        channels = run_cfg.get("channels")
        if channels is not None:
            if not isinstance(channels, list) or not channels:
                errors.append(f"{prefix}'channels' must be a non-empty list of channel indices")
            elif len(channels) > 16:
                errors.append(f"{prefix}'channels' supports at most 16 channels, got {len(channels)}")
            elif width is not None:
                bad = [c for c in channels if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c < width]
                if bad:
                    errors.append(f"{prefix}Invalid channel indices {bad} for layer width {width}")
        if target_index is not None:
            test_labels = dataset.labels("test")
            target_name = spec.class_names[target_index]
            counts = {}
            for lbl in test_labels:
                counts[lbl] = counts.get(lbl, 0) + 1
            pos = counts.get(target_name, 0)
            has_other_pair = any(cnt >= 2 for cls, cnt in counts.items() if cls != target_name)
            if pos < 2 or not has_other_pair:
                errors.append(
                    f"{prefix}Test split needs at least 2 target-class images and at least 2 "
                    f"images in another single class for patching (counts: {counts})"
                )
    elif kind == "concept":
        raw_alpha = run_cfg.get("alpha", 0.5)
        try:
            if isinstance(raw_alpha, bool) or float(raw_alpha) <= 0:
                raise ValueError()
        except (TypeError, ValueError):
            errors.append(f"{prefix}'alpha' must be a positive number, got {raw_alpha!r}")
        if "tune_c" in run_cfg and not isinstance(run_cfg["tune_c"], bool):
            errors.append(f"{prefix}'tune_c' must be a boolean, got {run_cfg['tune_c']!r}")
        if "c_grid" in run_cfg and run_cfg["c_grid"] is not None:
            grid = run_cfg["c_grid"]
            if (
                not isinstance(grid, list)
                or not grid
                or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) <= 0
                    for v in grid
                )
            ):
                errors.append(f"{prefix}'c_grid' must be a non-empty list of positive numbers")
        if "stability_resamples" in run_cfg:
            try:
                _int_bound(run_cfg, "stability_resamples", 10, 0, 100, prefix=prefix)
            except ValueError as exc:
                errors.append(str(exc))
        if target_index is not None:
            pos_tr, neg_tr = _split_class_counts("train")
            if pos_tr < 2 or neg_tr < 2:
                errors.append(
                    f"{prefix}Training split needs at least 2 target-class and 2 other-class "
                    f"images for concept fitting (found {pos_tr} target, {neg_tr} other)"
                )
            pos_va, neg_va = _split_class_counts("val")
            if pos_va < 1 or neg_va < 1:
                errors.append(
                    f"{prefix}Validation split needs at least 1 target-class and 1 other-class "
                    f"image for concept evaluation (found {pos_va} target, {neg_va} other)"
                )

    return errors, warnings


def _cmd_validate(args):
    load_local_factories()
    checks = []
    warnings = []
    errors = []
    mode = "experiment"
    runs_checked = 0

    def _emit():
        payload = {
            "valid": len(errors) == 0,
            "mode": mode,
            "runs_checked": runs_checked,
            "checks": checks,
            "warnings": warnings,
            "errors": errors,
        }
        print(json.dumps(payload, indent=2))
        return 0 if not errors else 2

    try:
        base_dir, cfg = _load_json_config(args.config)
        mode = _detect_config_mode(cfg)
        checks.append({"name": "config_json", "status": "ok"})
    except Exception as exc:
        checks.append({"name": "config_json", "status": "error"})
        errors.append(str(exc))
        return _emit()

    registry_root = (
        Path(cfg["registry_root"]) if cfg.get("registry_root")
        else workspace_path("workspace_registry")
    ).resolve()
    device = str(cfg.get("device", "cpu"))

    spec = None
    model = None
    try:
        spec = _resolve_model_spec(cfg, base_dir, registry_root)
        if not spec.checkpoint.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {spec.checkpoint}")
        model = load_model(spec, device=device)
        checks.append({
            "name": "model_load",
            "status": "ok",
            "model": spec.name,
            "factory": spec.factory,
        })
    except Exception as exc:
        checks.append({"name": "model_load", "status": "error"})
        errors.append(f"Model check failed: {exc}")

    dataset = None
    try:
        dataset = _resolve_dataset(cfg, base_dir, registry_root)
        if dataset.kind == "imported":
            ds_root = dataset.entry["path"].parent
            missing = [
                str(p) for p in dataset.frame.image_path
                if not (ds_root / p).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Dataset {dataset.entry['name']!r} is missing {len(missing)} source image(s), "
                    f"e.g. {missing[0]}"
                )
            if "content_sha256" in dataset.frame:
                overlap = dataset.frame.groupby("content_sha256")["split"].nunique()
                shared = int((overlap > 1).sum())
                if shared:
                    warnings.append(
                        f"Dataset contains {shared} identical image content hash(es) across multiple splits."
                    )
        checks.append({
            "name": "dataset_integrity",
            "status": "ok",
            "dataset": dataset.entry["name"],
            "counts": {s: dataset.count(s) for s in ("train", "val", "test")},
        })
    except Exception as exc:
        checks.append({"name": "dataset_integrity", "status": "error"})
        errors.append(f"Dataset check failed: {exc}")

    if spec is not None and model is not None and dataset is not None:
        try:
            pair_warnings = validate_pair(spec, dataset, model) or []
            warnings.extend(pair_warnings)
            checks.append({"name": "pair_compatibility", "status": "ok"})
        except Exception as exc:
            checks.append({"name": "pair_compatibility", "status": "error"})
            errors.append(f"Model-dataset pair check failed: {exc}")

    layer_info = None
    if spec is not None and model is not None:
        try:
            sample = torch.zeros((1, spec.input_channels, *spec.input_size))
            layer_info = discover_layer_info(model, sample)
            if not layer_info:
                raise ValueError("Model exposes zero 4D (N, C, H, W) feature-map layers")
            checks.append({
                "name": "layer_discovery",
                "status": "ok",
                "layers_found": len(layer_info),
            })
        except Exception as exc:
            checks.append({"name": "layer_discovery", "status": "error"})
            errors.append(f"Layer discovery failed: {exc}")

    if spec is not None and dataset is not None and layer_info is not None:
        try:
            run_specs = _expand_sweep_runs(cfg) if mode == "sweep" else [cfg]
        except Exception as exc:
            checks.append({"name": "run_specs", "status": "error"})
            errors.append(str(exc))
            return _emit()

        runs_checked = len(run_specs)
        run_errors = []
        for idx, run_cfg in enumerate(run_specs):
            prefix = f"run[{idx}]: " if mode == "sweep" else ""
            r_err, r_warn = _validate_run_entry(run_cfg, spec, dataset, layer_info, prefix=prefix)
            run_errors.extend(r_err)
            warnings.extend(r_warn)
        if run_errors:
            checks.append({"name": "run_specs", "status": "error", "runs_checked": runs_checked})
            errors.extend(run_errors)
        else:
            checks.append({"name": "run_specs", "status": "ok", "runs_checked": runs_checked})

    return _emit()


def build_parser():
    parser = argparse.ArgumentParser(
        prog="medcnn-run",
        description="Headless CLI runner for MedCNN Inspector experiments, sweeps, and provenance diffs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    exp_p = sub.add_parser("experiment", help="Run a single dataset experiment from a JSON config.")
    exp_p.add_argument("--config", required=True, help="Path to experiment JSON config.")
    exp_p.add_argument("--out-dir", help="Output registry root for saved experiment archive.")
    exp_p.set_defaults(func=_cmd_experiment)

    sweep_p = sub.add_parser("sweep", help="Run a batch sweep with Benjamini-Hochberg FDR adjustment.")
    sweep_p.add_argument("--config", required=True, help="Path to sweep JSON config.")
    sweep_p.add_argument("--out-dir", help="Output registry root for saved archives and sweep summary.")
    sweep_p.set_defaults(func=_cmd_sweep)

    cmp_p = sub.add_parser("compare", help="Compare provenance and specs between two saved runs.")
    cmp_p.add_argument("run_dir_a", help="Path to first saved experiment directory.")
    cmp_p.add_argument("run_dir_b", help="Path to second saved experiment directory.")
    cmp_p.set_defaults(func=_cmd_compare)

    val_p = sub.add_parser(
        "validate",
        help="Dry-run pre-flight check for an experiment or sweep JSON config without writing archives.",
    )
    val_p.add_argument("--config", required=True, help="Path to experiment or sweep JSON config.")
    val_p.set_defaults(func=_cmd_validate)

    rep_p = sub.add_parser(
        "report",
        help="Generate read-only comparison tables, vector figures, and Markdown/HTML reports from saved archives.",
    )
    rep_p.add_argument("--runs", nargs="+", help="One or more saved experiment archive directories.")
    rep_p.add_argument("--sweep-dir", help="Sweep output directory containing sweep_summary.json/csv.")
    rep_p.add_argument("--out-dir", help="Output directory for generated report bundle.")
    rep_p.add_argument("--title", help="Optional title for generated reports.")
    rep_p.add_argument(
        "--formats", nargs="+", default=["md", "html"], choices=("md", "html"),
        help="Report document formats to generate (default: md html).",
    )
    rep_p.add_argument(
        "--figure-formats", nargs="+", default=["svg", "png"], choices=("svg", "png", "pdf"),
        help="Figure formats to export (default: svg png).",
    )
    rep_p.set_defaults(func=_cmd_report)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, json.JSONDecodeError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
