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

from .catalog import DatasetHandle, list_datasets, list_models, validate_pair
from .general_experiments import (adjust_experiment_pvalues, run_experiment,
                                  run_ranking_stability, save_experiment,
                                  save_ranking_stability)
from .provenance import compare_provenance, config_fingerprint
from .utils import save_json, workspace_path
from .workbench import load_local_factories, load_model, read_spec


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

    if kind not in ("ablation", "patching", "concept"):
        raise ValueError(
            f"Unknown experiment kind {kind!r}; choose ablation, patching, concept, or ranking_stability"
        )
    method = str(cfg.get("baseline_mode", cfg.get("method", "zero")))
    raw, report, exp_cfg = run_experiment(
        model, spec, dataset, layer, target_class,
        kind=kind,
        sample_size=int(cfg.get("sample_size", 8)),
        repeats=int(cfg.get("repeats", 2)),
        seed=seed,
        reference_size=int(cfg.get("reference_size", 32)),
        channel_count=int(cfg.get("channel_count", 1)),
        channels=cfg.get("channels"),
        method=method,
        alpha=float(cfg.get("alpha", 0.5)),
        bootstrap_draws=int(cfg.get("bootstrap_draws", 500)),
        cache_dir=cache_dir,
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
    channel_counts = cfg.get("channel_counts") or [cfg.get("channel_count", 1)]

    expanded = []
    for layer, method, channels, ch_count in product(layers, methods, channels_list, channel_counts):
        item = dict(cfg)
        item["layer"] = layer
        item["baseline_mode"] = method
        item["method"] = method
        if channels is not None:
            item["channels"] = channels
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
