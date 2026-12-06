"""Structured provenance manifests and cross-run comparison for saved experiments.

Runtime provenance (timestamps, git commit, environment versions, device) is
stored in a sibling `provenance.json` so deterministic config fingerprinting in
`config.json` is never perturbed by runtime metadata.
"""

from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess


PROVENANCE_SCHEMA_VERSION = "2.0"
_ENV_PACKAGES = (
    "torch",
    "torchvision",
    "numpy",
    "pandas",
    "scikit-learn",
    "matplotlib",
    "pillow",
)
_SPEC_COMPARE_KEYS = (
    "model",
    "factory",
    "checkpoint_sha256",
    "dataset",
    "layer",
    "target_class",
    "kind",
    "study",
    "method",
    "baseline_mode",
    "seed",
    "sample_size",
    "repeats",
    "reference_size",
    "requested_reference_size",
    "channels",
    "channel_count",
    "alpha",
    "k",
    "draws",
    "bootstrap_draws",
    "preprocessing",
    "selected_content_sha256",
)


def config_fingerprint(configuration):
    """Deterministic 16-char SHA-256 fingerprint derived strictly from experiment config."""
    return sha256(json.dumps(configuration, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _package_version():
    try:
        return importlib.metadata.version("medcnn-inspector")
    except importlib.metadata.PackageNotFoundError:
        from . import __version__
        return __version__


def _git_commit(cwd=None):
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd or Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if completed.returncode == 0:
            value = completed.stdout.strip()
            if value:
                return value
    except Exception:
        pass
    return None


def _environment_versions():
    versions = {"python": platform.python_version()}
    for name in _ENV_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_provenance(configuration, spec=None, dataset=None, device="cpu",
                     timestamp_utc=None):
    """Build a JSON-serializable v2.0 provenance manifest for a saved run."""
    ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    selected_hashes = configuration.get("selected_content_sha256")
    preprocessing = configuration.get("preprocessing") or {}
    split_counts = None
    if dataset is not None and hasattr(dataset, "count"):
        try:
            split_counts = {split: int(dataset.count(split)) for split in ("train", "val", "test")}
        except Exception:
            split_counts = None
    entry = getattr(dataset, "entry", {}) if dataset is not None else {}
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "package_version": _package_version(),
        "timestamp_utc": ts,
        "git_commit": _git_commit(),
        "device": str(device or "cpu"),
        "environment": _environment_versions(),
        "model": {
            "name": spec.name if spec is not None else configuration.get("model"),
            "factory": spec.factory if spec is not None else configuration.get("factory"),
            "checkpoint_sha256": configuration.get("checkpoint_sha256"),
            "input_size": (list(spec.input_size) if spec is not None
                           else preprocessing.get("input_size")),
            "num_classes": len(spec.class_names) if spec is not None else None,
        },
        "dataset": {
            "dataset_id": entry.get("id") if entry else configuration.get("dataset"),
            "name": entry.get("name") if entry else None,
            "source_type": getattr(dataset, "kind", None) if dataset is not None else None,
            "split_counts": split_counts,
            "group_separated": bool(entry.get("group_separated", False)) if entry else None,
            "selected_content_sha256_count": (
                len(selected_hashes) if isinstance(selected_hashes, dict) else 0
            ),
            "selected_content_sha256": selected_hashes if isinstance(selected_hashes, dict) else None,
        },
        "experiment": {
            "kind": configuration.get("kind") or configuration.get("study"),
            "layer": configuration.get("layer"),
            "target_class": configuration.get("target_class"),
            "baseline_mode": configuration.get("baseline_mode", configuration.get("method")),
            "seed": configuration.get("seed"),
            "config_fingerprint": config_fingerprint(configuration),
        },
    }


def _load_run_metadata(run):
    if isinstance(run, dict):
        config = run.get("config", {})
        provenance = run.get("provenance")
        label = str(run.get("path") or run.get("run_dir") or "<memory>")
        return label, config, provenance
    path = Path(run).resolve()
    config_path = path / "config.json"
    if not path.is_dir() or not config_path.is_file():
        raise FileNotFoundError(f"Saved experiment config not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid config.json in {path}")
    prov_path = path / "provenance.json"
    provenance = None
    if prov_path.is_file():
        provenance = json.loads(prov_path.read_text(encoding="utf-8"))
        if not isinstance(provenance, dict):
            raise ValueError(f"Invalid provenance.json in {path}")
    return str(path), config, provenance


def _normalize(value):
    return json.loads(json.dumps(value, sort_keys=True))


def compare_provenance(run_a, run_b):
    """Compare two saved runs, separating material spec diffs from environment diffs."""
    label_a, cfg_a, prov_a = _load_run_metadata(run_a)
    label_b, cfg_b, prov_b = _load_run_metadata(run_b)

    spec_differences = {}
    for key in _SPEC_COMPARE_KEYS:
        if key in cfg_a or key in cfg_b:
            va = _normalize(cfg_a.get(key))
            vb = _normalize(cfg_b.get(key))
            if va != vb:
                spec_differences[key] = {"a": va, "b": vb}

    fp_a = config_fingerprint(cfg_a)
    fp_b = config_fingerprint(cfg_b)
    if fp_a != fp_b and not spec_differences:
        spec_differences["config_fingerprint"] = {"a": fp_a, "b": fp_b}

    env_differences = {}
    if prov_a is not None or prov_b is not None:
        pa = prov_a or {}
        pb = prov_b or {}
        for key in ("schema_version", "package_version", "device", "git_commit"):
            if pa.get(key) != pb.get(key):
                env_differences[key] = {"a": pa.get(key), "b": pb.get(key)}
        env_a = pa.get("environment") or {}
        env_b = pb.get("environment") or {}
        for pkg in sorted(set(env_a) | set(env_b)):
            if env_a.get(pkg) != env_b.get(pkg):
                env_differences[f"environment.{pkg}"] = {"a": env_a.get(pkg), "b": env_b.get(pkg)}

    return {
        "run_a": label_a,
        "run_b": label_b,
        "identical_spec": len(spec_differences) == 0,
        "config_fingerprint_a": fp_a,
        "config_fingerprint_b": fp_b,
        "spec_differences": spec_differences,
        "environment_differences": env_differences,
    }
