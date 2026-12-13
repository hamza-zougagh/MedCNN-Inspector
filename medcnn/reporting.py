"""Read-only multi-run comparison, vector figure export, and self-contained report generator.

Operates strictly on saved experiment archives (``config.json``, ``summary.json``,
``provenance.json``, ``pair_summary.csv``, ``sweep_summary.json``) without loading
PyTorch models or running inference.
"""

import html
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .general_experiments import load_saved_experiment
from .provenance import compare_provenance, config_fingerprint
from .stats import benjamini_hochberg
from .utils import save_json

METHODOLOGICAL_DISCLAIMER = (
    "MedCNN Inspector is a research workbench only. It is not clinically validated and is "
    "not intended for medical diagnosis or clinical decision-making. Observational activation "
    "associations, linear probe decodability, and internal intervention sensitivities can be "
    "out of distribution and do not establish biological or clinical disease mechanisms."
)


def _atomic_write_bytes(path, data):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def _safe_float(value):
    if value is None or isinstance(value, bool):
        return np.nan
    try:
        out = float(value)
        return out if np.isfinite(out) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _safe_int(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
        return int(f) if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _run_label(config, kind, run_dir):
    model = str(config.get("model", "unknown"))
    layer = str(config.get("layer", "unknown"))
    baseline = config.get("baseline_mode", config.get("method"))
    parts = [model, str(kind), layer]
    if baseline and kind in ("ablation", "interaction"):
        parts.append(str(baseline))
    return f"{' | '.join(parts)} ({run_dir[:8]})"


def resolve_sweep_runs(sweep_dir):
    """Resolve ordered saved experiment archive paths from a `medcnn-run sweep` directory."""
    root = Path(sweep_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Sweep directory not found: {root}")
    json_path = root / "sweep_summary.json"
    csv_path = root / "sweep_summary.csv"
    raw_paths = []
    if json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        runs = payload.get("runs") if isinstance(payload, dict) else None
        if not isinstance(runs, list) or not runs:
            raise ValueError(f"No runs listed in {json_path}")
        raw_paths = [str(entry.get("saved_dir", "")).strip() for entry in runs]
    elif csv_path.is_file():
        frame = pd.read_csv(csv_path)
        if "saved_dir" not in frame.columns or frame.empty:
            raise ValueError(f"No saved_dir entries found in {csv_path}")
        raw_paths = [str(v).strip() for v in frame["saved_dir"].tolist()]
    else:
        raise FileNotFoundError(
            f"Neither sweep_summary.json nor sweep_summary.csv found in {root}"
        )

    resolved = []
    for raw in raw_paths:
        if not raw:
            raise ValueError("Sweep summary contains an empty saved_dir entry")
        candidate = Path(raw)
        if candidate.is_dir():
            resolved.append(candidate.resolve())
            continue
        rel_candidate = (root / raw).resolve()
        if rel_candidate.is_dir():
            resolved.append(rel_candidate)
            continue
        exp_candidate = (root.parent.parent / "experiments" / Path(raw).name).resolve()
        if exp_candidate.is_dir():
            resolved.append(exp_candidate)
            continue
        raise FileNotFoundError(f"Saved run directory from sweep not found: {raw}")
    return resolved


def build_comparison(run_dirs):
    """Load saved experiment archives and return normalized comparison table + provenance audit."""
    dirs = [Path(p).resolve() for p in run_dirs]
    if not dirs:
        raise ValueError("Provide at least one saved experiment directory")

    loaded_runs = [load_saved_experiment(path) for path in dirs]
    rows = []
    for loaded in loaded_runs:
        cfg = loaded["config"]
        summary = loaded["summary"]
        prov = loaded.get("provenance")
        kind = str(loaded.get("kind", cfg.get("kind", "unknown")))
        baseline = cfg.get("baseline_mode", cfg.get("method"))
        if kind == "ranking_stability":
            baseline = None
        rows.append({
            "run_id": loaded["run_dir"],
            "label": _run_label(cfg, kind, loaded["run_dir"]),
            "model_name": str(cfg.get("model", "unknown")),
            "factory": str(cfg.get("factory", "")),
            "dataset_id": str(cfg.get("dataset", "unknown")),
            "kind": kind,
            "layer": str(cfg.get("layer", "unknown")),
            "target_class": str(cfg.get("target_class", "")),
            "baseline_mode": str(baseline) if baseline is not None else "",
            "seed": _safe_int(cfg.get("seed")),
            "config_fingerprint": config_fingerprint(cfg),
            "archive_path": str(loaded["path"]),
            "unique_test_images": _safe_int(summary.get("unique_test_images")),
            "bootstrap_unit": str(summary.get("bootstrap_unit", "image_id"))
            if kind != "ranking_stability" else "",
            "n_units": _safe_int(summary.get("n_units", summary.get("unique_test_images"))),
            "repeats": _safe_int(summary.get("repeats", summary.get("trials", summary.get("draws")))),
            "package_version": str(prov.get("package_version", "")) if prov else "",
            "schema_version": str(prov.get("schema_version", "")) if prov else "",
            "has_provenance": prov is not None,
            "checkpoint_sha256": str(cfg.get("checkpoint_sha256", "")),
            "mean_effect": _safe_float(summary.get("mean_effect")),
            "effect_ci_low": _safe_float(summary.get("effect_ci_low")),
            "effect_ci_high": _safe_float(summary.get("effect_ci_high")),
            "mean_paired_control_difference": _safe_float(summary.get("mean_paired_control_difference")),
            "paired_control_ci_low": _safe_float(summary.get("control_difference_ci_low")),
            "paired_control_ci_high": _safe_float(summary.get("control_difference_ci_high")),
            "effect_cohens_dz": _safe_float(summary.get("effect_cohens_dz")),
            "paired_control_cohens_dz": _safe_float(summary.get("paired_control_cohens_dz")),
            "paired_control_p_value": _safe_float(summary.get("paired_control_p_value")),
            "mean_logit_effect": _safe_float(summary.get("mean_logit_effect")),
            "logit_effect_ci_low": _safe_float(summary.get("logit_effect_ci_low")),
            "logit_effect_ci_high": _safe_float(summary.get("logit_effect_ci_high")),
            "mean_paired_logit_control_difference": _safe_float(
                summary.get("mean_paired_logit_control_difference")
            ),
            "logit_control_difference_ci_low": _safe_float(
                summary.get("logit_control_difference_ci_low")
            ),
            "logit_control_difference_ci_high": _safe_float(
                summary.get("logit_control_difference_ci_high")
            ),
            "logit_control_p_value": _safe_float(summary.get("logit_control_p_value")),
            "n_pairs_tested": _safe_int(summary.get("n_pairs_tested")),
            "strongest_logit_pair": summary.get("strongest_logit_pair"),
            "direction_stability_mean_cosine": _safe_float(
                summary.get("direction_stability_mean_cosine")
            ),
            "ranking_stability_top_channel": _safe_int(summary.get("top_channel")),
            "ranking_stability_top_frequency": _safe_float(summary.get("top_channel_frequency")),
        })

    df = pd.DataFrame(rows)
    df["fdr_q_value"] = benjamini_hochberg(df["paired_control_p_value"].tolist())
    df["logit_fdr_q_value"] = benjamini_hochberg(df["logit_control_p_value"].tolist())

    # Provenance & specification divergence audit against anchor run
    anchor = loaded_runs[0]
    pairwise_diffs = []
    varying_fields = set()
    env_diff_keys = set()
    for other in loaded_runs[1:]:
        diff = compare_provenance(anchor, other)
        pairwise_diffs.append(diff)
        varying_fields.update(diff["spec_differences"].keys())
        env_diff_keys.update(diff["environment_differences"].keys())

    ckpts = {r["checkpoint_sha256"] for r in rows if r["checkpoint_sha256"]}
    datasets = {r["dataset_id"] for r in rows if r["dataset_id"]}
    legacy_present = any(not r["has_provenance"] for r in rows)

    compatibility_summary = {
        "n_runs": len(loaded_runs),
        "same_checkpoint": len(ckpts) == 1 and all(bool(r["checkpoint_sha256"]) for r in rows),
        "same_dataset": len(datasets) == 1,
        "same_environment": len(env_diff_keys) == 0 and not legacy_present,
        "varying_fields": sorted(varying_fields),
        "environment_diff_fields": sorted(env_diff_keys),
        "legacy_archives_present": legacy_present,
    }
    return {
        "table": df,
        "runs": loaded_runs,
        "compatibility_summary": compatibility_summary,
        "pairwise_diffs": pairwise_diffs,
    }


def figure_bytes(fig, fmt="svg", dpi=300, close=False):
    """Serialize a Matplotlib Figure to vector (`svg`, `pdf`) or raster (`png`) bytes."""
    fmt_norm = str(fmt).lower()
    if fmt_norm not in ("svg", "pdf", "png"):
        raise ValueError(f"Unsupported figure format {fmt!r}; choose svg, pdf, or png")
    stream = BytesIO()
    kwargs = {"format": fmt_norm, "bbox_inches": "tight"}
    if fmt_norm == "png":
        kwargs["dpi"] = int(dpi)
    fig.savefig(stream, **kwargs)
    if close:
        plt.close(fig)
    return stream.getvalue()


def _metric_columns(metric, space):
    if space not in ("logit", "prob"):
        raise ValueError("space must be 'logit' or 'prob'")
    if metric not in ("paired_control", "effect"):
        raise ValueError("metric must be 'paired_control' or 'effect'")
    if space == "logit":
        if metric == "paired_control":
            return (
                "mean_paired_logit_control_difference",
                "logit_control_difference_ci_low",
                "logit_control_difference_ci_high",
                "logit_control_p_value",
                "logit_fdr_q_value",
                "Logit intervention − matched random control (95% bootstrap CI)",
            )
        return (
            "mean_logit_effect",
            "logit_effect_ci_low",
            "logit_effect_ci_high",
            "logit_control_p_value",
            "logit_fdr_q_value",
            "Target-class logit shift vs. baseline (95% bootstrap CI)",
        )
    if metric == "paired_control":
        return (
            "mean_paired_control_difference",
            "paired_control_ci_low",
            "paired_control_ci_high",
            "paired_control_p_value",
            "fdr_q_value",
            "Probability intervention − matched random control (95% bootstrap CI)",
        )
    return (
        "mean_effect",
        "effect_ci_low",
        "effect_ci_high",
        "paired_control_p_value",
        "fdr_q_value",
        "Target-class probability shift vs. baseline (95% bootstrap CI)",
    )


def forest_plot_figure(comparison_df, *, metric="paired_control", space="logit", title=None):
    """Return a publication-clean horizontal forest plot Figure, or None if no finite rows."""
    est_col, lo_col, hi_col, p_col, q_col, xlabel = _metric_columns(metric, space)
    if comparison_df.empty or est_col not in comparison_df.columns:
        return None
    sub = comparison_df[np.isfinite(pd.to_numeric(comparison_df[est_col], errors="coerce"))].copy()
    if sub.empty:
        return None

    sub = sub.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(sub))
    est = sub[est_col].to_numpy(dtype=float)
    lo = pd.to_numeric(sub[lo_col], errors="coerce").to_numpy(dtype=float)
    hi = pd.to_numeric(sub[hi_col], errors="coerce").to_numpy(dtype=float)
    err_lo = np.where(np.isfinite(lo), np.maximum(0.0, est - lo), 0.0)
    err_hi = np.where(np.isfinite(hi), np.maximum(0.0, hi - est), 0.0)

    fig_h = max(2.8, 0.52 * len(sub) + 1.3)
    fig, ax = plt.subplots(figsize=(8.6, fig_h))
    color = "#176a84" if space == "logit" else "#b84a39"
    ax.errorbar(
        est, y, xerr=[err_lo, err_hi],
        fmt="o", color=color, ecolor=color, capsize=3.5, linewidth=1.4, markersize=5.5,
    )
    ax.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0)

    span = float(np.nanmax(np.r_[est + err_hi, [0.0]]) - np.nanmin(np.r_[est - err_lo, [0.0]]))
    pad = max(span * 0.04, 0.01)
    right_edge = float(np.nanmax(np.r_[est + err_hi, [0.0]]))
    for i, row in sub.iterrows():
        p_val = row.get(p_col)
        q_val = row.get(q_col)
        n_units = row.get("n_units")
        parts = [f"{est[i]:+.3f}"]
        if p_val is not None and np.isfinite(p_val):
            parts.append(f"p={float(p_val):.3g}")
        if q_val is not None and np.isfinite(q_val):
            parts.append(f"q={float(q_val):.3g}")
        if n_units is not None and not pd.isna(n_units):
            parts.append(f"n={int(n_units)}")
        ax.text(
            right_edge + pad, i, " · ".join(parts),
            va="center", ha="left", fontsize=8.5, color="#222222",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"].tolist(), fontsize=8.5)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_xlim(
        float(np.nanmin(np.r_[est - err_lo, [0.0]])) - pad * 2,
        right_edge + max(span * 0.55, 0.25),
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        title or f"Saved run comparison ({space} space · {metric.replace('_', ' ')})",
        fontsize=10.5, pad=8,
    )
    fig.tight_layout()
    return fig


def layer_baseline_profile_figure(
    comparison_df, *, metric="paired_control", space="logit", title=None
):
    """Grouped bar/whisker comparison across layers and/or baseline modes, or None if N/A."""
    est_col, lo_col, hi_col, _, _, ylabel = _metric_columns(metric, space)
    if comparison_df.empty or est_col not in comparison_df.columns:
        return None
    sub = comparison_df[np.isfinite(pd.to_numeric(comparison_df[est_col], errors="coerce"))].copy()
    if len(sub) < 2:
        return None

    layers = list(dict.fromkeys(sub["layer"].astype(str).tolist()))
    baselines = list(dict.fromkeys(
        [b if b else "(default)" for b in sub["baseline_mode"].fillna("").astype(str).tolist()]
    ))
    if len(layers) < 2 and len(baselines) < 2:
        return None

    sub["_baseline"] = [b if b else "(default)" for b in sub["baseline_mode"].fillna("").astype(str)]
    palette = ["#176a84", "#b84a39", "#3b8a5a", "#8a5a9c", "#d9822b", "#4c5b61"]
    fig, ax = plt.subplots(figsize=(max(6.4, 1.5 * len(layers) + 2.2), 4.0))
    x = np.arange(len(layers))
    width = min(0.75 / max(len(baselines), 1), 0.32)

    for b_idx, baseline in enumerate(baselines):
        offset = (b_idx - (len(baselines) - 1) / 2.0) * width
        vals, err_lo, err_hi = [], [], []
        for layer in layers:
            matched = sub[(sub["layer"].astype(str) == layer) & (sub["_baseline"] == baseline)]
            if matched.empty:
                vals.append(np.nan)
                err_lo.append(0.0)
                err_hi.append(0.0)
            else:
                v = float(matched[est_col].mean())
                lo_v = pd.to_numeric(matched[lo_col], errors="coerce").mean()
                hi_v = pd.to_numeric(matched[hi_col], errors="coerce").mean()
                vals.append(v)
                err_lo.append(max(0.0, v - float(lo_v)) if np.isfinite(lo_v) else 0.0)
                err_hi.append(max(0.0, float(hi_v) - v) if np.isfinite(hi_v) else 0.0)
        vals_arr = np.asarray(vals, dtype=float)
        mask = np.isfinite(vals_arr)
        if mask.any():
            ax.bar(
                x[mask] + offset,
                vals_arr[mask],
                width=width * 0.9,
                yerr=[np.asarray(err_lo)[mask], np.asarray(err_hi)[mask]],
                capsize=3,
                color=palette[b_idx % len(palette)],
                alpha=0.88,
                label=baseline,
            )

    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(layers, rotation=20 if len(layers) > 4 else 0, ha="right" if len(layers) > 4 else "center")
    ax.set_ylabel(ylabel, fontsize=9.0)
    ax.set_title(
        title or f"Layer & baseline profile ({space} space)",
        fontsize=10.5, pad=8,
    )
    ax.legend(title="Baseline mode", fontsize=8.5, title_fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _fmt_num(val, digits=4):
    if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
        return "n/a"
    return f"{float(val):+.{digits}f}"


def _fmt_p(val):
    if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
        return "n/a"
    return f"{float(val):.4g}"


def _fmt_int(val):
    if val is None or pd.isna(val):
        return "n/a"
    return str(int(val))


def render_markdown_report(comparison, *, title=None, figure_relpaths=None):
    """Render a clean Markdown report from a `build_comparison()` result."""
    df = comparison["table"]
    compat = comparison["compatibility_summary"]
    heading = title or "MedCNN Inspector — Saved Experiment Comparison Report"
    lines = [
        f"# {heading}",
        "",
        f"> **Methodological Notice:** {METHODOLOGICAL_DISCLAIMER}",
        "",
        "## Executive & Provenance Summary",
        "",
        f"- **Runs compared:** {compat['n_runs']}",
        f"- **Same checkpoint SHA-256:** {'Yes' if compat['same_checkpoint'] else 'No'}",
        f"- **Same dataset:** {'Yes' if compat['same_dataset'] else 'No'}",
        f"- **Same software/device environment:** {'Yes' if compat['same_environment'] else 'No'}",
        f"- **Legacy archives without `provenance.json`:** {'Yes' if compat['legacy_archives_present'] else 'No'}",
        f"- **Varying spec fields:** {', '.join(compat['varying_fields']) if compat['varying_fields'] else 'None'}",
        "",
        "## Comparison Metrics",
        "",
        "| Run | Kind | Layer | Baseline | Unit (n) | Prob Δ | Prob Ctrl Δ | Prob p | Prob BH-q | Logit Δ | Logit Ctrl Δ | Logit p | Logit BH-q |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in df.to_dict(orient="records"):
        unit_str = f"{row['bootstrap_unit'] or 'n/a'} ({_fmt_int(row['n_units'])})"
        lines.append(
            f"| {row['label']} | {row['kind']} | `{row['layer']}` | {row['baseline_mode'] or '—'} | "
            f"{unit_str} | {_fmt_num(row['mean_effect'])} | {_fmt_num(row['mean_paired_control_difference'])} | "
            f"{_fmt_p(row['paired_control_p_value'])} | {_fmt_p(row['fdr_q_value'])} | "
            f"{_fmt_num(row['mean_logit_effect'])} | {_fmt_num(row['mean_paired_logit_control_difference'])} | "
            f"{_fmt_p(row['logit_control_p_value'])} | {_fmt_p(row['logit_fdr_q_value'])} |"
        )
    if figure_relpaths:
        lines.extend(["", "## Figures", ""])
        for label, relpath in figure_relpaths.items():
            lines.append(f"### {label}")
            lines.append(f"![{label}]({relpath})")
            lines.append("")
    lines.extend(["", "## Archive Provenance & Paths", ""])
    for row in df.to_dict(orient="records"):
        ckpt = (row["checkpoint_sha256"] or "n/a")[:12]
        pkg = row["package_version"] or "legacy (no provenance.json)"
        lines.append(
            f"- **`{row['run_id']}`** — model `{row['model_name']}`, dataset `{row['dataset_id']}`, "
            f"seed `{row['seed']}`, fingerprint `{row['config_fingerprint']}`, "
            f"checkpoint `{ckpt}`, package `{pkg}`, path `{row['archive_path']}`"
        )
    lines.append("")
    return "\n".join(lines)


def render_html_report(comparison, *, title=None, inline_svgs=None):
    """Render a completely self-contained HTML report with escaped dynamic text and inline SVGs."""
    df = comparison["table"]
    compat = comparison["compatibility_summary"]
    heading = html.escape(title or "MedCNN Inspector — Saved Experiment Comparison Report")
    esc = lambda v: html.escape(str(v) if v is not None else "")

    badges = [
        ("Runs", str(compat["n_runs"]), "neutral"),
        ("Same checkpoint", "Yes" if compat["same_checkpoint"] else "No",
         "ok" if compat["same_checkpoint"] else "warn"),
        ("Same dataset", "Yes" if compat["same_dataset"] else "No",
         "ok" if compat["same_dataset"] else "warn"),
        ("Same environment", "Yes" if compat["same_environment"] else "No",
         "ok" if compat["same_environment"] else "warn"),
        ("Legacy archives", "Yes" if compat["legacy_archives_present"] else "No",
         "warn" if compat["legacy_archives_present"] else "ok"),
    ]
    badge_html = "".join(
        f'<span class="badge {cls}"><strong>{esc(k)}:</strong> {esc(v)}</span>'
        for k, v, cls in badges
    )
    varying_str = ", ".join(compat["varying_fields"]) if compat["varying_fields"] else "None"

    table_rows = []
    for row in df.to_dict(orient="records"):
        unit_str = f"{row['bootstrap_unit'] or 'n/a'} ({_fmt_int(row['n_units'])})"
        table_rows.append(
            "<tr>"
            f"<td>{esc(row['label'])}</td>"
            f"<td>{esc(row['kind'])}</td>"
            f"<td><code>{esc(row['layer'])}</code></td>"
            f"<td>{esc(row['baseline_mode'] or '—')}</td>"
            f"<td>{esc(unit_str)}</td>"
            f"<td class='num'>{esc(_fmt_num(row['mean_effect']))}</td>"
            f"<td class='num'>{esc(_fmt_num(row['mean_paired_control_difference']))}</td>"
            f"<td class='num'>{esc(_fmt_p(row['paired_control_p_value']))}</td>"
            f"<td class='num'>{esc(_fmt_p(row['fdr_q_value']))}</td>"
            f"<td class='num'>{esc(_fmt_num(row['mean_logit_effect']))}</td>"
            f"<td class='num'>{esc(_fmt_num(row['mean_paired_logit_control_difference']))}</td>"
            f"<td class='num'>{esc(_fmt_p(row['logit_control_p_value']))}</td>"
            f"<td class='num'>{esc(_fmt_p(row['logit_fdr_q_value']))}</td>"
            "</tr>"
        )

    fig_blocks = []
    for fig_title, svg_text in (inline_svgs or {}).items():
        fig_blocks.append(
            f"<section class='figure-card'><h3>{esc(fig_title)}</h3>"
            f"<div class='svg-wrap'>{svg_text}</div></section>"
        )

    prov_rows = []
    for row in df.to_dict(orient="records"):
        ckpt = (row["checkpoint_sha256"] or "n/a")[:12]
        pkg = row["package_version"] or "legacy (no provenance.json)"
        prov_rows.append(
            "<tr>"
            f"<td><code>{esc(row['run_id'])}</code></td>"
            f"<td>{esc(row['model_name'])}</td>"
            f"<td>{esc(row['dataset_id'])}</td>"
            f"<td>{esc(row['seed'])}</td>"
            f"<td><code>{esc(row['config_fingerprint'])}</code></td>"
            f"<td><code>{esc(ckpt)}</code></td>"
            f"<td>{esc(pkg)}</td>"
            f"<td><code>{esc(row['archive_path'])}</code></td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{heading}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1c242b; background: #f8fafc; margin: 0; padding: 24px; line-height: 1.5; }}
  .container {{ max-width: 1220px; margin: 0 auto; background: #ffffff; border: 1px solid #dde3ea; border-radius: 8px; padding: 28px 32px; }}
  h1 {{ margin-top: 0; font-size: 1.65rem; color: #102a43; }}
  h2 {{ margin-top: 28px; font-size: 1.2rem; color: #102a43; border-bottom: 1px solid #e6ecf2; padding-bottom: 6px; }}
  .notice {{ background: #fff8e6; border-left: 4px solid #d9822b; padding: 12px 16px; border-radius: 4px; font-size: 0.92rem; margin: 16px 0; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0; }}
  .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 0.85rem; border: 1px solid #cbd5e1; background: #f1f5f9; }}
  .badge.ok {{ background: #e6f4ea; border-color: #81c995; color: #137333; }}
  .badge.warn {{ background: #fef3c7; border-color: #f59e0b; color: #92400e; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; margin-top: 12px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.82rem; }}
  .figure-card {{ margin: 18px 0; padding: 14px; border: 1px solid #e2e8f0; border-radius: 6px; background: #ffffff; }}
  .svg-wrap svg {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
</style>
</head>
<body>
<div class="container">
  <h1>{heading}</h1>
  <div class="notice"><strong>Methodological Notice:</strong> {esc(METHODOLOGICAL_DISCLAIMER)}</div>
  <h2>Provenance &amp; Specification Summary</h2>
  <div class="badges">{badge_html}</div>
  <p><strong>Varying specification fields:</strong> <code>{esc(varying_str)}</code></p>
  <h2>Comparison Metrics</h2>
  <div style="overflow-x:auto;">
    <table>
      <thead>
        <tr>
          <th>Run</th><th>Kind</th><th>Layer</th><th>Baseline</th><th>Unit (n)</th>
          <th>Prob Δ</th><th>Prob Ctrl Δ</th><th>Prob p</th><th>Prob BH-q</th>
          <th>Logit Δ</th><th>Logit Ctrl Δ</th><th>Logit p</th><th>Logit BH-q</th>
        </tr>
      </thead>
      <tbody>{"".join(table_rows)}</tbody>
    </table>
  </div>
  {"<h2>Figures</h2>" + "".join(fig_blocks) if fig_blocks else ""}
  <h2>Archive Provenance &amp; Paths</h2>
  <div style="overflow-x:auto;">
    <table>
      <thead>
        <tr>
          <th>Run ID</th><th>Model</th><th>Dataset</th><th>Seed</th>
          <th>Config Fingerprint</th><th>Checkpoint</th><th>Package</th><th>Archive Path</th>
        </tr>
      </thead>
      <tbody>{"".join(prov_rows)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""


def export_report_bundle(
    run_dirs,
    out_dir,
    *,
    title=None,
    formats=("md", "html"),
    figure_formats=("svg", "png"),
):
    """Export comparison tables, vector/raster figures, and Markdown/HTML reports atomically."""
    fmt_set = {str(f).lower() for f in formats}
    invalid_fmt = fmt_set - {"md", "html"}
    if invalid_fmt:
        raise ValueError(f"Unsupported report format(s): {sorted(invalid_fmt)}")
    fig_fmts = [str(f).lower() for f in figure_formats]
    for f in fig_fmts:
        if f not in ("svg", "png", "pdf"):
            raise ValueError(f"Unsupported figure format: {f!r}")

    comparison = build_comparison(run_dirs)
    df = comparison["table"]
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    csv_path = _atomic_write_bytes(
        target_dir / "comparison_table.csv", df.to_csv(index=False).encode("utf-8")
    )
    json_records = json.loads(df.to_json(orient="records"))
    json_path = save_json(
        target_dir / "comparison_table.json",
        {
            "compatibility_summary": comparison["compatibility_summary"],
            "runs": json_records,
        },
    )

    figure_specs = [
        ("forest_logit", "Paired Control Contrast (Logit Space)",
         lambda: forest_plot_figure(df, metric="paired_control", space="logit")),
        ("forest_prob", "Paired Control Contrast (Probability Space)",
         lambda: forest_plot_figure(df, metric="paired_control", space="prob")),
        ("layer_baseline_logit", "Layer & Baseline Profile (Logit Space)",
         lambda: layer_baseline_profile_figure(df, metric="paired_control", space="logit")),
        ("layer_baseline_prob", "Layer & Baseline Profile (Probability Space)",
         lambda: layer_baseline_profile_figure(df, metric="paired_control", space="prob")),
    ]

    figures_generated = []
    figure_relpaths = {}
    inline_svgs = {}
    for stem, fig_label, builder in figure_specs:
        fig = builder()
        if fig is None:
            continue
        try:
            if "html" in fmt_set:
                inline_svgs[fig_label] = figure_bytes(fig, fmt="svg").decode("utf-8")
            for f in fig_fmts:
                out_file = _atomic_write_bytes(
                    target_dir / f"{stem}.{f}", figure_bytes(fig, fmt=f, dpi=300)
                )
                figures_generated.append(str(out_file))
                if fig_label not in figure_relpaths or f == "png":
                    figure_relpaths[fig_label] = out_file.name
        finally:
            plt.close(fig)

    report_md = None
    if "md" in fmt_set:
        md_text = render_markdown_report(
            comparison, title=title, figure_relpaths=figure_relpaths
        )
        report_md = str(_atomic_write_bytes(target_dir / "report.md", md_text.encode("utf-8")))

    report_html = None
    if "html" in fmt_set:
        html_text = render_html_report(
            comparison, title=title, inline_svgs=inline_svgs
        )
        report_html = str(
            _atomic_write_bytes(target_dir / "report.html", html_text.encode("utf-8"))
        )

    return {
        "out_dir": str(target_dir),
        "n_runs": comparison["compatibility_summary"]["n_runs"],
        "comparison_csv": str(csv_path),
        "comparison_json": str(json_path),
        "report_md": report_md,
        "report_html": report_html,
        "figures": figures_generated,
        "compatibility_summary": comparison["compatibility_summary"],
    }
