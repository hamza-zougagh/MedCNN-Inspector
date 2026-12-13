"""Read-only multi-run comparator inside Workspace -> Saved experiments."""

import matplotlib.pyplot as plt
import streamlit as st

from ..reporting import (
    build_comparison,
    figure_bytes,
    forest_plot_figure,
    layer_baseline_profile_figure,
    render_html_report,
    render_markdown_report,
)


def render_saved_comparator(healthy_entries):
    """Compare 2-8 saved experiment archives without loading models or running inference."""
    if len(healthy_entries) < 2:
        st.info("Save at least two healthy experiment runs to use the multi-run comparator.")
        return

    models = sorted({e["model"] for e in healthy_entries if e.get("model")})
    kinds = sorted({e["intervention"] for e in healthy_entries if e.get("intervention")})
    f1, f2 = st.columns(2)
    with f1:
        model_filter = st.selectbox(
            "Filter by model", ["All models", *models], key="cmp_filter_model"
        )
    with f2:
        kind_filter = st.selectbox(
            "Filter by experiment kind", ["All kinds", *kinds], key="cmp_filter_kind"
        )

    filtered = [
        e for e in healthy_entries
        if (model_filter == "All models" or e["model"] == model_filter)
        and (kind_filter == "All kinds" or e["intervention"] == kind_filter)
    ]
    if len(filtered) < 2:
        st.info("Fewer than two saved runs match the current filters.")
        return

    by_label = {e["label"]: e for e in filtered}
    labels = list(by_label.keys())
    selected_labels = st.multiselect(
        "Select 2–8 saved runs to compare",
        labels,
        default=labels[: min(4, len(labels))],
        max_selections=8,
        key="cmp_selected_runs",
    )
    if len(selected_labels) < 2:
        st.info("Select at least two saved runs to compare.")
        return

    selected_paths = [by_label[lbl]["path"] for lbl in selected_labels]
    try:
        comparison = build_comparison(selected_paths)
    except Exception as exc:
        st.error(f"Could not compare selected runs: {exc}")
        return

    compat = comparison["compatibility_summary"]
    df = comparison["table"]

    # Provenance & specification divergence badges
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Runs compared", compat["n_runs"])
    b2.metric("Same checkpoint", "Yes" if compat["same_checkpoint"] else "No")
    b3.metric("Same dataset", "Yes" if compat["same_dataset"] else "No")
    b4.metric("Same environment", "Yes" if compat["same_environment"] else "No")

    varying = ", ".join(compat["varying_fields"]) if compat["varying_fields"] else "None"
    st.caption(f"Varying specification fields: `{varying}`")
    if compat["legacy_archives_present"]:
        st.warning(
            "One or more selected runs are legacy archives without `provenance.json`; "
            "environment parity cannot be fully verified."
        )
    if not compat["same_checkpoint"] or not compat["same_dataset"]:
        st.warning(
            "Selected runs differ in checkpoint SHA-256 or dataset ID — interpret cross-run "
            "metric differences cautiously."
        )

    display_cols = [
        "label", "kind", "layer", "baseline_mode", "bootstrap_unit", "n_units",
        "mean_effect", "mean_paired_control_difference", "paired_control_cohens_dz",
        "paired_control_p_value", "fdr_q_value",
        "mean_logit_effect", "mean_paired_logit_control_difference",
        "logit_control_p_value", "logit_fdr_q_value",
    ]
    st.dataframe(df[[c for c in display_cols if c in df.columns]], hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        metric_label = st.radio(
            "Comparison metric",
            ("Paired control contrast", "Raw intervention effect"),
            horizontal=True,
            key="cmp_metric",
        )
    with c2:
        space_label = st.radio(
            "Measurement space",
            ("Logit", "Probability"),
            horizontal=True,
            key="cmp_space",
        )
    metric = "paired_control" if metric_label == "Paired control contrast" else "effect"
    space = "logit" if space_label == "Logit" else "prob"

    forest_fig = forest_plot_figure(df, metric=metric, space=space)
    svg_for_html = {}
    if forest_fig is not None:
        try:
            png_preview = figure_bytes(forest_fig, fmt="png", dpi=180)
            svg_data = figure_bytes(forest_fig, fmt="svg")
            pdf_data = figure_bytes(forest_fig, fmt="pdf")
            png_300 = figure_bytes(forest_fig, fmt="png", dpi=300)
            svg_for_html[f"{metric_label} ({space_label} space)"] = svg_data.decode("utf-8")
            st.image(png_preview, caption=f"{metric_label} ({space_label} space · 95% bootstrap CI)")
            d1, d2, d3 = st.columns(3)
            d1.download_button("Forest plot SVG", svg_data, f"forest_{space}.svg", "image/svg+xml")
            d2.download_button("Forest plot PDF", pdf_data, f"forest_{space}.pdf", "application/pdf")
            d3.download_button("Forest plot PNG (300 DPI)", png_300, f"forest_{space}.png", "image/png")
        finally:
            plt.close(forest_fig)
    else:
        st.info(
            f"No finite {space_label.lower()}-space estimates are available for the selected runs "
            "(for example, legacy v0.1.0-beta or ranking-stability-only archives)."
        )

    profile_fig = layer_baseline_profile_figure(df, metric=metric, space=space)
    if profile_fig is not None:
        try:
            prof_preview = figure_bytes(profile_fig, fmt="png", dpi=180)
            prof_svg = figure_bytes(profile_fig, fmt="svg")
            svg_for_html[f"Layer & Baseline Profile ({space_label} space)"] = prof_svg.decode("utf-8")
            st.image(prof_preview, caption=f"Layer & baseline profile ({space_label} space)")
        finally:
            plt.close(profile_fig)

    md_report = render_markdown_report(comparison)
    html_report = render_html_report(comparison, inline_svgs=svg_for_html)
    r1, r2, r3 = st.columns(3)
    r1.download_button("Comparison table CSV", df.to_csv(index=False), "comparison_table.csv", "text/csv")
    r2.download_button("Markdown report (.md)", md_report, "report.md", "text/markdown")
    r3.download_button("Self-contained HTML report", html_report, "report.html", "text/html")
