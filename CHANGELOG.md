# Changelog

All notable changes to MedCNN Inspector are documented in this file.

## [0.3.0] - 2026-12-13

### Dataset-Level Feature Interactions
- Added `kind="interaction"` to `run_experiment()` in `medcnn/general_experiments.py` supporting `zero`, `training_mean`, and `resample` baselines, explicit `channels`/`pairs` or leak-free train-only top-$k$ channel selection, per-trial single-channel and joint caching, batched CPU evaluation, and matched random-pair controls.
- Added `summarize_interactions()` computing pair-level and run-level nonadditivity ($\Delta_{a,b} - (\Delta_a + \Delta_b)$) in both **logit space** and **probability space**, `group_id` cluster-aware bootstrapping, Benjamini–Hochberg FDR across tested pairs (`pair_summary.csv`), and side-by-side logit/probability forest plots in `summary_png()`.
- Wired `kind="interaction"` across `save_experiment()` / `load_saved_experiment()`, **Dataset Experiments**, **Saved experiments**, and `medcnn-run validate` / `experiment` / `sweep`.

### Concept Probe Diagnostics & Orthogonal Controls
- Added `concept_direction_stability()` in `medcnn/concepts.py` measuring pairwise cosine stability across stratified fit-split resamples (with graceful bootstrap fallback on tiny class counts) and integrated additive stability metrics into `fit_concept()` and `run_experiment(..., kind="concept")`.
- Added opt-in leak-free regularization (`C`) tuning (`tune_c=True`, `c_grid`) using stratified K-fold CV strictly inside the fit split in `fit_concept()` and strictly on `train → val` in `run_experiment(..., kind="concept")`, preserving exact v0.2.0 default behavior and config fingerprints when `tune_c=False`.
- Added `orthogonalize_direction()` and `fit_class_direction_reference()`, and extended `concept_intervention(..., reference_direction=...)` and **Concept Explorer** (`medcnn/ui/concepts.py`) with class-direction collinearity diagnostics and a matched-norm orthogonalized shift control.

### Multi-Run Comparator, Vector Figures & `medcnn-run report`
- Added `medcnn/reporting.py` (`build_comparison`, `resolve_sweep_runs`, `forest_plot_figure`, `layer_baseline_profile_figure`, `figure_bytes`, `render_markdown_report`, `render_html_report`, `export_report_bundle`) generating zero-inference cross-run comparison tables, provenance divergence audits, publication-ready vector `SVG`/`PDF` and 300-DPI `PNG` figures, and XSS-escaped self-contained offline HTML + Markdown reports across all experiment kinds (including legacy `v0.1.0-beta` archives).
- Added `medcnn-run report` (`--runs` or `--sweep-dir`, `--out-dir`, `--formats`, `--figure-formats`) in `medcnn/cli.py`.
- Added **Workspace → Saved experiments → Compare saved runs** (`medcnn/ui/comparator.py`) for read-only multi-run comparison and one-click vector/report downloads without loading models or running inference.

### CLI Pre-Flight Validation, Modular UI & Multi-OS CI
- Modularized `medcnn/workbench_ui.py` (903 → 243 lines) into focused page modules under `medcnn/ui/` (`common`, `inspector`, `discovery`, `patching`, `concepts`, `interactions`, `experiments`, `comparator`) while preserving `workbench_ui.py` as a backward-compatible facade.
- Added dry-run pre-flight validator `medcnn-run validate --config <path.json>` checking JSON schema, checkpoint/model compatibility, dataset source-file integrity, 4D single-call layers, and split class balances without writing archive directories.
- Added cross-OS / multi-Python CI matrix in `.github/workflows/ci-matrix.yml` (Ubuntu Python 3.10 & 3.12 + Windows Python 3.12) alongside the pinned Python 3.14 `.github/workflows/ubuntu-release-gate.yml`.

### Cross-Architecture & Multiclass Benchmarks
- Added `examples/benchmarks/run_benchmarks.py` (with offline `--smoke-test` mode) and `examples/benchmarks/README.md`, plus verified 4-backbone PneumoniaMNIST (`resnet18`, `densenet121`, `efficientnet_b0`, `vgg16`) and 7-class DermaMNIST benchmark tables in `medcnn/docs/BENCHMARKS.md`.

### Statistical & Reliability Hardening
- Added float32 rounding-noise floor (`zero_tol=1e-5`) to `paired_sign_flip_pvalue()` and `paired_cohens_dz()` in `medcnn/stats.py` preventing mathematically zero linear-head residuals (`~1e-7`–`2e-6`) from producing spurious small p-values or inflated Cohen's $d_z$.
- Fixed multiclass `kind="patching"` donor selection in `medcnn/general_experiments.py` to exclude singleton rare classes from the opposite-label donor pool so matched same-label controls always exist; aligned `medcnn-run validate` bounds (`bootstrap_draws >= 100` and per-class patching counts).
- Fixed integer/missing `n_units` formatting in `medcnn/reporting.py` for mixed comparisons containing `ranking_stability` archives.

## [0.2.0] - 2026-12-06

### Statistical & Mechanistic Rigor
- Added `medcnn/stats.py` with deterministic Benjamini–Hochberg FDR adjustment (`benjamini_hochberg`, `adjust_experiment_pvalues`), exact ($n \le 12$) and Monte Carlo ($n > 12$) two-sided paired sign-flip permutation tests (`paired_sign_flip_pvalue`), standardized paired Cohen's $d_z$ (`paired_cohens_dz`), and cluster-aware percentile bootstrap intervals (`cluster_bootstrap_ci`).
- Upgraded `medcnn/general_experiments.py` with additive logit-space tracking (`baseline_logit`, `intervened_logit`, `logit_effect`, `paired_logit_control_difference`), `group_id` cluster-aware bootstrapping (`bootstrap_unit`, `n_units`), paired effect sizes and sign-flip p-values, and the `"resample"` spatial ablation baseline (training-split reference activation replacement).
- Added a deterministic shuffled-label null permutation control to `fit_concept()` (`null_eval_accuracy_mean`, `null_eval_auc_mean`, `decodability_above_null`) and surfaced it in Concept Explorer.
- Clarified single-image (`n=1`) descriptive vs. dataset-level inferential boundaries across `sensitivity_scan()`, `interaction_experiment()`, and the UI.

### Provenance, Archives & Headless CLI
- Added `medcnn/provenance.py` (`PROVENANCE_SCHEMA_VERSION = "2.0"`) writing `provenance.json` atomically alongside saved runs without perturbing deterministic 16-char config fingerprints, plus `compare_provenance()` separating material spec diffs from environment version drift.
- Added `save_ranking_stability()` and extended `list_saved_experiments()` / `load_saved_experiment()` and **Workspace → Saved experiments** to reopen saved `ranking_stability` archives and display provenance metadata while retaining full backward compatibility with v0.1.0-beta archives.
- Added the headless `medcnn-run` CLI (`medcnn/cli.py` / `python -m medcnn.cli`) with `experiment`, `sweep` (automatic Benjamini–Hochberg FDR summary), and `compare` subcommands, plus documented configs in `examples/cli_experiment_example.json` and `examples/cli_sweep_example.json`.
- Added centralized `MEDCNN_WORKSPACE_DIR` path override (`medcnn/utils.py:workspace_path`) across registry, feature cache, CLI, and data paths while keeping default relative paths unchanged.

### CPU Performance, Reliability & Diagnostics
- Added baseline caching and batched CPU inference (`batch_size=16` default, ~3–8× speedup on multi-trial CPU runs with numerical equivalence verified within `atol=1e-5`, including baseline-restoration assertions for batched `patching` and `concept`).
- Optimized Streamlit reruns via `list_datasets(verify_files=False)` in UI listings and session-state caching of Feature Discovery paired test samples, with clean error handling for missing/deleted source images.
- Extracted `manual_channel_ablation()`, `estimate_training_mean()`, and `activation_overlay_figure()` out of `medcnn/workbench_ui.py` into tested core library modules.
- Made `save_json()` and `extract_bank()` `.npz` cache writes atomic with `CACHE_SCHEMA_VERSION = 1` validation, guarded 2D PCA projections on 1-channel/small-sample layers, made `_ModelForwardTracker` thread-safe with thread-local depth, and hardened `checkpoint_threshold()` against unreadable files.
- Added fault-tolerant `load_local_factories()` + `local_factory_errors()` diagnostics in Add Model / Manage tabs, and actionable `load_model()` / `register_model()` error messages for key/shape/head/rank/4D-layer mismatches.

### Testing, Packaging & CI
- Added `[tool.pytest.ini_options]` (`testpaths = ["medcnn/tests"]`, `norecursedirs`) so bare `pytest` works cleanly from the repo root.
- Added clean-CI end-to-end coverage across all 4 built-in torchvision backbones (`resnet18`, `densenet121`, `efficientnet_b0`, `vgg16`) without trained checkpoints, plus dedicated test suites for statistical rigor, CLI/provenance parity, and performance/diagnostics (91 passing tests).
- Packaged `medcnn/docs/*` cleanly in the wheel and updated `.github/workflows/ubuntu-release-gate.yml` to verify wheel builds and `medcnn-run --help`.

## [0.1.0-beta] - 2026-11-27

- Initial standalone beta release of MedCNN Inspector: model-agnostic 2D CNN workbench (`resnet18`, `densenet121`, `efficientnet_b0`, `vgg16`, trusted local factories), persistent model/dataset catalog with split-leakage guards, Feature Discovery (including confident false-positives browser and uploads), Activation Patching (with discovery donor handoff), Concept Explorer, Feature Interaction Lab, Dataset Experiments (`ablation`, `patching`, `concept`, `ranking_stability`), reused-module edit guards, and read-only Saved Experiments archive.
