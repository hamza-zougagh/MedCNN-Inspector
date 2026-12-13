# MedCNN Inspector (v0.3.0)

MedCNN Inspector is a local workbench and headless CLI for mechanistic interpretability of trained **2D PyTorch classification CNNs**. Import a trusted tensor `state_dict`, pair it with an image dataset, inspect 4D feature maps and confident false positives, run controlled dataset-level interventions (ablation, patching, concept directions, paired feature interactions, and ranking stability), and export read-only multi-run comparison reports with vector figures.

> **Research use only:** MedCNN Inspector is **not clinically validated** and is **not intended for medical diagnosis or patient care**. Association, linear decodability, direction stability, and intervention sensitivity are distinct quantities; internal activation edits can be out of distribution and do not establish clinical or biological disease mechanisms.

![Unified model and dataset workspace](medcnn/docs/medcnn_workspace.png)

![General dataset experiment controls](medcnn/docs/medcnn_dataset_experiments.png)

## Install → Launch → Import Model → Import Dataset → Analyze

Use **Python 3.14** for the pinned lock file (package supports Python >=3.10; cross-OS CI tests Ubuntu Python 3.10/3.12/3.14 and Windows Python 3.12). From the `MedCNN-Inspector/` directory:

**Windows PowerShell**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps .
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Linux**

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip install --no-deps .
.venv/bin/python -m streamlit run app.py
```

**Launch does not train or prepare example models.** Missing example checkpoints show as unavailable; you can import your own model and dataset immediately. Set `MEDCNN_WORKSPACE_DIR` to redirect default `workspace_registry/`, `workbench_cache/`, and `cache/data/` paths to another directory.

## Key Capabilities in v0.3.0

- **Dataset-Level Paired Feature Interactions (`kind="interaction"`):**
  - Evaluates pairwise channel nonadditivity ($\Delta_{a,b} - (\Delta_a + \Delta_b)$) across held-out test images with single-channel caching, matched random-pair controls, all three ablation baselines (`zero`, `training_mean`, `resample`), both **logit-space and probability-space** nonadditivity, `group_id` cluster-aware bootstrapping, and Benjamini–Hochberg FDR across tested pairs (`pair_summary.csv`).
- **Concept Probe Diagnostics & Orthogonal Controls:**
  - **Training-resample direction stability:** Quantifies pairwise cosine similarity across stratified fit-split resamples (`direction_stability_mean_cosine`, `min`, `std`, cosine to full fit).
  - **Opt-in leak-free regularization (`C`) tuning:** Stratified K-fold CV inside the fit split (`fit_concept(..., tune_c=True)`) or strictly on `train → val` (`run_experiment(..., kind="concept", tune_c=True)`), never touching evaluation/test labels.
  - **Class-direction collinearity & orthogonalized projection control:** In Concept Explorer, compares user-defined concept directions against the layer's training-split target-class direction and runs a matched-norm intervention along the orthogonalized residual direction alongside positive, negative, random, and zero-shift controls.
  - **Shuffled-label null baseline:** Deterministic permutation null control on the exact same digest-disjoint split.
- **Read-Only Multi-Run Comparator & Vector Report Exporter (`medcnn/reporting.py`):**
  - **Workspace → Saved experiments → Compare saved runs** (`medcnn/ui/comparator.py`) compares 2–8 saved archives (`ablation`, `patching`, `concept`, `interaction`, `ranking_stability`, and legacy `v0.1.0-beta` runs) with **zero model loading or inference**, surfacing provenance divergence badges, cross-run BH-FDR, interactive logit/probability forest plots, layer/baseline sensitivity profiles, and one-click `SVG`, `PDF`, 300-DPI `PNG`, `CSV`, `report.md`, and self-contained offline `report.html` downloads.
- **Statistical & Mechanistic Rigor:**
  - Probability + logit-space tracking, standardized paired Cohen's $d_z$, two-sided paired sign-flip permutation p-values with a float32 rounding-noise floor (`zero_tol=1e-5`), Benjamini–Hochberg FDR, `group_id` cluster-aware bootstrap, `"resample"` spatial ablation, training-only channel-ranking stability, and per-forward reused-module edit guards.
- **Modular UI Architecture & Cross-OS CI:**
  - Modular Streamlit page renderers under `medcnn/ui/` (`inspector`, `discovery`, `patching`, `concepts`, `interactions`, `experiments`, `comparator`, `common`) behind the backward-compatible `medcnn/workbench_ui.py` facade.
  - Automated GitHub Actions CI covering Ubuntu (Python 3.10, 3.12, and pinned 3.14 release gate) and Windows (Python 3.12).

## Headless CLI (`medcnn-run`)

Run the exact same core validation, experiment, sweep, provenance comparison, and reporting engine headlessly (via `medcnn-run` after install, or `python -m medcnn.cli`):

```powershell
# 1. Dry-run pre-flight validation (checks schema, checkpoint, dataset files, 4D layers, split sizes; writes zero archives)
.\.venv\Scripts\python.exe -m medcnn.cli validate --config examples/cli_experiment_example.json

# 2. Single experiment (ablation, patching, concept, interaction, or ranking_stability)
.\.venv\Scripts\python.exe -m medcnn.cli experiment --config examples/cli_experiment_example.json --out-dir workspace_registry

# 3. Multi-layer / multi-baseline sweep with Benjamini-Hochberg FDR q-values
.\.venv\Scripts\python.exe -m medcnn.cli sweep --config examples/cli_sweep_example.json --out-dir workspace_registry

# 4. Compare two saved runs (separating material spec diffs from environment version drift)
.\.venv\Scripts\python.exe -m medcnn.cli compare workspace_registry/experiments/<run_a> workspace_registry/experiments/<run_b>

# 5. Export read-only comparison tables, vector SVG/PDF/PNG figures, and Markdown/HTML reports
.\.venv\Scripts\python.exe -m medcnn.cli report --runs workspace_registry/experiments/<run_a> workspace_registry/experiments/<run_b> --out-dir workspace_registry/reports/my_study
.\.venv\Scripts\python.exe -m medcnn.cli report --sweep-dir workspace_registry/sweeps/<sweep_id> --out-dir workspace_registry/reports/my_sweep
```

See [examples/cli_experiment_example.json](examples/cli_experiment_example.json) and [examples/cli_sweep_example.json](examples/cli_sweep_example.json).

## Architecture Benchmarks & Inputs

All four built-in torchvision backbones and multiclass MedMNIST workflows have reproducible public-dataset research benchmarks (not clinical validation) documented in [medcnn/docs/BENCHMARKS.md](medcnn/docs/BENCHMARKS.md) and runnable via [examples/benchmarks/run_benchmarks.py](examples/benchmarks/run_benchmarks.py):

| Input / Backbone | Status & Verified Scope |
|---|---|
| Built-in backbones (`resnet18`, `densenet121`, `efficientnet_b0`, `vgg16`) | Verified end-to-end on CPU in clean CI synthetic fixtures AND in local PneumoniaMNIST (64×64, `n = 624` test) benchmarks (`resnet18`/`densenet121` reused frozen-ImageNet linear heads; `efficientnet_b0`/`vgg16` 2-epoch `head_and_last_block` fine-tuning). Multiclass `resnet18` verified on 7-class DermaMNIST (`n = 302` test, 3-epoch `head_and_last_block`). See [BENCHMARKS.md](medcnn/docs/BENCHMARKS.md). |
| Custom factories | Register trusted local `nn.Module` factories in `medcnn/local_models.py` plus a tensor `state_dict` (`torch.load(..., weights_only=True)`). Fault-tolerant loading surfaces file/line diagnostics without crashing the app; uploaded Python code and pickled whole-model modules are never executed. |
| Datasets | `class/image.png` folders; `train/val/test` class folders; ZIP archive; or CSV manifest with optional `split` and `group_id` columns. |
| Outputs | Binary or multiclass logits or probabilities with 4D `N,C,H,W` intermediate maps and 1- or 3-channel images. |

## Documentation

- [Changelog](CHANGELOG.md): `v0.3.0`, `v0.2.0`, and `v0.1.0-beta` release history.
- [Benchmarks](medcnn/docs/BENCHMARKS.md): verified 4-backbone PneumoniaMNIST and 7-class DermaMNIST research benchmark tables and reproduction commands (see also [examples/benchmarks/README.md](examples/benchmarks/README.md)).
- [Methods and interpretation](medcnn/docs/METHODS.md): statistical controls, logit-space metrics, paired interactions, concept stability & orthogonalization, cluster bootstrap, FDR adjustment, and limitations.
- [Advanced setup and model integration](medcnn/docs/ADVANCED.md): trusted custom factories, dataset layouts, example preparation, CLI experiments, and local storage.
- [Validation report](medcnn/docs/VALIDATION.md) & [Release audit](medcnn/docs/RELEASE_AUDIT.md): historical validation and release audit evidence.

## License and attribution

Project code is MIT licensed; see [LICENSE](LICENSE). MedMNIST datasets (`PneumoniaMNIST`, `DermaMNIST`, etc.) are provided by [MedMNIST](https://github.com/MedMNIST/MedMNIST) under CC BY 4.0; cite Yang et al., *Scientific Data* 10, 41 (2023), and the source chest X-ray work by Kermany et al., *Cell* 172, 1122–1131 (2018). MedMNIST code is Apache-2.0; [Torchvision](https://github.com/pytorch/vision/blob/main/LICENSE) is BSD-3-Clause. Downloaded weights and datasets retain their own terms. Local checkpoints, imports, and caches are excluded from Git.
