# MedCNN Inspector (v0.2.0)

MedCNN Inspector is a local workbench and headless CLI for mechanistic interpretability of trained **2D PyTorch classification CNNs**. Import a trusted tensor `state_dict`, pair it with an image dataset, inspect 4D feature maps and confident false positives, and run controlled, reproducible interventions with statistical diagnostics. Optional ResNet-18 and DenseNet-121 pneumonia classifiers are supported as local examples.

> **Research use only:** MedCNN Inspector is **not clinically validated** and is **not intended for medical diagnosis or patient care**. Association, linear decodability, and intervention sensitivity are distinct quantities; internal activation edits can be out of distribution and do not establish clinical or biological disease mechanisms.

![Unified model and dataset workspace](medcnn/docs/medcnn_workspace.png)

![General dataset experiment controls](medcnn/docs/medcnn_dataset_experiments.png)

## Install → Launch → Import Model → Import Dataset → Analyze

Use **Python 3.14** for the pinned lock file (package supports Python >=3.10). From the `MedCNN-Inspector/` directory:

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

**Launch does not train or prepare pneumonia models.** Missing example checkpoints show as unavailable; you can import your own model and dataset immediately. Set `MEDCNN_WORKSPACE_DIR` to redirect default `workspace_registry/`, `workbench_cache/`, and `cache/data/` paths to another directory.

## Key Capabilities in v0.2.0

- **Statistical & mechanistic rigor:**
  - **Probability + logit-space tracking:** Per-image rows and summaries record both target-class probability shifts and logit-space shifts (`baseline_logit`, `intervened_logit`, `logit_effect`, `paired_logit_control_difference`) so interventions masked by sigmoid/softmax saturation remain visible.
  - **Standardized effect sizes & permutation tests:** Paired Cohen's $d_z$, two-sided paired sign-flip permutation p-values (exact for $n \le 12$, deterministic Monte Carlo for $n > 12$), and Benjamini–Hochberg FDR `fdr_q_value` adjustment across multi-run sweeps.
  - **Cluster-aware bootstrap:** Automatically resamples at the `group_id` (patient/group) cluster level when supplied group IDs span multiple images (`bootstrap_unit="group_id"`), falling back cleanly to `image_id` otherwise.
  - **Resample ablation baseline:** Alongside `zero` and `training_mean`, `"resample"` replaces selected channels with a training-split reference image's spatial activation map, preserving spatial structure closer to the activation manifold.
  - **Concept Explorer null-label control:** `fit_concept()` runs a deterministic shuffled-label permutation baseline on the same digest-disjoint train/eval split (`null_eval_accuracy_mean`, `null_eval_auc_mean`, `decodability_above_null`).
  - **Channel-ranking stability & reused-module guard:** Training-only ranking stability across repeated draws (reporting every channel including zero-frequency channels) and per-forward hook guards blocking ambiguous edits to modules invoked more than once per forward pass.
- **Feature Discovery & Activation Patching workflow:**
  - Browse confident false positives across the entire extracted sample using each binary checkpoint's saved validation threshold (or `argmax` when absent), switch between paired test images and uploaded images, and click **Use as patch donor** to hand off any example directly into single-channel Activation Patching.
- **Reproducibility, Provenance & Saved Experiments Archive:**
  - Every saved run writes `provenance.json` (schema v2.0: package version, UTC timestamp, git commit, device, library versions, checkpoint SHA-256, dataset split counts, and config fingerprint) alongside `config.json`, `summary.json`, and CSV/PNG outputs without perturbing deterministic 16-char config fingerprints.
  - Reopen completed `ablation`, `patching`, `concept`, and `ranking_stability` runs read-only from **Workspace → Saved experiments** (or `/?view=saved`) without loading models or running inference. Legacy v0.1.0-beta archives remain readable.
- **CPU performance & custom-factory onboarding:**
  - Batched CPU inference with cached baselines/activation maps delivers ~3–8× speedups on multi-trial runs while preserving numerical equivalence.
  - Fault-tolerant `medcnn/local_models.py` loading surfaces file/line diagnostics in **Add Model** and **Manage** without crashing the app, and `load_model()` / `register_model()` report actionable diagnostics for key mismatches, classifier head class-count mismatches, non-2D outputs, or zero-4D-layer models.

## Headless CLI (`medcnn-run`)

Run the exact same core experiment, sweep, and provenance comparison engine headlessly (via `medcnn-run` after install, or `python -m medcnn.cli`):

```powershell
# Single experiment (ablation with zero/training_mean/resample, patching, concept, or ranking_stability)
.\.venv\Scripts\python.exe -m medcnn.cli experiment --config examples/cli_experiment_example.json --out-dir workspace_registry

# Multi-layer / multi-baseline sweep with Benjamini-Hochberg FDR q-values
.\.venv\Scripts\python.exe -m medcnn.cli sweep --config examples/cli_sweep_example.json --out-dir workspace_registry

# Compare two saved runs (separating material spec diffs from environment version drift)
.\.venv\Scripts\python.exe -m medcnn.cli compare workspace_registry/experiments/<run_a> workspace_registry/experiments/<run_b>
```

See [examples/cli_experiment_example.json](examples/cli_experiment_example.json) and [examples/cli_sweep_example.json](examples/cli_sweep_example.json).

## Architecture Validation Status & Inputs

| Input / Backbone | Status & Accepted Form |
|---|---|
| Built-in backbones (trained examples) | **ResNet-18** and **DenseNet-121** validated with trained local PneumoniaMNIST checkpoints (`medcnn_runs/`). |
| Built-in backbones (compatibility) | **EfficientNet-B0** and **VGG-16** validated end-to-end on synthetic multiclass fixtures (4D discovery, patching, concept probes, interactions, dataset experiments). Trained medical performance is not established. |
| Custom factories | Register trusted local `nn.Module` factories in `medcnn/local_models.py` plus a tensor `state_dict` (`torch.load(..., weights_only=True)`). Uploaded Python code and pickled whole-model modules are never executed. |
| Datasets | `class/image.png` folders; `train/val/test` class folders; ZIP archive; or CSV manifest with optional `split` and `group_id` columns. |
| Outputs | Binary or multiclass logits or probabilities with 4D `N,C,H,W` intermediate maps and 1- or 3-channel images. |

## Documentation

- [Changelog](CHANGELOG.md): v0.2.0 and v0.1.0-beta release history.
- [Advanced setup and model integration](medcnn/docs/ADVANCED.md): trusted custom factories, dataset layouts, example preparation, CLI experiments, and local storage.
- [Methods and interpretation](medcnn/docs/METHODS.md): statistical controls, logit-space metrics, cluster bootstrap, FDR adjustment, resample ablation, null probes, and limitations.
- [Validation report](medcnn/docs/VALIDATION.md): executed tests and saved-model checks.
- [Release audit](medcnn/docs/RELEASE_AUDIT.md): v0.1.0-beta release audit evidence and verification gate.

## License and attribution

Project code is MIT licensed; see [LICENSE](LICENSE). PneumoniaMNIST is provided by [MedMNIST](https://github.com/MedMNIST/MedMNIST) under CC BY 4.0; cite Yang et al., *Scientific Data* 10, 41 (2023), and the source chest X-ray work by Kermany et al., *Cell* 172, 1122–1131 (2018). MedMNIST code is Apache-2.0; [Torchvision](https://github.com/pytorch/vision/blob/main/LICENSE) is BSD-3-Clause. Downloaded weights and datasets retain their own terms. Local checkpoints, imports, and caches are excluded from Git.
