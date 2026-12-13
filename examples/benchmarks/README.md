# MedCNN Inspector — Reproducible Benchmark Runner

[`run_benchmarks.py`](run_benchmarks.py) runs end-to-end, reproducible CPU benchmarks using the exact same `medcnn` catalog, experiment, and reporting APIs as the workbench and CLI. All checkpoints, registries, archives, and report bundles are written strictly under `--out-dir` (default `medcnn_runs/benchmarks_v030`, which is gitignored).

> **Research benchmarks only:** These benchmarks evaluate public MedMNIST datasets to verify cross-architecture compatibility and interpretability workflows. They do **not** constitute clinical validation and are not intended for medical diagnosis.

## Quick Commands

### 1. Fast Offline Smoke Check (Zero Network, CI-Safe)
Exercises both binary and multiclass pipelines on tiny deterministic synthetic datasets (`1` epoch, `16×16` images) and exports full `report.md`, `report.html`, `comparison_table.csv`, and `provenance.json` bundles:

```bash
python examples/benchmarks/run_benchmarks.py --smoke-test --out-dir medcnn_runs/smoke_check
```

### 2. 4-Backbone PneumoniaMNIST Suite (`resnet18`, `densenet121`, `efficientnet_b0`, `vgg16`)
By default, reuses existing compatible local checkpoints in `medcnn_runs/resnet18_full/model.pt` and `medcnn_runs/densenet121_full/model.pt` when present (pass `--no-reuse-existing` to train all backbones fresh):

```bash
python examples/benchmarks/run_benchmarks.py \
  --suite pneumonia \
  --architectures resnet18 densenet121 efficientnet_b0 vgg16 \
  --out-dir medcnn_runs/benchmarks_v030 \
  --epochs 2 --batch-size 32 --lr 1e-3 --seed 42 \
  --train-scope head_and_last_block --pretrained \
  --max-train 600 --max-val 200 \
  --sample-size 24 --repeats 2 --reference-size 32 --bootstrap-draws 200
```

### 3. Multiclass MedMNIST Suite (`dermamnist`, `bloodmnist`, or `organamnist`)
Imports the dataset via `medcnn/catalog.py` with strict cross-split deduplication, trains a multiclass CNN, evaluates held-out macro OVR ROC-AUC & accuracy, and runs `ablation` (`zero`/`training_mean`/`resample`), `patching`, `concept`, and `interaction` sweeps:

```bash
python examples/benchmarks/run_benchmarks.py \
  --suite multiclass --dataset dermamnist --multiclass-arch resnet18 \
  --out-dir medcnn_runs/benchmarks_v030 \
  --epochs 3 --batch-size 32 --lr 1e-3 --seed 42 \
  --train-scope head_and_last_block --pretrained \
  --max-train 700 --max-val 210 --max-test 350 \
  --sample-size 24 --repeats 2 --reference-size 32 --bootstrap-draws 200
```

## Key CLI Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--suite` | `all` | `pneumonia`, `multiclass`, or `all` |
| `--architectures` | `resnet18 densenet121 efficientnet_b0 vgg16` | Backbones for the pneumonia suite |
| `--dataset` | `dermamnist` | Multiclass MedMNIST dataset (`dermamnist`, `bloodmnist`, `organamnist`) |
| `--multiclass-arch` | `resnet18` | Backbone for the multiclass suite |
| `--out-dir` | `medcnn_runs/benchmarks_v030` | Output directory for checkpoints, registries, and reports |
| `--train-scope` | `head_and_last_block` | Trainable parameters (`head`, `head_and_last_block`, or `full`) |
| `--pretrained` | `False` | Initialize from Torchvision ImageNet weights |
| `--no-reuse-existing` | `reuse_existing=True` | Force retraining instead of reusing `medcnn_runs/*_full/model.pt` |
| `--smoke-test` | `False` | Offline synthetic binary + multiclass smoke verification |

See [medcnn/docs/BENCHMARKS.md](../../medcnn/docs/BENCHMARKS.md) for verified benchmark tables and methodological notes.
