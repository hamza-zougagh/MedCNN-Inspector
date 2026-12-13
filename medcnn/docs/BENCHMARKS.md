# MedCNN Inspector — Verified Multi-Backbone & Multiclass Benchmarks

> **Methodological & Clinical Disclaimer:** MedCNN Inspector is a research workbench only. It is **not clinically validated** and is **not intended for medical diagnosis or clinical decision-making**. Held-out benchmark accuracy/ROC-AUC, observational activation associations, linear probe decodability, direction stability, and controlled intervention sensitivities (ablation, patching, concept shifts, paired nonadditivity) do **not** establish biological or clinical disease mechanisms.

All benchmarks below were executed with real PyTorch inference on CPU using [`examples/benchmarks/run_benchmarks.py`](../../examples/benchmarks/run_benchmarks.py) and summarized read-only via [`medcnn/reporting.py`](../reporting.py). No binary checkpoints (`.pt`) or raw datasets (`.npz`) are tracked in git; every command below reproduces the full pipeline into a gitignored output directory.

---

## 1. 4-Backbone PneumoniaMNIST Benchmark (Binary, 64×64, Held-Out Test `n = 624`)

### Training Protocol & Held-Out Performance

All four built-in torchvision backbones were evaluated on the exact same 624-image held-out PneumoniaMNIST test split (`seed = 42`, `input_size = 64×64`). `resnet18` and `densenet121` reuse the existing frozen-ImageNet linear-head checkpoints from `medcnn_runs/`; `efficientnet_b0` and `vgg16` were fine-tuned on CPU (`head_and_last_block`, pretrained ImageNet weights, AdamW `lr = 1e-3`, `batch_size = 32`, `epochs = 2`, stratified `train = 600` / `val = 200` subsamples for CPU time-boxing, evaluated on all `624` test images).

| Backbone | Factory | Final Editable 4D Layer | Training Scope | Epochs | CPU Train Time | CPU Sweep Time | Test `n` | Test ROC-AUC | Test Accuracy | Balanced Acc |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `densenet121` | `medical_densenet121` | `backbone.features.denseblock4` | Frozen ImageNet + linear head (reused) | 0 (reused) | 0.00 s | 27.97 s | 624 | **0.9767** | 0.8958 | 0.8714 |
| `resnet18` | `medical_resnet18` | `backbone.layer4` | Frozen ImageNet + linear head (reused) | 0 (reused) | 0.00 s | 23.79 s | 624 | **0.9710** | 0.8910 | 0.8615 |
| `vgg16` | `vgg16` | `features.28` | Pretrained `head_and_last_block` | 2 | 127.16 s | 48.57 s | 624 | **0.9438** | 0.7484 | 0.6671 |
| `efficientnet_b0` | `efficientnet_b0` | `features.8` | Pretrained `head_and_last_block` | 2 | 23.16 s | 10.68 s | 624 | **0.9273** | 0.8205 | 0.7735 |

### Real-Inference Interpretability Sweep (`sample_size = 24`, `repeats = 2`, `reference_size = 32`, `bootstrap_draws = 200`, `seed = 42`)

Benjamini–Hochberg FDR (`Prob BH-q`, `Logit BH-q`) is computed across all 20 runs in the combined comparison table.

| Backbone | Kind | Baseline | Prob Δ | Prob Ctrl Δ | Prob BH-q | Logit Δ | Logit Ctrl Δ | Logit BH-q | Concept Stability (cos) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet18` | `ablation` | `zero` | -0.0198 | -0.0146 | 0.0145 | -0.5226 | -0.3211 | 0.0009 | — |
| `resnet18` | `ablation` | `training_mean` | -0.0064 | -0.0093 | 0.1865 | -0.2333 | -0.1885 | 0.0413 | — |
| `resnet18` | `ablation` | `resample` | -0.0117 | -0.0145 | 0.0478 | -0.1979 | -0.1512 | 0.2087 | — |
| `resnet18` | `interaction` | `resample` | -0.0016 | +0.0010 | 1.0000 | -0.0000 | -0.0000 | 1.0000 | — |
| `resnet18` | `concept` | `zero` | +0.0089 | +0.0170 | 0.0003 | +0.2067 | +0.4223 | 0.0003 | 0.273 |
| `densenet121` | `ablation` | `zero` | -0.0050 | -0.0030 | 0.2677 | -0.1516 | -0.1210 | 0.0068 | — |
| `densenet121` | `ablation` | `training_mean` | +0.0003 | +0.0026 | 0.3537 | +0.0347 | +0.0948 | 0.0413 | — |
| `densenet121` | `ablation` | `resample` | -0.0004 | +0.0017 | 0.5874 | +0.0062 | +0.0782 | 0.2641 | — |
| `densenet121` | `interaction` | `resample` | -0.0000 | +0.0000 | 1.0000 | -0.0000 | -0.0000 | 1.0000 | — |
| `densenet121` | `concept` | `zero` | +0.1442 | +0.1574 | 0.0003 | +4.5415 | +5.8440 | 0.0003 | 0.843 |
| `efficientnet_b0` | `ablation` | `zero` | -0.0003 | -0.0002 | 0.5696 | -0.0090 | -0.0062 | 0.1935 | — |
| `efficientnet_b0` | `ablation` | `training_mean` | +0.0008 | +0.0007 | 0.0089 | +0.0031 | +0.0030 | 0.5299 | — |
| `efficientnet_b0` | `ablation` | `resample` | +0.0011 | +0.0012 | 0.0416 | +0.0039 | +0.0045 | 0.4078 | — |
| `efficientnet_b0` | `interaction` | `resample` | -0.0000 | -0.0000 | 1.0000 | +0.0000 | +0.0000 | 1.0000 | — |
| `efficientnet_b0` | `concept` | `zero` | +0.0049 | +0.0053 | 0.0003 | +0.0402 | +0.0512 | 0.0003 | 0.706 |
| `vgg16` | `ablation` | `zero` | -0.0155 | -0.0155 | 0.0003 | -0.8686 | -0.8686 | 0.0003 | — |
| `vgg16` | `ablation` | `training_mean` | -0.0155 | -0.0155 | 0.0003 | -0.8686 | -0.8686 | 0.0003 | — |
| `vgg16` | `ablation` | `resample` | +0.0071 | +0.0071 | 0.3367 | -0.4572 | -0.4572 | 0.0003 | — |
| `vgg16` | `interaction` | `resample` | -0.0026 | -0.0026 | 0.1911 | +0.0959 | +0.0959 | 0.0003 | — |
| `vgg16` | `concept` | `zero` | +0.0031 | +0.0032 | 0.0003 | +0.0327 | +0.0326 | 0.0003 | 0.893 |

**Key methodological observations:**
- **Logit additivity vs. nonlinear classifier heads:** In `resnet18`, `densenet121`, and `efficientnet_b0`, the final 4D conv layer feeds directly into Global Average Pooling followed by a single linear layer, so logit-space nonadditivity is floating-point zero ($\approx 10^{-7}$), while probability-space nonadditivity can still be nonzero due to sigmoid/softmax saturation. In `vgg16`, `features.28` feeds into a nonlinear ReLU + MaxPool + 3-layer MLP head, yielding genuine logit-space nonadditivity (`+0.0959`, BH-FDR `q = 0.0003`).
- **Baseline sensitivity:** Across `resnet18` and `densenet121`, `zero` ablation induces larger logit shifts than `training_mean` or spatial `resample` ablation, underscoring the importance of reporting manifold-closer baselines alongside zero ablation.

---

## 2. Multiclass MedMNIST Benchmark (`dermamnist`, 7 Classes, 64×64)

### Dataset & Training Protocol

- **Dataset:** `dermamnist` (64×64 RGB, 7 classes) imported through `medcnn/catalog.py` with strict cross-split pixel-digest deduplication (`train = 679`, `val = 176`, `test = 302`).
- **Model & Training:** `resnet18` (pretrained ImageNet weights, `head_and_last_block`, AdamW `lr = 1e-3`, `batch_size = 32`, `epochs = 3`, `seed = 42`, target layer `layer4`).
- **CPU Runtime:** **24.26 s** training + **8.81 s** interpretability sweep (6 experiments).
- **Held-Out Multiclass Metrics (`n = 302`):** Macro OVR ROC-AUC = **0.8826**, Accuracy = **0.5563**, Balanced Accuracy = **0.5562**.

### Multiclass Interpretability Sweep (`target_class = 1`, `sample_size = 24`, `repeats = 2`, `reference_size = 32`, `bootstrap_draws = 200`, `seed = 42`)

| Kind | Layer | Baseline | Prob Δ | Prob Ctrl Δ | Prob BH-q | Logit Δ | Logit Ctrl Δ | Logit BH-q | Concept Stability (cos) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ablation` | `layer4` | `zero` | -0.0108 | -0.0059 | 0.0003 | -0.0718 | -0.0152 | 0.4569 | — |
| `ablation` | `layer4` | `training_mean` | +0.0093 | +0.0071 | 0.0122 | +0.1201 | +0.1037 | 0.0003 | — |
| `ablation` | `layer4` | `resample` | +0.0151 | +0.0121 | 0.0334 | +0.1517 | +0.1352 | 0.0006 | — |
| `patching` | `layer4` | `zero` | +0.0008 | +0.0009 | 0.2596 | -0.0015 | -0.0010 | 1.0000 | — |
| `interaction` | `layer4` | `resample` | +0.0001 | +0.0001 | 0.1920 | +0.0000 | +0.0000 | 1.0000 | — |
| `concept` | `layer4` | `zero` | +0.0126 | +0.0130 | 0.0003 | +0.1268 | +0.1305 | 0.0003 | 0.878 |

---

## 3. Exact Reproduction Commands

### Offline Synthetic Smoke Check (CI-Safe, Zero Network, < 15s)
```bash
python examples/benchmarks/run_benchmarks.py --smoke-test --out-dir medcnn_runs/smoke_check
```

### 4-Backbone PneumoniaMNIST Benchmark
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

### Multiclass DermaMNIST Benchmark (7 Classes)
```bash
python examples/benchmarks/run_benchmarks.py \
  --suite multiclass --dataset dermamnist --multiclass-arch resnet18 \
  --out-dir medcnn_runs/benchmarks_v030 \
  --epochs 3 --batch-size 32 --lr 1e-3 --seed 42 \
  --train-scope head_and_last_block --pretrained \
  --max-train 700 --max-val 210 --max-test 350 \
  --sample-size 24 --repeats 2 --reference-size 32 --bootstrap-draws 200
```
