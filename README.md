# GeoShift

[![CI](https://github.com/souro26/geoshift/actions/workflows/ci.yml/badge.svg)](https://github.com/souro26/geoshift/actions/workflows/ci.yml)

**Geographic domain-generalization, uncertainty calibration, and selective prediction for everyday object classification (`MLap/GeoDE`).**

- **Live Demo (AWS Lambda):** https://znppbayhfjlzw5ttdhb73xpr6q0fddkf.lambda-url.ap-south-1.on.aws/
- **Interactive API Docs (Swagger):** https://znppbayhfjlzw5ttdhb73xpr6q0fddkf.lambda-url.ap-south-1.on.aws/docs

GeoShift measures how reliably pretrained vision models generalize when evaluated on a **completely unseen geographic region**—and serves a containerized **FastAPI + Pydantic** inference app on AWS Lambda that abstains on low-confidence inputs instead of guessing wrong.

---

## 1. Problem & Experimental Design

Standard random train/test splits hide geographic bias. GeoShift evaluates **leave-one-region-out** generalization across [`MLap/GeoDE`](https://huggingface.co/datasets/MLap/GeoDE) (pinned revision `acbae31823b22f84c3bbb11585d37d50aabaac44`):

- **Dataset:** `61,925` everyday object photographs in the Hugging Face mirror across **40 object classes**, **6 geographic regions**, and **43 raw countries** *(the original GeoDE paper reports ~61,940 images; this repository documents and pins the verified 61,925-sample mirror)*.
- **6 Geographic Holdouts:** For each target region (`Africa`, `Americas`, `EastAsia`, `Europe`, `SouthEastAsia`, `WestAsia`), all samples from that region are strictly held out for OOD testing. The remaining 5 regions are split `85% / 15%` (stratified by `label × region`, `seed=42`) into training and in-distribution validation.
- **Leak-Free Threshold Calibration:** Both temperature scaling (`T`) and selective-prediction confidence thresholds are calibrated **strictly on in-distribution validation logits**—never on the held-out test fold—and then evaluated on the unseen region.
- **Backbones Compared:** Parameter-matched ImageNet-pretrained models trained with shuffled mini-batch linear probes:
  - **CNN (Champion):** `resnet50` (~25.6M params, 2048-d features)
  - **Vision Transformer (Challenger):** `swin_t` (~28.3M params, 768-d features)

---

## 2. Key Findings (6-Fold Leave-One-Region-Out)

### A. ResNet-50 (CNN) vs. Swin-Tiny (Vision Transformer)

| Held-Out Region | ResNet-50 In-Dist | ResNet-50 OOD | ResNet-50 Gap | Swin-T In-Dist | Swin-T OOD | Swin-T Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Africa** | 91.97% | **87.81%** | +4.16 pp | 91.86% | 87.68% | +4.18 pp |
| **EastAsia** | 91.31% | 88.91% | +2.40 pp | 91.35% | **89.14%** | +2.22 pp |
| **SouthEastAsia** | 90.65% | 89.66% | +0.99 pp | 91.12% | **89.86%** | +1.26 pp |
| **Americas** | 91.57% | **91.21%** | +0.36 pp | 91.47% | 91.00% | +0.47 pp |
| **WestAsia** | 91.00% | 91.03% | -0.03 pp | 91.64% | **91.38%** | +0.26 pp |
| **Europe** | 91.28% | 91.59% | -0.31 pp | 91.09% | **91.92%** | -0.83 pp |
| **6-Fold Mean** | **91.30%** | **90.03%** | **+1.26 pp** | **91.42%** | **90.16%** | **+1.26 pp** |

- **Asymmetric geographic shift:** Both architectures generalize well to `Europe` (slightly exceeding rest-of-world validation) while suffering their steepest drops on `Africa` (`~4.2 pp`) and `EastAsia` (`~2.2–2.4 pp`).

### B. Per-Class Failure Analysis (Held-Out: Africa)

Aggregate accuracy hides severe collapse on culturally and regionally distinct object categories:

| Object Class | ResNet-50 In-Dist → OOD (Drop) | Swin-T In-Dist → OOD (Drop) |
| :--- | :---: | :---: |
| `religious_building` | 87.65% → 64.35% (**-23.31 pp**) | 91.98% → 54.35% (**-37.63 pp**) |
| `bus` | 96.91% → 76.25% (**-20.66 pp**) | 98.15% → 72.50% (**-25.65 pp**) |
| `fence` | 88.32% → 65.84% (**-22.49 pp**) | 88.32% → 66.77% (**-21.55 pp**) |
| `storefront` | 87.73% → 76.14% (**-11.59 pp**) | 87.12% → 74.51% (**-12.61 pp**) |

**Deployment Rationale (Why ResNet-50 is Champion):** Although `swin_t` edges out `resnet50` in mean OOD accuracy (`90.16%` vs `90.03%`, `+0.13 pp`), `resnet50` achieves **2.4× better OOD calibration on Africa** (`ECE 0.0081` vs `0.0196`) and avoids `swin_t`'s severe `-37.63 pp` collapse on African `religious_building`. Both heads are bundled in `models/serving/` so deployment can switch backbones via environment variables without code changes.

![ResNet-50 and Swin-T Africa comparison](outputs/figures/cnn_vs_vit_africa.png)

### C. Calibration & Selective Prediction

- **In-distribution temperature scaling does not automatically transfer OOD:** Because frozen-backbone linear probes are already well-calibrated in-distribution, LBFGS temperature scaling yields `T < 1` (`0.914–0.965` for ResNet-50; `0.926–1.006` for Swin-T). Sharpening logits improves `Europe`/`Americas` ECE, **but worsens Africa OOD ECE** (`0.0081 → 0.0183` for ResNet-50; `0.0196 → 0.0225` for Swin-T).
- **Selective prediction reliably recovers OOD accuracy:** Rejecting low-confidence predictions boosts accuracy across all 6 held-out regions:
  - **ResNet-50 (6-fold mean):** `90.03%` (100% cov) → **`94.41%`** (90% cov) → **`96.98%`** (80% cov)
  - **Swin-T (6-fold mean):** `90.16%` (100% cov) → **`94.54%`** (90% cov) → **`97.09%`** (80% cov)
  - **Africa (ResNet-50):** `87.81%` (100% cov) → **`92.41%`** (90% cov) → **`95.31%`** (80% cov)

![Regional generalization gap](outputs/figures/regional_generalization_gap.png)

![Selective prediction curves](outputs/figures/selective_prediction_curves.png)

---

## 3. Repository Structure

```text
geoshift/
├── .github/workflows/ci.yml        # GitHub Actions CI (ruff + pytest)
├── Dockerfile                      # Dual-ready local Docker & AWS Lambda Web Adapter container
├── pyproject.toml                  # Package metadata & optional dependency groups
├── configs/                        # YAML configs for data, models, training, evaluation, inference
├── assets/samples/                 # Lightweight sample photos for one-click web UI testing
├── models/serving/                 # Tracked compact serving heads (330 KB ResNet-50, 125 KB Swin-T) + ID thresholds
├── scripts/
│   ├── run_data_pipeline.py        # Stream metadata, clean, validate, profile, build 6 manifests
│   ├── extract_features.py         # Single-pass O(1)-chunked GPU feature extractor
│   ├── run_linear_probe.py         # 6-fold shuffled linear probe training & evaluation
│   ├── run_reliability_eval.py     # Validation temperature scaling, ECE/Brier/NLL, selective prediction
│   ├── export_serving_artifacts.py # Export compact serving heads & ID-only reliability metadata
│   ├── analyze_results.py          # Per-class drop analysis & matplotlib charts
│   ├── compare_models.py           # Side-by-side CNN vs ViT Africa failure chart
│   └── smoke_test_geode.py         # Live Hugging Face smoke test
├── src/geoshift/
│   ├── data/                       # GeoDE adapter, ingestion, cleaning, validation, splits, dataset
│   ├── models/                     # Unified GeoClassifier (resnet50, convnext_tiny, efficientnet_b0, swin_t)
│   ├── training/                   # AMP training/validation loop & atomic checkpointing
│   ├── evaluation/                 # Classification metrics, ECE, Brier, NLL, selective prediction
│   ├── inference/                  # Calibrated GeoShiftPredictor with validation-derived abstention
│   └── api/                        # FastAPI + Pydantic service, web UI (/), and live /metrics monitor
└── tests/                          # 171 unit & integration tests across all modules
```
