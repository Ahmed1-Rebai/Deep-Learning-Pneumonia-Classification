# Pediatric Chest X-Ray Pneumonia Classification & Continuous MLOps Platform

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.9ms_CPU-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Prefect](https://img.shields.io/badge/Prefect-Orchestration-070E10?logo=prefect&logoColor=white)](https://www.prefect.io/)
[![MLflow](https://img.shields.io/badge/MLflow-Registry-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![DVC](https://img.shields.io/badge/DVC-Data_Versioning-945DD6?logo=dvc&logoColor=white)](https://dvc.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

End-to-end Deep Learning study and production MLOps prototype (**Pulmo**) for binary pneumonia detection (`NORMAL` vs. `PNEUMONIA`) on pediatric chest radiographs.

This repository compares two opposing computer vision paradigms under an identical experimental protocol — a **Custom CNN trained from scratch** vs. **MobileNetV2 with two-phase Transfer Learning** — and goes beyond single-run accuracy with **statistical testing (McNemar)**, **Grad-CAM visual interpretability**, **critical distribution-shift diagnosis**, a **45-run multi-seed ablation study**, and a **human-in-the-loop MLOps continuous learning platform** gated by a clinical safety guardrail.

---

## Table of Contents

1. [Dataset & Preprocessing](#dataset--preprocessing)
2. [Model Architectures & Training Protocol](#model-architectures--training-protocol)
3. [Test Evaluation & Critical Analysis](#test-evaluation--critical-analysis)
4. [Multi-Seed Ablation Study (45 Runs)](#multi-seed-ablation-study-45-runs)
5. [Pulmo — Continuous Learning & MLOps Platform](#pulmo--continuous-learning--mlops-platform)
6. [Repository Structure](#repository-structure)
7. [Quick Start](#quick-start)
8. [Limitations & Clinical Disclaimer](#limitations--clinical-disclaimer)

---

## Dataset & Preprocessing

Source: [Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (Kermany et al., 2018 — 5,856 pediatric JPEG radiographs, widths from 384 to 2,916 px).

Two structural challenges in the raw dataset were addressed before training:
- **Severe class imbalance (~74% `PNEUMONIA`):** A naive majority-class classifier already achieves 74% validation accuracy; therefore **Sensitivity (Recall)**, **Specificity**, and **ROC-AUC** are tracked alongside accuracy.
- **Unusable original validation split:** Only 16 images in the Kaggle `val/` folder. The original training set (5,216 images) was re-split into a **stratified 80/20 train/validation split** (`seed=42`).

| Split | `NORMAL` | `PNEUMONIA` | Total | Pneumonia Share |
| :--- | :---: | :---: | :---: | :---: |
| **Train (80%)** | 1,073 | 3,099 | **4,172** | 74.3% |
| **Validation (20%)** | 268 | 776 | **1,044** | 74.3% |
| **Test (Official Held-Out)** | 234 | 390 | **624** | 62.5% |

**Preprocessing pipeline:**
- **Resizing & Normalization:** All images unified to `224 × 224 × 3` and scaled to `[0, 1]` (plus an internal `Rescaling([-1, 1])` layer for MobileNetV2).
- **Class Weighting:** Balanced loss weighting (`NORMAL = 1.944`, `PNEUMONIA = 0.673`) penalizing errors on healthy scans ~2.9× more heavily.
- **On-the-Fly Data Augmentation (Train Only):** Random rotation (`±15°`), zoom (`±15%`), shift (`±10%`), and shear (`±10%`) generated dynamically per epoch (`4,172` unique variants every epoch, zero augmentation on validation or test).

---

## Model Architectures & Training Protocol

Both models share the exact same dataset split, optimizer (`Adam`), loss (`Binary Cross-Entropy`), batch size (`32`), `class_weight`, `EarlyStopping(patience=5)`, and `ReduceLROnPlateau(factor=0.5, patience=2)`.

| Property | Model 1: Custom CNN (from scratch) | Model 2: MobileNetV2 (Transfer Learning) |
| :--- | :--- | :--- |
| **Backbone** | 4 convolutional blocks (`32 → 64 → 128 → 256`), `Conv 3×3 + BN + MaxPool 2×2` | ImageNet-pretrained backbone (154 layers, 17 inverted residual blocks, stride-2 downsampling) |
| **Classifier Head** | `GlobalAveragePooling` → `Dense(128, ReLU)` → `Dropout(0.5)` → `Sigmoid` | `GAP + BN` → `Dropout(0.3)` → `Dense(128, ReLU)` → `Dropout(0.2)` → `Sigmoid` |
| **Total Parameters** | **423,361** (`5.0 MB`, 16× fewer than with `Flatten`) | **2,427,201** (`23 MB`, 93% ImageNet / 7% new head) |
| **Training Strategy** | 15 epochs from random weights (`lr = 1e-3`) | **Phase 1 (Feature Extraction):** 8 epochs, frozen backbone (`lr = 1e-3`)<br>**Phase 2 (Fine-Tuning):** 6 epochs, top 30 layers unfrozen, **BatchNorm frozen** (`lr = 1e-5`) |
| **Training Time (RTX 5050)** | 923 s | 888 s |

---

## Test Evaluation & Critical Analysis

### Single-Run Notebook Benchmark (624 Held-Out Test Images, Threshold = 0.50)

| Metric | Custom CNN (from scratch) | MobileNetV2 (Transfer Learning) |
| :--- | :---: | :---: |
| **Accuracy** | **84.13%** | 83.01% |
| **Precision** | **79.88%** | 78.98% |
| **Sensitivity (Recall)** | **99.74%** (1 FN / 390) | 99.23% (3 FN / 390) |
| **Specificity** | **58.12%** (98 FP / 234) | 55.98% (103 FP / 234) |
| **F1-Score** | **88.71%** | 87.95% |
| **ROC-AUC** | **0.9596** | 0.9577 |

- **Statistical Tie:** McNemar's paired test on discordant predictions (34 vs. 27 images) yields **`p = 0.44`** — the ~1-point difference on a single run is **not statistically significant**.
- **Grad-CAM Interpretability:** Saliency maps confirm that both models generally attend to pulmonary opacities on positive cases, yet occasionally activate non-pulmonary regions (shoulder, neck, diaphragm) on normal radiographs — showing that high test scores alone do not guarantee clinically sound visual reasoning.
- **Investigating the 98% Val → 84% Test Drop:** Sensitivity remains at ~99% while specificity drops sharply (`96% → 58%`). Three hypotheses were explicitly tested:
  1. *Patient leakage across train/val:* Real (`61%` of validation scans share a patient ID with train), yet removing leaked images still leaves CNN validation accuracy at `97.5%` — not the main cause.
  2. *Class prior shift (`74% → 62.5%`):* Ruled out, as specificity depends solely on negative cases.
  3. *Test `NORMAL` distribution shift:* Confirmed — median CNN score on `NORMAL` radiographs jumps from **`0.017` (validation)** to **`0.353` (test)**.
- **Threshold Calibration:** Selecting an operating threshold on validation via **Youden's J statistic** (`0.81` for MobileNetV2) reduces test false positives (`103 → 78`) while maintaining high sensitivity (`97.9%`).

---

## Multi-Seed Ablation Study (45 Runs)

Because the single-run notebook ended in a statistical tie (`p = 0.44`) while the Custom CNN showed severe validation oscillations during training, every architectural and training choice was re-evaluated across **3 random seeds (`42`, `7`, `2024`)** on the fixed test set ([`ablation/ablation_study.py`](ablation/ablation_study.py), [`ablation/results.jsonl`](ablation/results.jsonl)).

### Model 1 — Custom CNN from Scratch (21 Runs)

| Variant | Mean Test AUC | AUC Spread (3 Seeds) | Key Measured Impact |
| :--- | :---: | :---: | :--- |
| **Full Model (Reference)** | **0.903** | `0.848 – 0.931` (**0.083**) | High seed instability; notebook `0.960` not reproducible |
| Without `BatchNorm` | 0.926 | `0.916 – 0.935` | Variance `÷ 4` (`0.019`) |
| Without `Dropout` | 0.899 | `0.859 – 0.944` | Same high variance (`0.085`) |
| `Flatten` instead of `GAP` | 0.919 | `0.908 – 0.927` | **`16×` more parameters** (`6.81M` vs. `423K`) |
| Without Augmentation | 0.917 | `0.884 – 0.937` | Within baseline noise (`0.053`) |
| Without `class_weight` | 0.941 | `0.926 – 0.951` | Lower `val_loss` (`0.14` vs. `0.36`), more stable |
| Without `ReduceLROnPlateau` | 0.873 | `0.814 – 0.929` | Convergence degrades (`val_loss 0.85` vs. `0.36`) |

### Model 2 — MobileNetV2 Transfer Learning (24 Runs)

| Variant | Mean Test AUC | AUC Spread (3 Seeds) | Key Measured Impact |
| :--- | :---: | :---: | :--- |
| **Full Model (Reference)** | **0.966** | `0.962 – 0.972` (**0.010**) | **8× more stable** than CNN; mean specificity **64.0%** |
| Without ImageNet Weights | **0.521** | `0.511 – 0.539` | **CRITICAL:** collapses to majority class (`0%` specificity) |
| Fine-Tuning at `lr = 1e-3` | **0.646** | `0.479 – 0.958` | **CRITICAL:** destroys pretrained filters (`-0.32` AUC) |
| Without Augmentation | 0.957 | `0.956 – 0.960` | Specificity drops **`-17 pts`** (`47.0%` vs. `64.0%`) |
| Without `class_weight` | 0.967 | `0.963 – 0.970` | Specificity drops **`-7 pts`** (`57.4%` vs. `64.0%`) |
| Unfrozen `BatchNorm` | 0.962 | `0.953 – 0.969` | Specificity drops **`-10 pts`** (`54.1%` vs. `64.0%`) |
| Without Fine-Tuning | 0.966 | `0.965 – 0.967` | Higher `val_loss` (`+0.02`), neutral on test AUC |
| Without `Dropout` | 0.968 | `0.964 – 0.972` | Marginal on test (`ΔAUC ≤ 0.002`) |

> **Final Model Selection:** Although the Custom CNN tied MobileNetV2 on a single run, multi-seed testing reveals severe instability (`0.848–0.931` AUC, `12%` mean specificity). **MobileNetV2** is selected for production deployment (`0.962–0.972` AUC, `64%` mean specificity).

---

## Pulmo — Continuous Learning & MLOps Platform

To move beyond a static notebook, the selected MobileNetV2 model is deployed inside **Pulmo** (`plateforme/`), a containerized human-in-the-loop platform where clinician decisions become training labels and automatically trigger guarded retraining cycles.

### Automated MLOps Loop

1. **Ingestion (`FastAPI`):** Radiographs arrive via `POST /api/radios`.
2. **Inference (`ONNX Runtime` + `Grad-CAM`):** Exported ONNX model scores each X-ray in **`1.9 ms` on CPU** (vs. `121 ms` in direct Keras, with **`0 / 624`** prediction changes on the test set) using the calibrated `0.81` threshold, paired with on-demand Grad-CAM heatmaps.
3. **Clinician Decision (`Web UI`):** Radiologists review the X-ray (with optional blind mode before seeing the AI score) and record `NORMAL` or `PNEUMONIA`.
4. **Data Versioning (`SQLite` + `DVC`):** Decisions are stored locally and each new retraining batch is fingerprinted with DVC (`52 MB` batch tracked as a 5-line `.dvc` pointer outside Git).
5. **Orchestrated Retraining & Guardrail (`Prefect` + `MLflow` + `Docker`):** Once the decision threshold is reached (`2,000` in production, `200` for demo cycles), Prefect runs a 6-task GPU fine-tuning flow (`1 min 26 s`, mixing 1 new scan per 3 replay scans to prevent catastrophic forgetting) and logs the challenger in MLflow.
   - **Clinical Guardrail:** A challenger replaces the active `@champion` **only if** held-out test `AUC` does not regress **and** `Sensitivity ≥ 95%`. Otherwise it is automatically rejected (e.g., Version 3 achieved higher `AUC = 0.965` but dropped to `93.1%` sensitivity and was automatically blocked).

### Platform Captures

#### Clinician Reading Screen & On-Demand Grad-CAM
![Pulmo Clinician Reading Interface with Grad-CAM](assets/pulmo-reading-gradcam.png)

#### Model Health Monitoring Dashboard (Retraining Counter, Disagreement Rate & Uncertainty Zone)
![Pulmo Model Health Dashboard](assets/pulmo-monitoring-dashboard.png)

#### Automated 6-Task Retraining Flow in Prefect & Champion/Challenger Registry in MLflow
| Prefect Orchestration (`1m 26s`, 6 tasks) | MLflow Model Registry (`@champion` vs. `@challenger`) |
| :---: | :---: |
| ![Prefect Retraining Flow](assets/prefect-retraining-flow.png) | ![MLflow Model Registry](assets/mlflow-model-registry.png) |

---

## Repository Structure

```text
.
├── Projet_CNN_Pneumonia_Classification.ipynb   # Main Deep Learning notebook (EDA, training, test, Grad-CAM)
├── ablation/
│   ├── ablation_study.py                       # 45-run multi-seed ablation benchmark (CNN & MobileNetV2)
│   └── results.jsonl                           # Raw experimental metrics for all 45 runs
├── models/
│   ├── cnn_maison_pneumonia.keras              # Trained Custom CNN weights (5.0 MB)
│   └── mobilenetv2_pneumonia.keras             # Trained MobileNetV2 weights (23 MB)
├── plateforme/                                 # Pulmo continuous learning & MLOps stack
│   ├── app.py                                  # FastAPI backend & REST endpoints
│   ├── ia.py                                   # ONNX Runtime inference & Keras Grad-CAM
│   ├── flux.py                                 # 6-task Prefect retraining flow
│   ├── reentrainement.py                       # Fine-tuning with replay buffer & clinical guardrail
│   ├── mlops.py                                # DVC batch versioning, ONNX export & MLflow registry
│   ├── static/index.html                       # Clinician reading & monitoring dashboard UI
│   ├── compose.yml                             # 4-service Docker Compose stack (API, Worker, Prefect, MLflow)
│   ├── docker.sh                               # One-command Docker launcher / reset / stop
│   └── docker/                                 # Dockerfile & pinned Python requirements
├── docs/
│   ├── FICHE_TECHNIQUE_CNN_MAISON.md           # Layer-by-layer technical sheet (Custom CNN)
│   └── FICHE_TECHNIQUE_MOBILENETV2.md          # Layer-by-layer technical sheet (MobileNetV2)
├── assets/                                     # README showcase screenshots
└── README.md
```

---

## Quick Start

### 1. Run the Deep Learning Notebook
```bash
pip install tensorflow numpy pandas opencv-python matplotlib scikit-learn jupyter
jupyter notebook Projet_CNN_Pneumonia_Classification.ipynb
```
*(The notebook downloads and extracts the Kaggle Chest X-Ray dataset into `chest_xray/`.)*

### 2. Reproduce the 45-Run Ablation Study
```bash
python ablation/ablation_study.py
```

### 3. Launch the Pulmo MLOps Stack (Docker)
```bash
bash plateforme/docker.sh
```
This starts all 4 services:
- **Pulmo Clinical UI:** `http://localhost:8000`
- **MLflow Model Registry:** `http://localhost:5000`
- **Prefect Orchestration UI:** `http://localhost:4200`

To stop the stack cleanly:
```bash
bash plateforme/docker.sh --arreter
```

---

## Limitations & Clinical Disclaimer

- **Single-center pediatric cohort:** Trained and tested solely on Kermany et al. (2018) pediatric radiographs; external validation on adult and multi-center datasets (e.g., CheXpert, NIH ChestX-ray14) is required before any clinical use.
- **Patient-level splitting:** The initial stratified split is image-level (`61%` patient overlap between train and validation); future iterations should enforce strict patient-grouped splitting (`GroupKFold`).
- **Prototype status:** Pulmo is an academic research prototype and **not** a certified medical device. It must not be used for real clinical diagnosis.

---

## Author & Acknowledgments

- **Author:** Ahmed Rebai — Computer Engineering (I2), Faculty of Sciences of Sfax (FSS), 2026–2027
- **Supervisors:** Prof. Emna Fendri & Prof. Sahar Dammak (*Deep Learning* course)
