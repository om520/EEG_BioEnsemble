# Robust Clinical EEG Seizure Detection Pipeline (v2)

This repository implements a dual-branch, physiologically grounded Deep Learning pipeline for epileptic seizure detection on continuous scalp EEG (CHB-MIT). Every neural seizure proposal (Branch 1) is audited by a training-free, patient-relative clinical EEG biomarker and artifact validation engine (Branch 2).

---

## Quick Start

### Option A: Docker
1. Clone the repository and enter `pipeline/`
2. Run: `docker-compose up --build` (or `docker-compose -f docker-compose.yml -f docker-compose.gpu.yml up --build` for NVIDIA GPU)

### Option B: Local Python Environment
1. Install dependencies: `pip install -r requirements.txt`
2. Run unit/integration tests: `python tests_pipeline.py`
3. Train Branch 1 models on `chb01` (event/file-level split, causal z-score normalization, sample-level U-Net masks): `python train.py`
4. Run end-to-end detection on a recording: `python main.py --patient chb01 --file chb01_03.edf`
5. Run the 5-hour held-out evaluation + A1–A5 ablations: `python evaluate_chb01.py`
6. Run multi-patient Leave-One-Patient-Out (LOPO) benchmarking: `python run_lopo.py --patients chb01 chb02 --epochs 8`

---

## Core Design Principles
1. **Zero File & Future Leakage**: Event/file-level train/val/test splits paired with strictly causal trailing z-score normalization (`causal_zscore_normalize`) in `data_processor.py`.
2. **Class Imbalance & Boundary Supervision**: `FocalLoss` (`alpha=0.90, gamma=2.0`) handles `<1%` seizure prevalence across CNN, Transformer, and a 1D U-Net supervised with per-sample seizure masks (`forward_map`) and top-k temporal pooling (`1.0 s`).
3. **Training-Free Physiological Verification (Branch 2)**: Neural candidate episodes (`P >= 0.5`) are audited against an uncontaminated time-neighbor baseline (`get_temporal_baseline` excluding nearby high-probability clusters) using 8 clinical EEG biomarkers, EMG/EOG artifact rejection gates, robust Median/MAD contrast + Cohen's d + bootstrap CI, ictal signature matching, and optional split-conformal calibration (`CICalibrator`).

---

## Pipeline Architecture

```mermaid
graph TD
    A["Raw Clinical EEG (.edf)"] --> B["Causal Bandpass, Notch & 300s Trailing Z-Score"]
    B --> C["18 Canonical Bipolar Channels (4s Windows, 2s Step)"]

    subgraph Branch 1: Deep Learning Ensemble
        C --> D["1D ResNet CNN"]
        C --> E["EEG Transformer"]
        C --> F["1D U-Net (Sample Map + Top-k)"]
    end

    D & E & F --> G{"Ensemble Prob >= 0.5?"}
    G -- No --> H["Discard Non-Seizure"]
    G -- Yes --> I["Episode Grouping & U-Net Onset Refinement"]

    subgraph Branch 2: Physiological Validation
        I --> J["Time-Neighbor Baseline (Candidate-Exclusion)"]
        J --> K["Compute 8 Biomarkers per Channel"]
        K --> L{"Artifact Gates (EMG / EOG)"}
        L -- Artifact --> M["REJECTED"]
        L -- PASS --> N["Robust Contrast (Median/MAD, Cohens d, Bootstrap CI)"]
        N --> O["Ictal Signature Match + Split-Conformal Calibration"]
    end

    O --> P(("Confidence Index & Verdict"))
```

---

## Repository Structure
* `data_processor.py`: Downloads CHB-MIT EDFs, extracts the 18 canonical bipolar channels, applies bandpass + configurable notch filtering (`50/60 Hz`), and performs strictly causal trailing z-score normalization.
* `model_cnn.py`: 1D PyTorch ResNet for ictal morphology extraction.
* `model_transformer.py`: Patch-based EEG Transformer for temporal self-attention across 4-second windows.
* `model_unet.py`: 1D U-Net predicting `(B, T)` per-sample probabilities (`forward_map`) and pooled top-k window probabilities for sub-second boundary localization.
* `biomarkers.py`: Computes 8 physiological biomarkers per channel (spectral entropy, permutation entropy, theta/delta/gamma power, spectral slope, Hjorth mobility, line length), cleans time-neighbor baselines, and evaluates Median/MAD contrasts, Cohen's `d`, and bootstrap CIs.
* `ensemble_connector.py`: Applies EMG/EOG artifact rejection gates, ictal signature matching, and Confidence Index scoring.
* `calibrate_ci.py`: Fits a logistic score + split-conformal operating threshold (`CICalibrator`) over episode audit features with JSON serialization.
* `train.py`: Memory-mapped `.npy` dataset cache (`data/cache/v2_...`) and training loop with sample-level U-Net supervision.
* `main.py`: Full-recording inference, episode grouping, U-Net boundary refinement, and Branch 2 audit runner.
* `evaluate_chb01.py`: 5-hour held-out `chb01` evaluation and A1–A5 ablation benchmark.
* `run_lopo.py`: Patient-level LOPO evaluation harness with SzCORE event scoring, A1–A5 ablations, and cross-fold Wilcoxon testing.
* `tests_pipeline.py`: Automated unit and integration tests for leakage, vectorization, baseline fallback, artifact gates, U-Net masks, calibration, and SzCORE scoring.
