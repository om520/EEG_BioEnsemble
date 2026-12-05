# Comprehensive Project Analysis, Novelty Assessment, and Research Gap Report

**Project Evaluated:** `EEG_BioEnsemble` — Dual-Branch Deep Learning & Physiological Biomarker Seizure Detection Pipeline  
**Workspace Audited:** `c:\Users\Om mishra\Desktop\eeg\` (Primary codebase in `pipeline/`, standalone utility `chbmit_explorer.py`, proposal `GPU_Access_Request_Report.md`)  
**Inspection Scope:** Full source-code audit of all Python modules, Docker/dependency configurations, CHB-MIT annotation/data artifacts, and observed execution runs on `chb01`. *(No project files were modified during this analysis.)*

---

## 1. Complete Project Understanding

### 1.1 Simple Language Explanation

Hospitals record hours of brainwave data (scalp EEG) from epilepsy patients, and neurologists must review those recordings to spot seizures that often last less than a minute. Standard AI models trained to detect seizures often fail in real clinics for three reasons: (1) researchers accidentally test models on windows cut from the same recording segments they trained on, (2) seizures are rare (~1% of the recording), so models struggle with extreme class imbalance, and (3) normal muscle clenching (EMG) or eye blinks (EOG) look like seizure spikes to neural networks, generating constant false alarms.

This project attempts to solve that by building a **two-branch "AI + Clinical Verification" detector**:
1. **Branch 1 (The Neural Network Ensemble)** uses three deep learning models (a 1D ResNet CNN, a patch-based EEG Transformer, and a 1D U-Net) to scan 4-second EEG slices and flag suspicious time intervals.
2. **Branch 2 (The Physiological Auditor)** takes any episode flagged by the AI, looks back 5–10 minutes earlier in that *same patient's* recording to establish a normal resting baseline, checks whether the flagged segment looks like muscle noise or eye blinks, measures whether 8 established mathematical EEG biomarkers actually shifted compared to the patient's own baseline, and outputs a human-readable verdict (`CONFIRMED`, `PROBABLE`, or `REJECTED`) along with which brain channels were most active.

### 1.2 Technical Explanation

- **Problem Addressed:** Automated, low-false-alarm epileptic seizure event detection in continuous multi-channel scalp EEG under severe class imbalance (<1–2% ictal prevalence), non-stationarity across time/subjects, and physiological artifact contamination (EMG/EOG).
- **Proposed Solution & Working Principle:** A decoupled neuro-symbolic two-stage architecture operating on standardized 18-channel longitudinal bipolar EEG (`CANONICAL_BIPOLAR_18`, 256 Hz, 0.5–45 Hz FIR bandpass + 60 Hz notch, per-recording z-score normalization, 4 s windows with 2 s step / 50% overlap):
  - **Stage 1 (Neural Proposal):** Independent window-level probability estimates $p_{\text{cnn}}, p_{\text{trans}}, p_{\text{unet}} \in (0, 1)$ are fused linearly ($P = 0.35 p_{\text{cnn}} + 0.35 p_{\text{trans}} + 0.30 p_{\text{unet}}$). Windows with $P \ge 0.5$ are aggregated into contiguous candidate episodes (`group_contiguous`, gap tolerance `tol=3` indices $\le 6$ s).
  - **Stage 2 (Deterministic Physiological Audit):** For each candidate episode, an independent time-neighbor baseline (5–10 min prior, or 5–10 min post-seizure if near recording start) is extracted. Eight channel-wise features (`line_length`, `rms`, `kurtosis`, `hjorth_complexity`, `rel_theta_delta_power`, `rel_high_gamma_power`, `spectral_entropy`, and permutation-entropy proxy labeled `sample_entropy`) are extracted across all 18 channels. Rule-based artifact gates check for broadband myogenic noise (`REJECT_MUSCLE`) and non-propagating frontopolar blinks (`REJECT_EYEBLINK`). Overlap-adjusted z-score significance ($|z| > 2\sqrt{N/N_{\text{eff}}}$) yields the supporting biomarker ratio $B$, fused multiplicatively with mean episode probability $\bar{P}$ and normalized model agreement $A_{\text{norm}} = \bar{v}/3$ into a Confidence Index $\text{CI} = \bar{P} \cdot A_{\text{norm}} \cdot B$.
- **Algorithms, Models, Architectures & Technologies:**
  - *Signal Processing:* MNE-Python (`mne>=1.6.0`), SciPy (`scipy.signal.welch`, `scipy.stats.kurtosis`), NumPy.
  - *Deep Learning:* PyTorch (`torch>=2.0.0`), 1D ResNet (`CNN1DModel`), 4-layer 8-head Patch Transformer (`EEGTransformer`), 4-level 1D U-Net (`UNet1DModel`), `AdamW`, probability-space `FocalLoss` ($\alpha=0.90, \gamma=2.0$).
  - *Evaluation & Infrastructure:* `scikit-learn` (precision, recall, F1), PhysioNet CHB-MIT downloader (`urllib.request`), Docker / NVIDIA GPU Compose templates.

### 1.3 Complete End-to-End Workflow

```text
PhysioNet CHB-MIT (.edf + chbXX-summary.txt)
   │
   ├─► Training (train.py): file-level split → preprocess_edf() → overlap >= 1s labels
   │      → .npz cache → FocalLoss + AdamW → best F1 checkpoints (weights_*.pth)
   │
   └─► Inference (main.py / evaluate_chb01.py): download_edf() → preprocess_edf() → (N, 18, 1024)
          │
          ▼
       [CNN1DModel, EEGTransformer, UNet1DModel] → P = 0.35*p_c + 0.35*p_t + 0.30*p_u
          │
          ▼  (P >= 0.5 → group_contiguous(tol=3) → candidate episodes)
       get_temporal_baseline() [5–10 min prior, or post-seizure fallback]
          │
          ▼
       extract_biomarkers_per_channel() [8 features × 18 channels]
          │
          ├─► check_artifact_rejection() ──► REJECT_MUSCLE / REJECT_EYEBLINK (CI = 0.0)
          │
          └─► PASS ─► compute_contrast_per_channel() + compute_confidence_index()
                         └─► CONFIRMED / PROBABLE / REJECTED + focal_channels
```

### 1.4 Current Achievement & Feature Status Matrix

During verified execution on patient `chb01` (`train.py` over 10 CPU epochs, `main.py`, and `evaluate_chb01.py`):
- **Training (`chb01` file-level split):** `8,995` train windows (`63` seizure-positive across `chb01_01, 02, 04, 15, 16`) and `3,598` validation windows (`46` seizure-positive across `chb01_05, 18`). Validation F1 reached `0.978` (CNN), `0.928` (Transformer), and `1.000` (U-Net).
- **Unseen Single-Patient Test (`evaluate_chb01.py` across `chb01_03, 06, 07, 08, 09`):** Detected the single ground-truth seizure in `chb01_03.edf` (`2996s–3036s`) at `[2998s–3038s]` with **0 false positive episodes** across ~5 unseen test hours (`0` FP before Branch 2, `0` FP after Branch 2; final verdict `PROBABLE`, `CI=0.389`, `3/3` models, `4/8` biomarkers).

| Feature / Capability | Status | Evidence in Codebase |
|---|---|---|
| PhysioNet EDF download, filtering, 18-ch bipolar extraction, windowing | **Implemented** | [data_processor.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/data_processor.py#L16-L110) |
| Three deep learning architectures (`CNN1DModel`, `EEGTransformer`, `UNet1DModel`) | **Implemented** | `pipeline/model_*.py` |
| Real CHB-MIT summary parsing, `.npz` caching, file-split training, `FocalLoss`, best-checkpoint saving | **Implemented (single-patient default)** | [train.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/train.py#L27-L260) |
| 8-biomarker extraction & z-score contrast against time-neighbor baseline | **Implemented** | [biomarkers.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/biomarkers.py#L4-L135) |
| EMG/EOG artifact gates & `Confidence Index` verdict | **Implemented** | [ensemble_connector.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/ensemble_connector.py#L6-L105) |
| Ictal signature matching (`sig_a`, `sig_b`), Cohen's $d$, and bootstrap CIs influencing final verdict | **Partially implemented (computed, not wired into `CI`/`status`)** | [biomarkers.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/biomarkers.py#L107-L131), [ensemble_connector.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/ensemble_connector.py#L32-L105) |
| Multi-patient Leave-One-Patient-Out (LOPO) cross-validation across all 23 CHB-MIT subjects | **Proposed only** | [GPU_Access_Request_Report.md](file:///c:/Users/Om%20mishra/Desktop/eeg/GPU_Access_Request_Report.md#L56-L70) |
| Hard Negative Mining & ensemble weight grid search | **Proposed only (claimed in README/report, absent in code)** | [README.md](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/README.md#L42), [GPU_Access_Request_Report.md](file:///c:/Users/Om%20mishra/Desktop/eeg/GPU_Access_Request_Report.md#L70) |
| Mixed precision (`torch.cuda.amp`), early stopping, periodic epoch checkpointing | **Proposed only** | [GPU_Access_Request_Report.md](file:///c:/Users/Om%20mishra/Desktop/eeg/GPU_Access_Request_Report.md#L189-L191) |
| U-Net per-sample boundary segmentation supervision | **Partially implemented (decoder outputs `(B,1,1024)` then `.mean(dim=1)` collapses to window label)** | [model_unet.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/model_unet.py#L55-L59) |

---

## 2. File-by-File Technical Analysis

### 2.1 Core Pipeline Modules (`pipeline/`)

#### [`pipeline/data_processor.py`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/data_processor.py) (110 lines)
- **Role:** Data acquisition, preprocessing, montage standardization, normalization, and sliding-window segmentation. Required by both training and inference.
- **Logic:**
  - `download_edf(patient_id, file_name, download_dir="data")` (L16–L32): Downloads `{PHYSIONET_BASE_URL}{patient_id}/{file_name}` if absent locally.
  - `preprocess_edf(file_path, window_sec=4, overlap_sec=2, target_fs=256)` (L34–L110): Loads EDF via `mne.io.read_raw_edf(..., preload=True)`, cleans channel names (`EEG `, `-REF`, `-LE`), resamples to `target_fs` if mismatched (L49–L51), applies 0.5–45.0 Hz FIR bandpass + 60.0 Hz notch filters (L55–L56), extracts 18 canonical bipolar channels (`CANONICAL_BIPOLAR_18`, L8–L14) handling exact labels, `-0` duplicate suffixes (`T8-P8-0`), referential subtraction (`anode - cathode`), or zero-padding fallback (L63–L88). Applies per-channel recording-wide z-score normalization (L93–L95) and slices `(18, N_samples)` into `(N_windows, 18, 1024)` windows at 512-sample step (L98–L108).
- **Inputs/Outputs:** Takes patient/file strings or EDF path; returns `(windows_array, ch_names, fs)`.
- **Dependencies:** `os`, `urllib.request`, `mne`, `numpy`. Used by `main.py`, `train.py`, `evaluate_chb01.py`.
- **Issues Identified:**
  1. Recording-wide z-score normalization (L93–L95) leaks future signal statistics within the 1-hour file into earlier windows during inference and slightly attenuates high-amplitude seizures depending on seizure duration in that file.
  2. Hardcoded `60.0` Hz notch filter assumes North American power-line frequency.
  3. On duplicate `T8-P8`, `T8-P8-0` is kept and `T8-P8-1` is ignored (identical in `chb01_03.edf`, unverified across all 23 subjects).

#### [`pipeline/model_cnn.py`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/model_cnn.py) (57 lines)
- **Role:** Branch 1 convolutional classifier capturing local spike-and-wave temporal morphology.
- **Logic:** `ResBlock` (two `Conv1d(kernel_size=7, padding=3)` + `BatchNorm1d` + `ReLU` + residual skip with optional 1x1 stride-2 projection, L4–L32). `CNN1DModel` uses an initial stem (`Conv1d(18→64, k=7, s=2)`) followed by 3 residual stages (`64→64`, `64→128 (s=2)`, `128→256 (s=2)`), `AdaptiveAvgPool1d(1)`, `Linear(256, 1)`, and `Sigmoid` (L34–L57).
- **Inputs/Outputs:** `(B, 18, 1024)` float32 tensor → `(B,)` probabilities in `(0, 1)`.
- **Dependencies:** `torch`, `torch.nn`. Used by `main.py`, `train.py`, `evaluate_chb01.py`.
- **Issues:** Outputs post-`Sigmoid` probabilities rather than raw logits (making standard `BCEWithLogitsLoss` incompatible without modification); lacks dropout or spatial channel attention.

#### [`pipeline/model_transformer.py`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/model_transformer.py) (53 lines)
- **Role:** Branch 1 patch-based Transformer encoder modeling intra-window attention across 4 seconds.
- **Logic:** `PositionalEncoding` adds sinusoidal embeddings (L5–L18). `EEGTransformer` splits `(B, 18, 1024)` into `num_patches = 64` non-overlapping temporal patches of size `16` (`18×16=288` dims per patch), linearly projects to `d_model=256`, prepends a learnable `cls_token` (`(B, 65, 256)`), passes through 4 `TransformerEncoderLayer` blocks (`nhead=8`, `dim_feedforward=512`, `batch_first=True`), and projects `cls_out` via `Linear(256, 1)` + `Sigmoid` (L20–L53).
- **Inputs/Outputs:** `(B, 18, 1024)` → `(B,)` probabilities.
- **Dependencies:** `torch`, `torch.nn`, `math`. Used by `main.py`, `train.py`, `evaluate_chb01.py`.
- **Issues:** Only attends within a single 4 s window (cannot model multi-minute evolution across windows despite README phrasing "long-term attention dependencies"); `patch_proj` flattens all 18 channels jointly, mixing spatial channels before attention.

#### [`pipeline/model_unet.py`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/model_unet.py) (59 lines)
- **Role:** Branch 1 1D U-Net encoder-decoder meant for fine-grained temporal localization.
- **Logic:** `UNetBlock` (two `Conv1d(k=3, pad=1) + BN + ReLU`, L4–L16). `UNet1DModel` downsamples 4 times (`18→32→64→128→256` with `MaxPool1d(2)`), passes through a `512`-channel bottleneck, upsamples via nearest-neighbor `Upsample(scale_factor=2)` + channel concatenation skip connections back to `32`, projects via `Conv1d(32, 1, k=1)` + `Sigmoid` to `(B, 1024)`, and returns `.mean(dim=1)` (L18–L59).
- **Inputs/Outputs:** `(B, 18, 1024)` → `(B,)` probabilities.
- **Dependencies:** `torch`, `torch.nn`. Used by `main.py`, `train.py`, `evaluate_chb01.py`.
- **Issues:** Collapsing the `(B, 1024)` sample map via `.mean(dim=1)` and training on window-level binary labels wastes U-Net's dense decoder capacity (a 10-layer decoder is doing global window classification rather than boundary segmentation).

#### [`pipeline/biomarkers.py`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/biomarkers.py) (135 lines)
- **Role:** Core deterministic feature extraction and patient-baseline statistical contrast engine (Branch 2).
- **Logic:**
  - `get_temporal_baseline(all_windows, seizure_start_idx, fs_windows=0.5)` (L4–L22): Extracts windows 5–10 min prior (`[idx-300, idx-150]`); if `< 30` windows available (seizure near file start), takes `[idx+150, min(N, idx+300)]` post-seizure, or returns empty slice `all_windows[0:0]`.
  - `extract_biomarkers_per_channel(windows, fs=256)` (L25–L89): Computes 8 features per window per channel (`(N, 18)`): `line_length`, `rms`, `kurtosis`, `hjorth_complexity`, Welch PSD (`nperseg=256`) `rel_theta_delta_power` (0.5–8 Hz) and `rel_high_gamma_power` (25–45 Hz), normalized `spectral_entropy`, and permutation entropy (`order=3, delay=1` on `::4` subsampled signal, stored under key `'sample_entropy'`, L67–L87).
  - `compute_contrast_per_channel(seizure_bio, baseline_bio, n_seizure_windows, overlap_fraction=0.5)` (L91–L135): Computes channel-wise `z_scores` (safe masked division for `base_std > 1e-10`), `cohens_d`, overlap-adjusted threshold `z_threshold = 2.0 * sqrt(N / N_eff)` (`N_eff = max(1, int(N * 0.5))`), `reliable = N >= 5`, and 100-iteration bootstrap 95% CIs when `5 <= N < 30`.
- **Inputs/Outputs:** `(N_windows, 18, 1024)` NumPy arrays → dict of `(N, 18)` biomarker matrices → dict of contrast statistics per biomarker.
- **Dependencies:** `numpy`, `scipy.stats`, `scipy.signal`, `itertools.permutations`. Used by `main.py`, `evaluate_chb01.py`.
- **Issues:**
  1. Key `'sample_entropy'` actually computes **permutation entropy** (`_perm_entropy`, L67) on 64 Hz downsampled (`::4`) data, which is slow in pure-Python nested loops (`O(N * 18 * 254 * 6)`).
  2. Docstring still says "7 retained biomarkers" (L27) while 8 are returned.
  3. `cohens_d`, `ci_low`, and `ci_high` are computed here but unused downstream in `ensemble_connector.py`.
  4. When `n_seizure_windows = 1` and `overlap_fraction = 0.5`, `n_eff = max(1, int(0.5)) = 1`, `z_threshold = 2.0`. For `n_seizure_windows >= 2`, `z_threshold` stays $\approx 2\sqrt{2} \approx 2.828$. For short episodes (`< 5` windows, i.e. `< 12` s), `reliable = False` causes `B = 0`, auto-rejecting ultra-brief seizures.
  5. Post-seizure fallback in `get_temporal_baseline` assumes 5–10 min post-onset is seizure-free (which can fail in clustered seizures or post-ictal generalized EEG suppression / PGES, where baseline variance drops abnormally!).

#### [`pipeline/ensemble_connector.py`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/ensemble_connector.py) (105 lines)
- **Role:** Branch 2 artifact rejection gates, ictal signature matcher, and final Confidence Index fusion logic.
- **Logic:**
  - `check_artifact_rejection(bio_window, baseline_stats)` (L6–L30): Hard-rejects `'REJECT_MUSCLE'` if $\ge 4$ channels satisfy `gamma_rel > 0.45 & spec_ent > 0.80 & ll_ratio > 3.0`; hard-rejects `'REJECT_EYEBLINK'` if mean `td_rel > 0.70` and mean `kurt > 4.0` on `FRONTAL_CHANNELS = [0, 4, 8, 12]` while mean `rms_ratio < 1.3` on `OTHER_CHANNELS`.
  - `match_ictal_signatures(bio_window, baseline_stats)` (L32–L50): Counts channels matching spike-wave (`sig_a`: `ll_ratio > 2.5 & kurt > 3.0 & spec_ent < 0.65`) or rhythmic sync (`sig_b`: `spec_ent < 0.55 & td_rel > 0.50 & ll_ratio > 1.8 & hjorth_c < 1.35`).
  - `compute_confidence_index(...)` (L52–L105): Returns `CI=0.0, REJECTED` if artifact check failed; otherwise computes `A_norm = model_agreement / 3.0`, `B = significant_count / 8` (biomarkers with `n_significant >= 4` and `reliable == True`), and `CI = ensemble_prob * A_norm * B`. Assigns `CONFIRMED` (`CI >= 0.45 & A_norm >= 0.67 & B >= 0.43`), `PROBABLE` (`CI >= 0.15 & (A_norm >= 0.33 or B >= 0.29)`), or `REJECTED`, plus `focal_channels` (channels significant in $\ge 3$ biomarkers).
- **Dependencies:** `numpy`, `collections.Counter`. Used by `main.py`, `evaluate_chb01.py`.
- **Issues:**
  1. `signature_match` (`sig_a`, `sig_b`) is passed in and returned in the output dict (L102), **but never influences `CI` or `status`**.
  2. Naming mismatch: `ensemble_connector.py` does **not** connect the 3 neural models (`CNN`, `Transformer`, `U-Net`); that happens inside `main.py` / `evaluate_chb01.py`.
  3. Multiplicative `CI = P * A_norm * B` penalizes biologically normal seizures where 4/8 biomarkers shift (`B = 0.5`, capping `CI` below `0.45` unless $\bar{P} \ge 0.90$ — causing the real `chb01_03` seizure to be scored `PROBABLE` at `0.389`).

#### [`pipeline/train.py`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/train.py) (260 lines)
- **Role:** End-to-end training pipeline on real CHB-MIT recordings with strict file-level splitting.
- **Logic:** Fixed seeds (`42`, L17–L21); `parse_summary_txt` (L27–L79) handles single- and multi-seizure formatting; `FocalLoss(alpha=0.90, gamma=2.0)` on clamped probabilities (L85–L96); `EEGEventDataset` (L102–L155) downloads/preprocesses EDFs, labels windows with $\ge 1.0$ s seizure overlap as `1.0`, and caches `.npz` files under `data/cache/`; `train_model` (L161–L234) trains with `AdamW(lr=1e-4, weight_decay=1e-5)` for 10 epochs and saves best F1 (or lowest val loss when F1=0) to `weights_{model_name}.pth`.
- **Issues:**
  1. Loads all concatenated windows eagerly into CPU RAM (`self.samples = torch.from_numpy(np.concatenate(...))`, L148), which does not scale to 23 patients (~110+ GB RAM).
  2. File lists are hardcoded to 5 train + 2 val files of `chb01` only (L238–L248).
  3. `FocalLoss` uses hardcoded `alpha=0.90`; while effective for `chb01`, extreme dataset-wide ratios (~0.5–0.7%) may need calibration across subjects.

#### [`pipeline/main.py`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/main.py) (163 lines)
- **Role:** Primary end-to-end inference entry point on a single recording (`chb01_03.edf`).
- **Logic:** Loads `weights_*.pth` (or warns and uses random weights), preprocesses `chb01_03.edf`, runs batch inference capped at `max_windows_demo = min(2000, len(windows_tensor))` (L91), computes `P` and `votes` (L104–L105), groups episodes (`tol=3`, L114), and runs Branch 2 biomarker + artifact validation per episode (L117–L160).
- **Issues:** Hardcodes `chb01_03.edf` (L62–L63), caps inference at `2000` windows (`~4004` s, which would truncate recordings $> 66$ minutes, L91), and prints `ARTIFACT REJECTED` at L143 then still runs contrast/signature calculation before returning `REJECTED` at L153.

#### [`pipeline/evaluate_chb01.py`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/evaluate_chb01.py) (150 lines)
- **Role:** Standalone evaluation script created to benchmark trained `chb01` checkpoints across 5 unseen `chb01` hours (`chb01_03, 06, 07, 08, 09`) and measure FP episodes before vs. after Branch 2.
- **Logic:** Imports preprocessing, summary parser, `group_contiguous`, models, biomarkers, and connector; prints ground-truth intervals, raw TP/FP episodes, kept `CONFIRMED`/`PROBABLE` episodes, and 5-hour FP totals.

### 2.2 Supporting Infrastructure, Root Files & Unrelated Workspace Content

| File | Purpose & Role | Dependencies / Issues |
|---|---|---|
| [`chbmit_explorer.py`](file:///c:/Users/Om%20mishra/Desktop/eeg/chbmit_explorer.py) (233 lines) | Standalone CHB-MIT utility: summary parser (`parse_summary_text`), channel cleaner, and pure-Python binary EDF header reader (`read_edf_header`). | **Disconnected** from `pipeline/`. Duplicates `parse_summary_txt` and `CANONICAL_BIPOLAR_18` (`pipeline/data_processor.py` & `train.py` reimplement them). Also `STANDARD_CHBMIT_23` (L30–L32) has only 22 items (missing the duplicate `T8-P8` at index 23). |
| [`GPU_Access_Request_Report.md`](file:///c:/Users/Om%20mishra/Desktop/eeg/GPU_Access_Request_Report.md) (204 lines) | Institutional GPU allocation request (100 hrs A100/V100) for scaling to 23 CHB-MIT patients. | **Out of sync with current code:** states 7 biomarkers, claims `train.py` trains `50` epochs × 23 folds and mentions mixed precision/early stopping/checkpointing every 5 epochs—none implemented in `train.py`. |
| [`pipeline/README.md`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/README.md) (87 lines) | Repository documentation and Mermaid diagram. | **Out of sync with code:** claims Hard Negative Mining (absent), 7 biomarkers (actually 8), and still references unimplemented features. |
| [`pipeline/requirements.txt`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/requirements.txt) (5 lines) | `mne>=1.6.0`, `torch>=2.0.0`, `numpy>=1.24.0`, `scipy>=1.10.0`, `scikit-learn>=1.3.0`. | Installed cleanly in `pipeline/.venv` (`Python 3.14.0`). |
| [`pipeline/Dockerfile`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/Dockerfile) (25 lines) | Builds `python:3.11-slim` image, installs `requirements.txt`, defaults `CMD ["python", "main.py"]`. | Supporting infrastructure. |
| [`pipeline/docker-compose.yml`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/docker-compose.yml) (20 lines) | Mounts `./data:/app/data`, sets `PYTHONUNBUFFERED=1`. | Supporting infrastructure. |
| [`pipeline/docker-compose.gpu.yml`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/docker-compose.gpu.yml) (11 lines) | NVIDIA GPU reservation overlay (`driver: nvidia`). | Supporting infrastructure. |
| [`pipeline/.dockerignore`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/.dockerignore) & [`pipeline/.gitignore`](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/.gitignore) | Excludes `data/`, `.venv/`, `__pycache__/`, `*.pyc`, `.env`, `*.pth`. | `.dockerignore` excludes `.env`/`.venv`, while `.gitignore` excludes `*.pth` as well. |
| `3d_dl_tutorial/` & [`chat_history.md`](file:///c:/Users/Om%20mishra/Desktop/eeg/chat_history.md) | Unrelated 3D deep learning tutorial execution artifacts (`PointNet++`, `VoxelCNN`, `MeshCNN`) and exported session transcript. | **Completely unrelated** to EEG research; must be excluded from EEG repository packaging/submission. |

---

## 3. Complete Project Architecture and File Connections

### 3.1 Project Directory Tree

```text
c:\Users\Om mishra\Desktop\eeg\
├── chbmit_explorer.py                 # Standalone CHB-MIT summary & binary EDF parser (unused by pipeline)
├── GPU_Access_Request_Report.md       # GPU resource proposal (out-of-sync specs vs. current code)
├── chat_history.md                    # Session chat transcript export (non-research artifact)
├── 3d_dl_tutorial/                    # Separate 3D DL tutorial artifacts (unrelated to EEG)
└── pipeline/                          # Git repository (github.com/om520/EEG_BioEnsemble.git)
    ├── .dockerignore
    ├── .gitignore
    ├── Dockerfile
    ├── docker-compose.yml
    ├── docker-compose.gpu.yml
    ├── requirements.txt
    ├── README.md
    ├── data_processor.py              # EDF download, filtering, 18-ch bipolar montage, windowing
    ├── model_cnn.py                   # 1D ResNet classifier
    ├── model_transformer.py           # Patch EEG Transformer classifier
    ├── model_unet.py                  # 1D U-Net classifier (time-averaged output)
    ├── biomarkers.py                  # Baseline slicing, 8 biomarkers, z-score/Cohen's d/bootstrap
    ├── ensemble_connector.py          # Artifact gates, ictal signature check, Confidence Index
    ├── train.py                       # File-split dataset + cache + FocalLoss training → weights_*.pth
    ├── main.py                        # Single-file inference & validation orchestrator
    ├── evaluate_chb01.py              # 5-file unseen evaluation harness on chb01
    ├── weights_*.pth                  # Trained chb01 checkpoints (gitignored)
    └── data/                          # chb01-summary.txt, 12 .edf files, cache/*.npz (gitignored)
```

### 3.2 Module Dependency Map & Pipeline Data Flow

```mermaid
flowchart TB
    subgraph Training ["Training Path (train.py)"]
        T["train.py<br/>parse_summary_txt() + EEGEventDataset + FocalLoss"]
        DP["data_processor.py<br/>download_edf() + preprocess_edf()"]
        MC["model_cnn.py<br/>CNN1DModel"]
        MT["model_transformer.py<br/>EEGTransformer"]
        MU["model_unet.py<br/>UNet1DModel"]
        W["Saved Checkpoints<br/>weights_cnn.pth, weights_transformer.pth, weights_unet.pth"]
        T -->|imports| DP
        T -->|imports| MC & MT & MU
        T -->|saves best F1| W
    end

    subgraph Inference ["Inference & Validation Path (main.py / evaluate_chb01.py)"]
        M["main.py (Entry Point)<br/>Inference Loop + group_contiguous()"]
        EV["evaluate_chb01.py (5-Hour Eval)"]
        BIO["biomarkers.py<br/>get_temporal_baseline() + extract_biomarkers_per_channel() + compute_contrast_per_channel()"]
        EC["ensemble_connector.py<br/>check_artifact_rejection() + match_ictal_signatures() + compute_confidence_index()"]
        W -.->|loads state_dict| M & EV
        M -->|imports| DP & MC & MT & MU & BIO & EC
        EV -->|imports| M & T & DP & MC & MT & MU & BIO & EC
    end

    subgraph Disconnected ["Disconnected / Standalone"]
        EXP["chbmit_explorer.py"]
        TUT["3d_dl_tutorial/"]
    end
```

### 3.3 Data Transformations & Shapes Across Modules

1. **EDF on disk** (`data/chb01_XX.edf`, ~42.4 MB/hour, 23 channels @ 256 Hz) → MNE `RawEDF` (`preload=True`).
2. **Filtered & Bipolar Array** (`data_processor.py`): `np.ndarray` shape `(18, 921600)` for a 1-hour file → z-score normalized per channel (`(18, 921600)`).
3. **Window Tensor** (`data_processor.py` → `train.py` / `main.py`): `np.ndarray` shape `(1799, 18, 1024)` (`float32` in `train.py` cache; batched to `torch.Tensor` `(B, 18, 1024)` with `B=64` in training, `B=32` in inference).
4. **Neural Outputs**: Each model outputs `(B,)` probabilities in `(0, 1)`. `main.py` fuses them to scalar `P` and integer `votes` $\in \{0,1,2,3\}$ per window, grouping `P >= 0.5` into episodes `(ep_start, ep_end)`.
5. **Biomarker Matrices** (`biomarkers.py`): Given `seiz_wins` `(N_seiz, 18, 1024)` and `baseline_wins` `(N_base, 18, 1024)`, outputs 8 arrays of shape `(N_seiz, 18)` and `(N_base, 18)`. Averaging over time yields 1D `(18,)` vectors per biomarker for `check_artifact_rejection()` and `match_ictal_signatures()`; `compute_contrast_per_channel()` outputs `(18,)` `z_scores`, `(18,)` `cohens_d`, and boolean `(18,)` `significant_channels`.
6. **Final Output** (`ensemble_connector.py`): Dictionary containing `confidence_index`, `status` (`CONFIRMED`/`PROBABLE`/`REJECTED`), `reasoning`, `focal_channels`, `mean_z_score`, `ictal_signature`, and `reliable`.

### 3.4 Entry Points & Disconnected Modules
- **Entry points:** `pipeline/main.py` (single-file inference), `pipeline/train.py` (training), `pipeline/evaluate_chb01.py` (5-hour evaluation), `chbmit_explorer.py` (standalone explorer).
- **Disconnected/redundant:** `chbmit_explorer.py` duplicates summary parsing and channel lists without being imported anywhere in `pipeline/`; `3d_dl_tutorial/` is completely unrelated. Within `pipeline/`, `match_ictal_signatures()` and `cohens_d`/bootstrap CIs are computed but logically disconnected from the final classification decision.

---

## 4. What Is NOT Novel

To avoid overclaiming in a peer-reviewed manuscript, every established method must be explicitly acknowledged as prior art:

1. **Completely Established Concepts (Used Without Modification):**
   - **CHB-MIT 18-channel longitudinal bipolar montage, 0.5–45 Hz bandpass + 60 Hz notch, 4 s / 2 s sliding windows:** Standard clinical preprocessing since Shoeb & Guttag (ICML 2010).
   - **Time-frequency & nonlinear EEG biomarkers:** Line length, RMS, kurtosis, Hjorth complexity, Welch relative band powers ($\delta/\theta$, high-$\gamma$), spectral entropy, and permutation entropy (`order=3`) are textbook quantitative EEG features (`scipy`/`numpy`).
   - **1D ResNet, Patch Transformer, 1D U-Net, and weighted voting ensembles:** Standard neural architectures (He et al. 2016; Dosovitskiy et al. 2020; Ronneberger et al. 2015) and widely applied to CHB-MIT (e.g., Ke et al., CIKM 2022; Peh et al., *IJNS* 2023; Wu et al., *SeizureTransformer*, 2025).
   - **Focal Loss for seizure class imbalance:** Already introduced to CHB-MIT EEG detection by Xu et al. (*IJNS* 2021) and subsequent attention networks (2023, 2025).
   - **File-level / event-based splitting & episode grouping (`group_contiguous`):** Formalized as methodological requirements to avoid data leakage by Pale et al. (*IEEE EMBC* 2023), Ali et al. (*R. Soc. Open Sci.* 2024), Dan et al. (*Epilepsia* 2024, SzCORE), and Shafiezadeh et al. (*J. Neural Eng.* 2024).

2. **Existing Methods Applied / Combined in a Standard Way:**
   - Combining CNN + Transformer + U-Net via fixed probability weights (`0.35 / 0.35 / 0.30`) is a straightforward model ensemble—no meta-learner, uncertainty-weighted fusion, or architectural novelty inside the networks themselves.
   - Computing per-recording z-scores and statistical effect sizes (z-score, Cohen's $d$, bootstrap CIs) is standard statistical inference.

3. **Minor Implementation Improvements (Engineering, Not Scientific Novelty):**
   - Handling MNE's duplicate channel suffix `T8-P8-0`, masking `base_std <= 1e-10` to prevent divide-by-zero warnings, caching `.npz` windows, and fixing the post-seizure fallback in `get_temporal_baseline()` are clean software engineering fixes rather than algorithmic contributions.

---

## 5. What IS Genuinely Novel (Separated from Assumed Novelty)

### 5.1 Assumed Novelty That Does Not Hold Up
- *"We use CNN + Transformer + U-Net together"* → Already surpassed architecturally by integrated models like *SeizureTransformer* (Wu et al., 2025), and `UNet1DModel` here is not trained for sample-level segmentation.
- *"We avoid data leakage and use Focal Loss"* → Essential hygiene already demanded by SzCORE (Dan et al., 2024) and Ali et al. (2024). Moreover, single-patient file splitting (`chb01`) only removes *segment leakage*, not *patient-specific memorization*.
- *"We remove EMG/EOG false positives"* → Not yet demonstrated on actual data: on `chb01`, raw neural FPs were already `0` (`0` before vs. `0` after in `evaluate_chb01.py`).

### 5.2 Potentially Genuine Research Contributions

| Potential Contribution | Mechanism & Difference from Literature | Category & Implementation Status | Current Evidence |
|---|---|---|---|
| **1. Decoupled Post-Neural Neuro-Symbolic Physiological Audit (`biomarkers.py` + `ensemble_connector.py`)** | Unlike post-hoc XAI (SHAP/LIME/Grad-CAM, which only explains *what the black box attended to*) or secondary ML artifact classifiers (Ingolfsson et al., 2024, which need TUH-Artifact labels), Branch 2 keeps neural inference completely unconstrained in Branch 1 and validates every candidate episode **training-free** against explicit neurophysiological abnormality rules and artifact physics. | **Methodological / Architectural**<br/>*Implemented* (though `match_ictal_signatures` is not yet wired into `CI`). | Conceptually sound; **no empirical FP-reduction proof yet** because `chb01` had `0` raw FPs. |
| **2. Prediction-Independent Time-Neighbor Baseline Statistical Gating (`get_temporal_baseline` + `compute_contrast_per_channel`)** | Rather than fixed global thresholds or training-set normalization, each candidate detection is tested against the **same patient's own uncontaminated recording 5–10 min prior** using overlap-corrected z-score thresholds ($2\sqrt{N/N_{\text{eff}}}$) and spatial spread ($\ge 4/18$ channels). | **Methodological**<br/>*Implemented* (except `cohens_d`/bootstrap CIs are unused in `CI`). | Demonstrated mechanically on `chb01_03.edf` (`4/8` biomarkers shifted across `14` focal channels). **Not yet tested across subjects or sleep-state transitions.** |
| **3. Spatial-Spectral EMG vs. Frontopolar EOG Artifact Veto (`check_artifact_rejection`)** | Exploits spatial propagation physics without ICA: rejects muscle noise via broadband high-gamma + flat spectral entropy + line-length surge ($\ge 4$ channels), and rejects eye blinks via high frontal delta + kurtosis (`[0, 4, 8, 12]`) paired with flat non-frontal RMS ratio (`< 1.3`). | **Methodological / Domain-heuristic**<br/>*Implemented* | **Unvalidated empirically** — `check_artifact_rejection` never triggered on `chb01`, and risk of false-rejecting frontal-onset or tonic-EMG seizures is untested. |
| **4. Tri-State Multiplicative Confidence Index (`CI = P × A_norm × B`)** | Combines continuous neural confidence ($\bar{P}$), discrete architecture agreement ($A_{\text{norm}}$), and patient-relative physiological deviation ($B$) into `CONFIRMED` / `PROBABLE` / `REJECTED` + localized `focal_channels`. | **Methodological**<br/>*Implemented (uncalibrated)* | **Current calibration is flawed:** on the genuine seizure in `chb01_03.edf`, `3/3` agreement and `4/8` biomarkers yielded `CI=0.389 < 0.45`, downgrading a real seizure to `PROBABLE`. |

**Honest Assessment:** The **conceptual framing** (auditing black-box neural proposals via prediction-independent, patient-baseline-contrasted EEG biomarkers and spatial-spectral artifact rules) is genuinely promising and distinct. However, **at the current implementation and experimental stage, the novelty is unverified** because no cross-subject evaluation, artifact-rejection stress test, or ablation demonstrating improved FP/hr exists yet.

---

## 6. Literature Review and Novelty Verification

*Literature Search Methodology & Limitations:* Searches were conducted via live web indexing across PubMed/PMC, IEEE Xplore, *Nature Scientific Reports*, MDPI (*Sensors*, *Brain Sciences*), World Scientific (*IJNS*), Wiley (*Epilepsia*), *Royal Society Open Science*, ACM Digital Library, and arXiv. Because full-text subscription paywalls were not scraped for every paper, comparisons rely on verified abstracts, metadata, and DOIs returned in search outputs.

### 6.1 Closest Related Research Works

1. **Shoeb & Guttag (2010)** — *Application of Machine Learning to Epileptic Seizure Detection*, ICML 2010 (MIT / PhysioNet CHB-MIT benchmark). Established patient-specific SVM seizure onset detection on 18-ch CHB-MIT with file-level testing.
2. **Malekzadeh et al. (2021)** — *Epileptic Seizures Detection in EEG Signals Using Fusion Handcrafted and Deep Learning Features*, *Sensors* 21(22):7710, DOI: [`10.3390/s21227710`](https://doi.org/10.3390/s21227710). Fuses handcrafted statistical/frequency features with CNN-RNN representations inside a single classifier; lacks post-hoc physiological baseline auditing or artifact veto.
3. **Xu et al. (2021)** — *Graph Attention Network with Focal Loss for Seizure Detection on Electroencephalography Signals*, *Int. J. Neural Syst.*, DOI: [`10.1142/S0129065721500271`](https://doi.org/10.1142/S0129065721500271). Applies Focal Loss to CHB-MIT class imbalance with Graph Attention Networks.
4. **Ke et al. (2022)** — *Convolutional Transformer Networks for Epileptic Seizure Detection*, *ACM CIKM '22*, pp. 4109–4113, DOI: [`10.1145/3511808.3557568`](https://doi.org/10.1145/3511808.3557568). Two-branch CNN + Transformer combining time and frequency domains on CHB-MIT; lacks deterministic biomarker auditing.
5. **Peh et al. (2023)** — *Six-Center Assessment of CNN-Transformer with Belief Matching Loss for Patient-Independent Seizure Detection in EEG*, *Int. J. Neural Syst.* 33(03):2350012, DOI: [`10.1142/S0129065723500120`](https://doi.org/10.1142/S0129065723500120). Combines CNN + Transformer with imbalance/uncertainty loss across 6 clinical centers; no patient-relative post-detection physiological contrast.
6. **Pale, Teijeiro & Atienza (2023)** — *Importance of methodological choices in data manipulation for validating epileptic seizure detection models*, *IEEE EMBC 2023*, DOI: [`10.1109/EMBC40787.2023.10340493`](https://doi.org/10.1109/EMBC40787.2023.10340493). Quantifies how segment shuffling and post-processing choices distort CHB-MIT sensitivity and FP/hr.
7. **Ali, Angelova & Karmakar (2024)** — *Epileptic seizure detection using CHB-MIT dataset: The overlooked perspectives*, *Royal Society Open Science* 11(5), DOI: [`10.1098/rsos.230601`](https://doi.org/10.1098/rsos.230601). Exposes segment/file leakage and evaluates cross-subject event detection (RF over 32 features: 75.34% LOPO sensitivity).
8. **Dan, Pale, Amirshahi et al. (2024)** — *SzCORE: Seizure Community Open-Source Research Evaluation framework*, *Epilepsia*, DOI: [`10.1111/epi.18113`](https://doi.org/10.1111/epi.18113). Defines standardized event-based evaluation, FP/hr, and cross-patient validation benchmarks.
9. **Ingolfsson et al. (2024)** — *Minimizing artifact-induced false-alarms for seizure detection in wearable EEG devices with gradient-boosted tree classifiers*, *Scientific Reports*, DOI: [`10.1038/s41598-024-52551-0`](https://doi.org/10.1038/s41598-024-52551-0). Suppresses up to 96% of artifact false alarms using a **trained** secondary Gradient-Boosted Tree artifact classifier (trained on TUH-Artifact).
10. **Shafiezadeh et al. (2024)** — *A systematic review of cross-patient approaches for EEG epileptic seizure prediction*, *J. Neural Eng.*, DOI: [`10.1088/1741-2552/ad9682`](https://doi.org/10.1088/1741-2552/ad9682). Audits cross-patient data leakage across CHB-MIT studies.
11. **Wu, Zhao & Yener (2025)** — *SeizureTransformer: Scaling U-Net with Transformer for Simultaneous Time-Step Level Seizure Detection from Long EEG Recordings*, [`arXiv:2504.00336`](https://arxiv.org/abs/2504.00336), DOI: [`10.48550/arXiv.2504.00336`](https://doi.org/10.48550/arXiv.2504.00336). Integrates 1D U-Net + Transformer directly for continuous sequence-to-sequence detection on CHB-MIT.
12. **Smith & Oliver (2026)** — *Hybrid CNN transformer framework for EEG-based epileptic seizure detection (EEGSeizureSense)*, *Scientific Reports*, DOI: [`10.1038/s41598-026-59208-0`](https://doi.org/10.1038/s41598-026-59208-0). Hybrid CNN-Transformer with feature optimization on CHB-MIT.
13. **Rehman (2026)** — *Explainable AI-Enhanced Ensemble Protocol Using Gradient-Boosted Models for Zero-False-Alarm Seizure Detection from EEG*, *Sensors*, DOI: [`10.3390/s26030863`](https://doi.org/10.3390/s26030863). Handcrafted 27-feature GBDT ensemble with LOPO calibration + post-hoc SHAP/LIME explanations.
14. **E/I-DynPolyNet (2026)** — *Towards Interpretable Seizure Detection: An Excitation/Inhibition Dynamic Polynomial Network Framework*, *Sensors*, DOI: [`10.3390/s26113488`](https://doi.org/10.3390/s26113488). Embeds neurophysiological Wilson-Cowan constraints directly inside the model architecture.

### 6.2 Comparative Literature Table

| Research Work | Existing Method | Its Contribution | Limitation | Difference in Our Project |
|---|---|---|---|---|
| **Ke et al. (2022)** (`10.1145/3511808.3557568`) | Two-branch Convolutional Transformer (time + frequency) | Captures local + global EEG context on CHB-MIT | Black-box decision; no explicit artifact veto or patient baseline contrast | Separates 3 black-box DL models from a deterministic 8-biomarker + EMG/EOG audit branch |
| **Peh et al. (2023)** (`10.1142/S0129065723500120`) | CNN-Transformer with Belief Matching Loss | Multi-center patient-independent detection & uncertainty loss | No post-detection physiological contrast against patient baseline | Contrasts candidate events against same-patient 5–10 min baseline via z-scores |
| **Ali et al. (2024)** (`10.1098/rsos.230601`) | Random Forest on 32 handcrafted features + event aggregation | Exposes CHB-MIT leakage; rigorous LOPO evaluation (75.34% sens.) | Handcrafted features only (no deep representation learning) | Uses DL ensemble for sensitivity (Branch 1) + handcrafted biomarkers for verification (Branch 2) |
| **Ingolfsson et al. (2024)** (`10.1038/s41598-024-52551-0`) | Seizure detector + trained GBT artifact classifier | Reduces wearable EMG/EOG false alarms by up to 96% | Requires labeled artifact corpus (TUH-Artifact) and a second ML black box | Artifact gates (`EMG`, `EOG`) are training-free, zero-shot physiological rules with spatial check |
| **Wu et al. (2025)** (`arXiv:2504.00336`) | 1D U-Net + Transformer (`SeizureTransformer`) | Sample-level detection over long EEG without heavy post-processing | Pure neural black box; no interpretable clinical biomarker audit | Decouples neural proposal from clinical physiological verification & focal channel attribution |
| **Malekzadeh et al. (2021)** (`10.3390/s21227710`) | Early fusion of handcrafted + CNN/RNN features | Combines domain & deep features inside classifier | Early fusion prevents independent auditing if artifacts corrupt features | Asymmetric validation: Branch 2 acts as an independent post-detection veto gate |
| **Rehman (2026)** (`10.3390/s26030863`) | 27-feature GBDT + SHAP/LIME | Zero-false-alarm LOPO protocol with post-hoc XAI | SHAP only explains model weights; no deep end-to-end waveform learning | Post-hoc deterministic clinical rules actively override/downgrade DL predictions |
| **E/I-DynPolyNet (2026)** (`10.3390/s26113488`) | Differentiable Wilson-Cowan polynomial network | Intrinsic neuro-dynamic interpretability | Restricts backbone expressivity to polynomial dynamics | Keeps arbitrary expressive DL models in Branch 1 while enforcing clinical checks in Branch 2 |

**Confidence in Novelty Verification:** **High** for establishing that ResNet+Transformer+U-Net, Focal Loss, and file-splitting are well-published; **Moderate–High** that decoupled *prediction-independent time-neighbor statistical contrast + spatial-spectral artifact veto as a post-neural audit layer* is distinct from SHAP/LIME XAI and trained artifact classifiers (though similar rolling-baseline z-scoring exists in classical non-DL detectors).

---

## 7. Quantified Novelty Assessment

*(Preliminary research assessment following the requested 0–10 rubric.)*

| Dimension | Score (0–10) | Interpretation Band | Reasoning & Evidence |
|---|---|---|---|
| **Problem Novelty** | **2 / 10** | 0–2 (Established) | Seizure detection on CHB-MIT, class imbalance, data leakage, and EMG/EOG false alarms are exhaustively documented problems (Shoeb 2010; Pale 2023; Ali 2024; Ingolfsson 2024). |
| **Conceptual Novelty** | **6 / 10** | 5–6 (Meaningful) | Framing Branch 2 as an **independent physiological audit** (rather than feature concatenation or post-hoc SHAP) against the patient's own local temporal baseline is a crisp, clinically compelling concept. |
| **Algorithmic Novelty** | **3 / 10** | 3–4 (Minor mod.) | All individual algorithms (ResNet1D, Patch Transformer, UNet1D, FocalLoss, Welch PSD, Hjorth, permutation entropy, z-scores) are textbook or established. `CI = P * A_norm * B` is a simple unweighted heuristic product. |
| **Architectural Novelty** | **4 / 10** | 3–4 (Minor mod.) | Dual-branch separation (neural ensemble → deterministic gate) is clean systems engineering, but Branch 1 models are off-the-shelf and fused via fixed `0.35/0.35/0.30` weights. |
| **Methodological Novelty** | **5 / 10** | 5–6 (Meaningful) | Combining prediction-independent 5–10 min baseline extraction with overlap-adjusted z-score gating and spatial non-propagation EOG checks is a solid methodological idea, though currently weakened by unwired `match_ictal_signatures` and `cohens_d`. |
| **Application Novelty** | **3 / 10** | 3–4 (Minor mod.) | Standard scalp EEG seizure detection on CHB-MIT (`chb01` only so far). |
| **Experimental Novelty** | **2 / 10** | 0–2 (Established) | Only 1 patient (`chb01`: 5 train, 2 val, 5 unseen test hours) has been evaluated; no LOPO cross-subject run, no baseline comparison, and no Branch 2 ablation showing FP reduction yet. |
| **Overall Research Novelty** | **4 / 10** | 3–4 (Currently) / Potential 6–7 | **Currently 4/10** due to single-patient testing, uncalibrated `CI`, and unwired components. Can realistically reach **6–7/10** as a strong applied/methodological contribution once LOPO ablations and statistical gating fixes are executed. |

**Classification:** Currently an **Application-Oriented Research Prototype / Incremental Integration**; with the Stage 3 upgrades in Section 9, it can become a solid **Methodological + Application Contribution**.

---

## 8. Technical and Research Weaknesses

### 8.1 Code-Level Problems
1. **Eager In-Memory Dataset Concatenation ([train.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/train.py#L148-L149)):** `EEGEventDataset` concatenates all windows into RAM as `float32`. Across all 24 CHB-MIT cases (~844 hrs $\approx 1.5\text{M}$ windows), `1.5M × 18 × 1024 × 4` bytes $\approx$ **110 GB RAM** (plus `.npz` load overhead), causing immediate OOM crashes when scaling beyond a few patients.
2. **Recording-Wide Z-Score Look-Ahead ([data_processor.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/data_processor.py#L93-L95)):** Normalizing over the entire 1-hour file (`axis=1`) uses future EEG samples during inference and makes amplitude scaling depend on how long a seizure lasts inside that file.
3. **Pure-Python Permutation Entropy Bottleneck ([biomarkers.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/biomarkers.py#L67-L87)):** Nested Python loops over `(N, 18)` caused 85-episode runs to take several minutes on CPU; vectorized ordinal-pattern counting is >50× faster.
4. **Hardcoded Inference Cap & Single-File Target ([main.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/main.py#L62-L91)):** `max_windows_demo = min(2000, len(windows_tensor))` silently truncates recordings longer than ~66.7 minutes (CHB-MIT contains 2–4 hour files like `chb04`, `chb10`, `chb23`).
5. **U-Net Decoder Collapse ([model_unet.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/model_unet.py#L58-L59)):** Performs full encoder-decoder reconstruction to `(B, 1024)` only to take `.mean(dim=1)` for a window scalar.
6. **Dead / Unwired Diagnostic Computations:** `match_ictal_signatures()` ([ensemble_connector.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/ensemble_connector.py#L32-L50)), `cohens_d`, and `ci_low`/`ci_high` ([biomarkers.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/biomarkers.py#L107-L131)) do not affect `CI` or `status`.
7. **Doc/Code Drift:** `README.md` and `GPU_Access_Request_Report.md` claim Hard Negative Mining, 7 biomarkers, 50-epoch 23-fold training, AMP, and early stopping—none of which exist in `train.py`.

### 8.2 Research-Level Problems
1. **Single-Patient Evaluation Only (No Cross-Subject Generalization):** Testing only on `chb01` proves within-patient detection, **not** patient-independent clinical robustness. Models trained on `chb01` may overfit `chb01`'s montage impedance and seizure signature.
2. **Unproven Value of Branch 2 (Zero-Contrast Baseline):** Because Branch 1 already had 0 FPs on `chb01_06–09`, there is currently zero empirical evidence that Branch 2 lowers false positives compared to Branch 1 alone.
3. **Unproven Calibration of `CI` (`PROBABLE` on a True Seizure):** `CI = P * A_norm * B` assumes all 8 biomarkers (even `rel_high_gamma_power` and `rel_theta_delta_power`, which move inversely across different seizure morphologies!) should shift simultaneously; `4/8` shifting caps `CI <= 0.50`, causing `chb01_03` to score `0.389` (`PROBABLE`).
4. **Unvalidated Heuristic Thresholds & Clinical Edge Cases:**
   - *Frontal lobe seizures* (common in CHB-MIT) could falsely trigger `REJECT_EYEBLINK` (`frontal_delta > 0.70`, `frontal_kurt > 4.0`, localized spread).
   - *Tonic / hypermotor seizures with myogenic EMG* could falsely trigger `REJECT_MUSCLE` (`gamma_rel > 0.45`, `spec_ent > 0.80`).
   - *Ultra-short seizures* (`< 12` s / `< 5` windows) are unconditionally marked `reliable = False` → `B = 0` → `REJECTED`.
   - *Post-ictal suppression (PGES) or seizure clusters:* The post-seizure fallback in `get_temporal_baseline()` could sample post-ictal slowing or a second seizure as "clean baseline."
5. **No Comparative Benchmarks or Statistical Tests:** No comparison against SzCORE baselines, classical ML (Ali et al., 2024), or `SeizureTransformer` (Wu et al., 2025), and no statistical significance tests (e.g., McNemar / paired Wilcoxon across patients).

---

## 9. Specific Recommendations to Improve Novelty

### Priority 1: Essential Improvements (Required Before Paper Submission)

#### R1.1 Wire Clinical Signatures & Effect Size (`Cohen's d`) Properly into `CI`, and Calibrate `B`
1. **What to develop:** Replace naive unweighted `B = count/8` with a physiological-evidence score that rewards *statistically strong* shifts (`|z| > z_thresh` **and** `|Cohen's d| >= 0.8` or non-zero-crossing bootstrap CI) plus **ictal signature support** (`sig_a` spike-wave or `sig_b` rhythmic sync from `match_ictal_signatures`), rather than penalizing a slow-wave seizure for not spiking high-gamma.
2. **Files to modify:** [ensemble_connector.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/ensemble_connector.py) (`compute_confidence_index`), [biomarkers.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/biomarkers.py) (`compute_contrast_per_channel`). No new file needed.
3. **Methodology:** Define `B_stat = min(1.0, significant_strong_count / 4.0)` (requiring $\ge 4$ of 8 complementary biomarkers with $|d| \ge 0.8$ for full score) and add `sig_support = min(1.0, total_supporting_channels / 4.0)` into a calibrated fusion $\text{CI} = \bar{P} \cdot (0.5 A_{\text{norm}} + 0.5 \max(B_{\text{stat}}, \text{sig\_support}))$ or gated log-odds fusion.
4. **Why it improves novelty:** Unifies all currently disconnected parts of Branch 2 into a mathematically coherent neuro-symbolic rule grounded in statistical effect size and clinical ictal morphology.
5. **Differentiation:** Moves beyond simple z-score thresholding (standard in classical detectors) by requiring both effect-size magnitude and multi-channel ictal morphology agreement.
6. **Validation:** Show on `chb01_03` and multi-patient CHB-MIT that true seizures move cleanly from `PROBABLE (0.389)` to `CONFIRMED` without increasing FPs.
7. **Resources/Difficulty:** Zero extra hardware; Low difficulty, High research integrity value.

#### R1.2 Implement Lazy Memmap / Per-File Dataset & Full-CHB-MIT Leave-One-Patient-Out (LOPO) Training
1. **What to develop:** Replace eager RAM concatenation in `EEGEventDataset` with lazy per-file indexing (or `np.memmap` / shard loading) and add a **Leave-One-Patient-Out (LOPO)** runner across all 24 CHB-MIT cases (`chb01`–`chb24`, noting `chb24` is added later in CHB-MIT alongside `chb01`–`chb23`).
2. **Files to modify:** [train.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/train.py); add new `run_lopo.py`.
3. **Methodology:** Precompute `.npz` or `.npy` per EDF once (`float16`/`float32`), index `(file_idx, window_idx)` via `bisect` in `EEGEventDataset.__getitem__`, and run 24-fold LOPO (training on 23 patients, testing on the held-out patient's entire continuous recordings).
4. **Why it improves novelty:** Makes the central thesis testable—only under cross-patient generalization do raw neural models produce substantial false positives that Branch 2 must suppress.
5. **Differentiation:** Aligns directly with SzCORE (Dan et al., 2024) and Ali et al. (2024) zero-leakage protocols.
6. **Resources/Difficulty:** Requires ~35 GB disk + 1 GPU (e.g., T4/V100/A100, ~15–40 hrs total for LOPO); Medium difficulty, **Critical** research value.

#### R1.3 Remove Look-Ahead Z-Scoring & Cap Bug
1. **What to develop:** Replace global per-file z-scoring in `data_processor.py` with causal rolling-window or robust median/MAD scaling (computed over a trailing 5-minute buffer or initial resting segment), and remove `min(2000, ...)` truncation in `main.py`.
2. **Files to modify:** [data_processor.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/data_processor.py#L92-L95), [main.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/main.py#L91).
3. **Why:** Eliminates subtle future-sample data leakage inside test recordings, enabling valid online/real-time latency claims.
4. **Resources/Difficulty:** CPU only; Low difficulty, High scientific rigor.

---

### Priority 2: Strong Novelty Improvements

#### R2.1 Continuous Multi-Scale Artifact-Safe Baseline Estimation (Robust M-Estimator / Artifact-Excluded Pre-Ictal Buffer)
1. **What to develop:** In `get_temporal_baseline()`, the 5–10 min prior window could itself contain an earlier seizure (clustered seizures) or massive movement artifacts, inflating `base_std` and blinding the z-score detector to a real seizure! Replace raw `np.mean`/`np.std` with **robust baseline statistics (median & MAD)** and automatically exclude any prior windows where `P >= 0.5` or artifact gates trigger.
2. **Files to modify:** [biomarkers.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/biomarkers.py) (`get_temporal_baseline`, `compute_contrast_per_channel`).
3. **Why it improves novelty:** Solves a genuine failure mode of baseline-referenced EEG detectors (baseline contamination during seizure clusters or prolonged EMG bursts).
4. **Differentiation:** Goes beyond standard mean/std baseline z-scoring in clinical EEG tools.
5. **Validation:** Test specifically on CHB-MIT patients with seizure clusters (e.g., `chb06`, `chb12`, `chb14`, `chb16`) comparing raw mean/std vs. robust artifact-filtered MAD baseline.
6. **Resources/Difficulty:** Low compute; Medium difficulty, High methodological value.

#### R2.2 Learned Sample-Level Localization in `UNet1DModel` + Onset/Offset Boundary Alignment
1. **What to develop:** Stop collapsing `UNet1DModel` with `.mean(dim=1)` against window labels. Supervise `UNet1DModel` with **sample-level `(B, 1024)` binary masks** derived from exact `[s_start, s_end]` timestamps, and use its per-sample curve to pinpoint onset/offset seconds rather than coarse 2-second quantization.
2. **Files to modify:** [model_unet.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/model_unet.py), [train.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/train.py).
3. **Why it improves novelty:** Gives the three Branch 1 models genuinely orthogonal roles—CNN/Transformer classify windows, U-Net refines onset latency (`< 2` s error) and extracts tighter episode boundaries for Branch 2's biomarker averaging.
4. **Differentiation:** Directly comparable to *SeizureTransformer* (Wu et al., 2025) on onset latency and event F1.
5. **Resources/Difficulty:** Same GPU; Medium difficulty, Moderate–High value.

#### R2.3 Dual-Threshold / Hysteresis + Artifact Validation on Labeled Artifact Benchmark (TUH-EEG Artifact Corpus)
1. **What to develop:** Validate `check_artifact_rejection()` directly against real labeled EMG, EOG, and chewing epochs from the **TUH EEG Artifact Corpus (TUAR)** and CHB-MIT frontal-onset seizures (`chb04`, `chb10`, etc.), and tune thresholds via ROC/sensitivity-preserving sweeps (or add a soft confidence penalty rather than hard veto for borderline frontal/tonic cases).
2. **Files to create:** `evaluate_artifacts_tuar.py`; modify [ensemble_connector.py](file:///c:/Users/Om%20mishra/Desktop/eeg/pipeline/ensemble_connector.py).
3. **Why it improves novelty:** Directly answers the #1 reviewer criticism against Ingolfsson et al. (2024): showing how zero-shot physiological rules compare against a supervised GBT artifact classifier on actual labeled EMG/EOG artifacts **and** real frontal/tonic seizures.
4. **Resources/Difficulty:** Public TUAR download (~few GB); Medium difficulty, Very High reviewer impact.

---

### Priority 3: Advanced Research Extensions

#### R3.1 Differentiable Neuro-Symbolic Gating / Conformal Calibration of `CI`
1. **What to develop:** Replace hardcoded `CI` thresholds (`0.45`, `0.15`) and fixed `0.35/0.35/0.30` weights with **Conformal Prediction** or **Bayesian / Logistic Calibration** over `(P_cnn, P_trans, P_unet, B_stat, sig_support, art_scores)` fitted strictly on training patients, providing statistically guaranteed false-alarm control (target FP/hr $\le 0.5$).
2. **Files:** New `calibrate_ci.py` + update `ensemble_connector.py`.
3. **Why:** Elevates `CI` from an arbitrary formula into a calibrated risk score with finite-sample error bounds, differentiating cleanly from Peh et al. (2023) Belief Matching and Rehman (2026) GBDT calibration.
4. **Difficulty:** High; **High** theoretical & journal-tier value (IEEE TBME / *Epilepsia* / *Medical Image Analysis*).

#### R3.2 Cross-Dataset Zero-Shot Evaluation (Train on CHB-MIT → Test on Siena Scalp EEG)
1. **What to develop:** Run trained models + Branch 2 zero-shot on the **Siena Scalp EEG Database** (adult patients, 512 Hz, 50 Hz notch—requiring `target_fs=256` resampling already implemented in `data_processor.py` and configurable `notch_freq=50.0`).
2. **Why:** Proves that Branch 2's patient-relative baseline contrast stabilizes false positives across pediatric-to-adult domain shifts and hardware/line-frequency changes.
3. **Difficulty:** Medium; **Very High** publication value.

---

## 10. Experimental Plan Required to Prove Novelty

To prove that the dual-branch physiological audit genuinely advances seizure detection, execute the following experimental protocol using the **SzCORE event-based evaluation standard** (Dan et al., 2024):

1. **Datasets:**
   - **Primary:** Full CHB-MIT (all 24 subjects, ~844+ hours, ~198 seizures) via **24-fold Leave-One-Patient-Out (LOPO)** cross-validation.
   - **Artifact Stress Test:** TUH EEG Artifact Corpus (TUAR) for explicit EMG/EOG false-positive rejection rates.
   - **External Generalization (Recommended):** Siena Scalp EEG (14 adult patients) evaluated zero-shot.

2. **Baselines & SOTA Comparisons:**
   - Single architectures trained with identical LOPO folds: `CNN1DModel` alone, `EEGTransformer` alone, `UNet1DModel` alone.
   - Classical handcrafted baseline: Random Forest on the 8 biomarkers (following Ali et al., 2024 LOPO protocol).
   - Secondary ML artifact post-processor baseline: Trained GBT artifact suppressor (replicating Ingolfsson et al., 2024 on Branch 1 outputs) vs. your **training-free** Branch 2.
   - Published SOTA benchmark reference: *SeizureTransformer* (Wu et al., 2025) and *SzCORE* baselines under identical event-overlap rules.

3. **Core Ablation Studies (Most Important Table in the Paper):**
   - **A1:** Raw Neural Ensemble (`Branch 1` alone, $P \ge 0.5$)
   - **A2:** `Branch 1` + Temporal Smoothing / Duration Filter only (standard post-processing control)
   - **A3:** `Branch 1` + `check_artifact_rejection` (EMG/EOG gates only)
   - **A4:** `Branch 1` + `get_temporal_baseline` + Robust Statistical Contrast (`z-scores` + `Cohen's d`)
   - **A5:** Full Dual-Branch (`Branch 1` + Artifact Gates + Baseline Contrast + Ictal Signatures → `CI`)
   - **A6 (Baseline Contamination Check):** Global/non-robust baseline vs. Robust MAD artifact-excluded baseline.

4. **Metrics (Event-Based + Window-Based):**
   - **Event-based Sensitivity (Recall)**, **Event Precision**, **Event F1**, **False Positives per Hour (FP/hr)** (primary clinical metric!), **False Positive Reduction (%)** attributable to Branch 2, and **Seizure Onset Detection Latency (seconds)**.
   - **Window-level AUPRC & AUROC** (prefer AUPRC over accuracy under <1% positive prevalence).

5. **Statistical Significance, Complexity & Reproducibility:**
   - Paired Wilcoxon signed-rank test across the 24 LOPO patient folds comparing FP/hr and Event F1 between `A2` (standard temporal smoothing) and `A5` (full Branch 2) ($p < 0.05$ with Holm-Bonferroni correction).
   - Report inference latency per 4 s window (ms/window on CPU & GPU), total FLOPs/parameters, and exact deterministic seeds, channel mapping, and SzCORE-compatible scoring scripts.

6. **Falsification Criteria (What Supports vs. Invalidates Novelty):**
   - **Supports Novelty:** Under LOPO, `A5` cuts FP/hr substantially (e.g., $\ge 40\text{–}60\%$ reduction over `A2`) with negligible sensitivity drop ($\le 2\text{–}3\%$); `A5` rejects labeled TUAR EMG/EOG artifacts at high specificity while preserving frontal/tonic CHB-MIT seizures; and `A5` matches or approaches trained GBT artifact filtering without needing artifact training labels.
   - **Invalidates Novelty:** If `A2` (simple minimum-duration / smoothing post-processing) achieves the same FP/hr as `A5`; or if `check_artifact_rejection` drops real CHB-MIT LOPO sensitivity substantially (`> 5–10%`) by misclassifying frontal or myogenic seizures as artifacts.

---

## 11. Proposed Research Contribution

*(Clearly separating what exists today vs. what requires completing Sections 9–10 first.)*

- **Strongest Possible Research Contribution:** A **training-free, patient-baseline-referenced physiological verification and artifact-gating framework** that audits black-box deep learning seizure proposals against clinical EEG abnormalities, reducing cross-patient false alarms while providing channel-level physiological explanations.
- **Revised Research Objective:** Design, calibrate, and validate across all CHB-MIT subjects (LOPO) a decoupled dual-branch seizure detector in which a 3-model neural ensemble proposes candidate events and an interpretable, prediction-independent physiological branch—combining robust local baseline contrast, spatial-spectral artifact rejection, and ictal morphology matching—calibrates event confidence (`CONFIRMED` / `PROBABLE` / `REJECTED`) and localizes focal channels.
- **Technical Hypothesis:** Under patient-independent (LOPO) evaluation on continuous multi-hour scalp EEG, auditing deep learning seizure proposals with a local patient-baseline statistical contrast gate and spatial-spectral EMG/EOG rejection rules will significantly reduce false positives per hour compared to neural ensembling or temporal smoothing alone, without statistically significant loss in event-level seizure sensitivity.
- **Candidate Paper Titles:**
  1. *Physiological Auditing of Black-Box Neural Seizure Detectors via Patient-Baseline Contrast and Spatial-Spectral Artifact Gating*
  2. *Neuro-Symbolic False Alarm Suppression in Continuous Scalp EEG Seizure Detection Without Labeled Artifact Corpora*
  3. *Dual-Branch Clinical EEG Seizure Detection: Coupling Deep Ensembles with Training-Free Physiological Verification*
- **3–5 Defensible Contributions (Once Priority 1–2 Work Is Completed):**
  1. A decoupled dual-branch architecture separating black-box deep pattern proposal from training-free, clinician-interpretable physiological verification.
  2. A prediction-independent, robust local temporal baseline contrast mechanism (`5–10` min prior) with overlap-adjusted z-scores and effect sizes (`Cohen's d`) to handle inter-patient and state variability.
  3. Zero-shot spatial-spectral artifact veto rules distinguishing broadband EMG and non-propagating frontopolar EOG blinks from genuine multi-channel ictal evolution.
  4. Quantitative LOPO ablation across 24 CHB-MIT patients (and TUAR artifact validation) isolating the false-positive reduction gained beyond standard temporal smoothing.
- **Minimum Experiments Needed Before Making These Claims:** Priority 1 (`R1.1`–`R1.3`) + LOPO across all CHB-MIT patients + the `A1`–`A5` ablation table + frontal/tonic seizure false-rejection audit.

---

## 12. Final Research Assessment

1. **What does this project actually do?**
   It downloads, bandpass/notch filters, and converts PhysioNet CHB-MIT `.edf` files into 18-channel bipolar 4-second windows, trains a 3-model PyTorch ensemble (`CNN1DModel`, `EEGTransformer`, `UNet1DModel`) with `FocalLoss` on file-split `chb01` recordings, and runs inference (`main.py` / `evaluate_chb01.py`) gated by an 8-biomarker patient-baseline contrast and EMG/EOG artifact rejection layer (`biomarkers.py` + `ensemble_connector.py`). On 5 unseen `chb01` test hours, it detected the `chb01_03` seizure (`2998s–3038s`, `PROBABLE`, `CI=0.389`) with `0` false positives.

2. **What proportion of its technical foundation is established methods vs. potentially original work? *(Qualitative Estimate)*:**
   Qualitatively—not as a measurable scientific quantity—roughly **~80–85% of the technical foundation relies on established methods** (standard CHB-MIT montage/filtering, ResNet/Transformer/U-Net, Focal Loss, Welch PSD, Hjorth/kurtosis/entropy, z-scores, Cohen's $d$, bootstrap) and **~15–20% represents potentially original methodological design** (decoupling black-box neural proposals from a prediction-independent, patient-baseline-referenced physiological verification + spatial-spectral artifact veto + multiplicative `CI` tiering).

3. **What is genuinely novel right now?**
   Primarily the **architectural and methodological design of Branch 2 as a training-free, patient-baseline-contrasted physiological audit layer** over black-box deep detectors (as an active alternative to passive SHAP/LIME or separately trained artifact ML models).

4. **What is NOT novel?**
   The 3 neural architectures, `FocalLoss`, file-level splitting, 18-channel CHB-MIT preprocessing, and the 8 individual EEG biomarkers themselves.

5. **How significant is the existing novelty?**
   **Modest in its present state (4/10)** because it is uncalibrated (`chb01_03` scored `PROBABLE` instead of `CONFIRMED`), partially disconnected (`match_ictal_signatures` and `cohens_d` do not affect `CI`), and tested on only one subject where Branch 1 already had zero FPs.

6. **What is the biggest research gap?**
   **Absence of cross-patient (24-subject LOPO) evaluation and Branch 1 vs. Branch 1+2 ablation evidence** showing that Branch 2 actually suppresses real false positives without rejecting true frontal or myogenic seizures.

7. **What is the single most important improvement needed?**
   Implement scalable lazy dataset loading + run full **24-patient LOPO evaluation on CHB-MIT** with the **A1–A5 ablation study** (after fixing `CI` calibration and causal normalization).

8. **What should be developed next (exact order)?**
   1. Fix causal/rolling normalization in `data_processor.py` and remove the `2000`-window cap in `main.py`.
   2. Wire `cohens_d` + `match_ictal_signatures` into `compute_confidence_index()` and recalibrate `CI` thresholds (`R1.1`).
   3. Harden `get_temporal_baseline()` with robust median/MAD + artifact/seizure-excluded baseline windows (`R2.1`).
   4. Refactor `EEGEventDataset` for lazy per-file indexing and run full LOPO across all CHB-MIT subjects (`R1.2`) + TUAR artifact audit (`R2.3`).

9. **What would make this project suitable for a strong research publication?**
   Full CHB-MIT LOPO results + SzCORE-compliant event metrics (`FP/hr`, `Event F1`, `Latency`) + ablation proving Branch 2 outperforms temporal smoothing (`A2`) and competes with trained artifact classifiers (`Ingolfsson et al.`) without requiring labeled artifact data—ideally validated zero-shot on a second cohort like Siena Scalp EEG.

10. **Is the current project publishable, and at what level, if supported by its actual results?**
    - **Right now (with `chb01`-only results):** **No** for reputable peer-reviewed journals or main conferences (only suitable as a student/course technical project or GPU proposal).
    - **After completing Priority 1 + LOPO ablations (Section 10):** Publishable at reputable **IEEE/Springer/Elsevier biomedical engineering conferences or mid-tier journals** (e.g., *IEEE EMBC*, *IEEE BHI*, *Sensors*, *Biomedical Signal Processing and Control*).
    - **After completing Priority 1 + Priority 2 + Cross-dataset (Siena/TUAR) validation:** Competitive for **strong Q1 biomedical/neuroengineering venues** (e.g., *IEEE Transactions on Biomedical Engineering*, *Journal of Neural Engineering*, *Computers in Biology and Medicine*, *Scientific Reports*).
