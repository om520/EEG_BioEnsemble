import os
import urllib.request
import warnings
import mne
import numpy as np

PHYSIONET_BASE_URL = "https://physionet.org/files/chbmit/1.0.0/"

CANONICAL_BIPOLAR_18 = [
    ("FP1", "F7"), ("F7", "T7"), ("T7", "P7"), ("P7", "O1"),  # Left Temporal
    ("FP1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),  # Left Parasagittal
    ("FP2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),  # Right Parasagittal
    ("FP2", "F8"), ("F8", "T8"), ("T8", "P8"), ("P8", "O2"),  # Right Temporal
    ("FZ", "CZ"),  ("CZ", "PZ")                               # Midline
]


def download_edf(patient_id, file_name, download_dir="data"):
    os.makedirs(download_dir, exist_ok=True)
    file_path = os.path.join(download_dir, file_name)
    if not os.path.exists(file_path):
        url = f"{PHYSIONET_BASE_URL}{patient_id}/{file_name}"
        print(f"Downloading {url} to {file_path}...")
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response, open(file_path, 'wb') as out_file:
                out_file.write(response.read())
            print("Download complete.")
        except Exception as e:
            print(f"Failed to download {url}: {e}")
            return None
    else:
        print(f"File {file_path} already exists. Skipping download.")
    return file_path


def causal_zscore_normalize(signal_2d, fs=256, trailing_sec=300, warmup_sec=4):
    """
    Strictly causal per-channel z-score normalization along time axis=1.
    At sample t >= warmup_samples, mean and std are computed only over
    [max(0, t - W + 1), t], preventing future look-ahead within a recording.
    Samples during the initial warmup window [0, warmup_samples) use the
    initial warmup_sec segment statistics so window 0 is well-scaled.
    """
    C, T = signal_2d.shape
    W = max(1, int(trailing_sec * fs))
    warmup = min(T, max(2, int(warmup_sec * fs)))

    x = signal_2d.astype(np.float64, copy=False)
    csum = np.cumsum(x, axis=1)
    csum_sq = np.cumsum(x * x, axis=1)

    idx = np.arange(T, dtype=np.int64)
    win_len = np.minimum(idx + 1, W).astype(np.float64)

    # Sum over [t - W + 1, t]: csum[t] - csum[t - W] (0 when t < W)
    sum_w = csum.copy()
    sum_sq_w = csum_sq.copy()
    if T > W:
        sum_w[:, W:] = csum[:, W:] - csum[:, :-W]
        sum_sq_w[:, W:] = csum_sq[:, W:] - csum_sq[:, :-W]

    means = sum_w / win_len
    vars_w = np.maximum(sum_sq_w / win_len - means * means, 0.0)
    stds = np.sqrt(vars_w) + 1e-8

    # Stabilize the initial warmup prefix (< warmup samples) using warmup window stats
    if warmup > 0 and T >= warmup:
        init_mean = np.mean(x[:, :warmup], axis=1, keepdims=True)
        init_std = np.std(x[:, :warmup], axis=1, keepdims=True) + 1e-8
        means[:, :warmup] = init_mean
        stds[:, :warmup] = init_std

    normed = (x - means) / stds
    return normed.astype(np.float32)


def preprocess_edf(
    file_path,
    window_sec=4,
    overlap_sec=2,
    target_fs=256,
    notch_freq=60.0,
    norm_mode="causal",
    trailing_norm_sec=300,
):
    print(f"Loading {file_path}...")
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Channel names are not unique.*")
            raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    except Exception as e:
        print(f"Error reading EDF: {e}")
        return None, None, None

    # Standardize channel names (strip 'EEG ', remove '-REF' etc.)
    rename_dict = {}
    for ch in raw.ch_names:
        clean = ch.replace('EEG ', '').replace('-REF', '').replace('-LE', '').strip().upper()
        rename_dict[ch] = clean
    raw.rename_channels(rename_dict)

    if int(raw.info['sfreq']) != target_fs:
        print(f"Resampling from {int(raw.info['sfreq'])} Hz to {target_fs} Hz...")
        raw.resample(target_fs, verbose=False)

    # Filtering
    if notch_freq is not None:
        print(f"Applying filters (0.5-45 Hz bandpass, {notch_freq:.0f} Hz notch)...")
    else:
        print("Applying filters (0.5-45 Hz bandpass)...")
    raw.filter(l_freq=0.5, h_freq=45.0, fir_design='firwin', verbose=False)
    if notch_freq is not None and notch_freq < (target_fs / 2.0):
        raw.notch_filter(freqs=float(notch_freq), verbose=False)

    # Create bipolar channels
    print("Creating 18 canonical bipolar channels...")
    bipolar_data = []
    ch_names = []

    for anode, cathode in CANONICAL_BIPOLAR_18:
        target_bipolar = f"{anode}-{cathode}"
        if target_bipolar in raw.ch_names:
            idx = raw.ch_names.index(target_bipolar)
            data, _ = raw[idx, :]
            bipolar_data.append(data[0])
            ch_names.append(target_bipolar)
        elif f"{target_bipolar}-0" in raw.ch_names:
            idx = raw.ch_names.index(f"{target_bipolar}-0")
            data, _ = raw[idx, :]
            bipolar_data.append(data[0])
            ch_names.append(target_bipolar)
        elif anode in raw.ch_names and cathode in raw.ch_names:
            idx_a = raw.ch_names.index(anode)
            idx_c = raw.ch_names.index(cathode)
            data_a, _ = raw[idx_a, :]
            data_c, _ = raw[idx_c, :]
            bipolar_data.append(data_a[0] - data_c[0])
            ch_names.append(target_bipolar)
        else:
            print(f"Warning: Could not find {target_bipolar} or its referential components. Filling with zeros.")
            bipolar_data.append(np.zeros(raw.n_times, dtype=np.float32))
            ch_names.append(target_bipolar)

    bipolar_array = np.array(bipolar_data, dtype=np.float32)  # (18, N_samples)

    fs = int(raw.info['sfreq'])
    if norm_mode == "causal":
        bipolar_array = causal_zscore_normalize(
            bipolar_array, fs=fs, trailing_sec=trailing_norm_sec, warmup_sec=window_sec
        )
    else:
        means = np.mean(bipolar_array, axis=1, keepdims=True)
        stds = np.std(bipolar_array, axis=1, keepdims=True) + 1e-8
        bipolar_array = ((bipolar_array - means) / stds).astype(np.float32)

    # Windowing
    print(f"Slicing into {window_sec}s windows with {overlap_sec}s overlap...")
    window_samples = int(window_sec * fs)
    step_samples = int((window_sec - overlap_sec) * fs)

    if bipolar_array.shape[1] < window_samples:
        empty = np.empty((0, len(CANONICAL_BIPOLAR_18), window_samples), dtype=np.float32)
        print(f"Generated 0 windows of shape {empty.shape[1:]}")
        return empty, ch_names, fs

    windows = [
        bipolar_array[:, start : start + window_samples]
        for start in range(0, bipolar_array.shape[1] - window_samples + 1, step_samples)
    ]
    windows_array = np.array(windows, dtype=np.float32)  # (N_windows, 18, 1024)
    print(f"Generated {windows_array.shape[0]} windows of shape {windows_array.shape[1:]}")

    return windows_array, ch_names, fs
