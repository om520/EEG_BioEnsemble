from itertools import permutations
import numpy as np
from scipy import stats, signal

# Precompute permutation lookup for order=3 (6 valid permutations of {0,1,2})
_PERM_CODES = {
    9 * p[0] + 3 * p[1] + p[2]: idx
    for idx, p in enumerate(permutations(range(3)))
}
_CODE_LOOKUP = np.full(27, -1, dtype=np.int64)
for _code, _idx in _PERM_CODES.items():
    _CODE_LOOKUP[_code] = _idx


def get_temporal_baseline(
    all_windows,
    seizure_start_idx,
    fs_windows=0.5,
    candidate_probs=None,
    prob_thresh=0.5,
    min_windows=30,
):
    """
    Extract an uncontaminated patient-specific baseline from 5-10 minutes
    BEFORE the detected seizure (expanding up to 20 min prior or falling back
    to 5-10 min AFTER if the episode is near recording start).
    If candidate_probs is provided, any window with probability >= prob_thresh
    is excluded so prior clustered seizures do not contaminate the baseline.
    """
    n_total = len(all_windows)
    if n_total == 0:
        return all_windows[0:0]

    def _select_clean(start_i, end_i):
        s = max(0, int(start_i))
        e = min(n_total, int(end_i))
        if e <= s:
            return None
        indices = np.arange(s, e)
        if candidate_probs is not None:
            probs_arr = np.asarray(candidate_probs)
            indices = indices[probs_arr[indices] < prob_thresh]
        if len(indices) >= min_windows:
            return all_windows[indices]
        return None

    # 1. Primary window: 5-10 min before seizure
    win = _select_clean(
        seizure_start_idx - (10 * 60 * fs_windows),
        seizure_start_idx - (5 * 60 * fs_windows),
    )
    if win is not None:
        return win

    # 2. Extended prior window: 5-20 min before seizure (if clustered seizures reduced clean count)
    win = _select_clean(
        seizure_start_idx - (20 * 60 * fs_windows),
        seizure_start_idx - (5 * 60 * fs_windows),
    )
    if win is not None:
        return win

    # 3. Post-seizure fallback (for episodes near recording start): 5-15 min after onset
    win = _select_clean(
        seizure_start_idx + (5 * 60 * fs_windows),
        seizure_start_idx + (15 * 60 * fs_windows),
    )
    if win is not None:
        return win

    return all_windows[0:0]


def _vectorized_perm_entropy_order3(sub_windows):
    """
    Vectorized order-3, delay-1 permutation entropy across (N, C, M) windows.
    Matches scalar _perm_entropy(x, order=3, delay=1) to floating-point precision.
    """
    N, C, M = sub_windows.shape
    if M < 3:
        return np.zeros((N, C), dtype=np.float64)

    motifs = np.lib.stride_tricks.sliding_window_view(sub_windows, 3, axis=2)  # (N, C, M-2, 3)
    ranks = np.argsort(motifs, axis=-1, kind='stable')
    codes = 9 * ranks[..., 0] + 3 * ranks[..., 1] + ranks[..., 2]
    perm_ids = _CODE_LOOKUP[codes]  # (N, C, M-2) in [0..5]

    counts = np.zeros((N, C, 6), dtype=np.float64)
    for k in range(6):
        counts[..., k] = np.sum(perm_ids == k, axis=-1)

    totals = np.sum(counts, axis=-1, keepdims=True) + 1e-12
    probs = counts / totals
    with np.errstate(divide='ignore', invalid='ignore'):
        log_p = np.where(probs > 0, np.log2(probs), 0.0)
    return -np.sum(probs * log_p, axis=-1)


def extract_biomarkers_per_channel(windows, fs=256):
    """
    Extract 8 physiological biomarkers PER CHANNEL, PER WINDOW.
    windows: shape (N_windows, 18_channels, 1024_samples)
    Returns: dict of biomarker_name -> array shape (N_windows, 18_channels)
    """
    if len(windows) == 0:
        return {}

    N, C, T = windows.shape
    bio = {}

    # --- Time-domain ---
    bio['line_length'] = np.mean(np.abs(np.diff(windows, axis=2)), axis=2)   # (N, 18)
    bio['rms']         = np.sqrt(np.mean(windows ** 2, axis=2))              # (N, 18)
    bio['kurtosis']    = stats.kurtosis(windows, axis=2)                     # (N, 18)

    # Hjorth Complexity
    dx  = np.diff(windows, axis=2)
    ddx = np.diff(dx, axis=2)
    var_x   = np.var(windows, axis=2) + 1e-12
    var_dx  = np.var(dx, axis=2) + 1e-12
    var_ddx = np.var(ddx, axis=2) + 1e-12
    mobility_x  = np.sqrt(var_dx / var_x)
    mobility_dx = np.sqrt(var_ddx / var_dx)
    bio['hjorth_complexity'] = mobility_dx / (mobility_x + 1e-12)            # (N, 18)

    # --- Frequency-domain (Welch PSD per channel per window) ---
    flat = windows.reshape(N * C, T)
    freqs, psd = signal.welch(flat, fs=fs, nperseg=min(256, T), axis=1)
    total_power = np.sum(psd, axis=1, keepdims=True) + 1e-12

    theta_delta = np.sum(psd[:, (freqs >= 0.5) & (freqs < 8)], axis=1) / total_power.squeeze()
    high_gamma  = np.sum(psd[:, (freqs >= 25) & (freqs < 45)], axis=1) / total_power.squeeze()
    bio['rel_theta_delta_power'] = theta_delta.reshape(N, C)                 # (N, 18)
    bio['rel_high_gamma_power']  = high_gamma.reshape(N, C)                  # (N, 18)

    psd_norm = psd / total_power
    spec_ent = -np.sum(psd_norm * np.log2(psd_norm + 1e-12), axis=1) / np.log2(psd.shape[1])
    bio['spectral_entropy'] = spec_ent.reshape(N, C)                         # (N, 18)

    # Vectorized permutation entropy proxy (subsampled 4x -> 64 Hz)
    bio['sample_entropy'] = _vectorized_perm_entropy_order3(windows[:, :, ::4])

    return bio


def compute_contrast_per_channel(
    seizure_bio,
    baseline_bio,
    n_seizure_windows,
    overlap_fraction=0.5,
    robust=True,
):
    """
    Contrast candidate episode biomarkers against the patient's temporal baseline.
    Uses robust Median / MAD baseline statistics by default so occasional spikes
    in the baseline buffer do not inflate variance.
    """
    contrasts = {}
    n_eff = max(1, int(n_seizure_windows * (1 - overlap_fraction)))
    z_threshold = 2.0 * np.sqrt(n_seizure_windows / max(n_eff, 1))

    for name in seizure_bio:
        seiz_vals = seizure_bio[name]
        base_vals = baseline_bio[name]

        if robust:
            base_loc = np.median(base_vals, axis=0)
            base_mad = 1.4826 * np.median(np.abs(base_vals - base_loc), axis=0)
            base_std_raw = np.std(base_vals, axis=0)
            # Fall back to standard deviation only if MAD collapses on discrete/flat channels
            base_scale = np.where(base_mad > 1e-10, base_mad, base_std_raw)
            seiz_loc = np.median(seiz_vals, axis=0)
            seiz_mad = 1.4826 * np.median(np.abs(seiz_vals - seiz_loc), axis=0)
            seiz_std_raw = np.std(seiz_vals, axis=0)
            seiz_scale = np.where(seiz_mad > 1e-10, seiz_mad, seiz_std_raw)
        else:
            base_loc = np.mean(base_vals, axis=0)
            base_scale = np.std(base_vals, axis=0)
            seiz_loc = np.mean(seiz_vals, axis=0)
            seiz_scale = np.std(seiz_vals, axis=0)

        z_scores = np.zeros_like(base_loc, dtype=float)
        valid = base_scale > 1e-10
        z_scores[valid] = (seiz_loc[valid] - base_loc[valid]) / base_scale[valid]

        pooled = np.sqrt((base_scale**2 + seiz_scale**2) / 2.0) + 1e-12
        cohens_d = (seiz_loc - base_loc) / pooled

        significant = np.abs(z_scores) > z_threshold
        strong_effect = significant & (np.abs(cohens_d) >= 0.8)

        reliable = n_seizure_windows >= 3
        if 3 <= n_seizure_windows < 30:
            rng = np.random.default_rng(42)
            idx_mat = rng.integers(0, n_seizure_windows, size=(200, n_seizure_windows))
            boot_samples = seiz_vals[idx_mat]  # (200, n_seiz, 18)
            boot_locs = np.median(boot_samples, axis=1) if robust else np.mean(boot_samples, axis=1)
            ci_low  = np.percentile(boot_locs, 2.5, axis=0)
            ci_high = np.percentile(boot_locs, 97.5, axis=0)
            ci_non_zero = (ci_low > base_loc) | (ci_high < base_loc)
            strong_effect = strong_effect & ci_non_zero
        else:
            ci_low = ci_high = None

        contrasts[name] = {
            'z_scores': z_scores,
            'cohens_d': cohens_d,
            'significant_channels': significant,
            'strong_channels': strong_effect,
            'n_significant': int(np.sum(significant)),
            'n_strong': int(np.sum(strong_effect)),
            'reliable': reliable,
            'ci_low': ci_low,
            'ci_high': ci_high,
        }

    return contrasts
