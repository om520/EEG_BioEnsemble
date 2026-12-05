import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scipy import signal as sp_signal
from biomarkers import (
    _vectorized_perm_entropy_order3,
    compute_contrast_per_channel,
    extract_biomarkers_per_channel,
    get_temporal_baseline,
)
from calibrate_ci import CICalibrator
from data_processor import causal_zscore_normalize
from ensemble_connector import (
    FRONTAL_CHANNELS,
    check_artifact_rejection,
    compute_confidence_index,
    extract_episode_audit_features,
    match_ictal_signatures,
)
from main import refine_episode_bounds_with_unet
from model_unet import UNet1DModel
from run_lopo import evaluate_recording_ablations, score_szcore_events, split_train_val_files
import train as train_mod


class TestPipelineCore(unittest.TestCase):
    def test_causal_zscore_zero_future_leakage(self):
        rng = np.random.default_rng(123)
        fs = 256
        sig_a = rng.normal(0.0, 2.0, size=(18, fs * 20)).astype(np.float64)
        sig_b = sig_a.copy()
        sig_b[:, fs * 12 :] += 75.0  # Extreme perturbation strictly in future

        norm_a = causal_zscore_normalize(sig_a, fs=fs, trailing_sec=300, warmup_sec=4)
        norm_b = causal_zscore_normalize(sig_b, fs=fs, trailing_sec=300, warmup_sec=4)

        self.assertEqual(norm_a.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(norm_a)))
        np.testing.assert_allclose(norm_a[:, : fs * 12], norm_b[:, : fs * 12], atol=1e-6)

    def test_vectorized_perm_entropy_matches_reference(self):
        rng = np.random.default_rng(7)
        arr = rng.normal(size=(3, 18, 256))
        fast_pe = _vectorized_perm_entropy_order3(arr)

        ref_pe = np.zeros((3, 18), dtype=np.float64)
        for i in range(3):
            for c in range(18):
                x = arr[i, c]
                motifs = np.lib.stride_tricks.sliding_window_view(x, 3)
                ranks = np.argsort(motifs, axis=1, kind="stable")
                _, counts = np.unique(ranks, axis=0, return_counts=True)
                p = counts / counts.sum()
                ref_pe[i, c] = -np.sum(p * np.log2(p))

        np.testing.assert_allclose(fast_pe, ref_pe, atol=1e-11)

        zeros = np.zeros((2, 4, 32))
        np.testing.assert_allclose(_vectorized_perm_entropy_order3(zeros), 0.0, atol=1e-12)
        too_short = np.ones((2, 4, 2))
        np.testing.assert_allclose(_vectorized_perm_entropy_order3(too_short), 0.0, atol=1e-12)

    def test_unet_forward_and_map_shapes(self):
        model = UNet1DModel(in_channels=18, top_k_samples=256)
        model.eval()
        x = torch.randn(2, 18, 1024)
        with torch.no_grad():
            pmap = model.forward_map(x)
            pwin = model(x)
            pmap2 = model(x, return_map=True)

        self.assertEqual(pmap.shape, (2, 1024))
        self.assertEqual(pwin.shape, (2,))
        torch.testing.assert_close(pmap, pmap2)
        self.assertTrue(torch.all((pmap > 0.0) & (pmap < 1.0)).item())
        expected_win = pmap.topk(256, dim=-1).values.mean(dim=-1)
        torch.testing.assert_close(pwin, expected_win)

    def test_temporal_baseline_cluster_exclusion_and_fallback(self):
        windows = np.arange(500, dtype=np.float32)[:, None, None] * np.ones((1, 2, 4), dtype=np.float32)

        # Case 1: Early seizure at index 5 -> pre-seizure window unavailable -> post-seizure fallback
        post_base = get_temporal_baseline(windows, seizure_start_idx=5, fs_windows=0.5, min_windows=30)
        self.assertGreaterEqual(len(post_base), 30)
        self.assertTrue(np.all(post_base[:, 0, 0] >= 155))

        # Case 2: Contaminated 5-10 min prior expands cleanly to 5-20 min and skips high-prob windows
        probs = np.zeros(500, dtype=np.float32)
        probs[50:190] = 0.85  # Contaminates 5-10 min prior ([50..200]) for seizure at idx=350
        clean_base = get_temporal_baseline(
            windows, seizure_start_idx=350, fs_windows=0.5, candidate_probs=probs, prob_thresh=0.5, min_windows=30
        )
        self.assertGreaterEqual(len(clean_base), 30)
        chosen_idx = clean_base[:, 0, 0].astype(int)
        self.assertTrue(np.all(probs[chosen_idx] < 0.5))

    def test_artifact_gates_and_confidence_index_safety(self):
        rng = np.random.default_rng(42)
        fs = 256
        t = np.arange(1024) / fs

        # Realistic 0.5-30 Hz bandlimited EEG baseline (40 windows, 18 channels)
        sos_eeg = sp_signal.butter(4, [0.5, 30.0], btype="bandpass", fs=fs, output="sos")
        bg_noise = sp_signal.sosfiltfilt(sos_eeg, rng.normal(0.0, 0.4, size=(40, 18, 1024)), axis=2)
        base_wins = bg_noise + 0.3 * np.sin(2 * np.pi * 6.0 * t)
        bio_base = extract_biomarkers_per_channel(base_wins, fs=fs)
        base_stats = {k: np.mean(v, axis=0) for k, v in bio_base.items()}

        # 1. Broadband high-frequency EMG noise (20-44.5 Hz, matching preprocessed passband) across >= 4 channels
        sos_emg = sp_signal.butter(4, [20.0, 44.5], btype="bandpass", fs=fs, output="sos")
        emg_noise = sp_signal.sosfiltfilt(sos_emg, rng.normal(0.0, 1.0, size=(5, 18, 1024)), axis=2)
        emg_wins = base_wins[:5].copy() + 3.0 * emg_noise
        bio_emg = extract_biomarkers_per_channel(emg_wins, fs=fs)
        verdict_emg = check_artifact_rejection({k: np.mean(v, axis=0) for k, v in bio_emg.items()}, base_stats)
        self.assertEqual(verdict_emg[0], "REJECT_MUSCLE")

        contrasts_emg = compute_contrast_per_channel(bio_emg, bio_base, len(emg_wins))
        sig_emg = match_ictal_signatures({k: np.mean(v, axis=0) for k, v in bio_emg.items()}, base_stats)
        rep_emg = compute_confidence_index(0.95, 3, contrasts_emg, verdict_emg, sig_emg)
        self.assertEqual(rep_emg["status"], "REJECTED")
        self.assertEqual(rep_emg["confidence_index"], 0.0)
        self.assertEqual(rep_emg["focal_channels"], [])

        # 2. Frontal eyeblink transients (high delta + high kurtosis on FRONTAL_CHANNELS only)
        eog_wins = base_wins[:5].copy()
        blink_pulse = np.zeros(1024)
        blink_pulse[480:540] = 8.0 * np.sin(np.pi * np.arange(60) / 60.0)
        for ch in FRONTAL_CHANNELS:
            eog_wins[:, ch, :] += blink_pulse
        bio_eog = extract_biomarkers_per_channel(eog_wins, fs=fs)
        verdict_eog = check_artifact_rejection({k: np.mean(v, axis=0) for k, v in bio_eog.items()}, base_stats)
        self.assertEqual(verdict_eog[0], "REJECT_EYEBLINK")

        rep_eog = compute_confidence_index(0.90, 3, contrasts_emg, verdict_eog, sig_emg)
        self.assertEqual(rep_eog["status"], "REJECTED")
        self.assertEqual(rep_eog["artifact_type"], "REJECT_EYEBLINK")

        # 3. Genuine 3.5 Hz ictal spike-wave discharge across 10 channels
        seiz_wins = base_wins[:5].copy()
        spike_wave = (
            3.5 * np.sin(2 * np.pi * 3.5 * t)
            + 1.5 * np.sin(2 * np.pi * 7.0 * t)
            + 0.8 * np.sin(2 * np.pi * 10.5 * t)
        )
        for ch in range(4, 14):
            seiz_wins[:, ch, :] += spike_wave
        bio_seiz = extract_biomarkers_per_channel(seiz_wins, fs=fs)
        mean_seiz = {k: np.mean(v, axis=0) for k, v in bio_seiz.items()}
        verdict_ok = check_artifact_rejection(mean_seiz, base_stats)
        self.assertEqual(verdict_ok[0], "PASS")

        contrasts_ok = compute_contrast_per_channel(bio_seiz, bio_base, len(seiz_wins))
        sig_ok = match_ictal_signatures(mean_seiz, base_stats)
        self.assertGreaterEqual(sig_ok["total_supporting_channels"], 4)
        rep_ok = compute_confidence_index(0.92, 3, contrasts_ok, verdict_ok, sig_ok)
        self.assertTrue(rep_ok["reliable"])
        self.assertEqual(rep_ok["status"], "CONFIRMED")
        self.assertGreaterEqual(rep_ok["confidence_index"], 0.45)

        # 4. Contrast computation must be deterministic without mutating global np.random state
        np.random.seed(12345)
        expected_next = np.random.random()
        np.random.seed(12345)
        contrasts_repeat = compute_contrast_per_channel(bio_seiz, bio_base, len(seiz_wins))
        actual_next = np.random.random()
        self.assertEqual(expected_next, actual_next)
        np.testing.assert_allclose(
            contrasts_ok["line_length"]["ci_low"],
            contrasts_repeat["line_length"]["ci_low"],
            atol=1e-12,
        )

    def test_memmap_dataset_masks_and_unet_refinement(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            n_win = 14  # 30s recording (window=4, step=2)
            syn_windows = np.random.default_rng(11).normal(size=(n_win, 18, 1024)).astype(np.float32)

            with (
                patch.object(train_mod, "parse_summary_txt", return_value={"syn_01.edf": [(10, 16)]}),
                patch.object(train_mod, "download_edf", return_value=os.path.join(tmp_dir, "syn_01.edf")),
                patch.object(train_mod, "preprocess_edf", return_value=(syn_windows, [f"ch{i}" for i in range(18)], 256)),
            ):
                ds = train_mod.EEGEventDataset(
                    [("chb_syn", "syn_01.edf")],
                    window_sec=4,
                    overlap_sec=2,
                    data_dir=tmp_dir,
                    return_masks=True,
                )

            self.assertEqual(len(ds), n_win)
            # Window 4 covers [8s..12s] against seizure [10s..16s]: overlap=2.0s -> positive label, half mask active
            x4, y4, m4 = ds[4]
            self.assertEqual(tuple(x4.shape), (18, 1024))
            self.assertEqual(tuple(m4.shape), (1024,))
            self.assertEqual(float(y4.item()), 1.0)
            self.assertEqual(float(m4[:512].sum().item()), 0.0)
            self.assertEqual(float(m4[512:].sum().item()), 512.0)
            # Negative indexing
            x_last, _, _ = ds[-1]
            self.assertEqual(tuple(x_last.shape), (18, 1024))

            # 1-epoch U-Net smoke training + boundary refinement
            ckpt = os.path.join(tmp_dir, "test_unet.pth")
            saved_ckpt, _, best_loss = train_mod.train_model(
                "unet", ds, ds, epochs=1, batch_size=4, ckpt_path=ckpt
            )
            self.assertTrue(os.path.exists(saved_ckpt))
            self.assertTrue(np.isfinite(best_loss))

            unet = UNet1DModel(in_channels=18)
            unet.load_state_dict(torch.load(saved_ckpt, map_location="cpu", weights_only=True))
            unet.eval()
            ref_s, ref_e = refine_episode_bounds_with_unet(unet, syn_windows[4:7], ep_start_idx=4, device="cpu")
            self.assertGreaterEqual(ref_s, 8.0)
            self.assertLessEqual(ref_e, 16.0)
            self.assertLessEqual(ref_s, ref_e)
            ds.close()
            del ds

    def test_calibrator_and_szcore_scoring(self):
        rng = np.random.default_rng(99)
        feats, labels = [], []
        for _ in range(12):
            feats.append(
                {
                    "ensemble_prob": float(rng.uniform(0.80, 0.98)),
                    "A_norm": 1.0,
                    "strong_count": int(rng.integers(5, 8)),
                    "B_stat": 1.0,
                    "S_ictal": float(rng.uniform(0.5, 1.0)),
                    "B_phys": float(rng.uniform(0.8, 1.0)),
                    "mean_z": float(rng.uniform(4.0, 9.0)),
                    "mean_d": float(rng.uniform(1.5, 3.0)),
                }
            )
            labels.append(1)
            feats.append(
                {
                    "ensemble_prob": float(rng.uniform(0.50, 0.65)),
                    "A_norm": 0.33,
                    "strong_count": int(rng.integers(0, 2)),
                    "B_stat": float(rng.uniform(0.0, 0.25)),
                    "S_ictal": 0.0,
                    "B_phys": float(rng.uniform(0.0, 0.2)),
                    "mean_z": float(rng.uniform(0.5, 1.8)),
                    "mean_d": float(rng.uniform(0.1, 0.6)),
                }
            )
            labels.append(0)

        cal = CICalibrator(alpha_target_fpr=0.10, target_sensitivity=0.90).fit(feats, labels)
        with tempfile.TemporaryDirectory() as tmp_dir:
            cal_path = os.path.join(tmp_dir, "cal.json")
            cal.save(cal_path)
            cal2 = CICalibrator.load(cal_path)

        pos_ci1, pos_st1 = cal.predict_status(feats[0])
        pos_ci2, pos_st2 = cal2.predict_status(feats[0])
        neg_ci, neg_st = cal2.predict_status(feats[1])
        self.assertAlmostEqual(pos_ci1, pos_ci2, places=10)
        self.assertEqual(pos_st1, pos_st2)
        self.assertGreater(pos_ci1, neg_ci)
        self.assertIn(pos_st1, ("CONFIRMED", "PROBABLE"))
        self.assertEqual(neg_st, "REJECTED")

        # Test compute_confidence_index integration with calibrator
        extract_dummy = extract_episode_audit_features(0.95, 3, {}, {"total_supporting_channels": 8})
        self.assertIn("B_phys", extract_dummy)

        # SzCORE event scoring
        m1 = score_szcore_events([(2985.0, 3030.0)], [(2996.0, 3036.0)], 3600.0)
        self.assertEqual(m1["tp_gt"], 1)
        self.assertEqual(m1["fp_events"], 0)
        self.assertEqual(m1["sensitivity"], 1.0)
        self.assertEqual(m1["f1"], 1.0)
        self.assertEqual(m1["onset_latencies"], [-11.0])

        # Gap merging on FP events
        m0 = score_szcore_events([(100.0, 104.0), (106.0, 110.0), (500.0, 504.0)], [], 1800.0)
        self.assertIsNone(m0["sensitivity"])
        self.assertEqual(m0["fp_events"], 2)
        self.assertAlmostEqual(m0["fp_per_hour"], 4.0)

    def test_ablation_emg_rejection_and_disjoint_split(self):
        # Verify A1->A5 ablation eliminates a sustained broadband EMG false positive
        rng = np.random.default_rng(77)
        fs = 256
        t = np.arange(1024) / fs
        n_win = 350
        windows = rng.normal(0.0, 0.25, size=(n_win, 18, 1024)).astype(np.float32)
        for w in range(n_win):
            windows[w] += (0.2 * np.sin(2 * np.pi * 6.0 * t)).astype(np.float32)

        sos_emg = sp_signal.butter(4, [20.0, 44.5], btype="bandpass", fs=fs, output="sos")
        emg_burst = sp_signal.sosfiltfilt(sos_emg, rng.normal(0.0, 1.0, size=(5, 18, 1024)), axis=2)
        windows[320:325] = (windows[320:325] + 3.5 * emg_burst).astype(np.float32)

        results = [
            {
                "idx": i,
                "window": windows[i],
                "P": 0.92 if 320 <= i <= 324 else 0.05,
                "votes": 3 if 320 <= i <= 324 else 0,
                "pc": 0.92 if 320 <= i <= 324 else 0.05,
                "pt": 0.92 if 320 <= i <= 324 else 0.05,
                "pu": 0.92 if 320 <= i <= 324 else 0.05,
            }
            for i in range(n_win)
        ]

        abl = evaluate_recording_ablations(windows, results, gt_intervals=[], recording_duration_sec=n_win * 2 + 2)
        self.assertEqual(abl["A1_raw_ensemble"]["fp_events"], 1)
        self.assertEqual(abl["A2_duration_smoothing"]["fp_events"], 1)
        self.assertEqual(abl["A3_artifact_gate_only"]["fp_events"], 0)
        self.assertEqual(abl["A5_full_hybrid"]["fp_events"], 0)

        # Verify split_train_val_files is disjoint even with 1 train patient
        p_pairs = {"chb02": [("chb02", f"chb02_0{i}.edf") for i in range(1, 6)]}
        tr_f, va_f = split_train_val_files(p_pairs, ["chb02"])
        self.assertTrue(len(tr_f) > 0 and len(va_f) > 0)
        self.assertEqual(set(tr_f).intersection(set(va_f)), set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
