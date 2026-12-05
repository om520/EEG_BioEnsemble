import argparse
import os
import random

import numpy as np
import torch

from biomarkers import (
    compute_contrast_per_channel,
    extract_biomarkers_per_channel,
    get_temporal_baseline,
)
from data_processor import download_edf, preprocess_edf
from ensemble_connector import (
    check_artifact_rejection,
    compute_confidence_index,
    extract_episode_audit_features,
    match_ictal_signatures,
)
from model_cnn import CNN1DModel
from model_transformer import EEGTransformer
from model_unet import UNet1DModel

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


def group_contiguous(indices, tol=2):
    if not indices:
        return []
    episodes = []
    start = indices[0]
    last = indices[0]
    for i in indices[1:]:
        if i - last <= tol:
            last = i
        else:
            episodes.append((start, last))
            start = i
            last = i
    episodes.append((start, last))
    return episodes


def print_banner(text):
    print("\n" + "=" * 70)
    print(f" {text}")
    print("=" * 70)


def load_ensemble_models(device=None, weights_dir="."):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cnn = CNN1DModel(in_channels=18).to(device)
    transformer = EEGTransformer(in_channels=18).to(device)
    unet = UNet1DModel(in_channels=18).to(device)

    weight_files = {
        "cnn": (cnn, os.path.join(weights_dir, "weights_cnn.pth")),
        "transformer": (transformer, os.path.join(weights_dir, "weights_transformer.pth")),
        "unet": (unet, os.path.join(weights_dir, "weights_unet.pth")),
    }
    loaded = {}
    for name, (model, w_path) in weight_files.items():
        if os.path.exists(w_path):
            model.load_state_dict(torch.load(w_path, map_location=device, weights_only=True))
            loaded[name] = True
            print(f"Loaded trained weights for {name} from {w_path}.")
        else:
            loaded[name] = False
            print(f"Warning: {w_path} not found. Using untrained random weights for {name}.")
        model.eval()

    return cnn, transformer, unet, loaded


def run_ensemble_inference(windows, cnn, transformer, unet, device=None, batch_size=32):
    if device is None:
        device = next(cnn.parameters()).device

    results = []
    if windows is None or len(windows) == 0:
        return results

    with torch.no_grad():
        windows_tensor = torch.as_tensor(windows, dtype=torch.float32)
        for i in range(0, len(windows_tensor), batch_size):
            w = windows_tensor[i : i + batch_size].to(device)
            p_cnn = cnn(w).cpu().numpy()
            p_trans = transformer(w).cpu().numpy()
            p_unet = unet(w).cpu().numpy()

            for j in range(len(w)):
                idx = i + j
                p_c = float(p_cnn[j])
                p_t = float(p_trans[j])
                p_u = float(p_unet[j])
                P = 0.35 * p_c + 0.35 * p_t + 0.30 * p_u
                votes = int(p_c > 0.5) + int(p_t > 0.5) + int(p_u > 0.5)
                results.append(
                    {
                        "idx": idx,
                        "window": windows[idx],
                        "P": float(P),
                        "votes": votes,
                        "pc": p_c,
                        "pt": p_t,
                        "pu": p_u,
                    }
                )
    return results


def refine_episode_bounds_with_unet(
    unet,
    seiz_wins,
    ep_start_idx,
    window_sec=4,
    step_sec=2,
    fs=256,
    device=None,
    thresh=0.5,
    min_run_samples=64,
):
    """
    Use U-Net sample-level probability maps across an episode's windows to
    localize sub-second onset and offset boundaries.
    """
    coarse_start = float(ep_start_idx * step_sec)
    coarse_end = float((ep_start_idx + len(seiz_wins) - 1) * step_sec + window_sec)
    if unet is None or len(seiz_wins) == 0:
        return coarse_start, coarse_end

    if device is None:
        device = next(unet.parameters()).device

    win_len = int(window_sec * fs)
    step_len = int(step_sec * fs)
    total_samples = (len(seiz_wins) - 1) * step_len + win_len

    prob_sum = np.zeros(total_samples, dtype=np.float64)
    prob_cnt = np.zeros(total_samples, dtype=np.float64)

    with torch.no_grad():
        x = torch.as_tensor(seiz_wins, dtype=torch.float32, device=device)
        maps = unet.forward_map(x).cpu().numpy()

    for k in range(len(seiz_wins)):
        offset = k * step_len
        n_samp = min(win_len, maps.shape[1], total_samples - offset)
        prob_sum[offset : offset + n_samp] += maps[k, :n_samp]
        prob_cnt[offset : offset + n_samp] += 1.0

    avg_map = prob_sum / np.maximum(prob_cnt, 1.0)
    active = avg_map >= thresh
    if not np.any(active):
        return coarse_start, coarse_end

    # Find contiguous active runs; filter tiny isolated glitches if any >= min_run_samples exist
    padded = np.concatenate(([False], active, [False]))
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0] - 1

    sustained = [(s, e) for s, e in zip(starts, ends) if (e - s + 1) >= min_run_samples]
    runs = sustained if sustained else list(zip(starts, ends))

    refined_start = coarse_start + runs[0][0] / float(fs)
    refined_end = coarse_start + (runs[-1][1] + 1) / float(fs)
    return float(refined_start), float(refined_end)


def audit_episode(
    windows,
    results,
    ep_start,
    ep_end,
    unet=None,
    device=None,
    calibrator=None,
    window_sec=4,
    step_sec=2,
    fs=256,
):
    seiz_wins = np.array([r["window"] for r in results[ep_start : ep_end + 1]])
    candidate_probs = [r["P"] for r in results]
    baseline_wins = get_temporal_baseline(
        windows,
        ep_start,
        fs_windows=1.0 / step_sec,
        candidate_probs=candidate_probs,
        prob_thresh=0.5,
    )

    coarse_bounds = (ep_start * step_sec, ep_end * step_sec + window_sec)
    refined_bounds = (
        refine_episode_bounds_with_unet(
            unet, seiz_wins, ep_start, window_sec=window_sec, step_sec=step_sec, fs=fs, device=device
        )
        if unet is not None
        else (float(coarse_bounds[0]), float(coarse_bounds[1]))
    )

    if len(baseline_wins) == 0:
        return {
            "coarse_bounds": coarse_bounds,
            "refined_bounds": refined_bounds,
            "n_seiz_windows": len(seiz_wins),
            "n_base_windows": 0,
            "art_verdict": None,
            "contrasts": None,
            "signature": None,
            "report": None,
            "feats": None,
        }

    bio_seiz = extract_biomarkers_per_channel(seiz_wins, fs=fs)
    bio_base = extract_biomarkers_per_channel(baseline_wins, fs=fs)
    base_stats = {name: np.mean(vals, axis=0) for name, vals in bio_base.items()}
    mean_seiz_bio = {name: np.mean(vals, axis=0) for name, vals in bio_seiz.items()}

    art_verdict = check_artifact_rejection(mean_seiz_bio, base_stats)
    contrasts = compute_contrast_per_channel(bio_seiz, bio_base, len(seiz_wins))
    signature = match_ictal_signatures(mean_seiz_bio, base_stats)

    avg_P = float(np.mean([r["P"] for r in results[ep_start : ep_end + 1]]))
    avg_v = int(np.round(np.mean([r["votes"] for r in results[ep_start : ep_end + 1]])))
    feats = extract_episode_audit_features(avg_P, avg_v, contrasts, signature)
    report = compute_confidence_index(
        avg_P, avg_v, contrasts, art_verdict, signature, calibrator=calibrator
    )

    return {
        "coarse_bounds": coarse_bounds,
        "refined_bounds": refined_bounds,
        "n_seiz_windows": len(seiz_wins),
        "n_base_windows": len(baseline_wins),
        "art_verdict": art_verdict,
        "contrasts": contrasts,
        "signature": signature,
        "report": report,
        "feats": feats,
    }


def main():
    parser = argparse.ArgumentParser(description="Run hybrid EEG seizure detection on a CHB-MIT EDF file.")
    parser.add_argument("--patient", type=str, default="chb01")
    parser.add_argument("--file", type=str, default="chb01_03.edf")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--notch_freq", type=float, default=60.0)
    args = parser.parse_args()

    print_banner("CHB-MIT EEG SEIZURE DETECTION PIPELINE (v2)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Initializing Models on {device}...")
    cnn, transformer, unet, _ = load_ensemble_models(device=device)

    print_banner(f"Processing Patient: {args.patient} | File: {args.file}")
    edf_path = download_edf(args.patient, args.file, download_dir=args.data_dir)
    if not edf_path:
        return

    windows, ch_names, fs = preprocess_edf(edf_path, notch_freq=args.notch_freq)
    if windows is None:
        return

    print(f"\nChannel Montage ({len(ch_names)} channels):")
    for i, ch in enumerate(ch_names):
        print(f"[{i:02d}] {ch}", end="  ")
        if (i + 1) % 4 == 0:
            print()
    print("\n")

    print_banner("Running Ensemble Inference...")
    results = run_ensemble_inference(windows, cnn, transformer, unet, device=device, batch_size=32)

    seizure_indices = [r["idx"] for r in results if r["P"] >= 0.5]
    if not seizure_indices:
        print("NO SEIZURE DETECTED.")
        return

    episodes = group_contiguous(seizure_indices, tol=3)
    print(f"Detected {len(episodes)} potential seizure episode(s) from ensemble.")

    for ep_num, (ep_start, ep_end) in enumerate(episodes, 1):
        start_sec = ep_start * 2
        end_sec = ep_end * 2 + 4
        print_banner(f"Analyzing Episode {ep_num} [Coarse: {start_sec}s - {end_sec}s]")

        ep_audit = audit_episode(windows, results, ep_start, ep_end, unet=unet, device=device, fs=fs)
        ref_s, ref_e = ep_audit["refined_bounds"]
        print(
            f"Extracted {ep_audit['n_seiz_windows']} seizure windows, "
            f"{ep_audit['n_base_windows']} baseline windows | "
            f"U-Net refined span: {ref_s:.2f}s - {ref_e:.2f}s"
        )

        if ep_audit["n_base_windows"] == 0:
            print("Skipping biomarker validation: no uncontaminated baseline windows available.")
            continue

        if ep_audit["art_verdict"][0] != "PASS":
            print(f"[REJECTED ARTIFACT]: {ep_audit['art_verdict'][0]} - {ep_audit['art_verdict'][1]['reason']}")

        report = ep_audit["report"]
        print(f"\nFinal Verdict: {report['status']}")
        print(f"Confidence Index: {report['confidence_index']:.3f}")
        print(f"Reasoning: {report['reasoning']}")
        if report["focal_channels"]:
            active = [ch_names[i] for i in report["focal_channels"]]
            print(f"Focal Channels: {', '.join(active)}")


if __name__ == "__main__":
    main()
