import os
import random
import torch
import numpy as np

from data_processor import download_edf, preprocess_edf
from train import parse_summary_txt
from main import group_contiguous
from model_cnn import CNN1DModel
from model_transformer import EEGTransformer
from model_unet import UNet1DModel
from biomarkers import (
    get_temporal_baseline,
    extract_biomarkers_per_channel,
    compute_contrast_per_channel,
)
from ensemble_connector import (
    check_artifact_rejection,
    match_ictal_signatures,
    compute_confidence_index,
)

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


def overlaps_any_seizure(start_sec, end_sec, gt_intervals):
    for s_start, s_end in gt_intervals:
        if min(end_sec, s_end) > max(start_sec, s_start):
            return True
    return False


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn = CNN1DModel(in_channels=18).to(device)
    transformer = EEGTransformer(in_channels=18).to(device)
    unet = UNet1DModel(in_channels=18).to(device)

    for model, w_path in [
        (cnn, "weights_cnn.pth"),
        (transformer, "weights_transformer.pth"),
        (unet, "weights_unet.pth"),
    ]:
        model.load_state_dict(torch.load(w_path, map_location=device, weights_only=True))
        model.eval()

    seizures_by_file = parse_summary_txt("chb01", data_dir="data")
    test_files = [
        "chb01_03.edf",
        "chb01_06.edf",
        "chb01_07.edf",
        "chb01_08.edf",
        "chb01_09.edf",
    ]

    total_fp_before = 0
    total_fp_after = 0

    for fname in test_files:
        print("\n" + "=" * 70)
        print(f" FILE: {fname}")
        print("=" * 70)

        gt_intervals = seizures_by_file.get(fname, [])
        print(f"1. Ground truth seizures: {gt_intervals if gt_intervals else 'None (0 seizures)'}")

        edf_path = download_edf("chb01", fname, download_dir="data")
        windows, _, _ = preprocess_edf(edf_path)

        results = []
        with torch.no_grad():
            wt = torch.tensor(windows, dtype=torch.float32)
            for i in range(0, len(wt), 32):
                w = wt[i : i + 32].to(device)
                pc = cnn(w).cpu().numpy()
                pt = transformer(w).cpu().numpy()
                pu = unet(w).cpu().numpy()
                for j in range(len(w)):
                    idx = i + j
                    P = 0.35 * pc[j] + 0.35 * pt[j] + 0.30 * pu[j]
                    votes = int(pc[j] > 0.5) + int(pt[j] > 0.5) + int(pu[j] > 0.5)
                    results.append({"idx": idx, "window": windows[idx], "P": P, "votes": votes})

        seizure_indices = [r["idx"] for r in results if r["P"] >= 0.5]
        episodes = group_contiguous(seizure_indices, tol=3)

        print(f"2. Raw episodes before biomarker/artifact filter ({len(episodes)}):")
        if not episodes:
            print("   None")
        for ep_num, (ep_start, ep_end) in enumerate(episodes, 1):
            s_sec = ep_start * 2
            e_sec = ep_end * 2 + 4
            is_tp = overlaps_any_seizure(s_sec, e_sec, gt_intervals)
            tag = "TP" if is_tp else "FP"
            if not is_tp:
                total_fp_before += 1
            print(f"   Episode {ep_num}: [{s_sec}s - {e_sec}s] ({ep_end - ep_start + 1} windows) [{tag}]")

        kept = []
        for ep_num, (ep_start, ep_end) in enumerate(episodes, 1):
            s_sec = ep_start * 2
            e_sec = ep_end * 2 + 4
            seiz_wins = np.array([r["window"] for r in results[ep_start : ep_end + 1]])
            baseline_wins = get_temporal_baseline(windows, ep_start, fs_windows=0.5)

            if len(baseline_wins) == 0:
                continue

            bio_seiz = extract_biomarkers_per_channel(seiz_wins)
            bio_base = extract_biomarkers_per_channel(baseline_wins)
            base_stats = {k: np.mean(v, axis=0) for k, v in bio_base.items()}
            mean_seiz_bio = {k: np.mean(v, axis=0) for k, v in bio_seiz.items()}

            art_verdict = check_artifact_rejection(mean_seiz_bio, base_stats)
            contrasts = compute_contrast_per_channel(bio_seiz, bio_base, len(seiz_wins))
            signature = match_ictal_signatures(mean_seiz_bio, base_stats)

            avg_P = float(np.mean([r["P"] for r in results[ep_start : ep_end + 1]]))
            avg_v = int(np.round(np.mean([r["votes"] for r in results[ep_start : ep_end + 1]])))
            report = compute_confidence_index(avg_P, avg_v, contrasts, art_verdict, signature)

            if report["status"] in ("CONFIRMED", "PROBABLE"):
                is_tp = overlaps_any_seizure(s_sec, e_sec, gt_intervals)
                if not is_tp:
                    total_fp_after += 1
                kept.append((ep_num, s_sec, e_sec, report, "TP" if is_tp else "FP"))

        print(f"3. Episodes kept (CONFIRMED or PROBABLE) after biomarker/artifact filter ({len(kept)}):")
        if not kept:
            print("   None")
        for ep_num, s_sec, e_sec, rep, tag in kept:
            print(
                f"   Episode {ep_num} [{s_sec}s - {e_sec}s] [{tag}]: "
                f"status={rep['status']}, CI={rep['confidence_index']:.3f}, "
                f"reasoning={rep['reasoning']}"
            )

    print("\n" + "=" * 70)
    print(f"4. SUMMARY ACROSS ALL {len(test_files)} TEST FILES (~{len(test_files)} HOURS)")
    print(f"   Total False Positive episodes BEFORE biomarker/artifact filter: {total_fp_before}")
    print(f"   Total False Positive episodes AFTER  biomarker/artifact filter: {total_fp_after}")
    print("=" * 70)


if __name__ == "__main__":
    main()
