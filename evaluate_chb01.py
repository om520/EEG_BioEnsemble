import random
import numpy as np
import torch

from data_processor import download_edf, preprocess_edf
from main import (
    audit_episode,
    group_contiguous,
    load_ensemble_models,
    run_ensemble_inference,
)
from run_lopo import (
    ABLATION_KEYS,
    aggregate_event_metrics,
    evaluate_recording_ablations,
)
from train import parse_summary_txt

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
    cnn, transformer, unet, _ = load_ensemble_models(device=device)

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
    ablation_metrics = {k: [] for k in ABLATION_KEYS}

    for fname in test_files:
        print("\n" + "=" * 70)
        print(f" FILE: {fname}")
        print("=" * 70)

        gt_intervals = seizures_by_file.get(fname, [])
        print(f"1. Ground truth seizures: {gt_intervals if gt_intervals else 'None (0 seizures)'}")

        edf_path = download_edf("chb01", fname, download_dir="data")
        windows, _, fs = preprocess_edf(edf_path)
        rec_duration_sec = len(windows) * 2 + 2

        results = run_ensemble_inference(windows, cnn, transformer, unet, device=device, batch_size=32)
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
            ep_audit = audit_episode(windows, results, ep_start, ep_end, unet=unet, device=device, fs=fs)
            if ep_audit["report"] is None:
                continue
            s_sec, e_sec = ep_audit["coarse_bounds"]
            ref_s, ref_e = ep_audit["refined_bounds"]
            rep = ep_audit["report"]

            if rep["status"] in ("CONFIRMED", "PROBABLE"):
                is_tp = overlaps_any_seizure(s_sec, e_sec, gt_intervals)
                if not is_tp:
                    total_fp_after += 1
                kept.append((ep_num, s_sec, e_sec, ref_s, ref_e, rep, "TP" if is_tp else "FP"))

        print(f"3. Episodes kept (CONFIRMED or PROBABLE) after biomarker/artifact filter ({len(kept)}):")
        if not kept:
            print("   None")
        for ep_num, s_sec, e_sec, ref_s, ref_e, rep, tag in kept:
            print(
                f"   Episode {ep_num} [{s_sec}s - {e_sec}s | U-Net {ref_s:.2f}s-{ref_e:.2f}s] [{tag}]: "
                f"status={rep['status']}, CI={rep['confidence_index']:.3f}, "
                f"reasoning={rep['reasoning']}"
            )

        rec_abl = evaluate_recording_ablations(
            windows, results, gt_intervals, rec_duration_sec, unet=unet, device=device, fs=fs
        )
        for k in ABLATION_KEYS:
            ablation_metrics[k].append(rec_abl[k])

    print("\n" + "=" * 70)
    print(f"4. SUMMARY ACROSS ALL {len(test_files)} TEST FILES (~{len(test_files)} HOURS)")
    print(f"   Total False Positive episodes BEFORE biomarker/artifact filter: {total_fp_before}")
    print(f"   Total False Positive episodes AFTER  biomarker/artifact filter: {total_fp_after}")
    print("\n5. SZCORE EVENT-LEVEL ABLATION BENCHMARK (A1-A5 + U-NET REFINEMENT)")
    for k in ABLATION_KEYS:
        s = aggregate_event_metrics(ablation_metrics[k])
        print(
            f"   {k:22s} | Sens={s['sensitivity']} | Prec={s['precision']} | "
            f"F1={s['f1']} | FP/hr={s['fp_per_hour']} | Latency={s['mean_onset_latency_sec']}s"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
