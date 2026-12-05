import argparse
import json
import os
import random
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
from scipy.stats import wilcoxon

from calibrate_ci import CICalibrator
from data_processor import download_edf, preprocess_edf
from main import (
    audit_episode,
    group_contiguous,
    load_ensemble_models,
    run_ensemble_inference,
)
from train import EEGEventDataset, parse_summary_txt, train_model

DEFAULT_CHBMIT_PATIENTS = [f"chb{i:02d}" for i in range(1, 25)]

ABLATION_KEYS = [
    "A1_raw_ensemble",
    "A2_duration_smoothing",
    "A3_artifact_gate_only",
    "A4_contrast_only",
    "A5_full_hybrid",
    "A5_refined_bounds",
]


def merge_intervals(intervals, gap_sec=3.0):
    if not intervals:
        return []
    ordered = sorted((float(s), float(e)) for s, e in intervals)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s - prev_e <= gap_sec:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def score_szcore_events(
    pred_intervals,
    gt_intervals,
    recording_duration_sec,
    merge_gap_sec=3.0,
    pre_tolerance_sec=30.0,
    post_tolerance_sec=60.0,
):
    """
    Event-level scoring aligned with SzCORE tolerance bands:
    a predicted event matches a clinician-annotated seizure if it overlaps
    [gt_start - pre_tolerance_sec, gt_end + post_tolerance_sec].
    """
    merged_preds = merge_intervals(pred_intervals, gap_sec=merge_gap_sec)
    gt_list = sorted((float(s), float(e)) for s, e in gt_intervals)

    matched_gt = set()
    tp_preds = 0
    fp_events = 0
    earliest_latency_per_gt = {}

    for p_start, p_end in merged_preds:
        hit_any = False
        for g_idx, (g_start, g_end) in enumerate(gt_list):
            ext_start = g_start - pre_tolerance_sec
            ext_end = g_end + post_tolerance_sec
            if min(p_end, ext_end) > max(p_start, ext_start):
                hit_any = True
                matched_gt.add(g_idx)
                latency = p_start - g_start
                if g_idx not in earliest_latency_per_gt:
                    earliest_latency_per_gt[g_idx] = latency
        if hit_any:
            tp_preds += 1
        else:
            fp_events += 1

    tp_gt = len(matched_gt)
    fn_gt = len(gt_list) - tp_gt
    hours = max(float(recording_duration_sec) / 3600.0, 1e-9)

    sensitivity = (tp_gt / len(gt_list)) if gt_list else None
    precision = (tp_preds / (tp_preds + fp_events)) if (tp_preds + fp_events) > 0 else (1.0 if not gt_list else 0.0)
    if sensitivity is not None and (sensitivity + precision) > 0:
        f1 = 2.0 * sensitivity * precision / (sensitivity + precision)
    elif sensitivity is not None:
        f1 = 0.0
    else:
        f1 = None

    return {
        "n_gt": len(gt_list),
        "tp_gt": tp_gt,
        "fn_gt": fn_gt,
        "tp_preds": tp_preds,
        "fp_events": fp_events,
        "hours": hours,
        "fp_per_hour": fp_events / hours,
        "sensitivity": sensitivity,
        "precision": precision,
        "f1": f1,
        "onset_latencies": [earliest_latency_per_gt[i] for i in sorted(earliest_latency_per_gt)],
    }


def aggregate_event_metrics(file_metrics):
    total_gt = sum(m["n_gt"] for m in file_metrics)
    total_tp_gt = sum(m["tp_gt"] for m in file_metrics)
    total_tp_preds = sum(m["tp_preds"] for m in file_metrics)
    total_fp = sum(m["fp_events"] for m in file_metrics)
    total_hours = max(sum(m["hours"] for m in file_metrics), 1e-9)

    latencies = []
    for m in file_metrics:
        latencies.extend(m["onset_latencies"])

    sensitivity = (total_tp_gt / total_gt) if total_gt > 0 else None
    total_alarms = total_tp_preds + total_fp
    precision = (total_tp_preds / total_alarms) if total_alarms > 0 else (1.0 if total_gt == 0 else 0.0)
    if sensitivity is not None and (sensitivity + precision) > 0:
        f1 = 2.0 * sensitivity * precision / (sensitivity + precision)
    elif sensitivity is not None:
        f1 = 0.0
    else:
        f1 = None

    return {
        "n_gt": total_gt,
        "tp_gt": total_tp_gt,
        "fn_gt": total_gt - total_tp_gt,
        "fp_events": total_fp,
        "total_hours": round(total_hours, 4),
        "fp_per_hour": round(total_fp / total_hours, 4),
        "sensitivity": None if sensitivity is None else round(sensitivity, 4),
        "precision": round(precision, 4),
        "f1": None if f1 is None else round(f1, 4),
        "mean_onset_latency_sec": round(float(np.mean(latencies)), 3) if latencies else None,
        "median_onset_latency_sec": round(float(np.median(latencies)), 3) if latencies else None,
    }


def evaluate_recording_ablations(
    windows,
    results,
    gt_intervals,
    recording_duration_sec,
    unet=None,
    device=None,
    calibrator=None,
    window_sec=4,
    step_sec=2,
    fs=256,
):
    seizure_indices = [r["idx"] for r in results if r["P"] >= 0.5]
    raw_episodes = group_contiguous(seizure_indices, tol=3)

    buckets = {k: [] for k in ABLATION_KEYS}

    for ep_start, ep_end in raw_episodes:
        ep_audit = audit_episode(
            windows,
            results,
            ep_start,
            ep_end,
            unet=unet,
            device=device,
            calibrator=calibrator,
            window_sec=window_sec,
            step_sec=step_sec,
            fs=fs,
        )
        coarse = ep_audit["coarse_bounds"]
        refined = ep_audit["refined_bounds"]

        buckets["A1_raw_ensemble"].append(coarse)
        if ep_audit["n_seiz_windows"] >= 2:
            buckets["A2_duration_smoothing"].append(coarse)

        art_verdict = ep_audit["art_verdict"]
        if art_verdict is not None and art_verdict[0] == "PASS":
            buckets["A3_artifact_gate_only"].append(coarse)

        feats = ep_audit["feats"]
        if feats is not None and feats["B_stat"] >= 0.25:
            buckets["A4_contrast_only"].append(coarse)

        report = ep_audit["report"]
        if report is not None and report["status"] in ("CONFIRMED", "PROBABLE"):
            buckets["A5_full_hybrid"].append(coarse)
            buckets["A5_refined_bounds"].append(refined)

    return {
        k: score_szcore_events(buckets[k], gt_intervals, recording_duration_sec)
        for k in ABLATION_KEYS
    }


def select_patient_file_pairs(patient_id, data_dir="data", max_nonseizure=2, seed=42):
    summaries = parse_summary_txt(patient_id, data_dir=data_dir)
    seiz_files = []
    nonseiz_files = []
    for fname, intervals in summaries.items():
        if intervals:
            seiz_files.append((patient_id, fname))
        else:
            nonseiz_files.append((patient_id, fname))

    if max_nonseizure and max_nonseizure > 0 and len(nonseiz_files) > max_nonseizure:
        rng = random.Random(f"{seed}_{patient_id}")
        nonseiz_files = sorted(rng.sample(nonseiz_files, max_nonseizure))

    return seiz_files + nonseiz_files, summaries


def fit_fold_calibrator(
    file_pairs,
    summaries_by_patient,
    cnn,
    transformer,
    unet,
    device,
    data_dir="data",
    notch_freq=60.0,
    max_files=8,
):
    feat_dicts = []
    labels = []

    for pid, fname in file_pairs[:max_files]:
        edf_path = download_edf(pid, fname, download_dir=data_dir)
        if not edf_path:
            continue
        windows, _, fs = preprocess_edf(edf_path, notch_freq=notch_freq)
        if windows is None or len(windows) == 0:
            continue

        results = run_ensemble_inference(windows, cnn, transformer, unet, device=device)
        episodes = group_contiguous([r["idx"] for r in results if r["P"] >= 0.5], tol=3)
        gt_intervals = summaries_by_patient.get(pid, {}).get(fname, [])

        for ep_start, ep_end in episodes:
            ep_audit = audit_episode(windows, results, ep_start, ep_end, unet=unet, device=device, fs=fs)
            if ep_audit["feats"] is None or ep_audit["art_verdict"][0] != "PASS":
                continue
            s_sec, e_sec = ep_audit["coarse_bounds"]
            is_tp = any(min(e_sec, gs_end + 60.0) > max(s_sec, gs_start - 30.0) for gs_start, gs_end in gt_intervals)
            feat_dicts.append(ep_audit["feats"])
            labels.append(1 if is_tp else 0)

    calibrator = CICalibrator()
    calibrator.fit(feat_dicts, labels)
    return calibrator


def compute_wilcoxon_report(fold_results):
    a1_fps = [f["ablation_summary"]["A1_raw_ensemble"]["fp_per_hour"] for f in fold_results]
    a5_fps = [f["ablation_summary"]["A5_full_hybrid"]["fp_per_hour"] for f in fold_results]

    report = {
        "n_folds": len(fold_results),
        "A1_mean_fp_per_hour": round(float(np.mean(a1_fps)), 4) if a1_fps else None,
        "A5_mean_fp_per_hour": round(float(np.mean(a5_fps)), 4) if a5_fps else None,
        "wilcoxon_fp_per_hour": None,
    }
    diffs = np.array(a1_fps) - np.array(a5_fps)
    if len(fold_results) >= 5 and np.any(diffs != 0):
        stat, p_val = wilcoxon(a1_fps, a5_fps, alternative="greater")
        report["wilcoxon_fp_per_hour"] = {
            "statistic": float(stat),
            "p_value": float(p_val),
        }
    return report


def evaluate_patient_files(
    test_pid,
    file_names,
    summaries,
    cnn,
    transformer,
    unet,
    device,
    calibrator=None,
    data_dir="data",
    notch_freq=60.0,
):
    per_file = {}
    metrics_by_ablation = {k: [] for k in ABLATION_KEYS}

    for fname in file_names:
        edf_path = download_edf(test_pid, fname, download_dir=data_dir)
        if not edf_path:
            continue
        windows, _, fs = preprocess_edf(edf_path, notch_freq=notch_freq)
        if windows is None or len(windows) == 0:
            continue

        rec_duration_sec = len(windows) * 2 + 2
        gt_intervals = summaries.get(fname, [])
        results = run_ensemble_inference(windows, cnn, transformer, unet, device=device)

        abl = evaluate_recording_ablations(
            windows,
            results,
            gt_intervals,
            rec_duration_sec,
            unet=unet,
            device=device,
            calibrator=calibrator,
            fs=fs,
        )
        per_file[fname] = abl
        for k in ABLATION_KEYS:
            metrics_by_ablation[k].append(abl[k])

    summary = {k: aggregate_event_metrics(metrics_by_ablation[k]) for k in ABLATION_KEYS}
    return {"patient": test_pid, "per_file": per_file, "ablation_summary": summary}


def split_train_val_files(patient_pairs, train_pids):
    """Ensure zero file overlap between train and validation sets even for 2-patient runs."""
    if len(train_pids) > 1:
        val_pid = train_pids[-1]
        fit_pids = train_pids[:-1]
        return [pair for p in fit_pids for pair in patient_pairs[p]], list(patient_pairs[val_pid])

    pairs = list(patient_pairs[train_pids[0]])
    if len(pairs) <= 1:
        return pairs, pairs
    val_indices = set(range(0, len(pairs), max(2, len(pairs) // max(1, len(pairs) // 4))))
    val_files = [pair for idx, pair in enumerate(pairs) if idx in val_indices]
    train_files = [pair for idx, pair in enumerate(pairs) if idx not in val_indices]
    if not train_files:
        train_files, val_files = pairs[:-1], pairs[-1:]
    return train_files, val_files


def main():
    parser = argparse.ArgumentParser(description="CHB-MIT Leave-One-Patient-Out & Ablation Evaluation.")
    parser.add_argument("--patients", nargs="+", default=DEFAULT_CHBMIT_PATIENTS)
    parser.add_argument("--files", nargs="*", default=None, help="Optional EDF filenames filter in --eval_only mode.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--notch_freq", type=float, default=60.0)
    parser.add_argument("--max_nonseizure_train", type=int, default=2)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--output_dir", type=str, default="lopo_outputs")
    parser.add_argument("--eval_only", action="store_true", help="Skip training and evaluate existing weights on listed patients.")
    parser.add_argument("--use_calibrator", action="store_true", help="Fit split-conformal CICalibrator per fold.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.eval_only or len(args.patients) < 2:
        cnn, transformer, unet, _ = load_ensemble_models(device=device)
        fold_results = []
        for pid in args.patients:
            summaries = parse_summary_txt(pid, data_dir=args.data_dir)
            if args.files:
                local_files = [f for f in args.files if f in summaries]
            else:
                local_files = sorted(
                    fname
                    for fname in summaries
                    if os.path.exists(os.path.join(args.data_dir, pid, fname))
                    or os.path.exists(os.path.join(args.data_dir, fname))
                )
            if not local_files:
                pairs, summaries = select_patient_file_pairs(pid, data_dir=args.data_dir, max_nonseizure=args.max_nonseizure_train)
                local_files = [f for _, f in pairs]
            res = evaluate_patient_files(
                pid,
                local_files,
                summaries,
                cnn,
                transformer,
                unet,
                device=device,
                data_dir=args.data_dir,
                notch_freq=args.notch_freq,
            )
            fold_results.append(res)
            print(f"\n[{pid}] Ablation Summary:")
            for k in ABLATION_KEYS:
                s = res["ablation_summary"][k]
                print(f"  {k:22s}: Sens={s['sensitivity']} | Prec={s['precision']} | F1={s['f1']} | FP/hr={s['fp_per_hour']} | Lat={s['mean_onset_latency_sec']}s")
    else:
        fold_results = []
        patient_pairs = {}
        summaries_by_patient = {}
        for pid in args.patients:
            pairs, summ = select_patient_file_pairs(
                pid, data_dir=args.data_dir, max_nonseizure=args.max_nonseizure_train
            )
            patient_pairs[pid] = pairs
            summaries_by_patient[pid] = summ

        for test_pid in args.patients:
            print(f"\n{'='*70}\n LOPO FOLD: Test Patient = {test_pid}\n{'='*70}")
            train_pids = [p for p in args.patients if p != test_pid]
            train_files, val_files = split_train_val_files(patient_pairs, train_pids)
            test_files = list(summaries_by_patient[test_pid].keys())

            train_ds = EEGEventDataset(train_files, data_dir=args.data_dir, notch_freq=args.notch_freq, return_masks=True)
            val_ds = EEGEventDataset(val_files, data_dir=args.data_dir, notch_freq=args.notch_freq, return_masks=True)

            fold_dir = os.path.join(args.output_dir, f"fold_{test_pid}")
            os.makedirs(fold_dir, exist_ok=True)
            for m in ("cnn", "transformer", "unet"):
                train_model(
                    m,
                    train_ds,
                    val_ds,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    ckpt_path=os.path.join(fold_dir, f"weights_{m}.pth"),
                )
            train_ds.close()
            val_ds.close()

            cnn, transformer, unet, _ = load_ensemble_models(device=device, weights_dir=fold_dir)
            calibrator = None
            if args.use_calibrator:
                calibrator = fit_fold_calibrator(
                    val_files + train_files,
                    summaries_by_patient,
                    cnn,
                    transformer,
                    unet,
                    device,
                    data_dir=args.data_dir,
                    notch_freq=args.notch_freq,
                )
                calibrator.save(os.path.join(fold_dir, "calibrator.json"))

            res = evaluate_patient_files(
                test_pid,
                test_files,
                summaries_by_patient[test_pid],
                cnn,
                transformer,
                unet,
                device=device,
                calibrator=calibrator,
                data_dir=args.data_dir,
                notch_freq=args.notch_freq,
            )
            fold_results.append(res)

    stats_summary = compute_wilcoxon_report(fold_results)
    out_path = os.path.join(args.output_dir, "lopo_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"folds": fold_results, "stats": stats_summary}, f, indent=2)
    print(f"\nSaved LOPO report to {out_path}")
    print(f"Stats summary: {stats_summary}")


if __name__ == "__main__":
    main()
