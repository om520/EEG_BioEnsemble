import argparse
import bisect
import os
import random
import re
import sys
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import precision_score, recall_score, f1_score
from torch.utils.data import Dataset, DataLoader

from data_processor import PHYSIONET_BASE_URL, download_edf, preprocess_edf
from model_cnn import CNN1DModel
from model_transformer import EEGTransformer
from model_unet import UNet1DModel

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# =====================================================================
# 1. Summary Parser for CHB-MIT Annotations
# =====================================================================
def parse_summary_txt(patient_id, data_dir="data"):
    """
    Download <patient_id>-summary.txt if missing and parse seizure intervals
    for every EDF file listed. Supports both 'Seizure Start Time' and
    'Seizure <N> Start Time'.
    """
    os.makedirs(data_dir, exist_ok=True)
    summary_path = os.path.join(data_dir, f"{patient_id}-summary.txt")

    if not os.path.exists(summary_path):
        url = f"{PHYSIONET_BASE_URL}{patient_id}/{patient_id}-summary.txt"
        print(f"Downloading {url} to {summary_path}...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as response, open(summary_path, "wb") as out_file:
            out_file.write(response.read())

    with open(summary_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()

    seizures_by_file = {}
    current_file = None
    pending_start = None

    for line in lines:
        line_s = line.strip()
        if not line_s:
            continue

        file_match = re.match(r"File Name:\s*(.+)", line_s, re.IGNORECASE)
        if file_match:
            current_file = file_match.group(1).strip()
            seizures_by_file.setdefault(current_file, [])
            pending_start = None
            continue

        if current_file is None:
            continue

        start_match = re.match(
            r"Seizure(?:\s+\d+)?\s+Start\s+Time:\s*(\d+)\s*seconds", line_s, re.IGNORECASE
        )
        if start_match:
            pending_start = int(start_match.group(1))
            continue

        end_match = re.match(
            r"Seizure(?:\s+\d+)?\s+End\s+Time:\s*(\d+)\s*seconds", line_s, re.IGNORECASE
        )
        if end_match and pending_start is not None:
            seizures_by_file[current_file].append((pending_start, int(end_match.group(1))))
            pending_start = None

    return seizures_by_file


# =====================================================================
# 2. Focal Loss on Probabilities for Class Imbalance
# =====================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.90, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, probs, targets):
        probs = torch.clamp(probs, 1e-6, 1.0 - 1e-6)
        bce = -(targets * torch.log(probs) + (1.0 - targets) * torch.log(1.0 - probs))
        pt = torch.where(targets == 1.0, probs, 1.0 - probs)
        alpha_t = torch.where(targets == 1.0, self.alpha, 1.0 - self.alpha)
        return (alpha_t * (1.0 - pt) ** self.gamma * bce).mean()


# =====================================================================
# 3. Event-Based EEG Dataset (Zero File Leakage + Memmap Disk Cache)
# =====================================================================
def _atomic_save_npy(path, array):
    """Write a NumPy array atomically so interrupted runs do not corrupt caches."""
    tmp_path = path + ".tmp.npy"
    np.save(tmp_path, array)
    os.replace(tmp_path, path)


class EEGEventDataset(Dataset):
    """
    Lazy memory-mapped dataset storing versioned preprocessed `.npy` arrays
    (windows, window labels, and sample-level seizure masks) per EDF recording.
    """

    def __init__(
        self,
        file_pairs,
        window_sec=4,
        overlap_sec=2,
        data_dir="data",
        target_fs=256,
        notch_freq=60.0,
        norm_mode="causal",
        trailing_norm_sec=300,
        return_masks=True,
    ):
        cache_tag = f"v2_{norm_mode}_{int(round(notch_freq))}hz"
        cache_dir = os.path.join(data_dir, "cache", cache_tag)
        os.makedirs(cache_dir, exist_ok=True)

        self.return_masks = return_masks
        self._win_mmaps = []
        self._mask_mmaps = []
        self._offsets = [0]

        summaries = {}
        all_labels = []
        step_sec = window_sec - overlap_sec

        for patient_id, file_name in file_pairs:
            safe_fname = os.path.splitext(file_name)[0]
            stem = os.path.join(cache_dir, f"{patient_id}_{safe_fname}")
            win_path = f"{stem}_windows.npy"
            lbl_path = f"{stem}_labels.npy"
            msk_path = f"{stem}_masks.npy"

            if not (os.path.exists(win_path) and os.path.exists(lbl_path) and os.path.exists(msk_path)):
                if patient_id not in summaries:
                    summaries[patient_id] = parse_summary_txt(patient_id, data_dir=data_dir)
                seizures = summaries[patient_id].get(file_name, [])

                edf_path = download_edf(patient_id, file_name, download_dir=data_dir)
                if edf_path is None:
                    raise RuntimeError(f"Could not download {patient_id}/{file_name}")

                windows, _, fs_actual = preprocess_edf(
                    edf_path,
                    window_sec=window_sec,
                    overlap_sec=overlap_sec,
                    target_fs=target_fs,
                    notch_freq=notch_freq,
                    norm_mode=norm_mode,
                    trailing_norm_sec=trailing_norm_sec,
                )
                if windows is None:
                    raise RuntimeError(f"Could not preprocess {edf_path}")

                n_win, _, n_samples = windows.shape
                labels = np.zeros(n_win, dtype=np.float32)
                masks = np.zeros((n_win, n_samples), dtype=np.uint8)

                for idx in range(n_win):
                    w_start = idx * step_sec
                    w_end = w_start + window_sec
                    for s_start, s_end in seizures:
                        overlap = min(w_end, s_end) - max(w_start, s_start)
                        if overlap > 0:
                            seg_start = max(0, int(np.floor((max(w_start, s_start) - w_start) * fs_actual)))
                            seg_end = min(n_samples, int(np.ceil((min(w_end, s_end) - w_start) * fs_actual)))
                            if seg_end > seg_start:
                                masks[idx, seg_start:seg_end] = 1
                        if overlap >= 1.0:
                            labels[idx] = 1.0

                windows = np.asarray(windows, dtype=np.float32)
                _atomic_save_npy(win_path, windows)
                _atomic_save_npy(lbl_path, labels)
                _atomic_save_npy(msk_path, masks)

            win_mm = np.load(win_path, mmap_mode="r")
            lbl_arr = np.load(lbl_path).astype(np.float32)
            msk_mm = np.load(msk_path, mmap_mode="r")

            if len(win_mm) == 0:
                continue

            self._win_mmaps.append(win_mm)
            self._mask_mmaps.append(msk_mm)
            all_labels.append(lbl_arr)
            self._offsets.append(self._offsets[-1] + len(win_mm))

        if all_labels:
            self.labels = torch.from_numpy(np.concatenate(all_labels, axis=0)).float()
        else:
            self.labels = torch.empty(0, dtype=torch.float32)

    def close(self):
        """Release underlying memmap file handles cleanly (important on Windows)."""
        for mm in getattr(self, "_win_mmaps", []) + getattr(self, "_mask_mmaps", []):
            inner = getattr(mm, "_mmap", None)
            if inner is not None:
                try:
                    inner.close()
                except Exception:
                    pass
        self._win_mmaps = []
        self._mask_mmaps = []

    def __del__(self):
        self.close()

    def __len__(self):
        return self._offsets[-1]

    def __getitem__(self, idx):
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range for dataset of length {len(self)}")

        file_idx = bisect.bisect_right(self._offsets, idx) - 1
        local_idx = idx - self._offsets[file_idx]

        win = np.array(self._win_mmaps[file_idx][local_idx], dtype=np.float32, copy=True)
        x = torch.from_numpy(win)
        y = self.labels[idx]
        if self.return_masks:
            msk = np.array(self._mask_mmaps[file_idx][local_idx], dtype=np.float32, copy=True)
            return x, y, torch.from_numpy(msk)
        return x, y


# =====================================================================
# 4. Training & Best-Checkpoint Saving
# =====================================================================
def build_model(model_name, in_channels=18):
    if model_name == "cnn":
        return CNN1DModel(in_channels=in_channels)
    if model_name == "transformer":
        return EEGTransformer(in_channels=in_channels)
    if model_name == "unet":
        return UNet1DModel(in_channels=in_channels)
    raise ValueError(f"Invalid model name: {model_name}")


def _unpack_batch(batch, device):
    if len(batch) == 3:
        inputs, targets, masks = batch
        return inputs.to(device), targets.to(device), masks.to(device)
    inputs, targets = batch
    return inputs.to(device), targets.to(device), None


def train_model(
    model_name,
    train_dataset,
    val_dataset,
    epochs=10,
    batch_size=64,
    ckpt_path=None,
    lr=1e-4,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*50}\nStarting Training for {model_name.upper()} on {device}\n{'='*50}")

    model = build_model(model_name).to(device)
    criterion = FocalLoss(alpha=0.90, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    if ckpt_path is None:
        ckpt_path = f"weights_{model_name}.pth"
    best_f1 = -1.0
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            inputs, targets, masks = _unpack_batch(batch, device)
            optimizer.zero_grad()

            if model_name == "unet" and masks is not None:
                probs_map = model.forward_map(inputs)
                top_k = min(model.top_k_samples, probs_map.shape[-1])
                win_probs = probs_map.topk(top_k, dim=-1).values.mean(dim=-1)
                loss = 0.7 * criterion(probs_map, masks) + 0.3 * criterion(win_probs, targets)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        all_targets = []
        all_preds = []
        with torch.no_grad():
            for batch in val_loader:
                inputs, targets, _ = _unpack_batch(batch, device)
                outputs = model(inputs)
                val_loss += criterion(outputs, targets).item()
                predictions = (outputs > 0.5).float()
                all_targets.extend(targets.cpu().numpy())
                all_preds.extend(predictions.cpu().numpy())

        avg_train = train_loss / max(len(train_loader), 1)
        avg_val = val_loss / max(len(val_loader), 1)
        precision = precision_score(all_targets, all_preds, zero_division=0) if all_targets else 0.0
        recall = recall_score(all_targets, all_preds, zero_division=0) if all_targets else 0.0
        f1 = f1_score(all_targets, all_preds, zero_division=0) if all_targets else 0.0

        print(
            f"Epoch [{epoch:02d}/{epochs}] | "
            f"Train Loss: {avg_train:.4f} | "
            f"Val Loss: {avg_val:.4f} | "
            f"Precision: {precision:.3f} | Recall(Sens): {recall:.3f} | F1: {f1:.3f}"
        )

        improved = False
        if f1 > 0 and (f1 > best_f1 or (f1 == best_f1 and avg_val < best_val_loss)):
            best_f1 = f1
            best_val_loss = avg_val
            improved = True
        elif best_f1 <= 0 and avg_val < best_val_loss:
            best_val_loss = avg_val
            improved = True

        if improved:
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> Saved best checkpoint to {ckpt_path} (F1={f1:.3f}, Val Loss={avg_val:.4f})")

    print(f"Training for {model_name} completed. Best checkpoint: {ckpt_path}")
    return ckpt_path, best_f1, best_val_loss


def main():
    parser = argparse.ArgumentParser(description="Train Branch-1 EEG ensemble on CHB-MIT EDF files.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs per model.")
    parser.add_argument("--batch_size", type=int, default=64, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate.")
    parser.add_argument("--notch_freq", type=float, default=60.0, help="Powerline notch frequency (50 or 60 Hz).")
    parser.add_argument("--norm_mode", type=str, default="causal", choices=["causal", "global"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["cnn", "transformer", "unet"],
        choices=["cnn", "transformer", "unet"],
    )
    args = parser.parse_args()

    train_files = [
        ("chb01", "chb01_01.edf"),
        ("chb01", "chb01_02.edf"),
        ("chb01", "chb01_04.edf"),
        ("chb01", "chb01_15.edf"),
        ("chb01", "chb01_16.edf"),
    ]
    val_files = [
        ("chb01", "chb01_05.edf"),
        ("chb01", "chb01_18.edf"),
    ]

    print("Preparing training dataset...")
    train_dataset = EEGEventDataset(
        train_files,
        data_dir=args.data_dir,
        notch_freq=args.notch_freq,
        norm_mode=args.norm_mode,
        return_masks=True,
    )
    print(f"Train dataset: {len(train_dataset)} total windows, {int(train_dataset.labels.sum().item())} positive seizure windows")

    print("Preparing validation dataset...")
    val_dataset = EEGEventDataset(
        val_files,
        data_dir=args.data_dir,
        notch_freq=args.notch_freq,
        norm_mode=args.norm_mode,
        return_masks=True,
    )
    print(f"Val dataset:   {len(val_dataset)} total windows, {int(val_dataset.labels.sum().item())} positive seizure windows")

    for model_name in args.models:
        train_model(
            model_name,
            train_dataset,
            val_dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )


if __name__ == "__main__":
    main()
