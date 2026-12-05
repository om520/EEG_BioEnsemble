import os
import re
import random
import urllib.request
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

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
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response, open(summary_path, 'wb') as out_file:
            out_file.write(response.read())

    with open(summary_path, 'r', encoding='utf-8', errors='ignore') as f:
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
# 3. Event-Based EEG Dataset (Zero File Leakage + Disk Cache)
# =====================================================================
class EEGEventDataset(Dataset):
    def __init__(self, file_pairs, window_sec=4, overlap_sec=2, data_dir="data"):
        cache_dir = os.path.join(data_dir, "cache")
        os.makedirs(cache_dir, exist_ok=True)

        summaries = {}
        all_windows = []
        all_labels = []
        step_sec = window_sec - overlap_sec

        for patient_id, file_name in file_pairs:
            cache_path = os.path.join(cache_dir, f"{patient_id}_{file_name}.npz")
            if os.path.exists(cache_path):
                cached = np.load(cache_path)
                windows = cached["windows"]
                labels = cached["labels"]
            else:
                if patient_id not in summaries:
                    summaries[patient_id] = parse_summary_txt(patient_id, data_dir=data_dir)
                seizures = summaries[patient_id].get(file_name, [])

                edf_path = download_edf(patient_id, file_name, download_dir=data_dir)
                if edf_path is None:
                    raise RuntimeError(f"Could not download {patient_id}/{file_name}")

                windows, _, _ = preprocess_edf(edf_path, window_sec=window_sec, overlap_sec=overlap_sec)
                if windows is None:
                    raise RuntimeError(f"Could not preprocess {edf_path}")

                n_win = len(windows)
                labels = np.zeros(n_win, dtype=np.float32)
                for idx in range(n_win):
                    w_start = idx * step_sec
                    w_end = w_start + window_sec
                    for s_start, s_end in seizures:
                        overlap = min(w_end, s_end) - max(w_start, s_start)
                        if overlap >= 1.0:
                            labels[idx] = 1.0
                            break

                windows = windows.astype(np.float32)
                np.savez_compressed(cache_path, windows=windows, labels=labels)

            all_windows.append(windows)
            all_labels.append(labels)

        self.samples = torch.from_numpy(np.concatenate(all_windows, axis=0)).float()
        self.labels = torch.from_numpy(np.concatenate(all_labels, axis=0)).float()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]


# =====================================================================
# 4. Training & Best-Checkpoint Saving
# =====================================================================
def train_model(model_name, train_dataset, val_dataset, epochs=10, batch_size=64):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*50}\nStarting Training for {model_name.upper()} on {device}\n{'='*50}")

    if model_name == 'cnn':
        model = CNN1DModel().to(device)
    elif model_name == 'transformer':
        model = EEGTransformer().to(device)
    elif model_name == 'unet':
        model = UNet1DModel().to(device)
    else:
        raise ValueError(f"Invalid model name: {model_name}")

    criterion = FocalLoss(alpha=0.90, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    ckpt_path = f"weights_{model_name}.pth"
    best_f1 = -1.0
    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        all_targets = []
        all_preds = []
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                val_loss += criterion(outputs, targets).item()
                predictions = (outputs > 0.5).float()
                all_targets.extend(targets.cpu().numpy())
                all_preds.extend(predictions.cpu().numpy())

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        precision = precision_score(all_targets, all_preds, zero_division=0)
        recall = recall_score(all_targets, all_preds, zero_division=0)
        f1 = f1_score(all_targets, all_preds, zero_division=0)

        print(f"Epoch [{epoch:02d}/{epochs}] | "
              f"Train Loss: {avg_train:.4f} | "
              f"Val Loss: {avg_val:.4f} | "
              f"Precision: {precision:.3f} | Recall(Sens): {recall:.3f} | F1: {f1:.3f}")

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


if __name__ == "__main__":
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
    train_dataset = EEGEventDataset(train_files)
    print(f"Train dataset: {len(train_dataset)} total windows, {int(train_dataset.labels.sum().item())} positive seizure windows")

    print("Preparing validation dataset...")
    val_dataset = EEGEventDataset(val_files)
    print(f"Val dataset:   {len(val_dataset)} total windows, {int(val_dataset.labels.sum().item())} positive seizure windows")

    train_model('cnn', train_dataset, val_dataset, epochs=10)
    train_model('transformer', train_dataset, val_dataset, epochs=10)
    train_model('unet', train_dataset, val_dataset, epochs=10)
