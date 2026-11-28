"""
Reproducible MRL Eye-State CNN Trainer (Auxiliary Component Only) with Hardware & Timing Logging.

Note: MRL Eye Dataset (`mrlEyes_2018_01.zip`) is used strictly to evaluate the auxiliary
eye-state (open/closed) classifier on its 22 train / 8 val / 7 test subject-disjoint split.
"""

from __future__ import annotations

import argparse
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import get_system_metadata, save_json, set_all_seeds


class EyeStateCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class _EyeDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.images = images
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = torch.from_numpy(self.images[idx]).float().unsqueeze(0).div_(255.0)
        if self.augment and torch.rand(()) < 0.5:
            img = torch.flip(img, dims=[2])
        return img, int(self.labels[idx])


def _assign_split(subject: str) -> str:
    rem = int(subject[1:]) % 5
    if rem == 0:
        return "test"
    if rem == 1:
        return "validation"
    return "train"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MRL Eye-State CNN with full hardware & timing logs.")
    parser.add_argument("--archive", type=str, required=True, help="Path to mrlEyes_2018_01.zip")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-per-subject-class", type=int, default=1000)
    args = parser.parse_args()

    set_all_seeds(args.seed)
    archive_path = Path(args.archive)
    if not archive_path.is_file():
        raise FileNotFoundError(f"MRL archive not found: {archive_path}")

    t_start = time.perf_counter()
    records = []
    counts = defaultdict(int)
    with zipfile.ZipFile(archive_path) as zf:
        for name in sorted(zf.namelist()):
            fname = name.rsplit("/", 1)[-1]
            if not fname.lower().endswith(".png"):
                continue
            fields = fname[:-4].split("_")
            if len(fields) != 8 or not fields[0].startswith("s") or fields[4] not in {"0", "1"}:
                continue
            split = _assign_split(fields[0])
            key = (fields[0], int(fields[4]))
            if split == "train" and counts[key] >= args.max_train_per_subject_class:
                continue
            counts[key] += 1
            records.append((name, split, int(fields[4])))

    imgs, lbls = {"train": [], "validation": [], "test": []}, {"train": [], "validation": [], "test": []}
    with zipfile.ZipFile(archive_path) as zf:
        for name, split, lbl in records:
            arr = np.frombuffer(zf.read(name), dtype=np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if im is not None:
                imgs[split].append(cv2.resize(im, (64, 32), interpolation=cv2.INTER_AREA))
                lbls[split].append(lbl)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_loader = DataLoader(_EyeDataset(np.asarray(imgs["train"], dtype=np.uint8), np.asarray(lbls["train"]), augment=True), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(_EyeDataset(np.asarray(imgs["validation"], dtype=np.uint8), np.asarray(lbls["validation"])), batch_size=args.batch_size)
    te_loader = DataLoader(_EyeDataset(np.asarray(imgs["test"], dtype=np.uint8), np.asarray(lbls["test"])), batch_size=args.batch_size)

    model = EyeStateCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()

    t_train_start = time.perf_counter()
    best_acc, best_state, best_thr = -1.0, None, 0.5
    for epoch in range(1, args.epochs + 1):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.float().unsqueeze(1).to(device)
            opt.zero_grad()
            crit(model(bx), by).backward()
            opt.step()

        model.eval()
        vs, vl = [], []
        with torch.no_grad():
            for bx, by in val_loader:
                vs.extend(torch.sigmoid(model(bx.to(device))).cpu().numpy().ravel())
                vl.extend(by.numpy())
        vs_arr, vl_arr = np.asarray(vs), np.asarray(vl)
        acc = accuracy_score(vl_arr, vs_arr >= 0.5)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_thr = 0.5
    train_sec = time.perf_counter() - t_train_start

    model.load_state_dict(best_state)
    model.eval()
    ts, tl = [], []
    with torch.no_grad():
        for bx, by in te_loader:
            ts.extend(torch.sigmoid(model(bx.to(device))).cpu().numpy().ravel())
            tl.extend(by.numpy())
    ts_arr, tl_arr = np.asarray(ts), np.asarray(tl)
    preds = (ts_arr >= best_thr).astype(int)

    report = {
        "dataset": "MRL Eye Dataset (eye-state classification ONLY)",
        "hardware": get_system_metadata(),
        "device_used": str(device),
        "total_wall_time_sec": round(time.perf_counter() - t_start, 2),
        "training_time_sec": round(train_sec, 2),
        "test": {
            "accuracy": round(float(accuracy_score(tl_arr, preds)), 4),
            "precision_closed": round(float(precision_score(tl_arr, preds, pos_label=0, zero_division=0)), 4),
            "recall_closed": round(float(recall_score(tl_arr, preds, pos_label=0, zero_division=0)), 4),
            "f1_closed": round(float(f1_score(tl_arr, preds, pos_label=0, zero_division=0)), 4),
            "roc_auc_open": round(float(roc_auc_score(tl_arr, ts_arr)), 4),
            "confusion_matrix": confusion_matrix(tl_arr, preds, labels=[0, 1]).tolist(),
        },
    }
    save_json(report, Path("results/metrics/mrl_eye_cnn_retrained_report.json"))
    print(f"MRL CNN trained in {train_sec:.2f}s on {device}; test accuracy={report['test']['accuracy']}")


if __name__ == "__main__":
    main()
