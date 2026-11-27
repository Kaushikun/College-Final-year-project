"""Stage 1 CLI: Prepare subject-disjoint splits, contiguous-run manifests, and leakage check."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_prep import prepare_all_data
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare NTHU-DDD splits and run leakage audit.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = prepare_all_data(cfg)
    s = result["split_summary"]
    l = result["leakage_report"]

    print("=== STAGE 1: DATA PREP & LEAKAGE AUDIT ===")
    print(f"Subjects in NTHU-DDD : {s['all_subjects']}")
    print(f"Primary Split        : train={s['train_subjects']}, val={s['val_subjects']}, test={s['test_subjects']}")
    print(f"Train Budget Frames  : {s['train_budget_frames_count']} across {s['train_budget_runs_count']} contiguous runs")
    print(f"Train Class Counts   : {s['train_budget_class_counts']}")
    print(f"Train Eyewear Counts : {s['train_budget_eyewear_counts']}")
    print(f"Val / Test Frames    : {s['val_frames_count']} / {s['test_frames_count']}")
    print(f"Window Counts (900)  : {s['window_summary_budget900']}")
    print(f"Leakage Check Passed : {l['passed']} (checked {l['total_windows_checked']} windows)")


if __name__ == "__main__":
    main()
