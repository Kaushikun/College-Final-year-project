"""Shared utilities: configuration loading, deterministic seeding, and I/O helpers."""

from __future__ import annotations

import json
import os
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and resolve relative paths against repo root."""
    path = Path(config_path) if config_path else REPO_ROOT / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(path_str: str | Path) -> Path:
    """Resolve a path relative to REPO_ROOT if not already absolute."""
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def to_repo_relative(path: str | Path) -> str:
    """Convert path inside REPO_ROOT to forward-slash relative path for portable JSON reports."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.name if p.name else str(p).replace("\\", "/")


def set_all_seeds(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def save_json(data: Any, path: str | Path) -> Path:
    """Write JSON with pretty formatting and ensured parent directories."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return out


def get_system_metadata(num_threads: int | None = None) -> dict[str, Any]:
    """Collect reproducible CPU, RAM, OS, Python, and library metadata."""
    import cv2
    import mediapipe as mp
    import sklearn
    import xgboost as xgb

    mem = psutil.virtual_memory()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU only)"
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "processor": platform.processor() or platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(mem.total / (1024 ** 3), 2),
        "gpu_available": bool(torch.cuda.is_available()),
        "gpu_name": gpu_name,
        "torch_threads_configured": num_threads,
        "versions": {
            "torch": torch.__version__,
            "xgboost": xgb.__version__,
            "scikit_learn": sklearn.__version__,
            "mediapipe": mp.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
    }
