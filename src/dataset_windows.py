"""Build scaled temporal feature windows (B, T, 21) and landmark graph windows (B, T, 22, 3) from cached Stage 2 features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class WindowSplitData:
    X_train: np.ndarray
    G_train: np.ndarray
    y_train: np.ndarray
    meta_train: pd.DataFrame
    X_val: np.ndarray
    G_val: np.ndarray
    y_val: np.ndarray
    meta_val: pd.DataFrame
    X_test: np.ndarray
    G_test: np.ndarray
    y_test: np.ndarray
    meta_test: pd.DataFrame
    scaler: StandardScaler


def _extract_windows_for_indices(
    selected_mask: np.ndarray,
    features: np.ndarray,
    graph_nodes: np.ndarray,
    segment_ids: np.ndarray,
    subject_ids: np.ndarray,
    clip_ids: np.ndarray,
    frame_indices: np.ndarray,
    labels: np.ndarray,
    eyewear: np.ndarray,
    behavior: np.ndarray,
    window_length: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    idx_all = np.where(selected_mask)[0]
    if len(idx_all) == 0:
        return (
            np.empty((0, window_length, features.shape[1]), dtype=np.float32),
            np.empty((0, window_length, graph_nodes.shape[1], graph_nodes.shape[2]), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            pd.DataFrame(),
        )

    # Group selected frame indices by segment_id preserving sorted frame order
    X_list, G_list, y_list, meta_rows = [], [], [], []
    segs = segment_ids[idx_all]
    for seg_id in np.unique(segs):
        seg_pos = idx_all[segs == seg_id]
        # Order by frame_idx
        order = np.argsort(frame_indices[seg_pos])
        seg_pos = seg_pos[order]
        if len(seg_pos) < window_length:
            continue
        for start in range(0, len(seg_pos) - window_length + 1, stride):
            w_idx = seg_pos[start : start + window_length]
            # Strict boundary safety check
            assert len(set(subject_ids[w_idx])) == 1
            assert len(set(labels[w_idx])) == 1
            X_list.append(features[w_idx])
            G_list.append(graph_nodes[w_idx])
            y_list.append(int(labels[w_idx[0]]))
            meta_rows.append(
                {
                    "subject_id": str(subject_ids[w_idx[0]]),
                    "clip_id": str(clip_ids[w_idx[0]]),
                    "segment_id": int(seg_id),
                    "eyewear": str(eyewear[w_idx[0]]),
                    "behavior": str(behavior[w_idx[0]]),
                    "start_frame": int(frame_indices[w_idx[0]]),
                    "end_frame": int(frame_indices[w_idx[-1]]),
                    "label": int(labels[w_idx[0]]),
                }
            )
    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(G_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.int64),
        pd.DataFrame(meta_rows),
    )


def load_window_dataset(
    npz_path: str,
    budget_manifest_csv: str | None,
    train_subjects: list[str],
    val_subjects: list[str],
    test_subjects: list[str],
    window_length: int = 30,
    stride_train: int = 1,
    stride_eval: int = 2,
    use_budget_for_train: bool = True,
) -> WindowSplitData:
    """
    Build train/val/test window tensors for any subject split and window length.
    Fits StandardScaler strictly on X_train.
    """
    npz = np.load(npz_path, allow_pickle=False)
    features = npz["features"]
    graph_nodes = npz["graph_nodes"]
    subject_ids = npz["subject_ids"]
    clip_ids = npz["clip_ids"]
    segment_ids = npz["segment_ids"]
    frame_indices = npz["frame_indices"]
    labels = npz["labels"]
    eyewear = npz["eyewear"]
    behavior = npz["behavior"]
    paths = npz["paths"]

    if use_budget_for_train and budget_manifest_csv is not None:
        df_b = pd.read_csv(budget_manifest_csv, dtype={"subject_id": str})
        budget_train_paths = set(df_b.loc[df_b["split"] == "train", "path"].astype(str))
        train_mask = np.isin(subject_ids, train_subjects) & np.isin(paths, list(budget_train_paths))
    else:
        train_mask = np.isin(subject_ids, train_subjects)

    val_mask = np.isin(subject_ids, val_subjects)
    test_mask = np.isin(subject_ids, test_subjects)

    X_tr, G_tr, y_tr, meta_tr = _extract_windows_for_indices(
        train_mask, features, graph_nodes, segment_ids, subject_ids, clip_ids, frame_indices, labels, eyewear, behavior, window_length, stride_train
    )
    X_val, G_val, y_val, meta_val = _extract_windows_for_indices(
        val_mask, features, graph_nodes, segment_ids, subject_ids, clip_ids, frame_indices, labels, eyewear, behavior, window_length, stride_eval
    )
    X_te, G_te, y_te, meta_te = _extract_windows_for_indices(
        test_mask, features, graph_nodes, segment_ids, subject_ids, clip_ids, frame_indices, labels, eyewear, behavior, window_length, stride_eval
    )

    # Fit StandardScaler ONLY on train windows
    scaler = StandardScaler()
    n_tr, t_len, f_dim = X_tr.shape
    scaler.fit(X_tr.reshape(-1, f_dim))
    X_tr_norm = scaler.transform(X_tr.reshape(-1, f_dim)).reshape(n_tr, t_len, f_dim).astype(np.float32)
    X_val_norm = scaler.transform(X_val.reshape(-1, f_dim)).reshape(X_val.shape[0], t_len, f_dim).astype(np.float32)
    X_te_norm = scaler.transform(X_te.reshape(-1, f_dim)).reshape(X_te.shape[0], t_len, f_dim).astype(np.float32)

    return WindowSplitData(
        X_train=X_tr_norm,
        G_train=G_tr,
        y_train=y_tr,
        meta_train=meta_tr,
        X_val=X_val_norm,
        G_val=G_val,
        y_val=y_val,
        meta_val=meta_val,
        X_test=X_te_norm,
        G_test=G_te,
        y_test=y_te,
        meta_test=meta_te,
        scaler=scaler,
    )
