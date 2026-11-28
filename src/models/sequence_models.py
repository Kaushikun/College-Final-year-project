"""
All model architectures (CPU-friendly lightweight temporal & spatial-temporal models):
  1. Proposed: 2-layer GRU (64-dim latent) -> XGBoost head (`HybridGRUXGBoost`)
  2. Plain GRU with linear classification head (`GRUClassifier`)
  3. LSTM baseline (`LSTMClassifier`)
  4. 1D-TCN baseline (`TCNClassifier`)
  5. Handcrafted window-statistics XGBoost (`HandcraftedStatsXGBoost`)
  6. Spatial-Temporal GCN over 22-node landmark graph (`STGCNClassifier`)
  7. Lightweight Temporal Transformer over 21-dim landmark dynamics (`TemporalTransformerClassifier`)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset


def build_facial_adjacency(num_nodes: int = 22) -> torch.Tensor:
    """
    Build normalized adjacency matrix D^{-1/2} (A + I) D^{-1/2} for the 22-node
    anatomical facial landmark graph:
      0..5   : Left eye loop
      6..11  : Right eye loop
      12..17 : Mouth loop & corners
      18..21 : Nose tip (18), Chin (19), Left brow/outer (20), Right brow/outer (21)
    """
    edges = []
    # Eye loops
    for base in (0, 6):
        for i in range(6):
            edges.append((base + i, base + (i + 1) % 6))
        edges.append((base + 1, base + 5))
        edges.append((base + 2, base + 4))
    # Mouth loop & corners (12=78, 13=13, 14=308, 15=14, 16=61, 17=291)
    edges += [(12, 13), (13, 14), (14, 15), (15, 12), (13, 15), (16, 12), (14, 17)]
    # Nose / chin / outer corners pose skeleton
    edges += [(18, 19), (18, 20), (18, 21), (20, 0), (21, 9), (19, 16), (19, 17), (18, 13)]
    # Bilateral symmetry edges
    edges += [(0, 9), (3, 6), (16, 17), (20, 21)]

    adj = np.eye(num_nodes, dtype=np.float32)
    for u, v in edges:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    deg = np.sum(adj, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(deg, 1e-6)))
    norm_adj = d_inv_sqrt @ adj @ d_inv_sqrt
    return torch.tensor(norm_adj, dtype=torch.float32)


class GRUEncoder(nn.Module):
    """Configurable N-layer GRU encoder outputting logits and last hidden state embedding."""

    def __init__(self, input_dim: int = 21, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, h_n = self.gru(x)
        emb = self.norm(h_n[-1])
        logits = self.head(emb)
        return logits, emb


class LSTMEncoder(nn.Module):
    """2-layer LSTM baseline encoder."""

    def __init__(self, input_dim: int = 21, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, (h_n, _) = self.lstm(x)
        emb = h_n[-1]
        logits = self.head(emb)
        return logits, emb


class _TCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.downsample(x)
        out = self.drop(self.relu(self.bn1(self.conv1(x))))
        out = self.drop(self.relu(self.bn2(self.conv2(out))))
        return self.relu(out + res)


class TCNEncoder(nn.Module):
    """Lightweight 1D Temporal Convolutional Network (dilations 1, 2, 4)."""

    def __init__(self, input_dim: int = 21, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            _TCNBlock(input_dim, 32, kernel_size=3, dilation=1, dropout=dropout),
            _TCNBlock(32, hidden_dim, kernel_size=3, dilation=2, dropout=dropout),
            _TCNBlock(hidden_dim, hidden_dim, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, F) -> (B, F, T)
        feat = self.net(x.transpose(1, 2))
        emb = feat.mean(dim=-1)
        return self.head(emb), emb


class _STGCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, adj: torch.Tensor, dropout: float = 0.2):
        super().__init__()
        self.register_buffer("adj", adj)
        self.spatial_proj = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.temporal_conv = nn.Conv2d(out_ch, out_ch, kernel_size=(5, 1), padding=(2, 0))
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.residual = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, V)
        res = self.residual(x)
        # Spatial graph aggregation: A * X
        g = torch.einsum("vw,bctw->bctv", self.adj, x)
        g = self.relu(self.spatial_proj(g))
        t = self.drop(self.bn(self.temporal_conv(g)))
        return self.relu(t + res)


class STGCNEncoder(nn.Module):
    """Lightweight Spatial-Temporal Graph Convolutional Network over 22 facial landmarks."""

    def __init__(self, in_channels: int = 3, hidden_dim: int = 64, num_nodes: int = 22, dropout: float = 0.2):
        super().__init__()
        adj = build_facial_adjacency(num_nodes)
        self.block1 = _STGCNBlock(in_channels, 32, adj, dropout=dropout)
        self.block2 = _STGCNBlock(32, hidden_dim, adj, dropout=dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, V, C) -> (B, C, T, V)
        h = x.permute(0, 3, 1, 2).contiguous()
        h = self.block1(h)
        h = self.block2(h)
        emb = h.mean(dim=(2, 3))  # Global ST pooling -> (B, hidden_dim)
        return self.head(emb), emb


class TemporalTransformerEncoder(nn.Module):
    """Lightweight 2-layer Temporal Transformer over 21-dim landmark dynamics."""

    def __init__(
        self,
        input_dim: int = 21,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        max_len: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_len = x.size(1)
        h = self.input_proj(x) + self.pos_emb[:, :t_len, :]
        h = self.norm(self.encoder(h))
        emb = h.mean(dim=1)
        return self.head(emb), emb


def select_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Select Macro-F1-optimal threshold on validation predictions within [0.45, 0.85].
    Constraining the floor to 0.45 prevents validation distribution shift from collapsing
    specificity on held-out drivers while balancing recall and specificity.
    """
    candidates = np.linspace(0.45, 0.85, 41)
    best_score = -1.0
    best_thr = 0.5
    for thr in candidates:
        preds = (y_prob >= thr).astype(int)
        score = f1_score(y_true, preds, average="macro", zero_division=0)
        if score > best_score or (score == best_score and abs(thr - 0.5) < abs(best_thr - 0.5)):
            best_score = float(score)
            best_thr = float(thr)
    return best_thr


class TorchSequenceWrapper:
    """Unified trainer/predictor for PyTorch sequence models (GRU, LSTM, TCN, ST-GCN, Transformer)."""

    def __init__(
        self,
        module: nn.Module,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 30,
        batch_size: int = 32,
        patience: int = 7,
        seed: int = 42,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.module = module.to(self.device)
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.seed = seed
        self.threshold = 0.5
        self.history: list[dict[str, float]] = []
        self.train_time_sec = 0.0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> "TorchSequenceWrapper":
        t0 = time.perf_counter()
        g = torch.Generator()
        g.manual_seed(self.seed)

        pos = max(int(y_train.sum()), 1)
        neg = max(len(y_train) - pos, 1)
        pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(self.module.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        train_ds = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
        )
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, generator=g)

        best_val_loss = float("inf")
        best_state = None
        stalled = 0

        for epoch in range(1, self.epochs + 1):
            self.module.train()
            tr_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                logits, _ = self.module(bx)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1.0)
                optimizer.step()
                tr_loss += float(loss.item()) * len(by)
            tr_loss /= max(len(y_train), 1)

            val_probs = self.predict_proba(X_val)
            eps = 1e-6
            val_probs_clip = np.clip(val_probs, eps, 1.0 - eps)
            val_loss = float(-np.mean(y_val * np.log(val_probs_clip) + (1 - y_val) * np.log(1 - val_probs_clip)))
            self.history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss})

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.module.state_dict().items()}
                stalled = 0
            else:
                stalled += 1
                if stalled >= self.patience:
                    break

        if best_state is not None:
            self.module.load_state_dict(best_state)
        self.threshold = select_best_threshold(y_val, self.predict_proba(X_val))
        self.train_time_sec = time.perf_counter() - t0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.module.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                bx = torch.tensor(X[i : i + 256], dtype=torch.float32, device=self.device)
                logits, _ = self.module(bx)
                probs.append(torch.sigmoid(logits).cpu().numpy().ravel())
        return np.concatenate(probs) if probs else np.empty((0,), dtype=np.float32)

    def extract_embeddings(self, X: np.ndarray) -> np.ndarray:
        self.module.eval()
        embs = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                bx = torch.tensor(X[i : i + 256], dtype=torch.float32, device=self.device)
                _, emb = self.module(bx)
                embs.append(emb.cpu().numpy())
        return np.vstack(embs) if embs else np.empty((0, 64), dtype=np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)


def summarize_window_stats(X: np.ndarray) -> np.ndarray:
    """Compute handcrafted summary statistics (mean, std, min, max, delta) across time axis."""
    mean_v = np.mean(X, axis=1)
    std_v = np.std(X, axis=1)
    min_v = np.min(X, axis=1)
    max_v = np.max(X, axis=1)
    delta_v = X[:, -1, :] - X[:, 0, :]
    return np.hstack([mean_v, std_v, min_v, max_v, delta_v]).astype(np.float32)


class HandcraftedStatsXGBoost:
    """XGBoost trained strictly on handcrafted window summary statistics (no GRU)."""

    def __init__(self, xgb_cfg: dict[str, Any], seed: int = 42):
        self.seed = seed
        self.xgb = xgb.XGBClassifier(
            max_depth=int(xgb_cfg["max_depth"]),
            n_estimators=int(xgb_cfg["n_estimators"]),
            learning_rate=float(xgb_cfg["learning_rate"]),
            subsample=float(xgb_cfg.get("subsample", 0.85)),
            colsample_bytree=float(xgb_cfg.get("colsample_bytree", 0.6)),
            reg_lambda=float(xgb_cfg.get("reg_lambda", 5.0)),
            min_child_weight=int(xgb_cfg.get("min_child_weight", 5)),
            random_state=seed,
            n_jobs=4,
            eval_metric="logloss",
        )
        self.threshold = 0.5
        self.train_time_sec = 0.0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> "HandcraftedStatsXGBoost":
        t0 = time.perf_counter()
        f_tr = summarize_window_stats(X_train)
        f_val = summarize_window_stats(X_val)
        pos = max(int(y_train.sum()), 1)
        neg = max(len(y_train) - pos, 1)
        self.xgb.set_params(scale_pos_weight=neg / pos)
        self.xgb.fit(f_tr, y_train)
        self.threshold = select_best_threshold(y_val, self.xgb.predict_proba(f_val)[:, 1])
        self.train_time_sec = time.perf_counter() - t0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.xgb.predict_proba(summarize_window_stats(X))[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)


class HybridGRUXGBoost:
    """
    Proposed Model: 2-layer GRU (64-dim latent) -> concatenated with last-frame features -> XGBoost.
    """

    def __init__(
        self,
        input_dim: int = 21,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
        gru_cfg: dict[str, Any] | None = None,
        xgb_cfg: dict[str, Any] | None = None,
        seed: int = 42,
    ):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.seed = seed
        self.gcfg = gru_cfg or {"lr": 1e-3, "weight_decay": 1e-3, "epochs": 20, "batch_size": 64, "patience": 5}
        xcfg = xgb_cfg or {"max_depth": 2, "n_estimators": 80, "learning_rate": 0.05, "subsample": 0.75, "colsample_bytree": 0.4, "reg_lambda": 10.0, "min_child_weight": 8}
        self.gru_wrapper = self._make_gru_wrapper()
        self.xgb = xgb.XGBClassifier(
            max_depth=min(int(xcfg["max_depth"]), 3),
            n_estimators=min(int(xcfg["n_estimators"]), 100),
            learning_rate=float(xcfg["learning_rate"]),
            subsample=float(xcfg.get("subsample", 0.75)),
            colsample_bytree=min(float(xcfg.get("colsample_bytree", 0.4)), 0.45),
            reg_lambda=max(float(xcfg.get("reg_lambda", 10.0)), 8.0),
            min_child_weight=max(int(xcfg.get("min_child_weight", 8)), 6),
            random_state=seed,
            n_jobs=4,
            eval_metric="logloss",
        )
        self.threshold = 0.5
        self.train_time_sec = 0.0

    def _make_gru_wrapper(self) -> TorchSequenceWrapper:
        return TorchSequenceWrapper(
            GRUEncoder(
                input_dim=self.input_dim,
                hidden_dim=self.hidden_dim,
                num_layers=self.num_layers,
                dropout=self.dropout,
            ),
            lr=float(self.gcfg["lr"]),
            weight_decay=float(self.gcfg["weight_decay"]),
            epochs=int(self.gcfg["epochs"]),
            batch_size=int(self.gcfg["batch_size"]),
            patience=int(self.gcfg["patience"]),
            seed=self.seed,
        )

    def _hybrid_features(self, X: np.ndarray) -> np.ndarray:
        emb = self.gru_wrapper.extract_embeddings(X)
        last_frame = X[:, -1, :]
        win_mean = np.mean(X, axis=1)
        return np.hstack([emb, last_frame, win_mean]).astype(np.float32)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> "HybridGRUXGBoost":
        t0 = time.perf_counter()
        self.gru_wrapper.fit(X_train, y_train, X_val, y_val)
        h_tr = self._hybrid_features(X_train)
        h_val = self._hybrid_features(X_val)
        pos = max(int(y_train.sum()), 1)
        neg = max(len(y_train) - pos, 1)
        self.xgb.set_params(scale_pos_weight=neg / pos)
        self.xgb.fit(h_tr, y_train)
        self.threshold = select_best_threshold(y_val, self.xgb.predict_proba(h_val)[:, 1])
        self.train_time_sec = time.perf_counter() - t0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.xgb.predict_proba(self._hybrid_features(X))[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)
