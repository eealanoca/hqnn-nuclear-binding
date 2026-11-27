"""Training, validation-based epoch selection and inference for residual regressors."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_torch_model(
    model: nn.Module,
    X_train: np.ndarray,
    dB_train: np.ndarray,
    X_val: np.ndarray,
    dB_val: np.ndarray,
    epochs: int = 60,
    batch_size: int = 512,
    lr: float = 1.2e-2,
    weight_decay: float = 1e-4,
    seed: int = 42,
    num_threads: int = 4,
) -> Tuple[nn.Module, List[Dict[str, float]], float]:
    """Train a residual model on standardized features and standardized residuals."""
    set_seed(seed)
    torch.set_num_threads(num_threads)

    x_scaler = StandardScaler()
    X_tr_s = x_scaler.fit_transform(X_train)
    X_va_s = x_scaler.transform(X_val)

    y_mean = float(np.mean(dB_train))
    y_std = float(np.std(dB_train)) + 1e-8
    y_tr_s = (dB_train - y_mean) / y_std

    ds = TensorDataset(
        torch.tensor(X_tr_s, dtype=torch.float32),
        torch.tensor(y_tr_s, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    X_tr_t = torch.tensor(X_tr_s, dtype=torch.float32)
    X_va_t = torch.tensor(X_va_s, dtype=torch.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    history: List[Dict[str, float]] = []
    best_val_rmse = float("inf")
    best_state = None

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        sq_err_sum = 0.0
        n_tr_seen = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                pred_dB_b = pred.numpy() * y_std + y_mean
                true_dB_b = yb.numpy() * y_std + y_mean
                sq_err_sum += float(np.sum((true_dB_b - pred_dB_b) ** 2))
                n_tr_seen += len(xb)
        scheduler.step()

        tr_rmse = float(np.sqrt(sq_err_sum / max(1, n_tr_seen)))
        model.eval()
        with torch.no_grad():
            va_pred_dB = model(X_va_t).numpy() * y_std + y_mean
            va_rmse = float(np.sqrt(mean_squared_error(dB_val, va_pred_dB)))

        if va_rmse < best_val_rmse:
            best_val_rmse = va_rmse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        history.append({"epoch": epoch, "train_rmse": tr_rmse, "val_rmse": va_rmse})

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    # Attach scalers for clean inference
    model._x_scaler = x_scaler  # type: ignore[attr-defined]
    model._y_mean = y_mean      # type: ignore[attr-defined]
    model._y_std = y_std        # type: ignore[attr-defined]
    return model, history, elapsed


def predict_torch_model(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    X_s = model._x_scaler.transform(X)  # type: ignore[attr-defined]
    with torch.no_grad():
        pred_s = model(torch.tensor(X_s, dtype=torch.float32)).numpy()
    return pred_s * model._y_std + model._y_mean  # type: ignore[attr-defined]
