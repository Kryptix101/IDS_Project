"""
train.py
--------
Training pipeline for the LSTM-based intrusion detection model.

Features:
  - Cross-entropy loss with class-weight balancing (handles imbalance)
  - Adam optimizer with ReduceLROnPlateau scheduler
  - Early stopping (patience-based)
  - Model checkpointing (saves best val-accuracy)
  - Live per-epoch logging
  - Loss / accuracy curve export
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ──────────────────────────────────────────────────────────────────
# Dataset helpers
# ──────────────────────────────────────────────────────────────────
def make_dataloaders(
    X_train, y_train,
    X_val,   y_val,
    X_test,  y_test,
    batch_size: int = 256,
    num_workers: int = 0,
):
    """Wrap numpy arrays in TensorDatasets and return DataLoaders."""
    def _to(X, y):
        return TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )

    train_ds = _to(X_train, y_train)
    val_ds   = _to(X_val,   y_val)
    test_ds  = _to(X_test,  y_test)

    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=False)
    return (
        DataLoader(train_ds, shuffle=True,  **kw),
        DataLoader(val_ds,   shuffle=False, **kw),
        DataLoader(test_ds,  shuffle=False, **kw),
    )


def compute_class_weights(y_train: np.ndarray, n_classes: int, device: torch.device):
    """Compute balanced class weights for cross-entropy loss."""
    classes = np.arange(n_classes)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )
    return torch.tensor(weights, dtype=torch.float32).to(device)


# ──────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────
class EarlyStopping:
    """Stop training when monitored metric stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_score = score
            self.counter = 0
        return self.should_stop


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += len(y_batch)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += len(y_batch)
    return total_loss / total, correct / total


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    n_classes:    int,
    y_train:      np.ndarray,
    epochs:       int  = 50,
    lr:           float = 1e-3,
    patience:     int  = 10,
    checkpoint_path: str = "models/best_model.pt",
    results_dir:  str = "results",
    device:       torch.device = None,
) -> dict:
    """
    Full training loop.

    Returns
    -------
    history : dict with keys 'train_loss', 'val_loss', 'train_acc', 'val_acc'
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Training on: {device}")

    class_weights = compute_class_weights(y_train, n_classes, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    early_stop = EarlyStopping(patience=patience)

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    history = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
    best_val_acc = 0.0

    print(f"\n{'Epoch':>6} | {'TrainLoss':>10} | {'TrainAcc':>9} | "
          f"{'ValLoss':>9} | {'ValAcc':>8} | {'LR':>8} | {'Time':>6}")
    print("-" * 72)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        vl_loss, vl_acc = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step(vl_loss)
        elapsed = time.time() - t0

        for k, v in zip(
            ("train_loss", "val_loss", "train_acc", "val_acc"),
            (tr_loss, vl_loss, tr_acc, vl_acc),
        ):
            history[k].append(v)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"{epoch:>6} | {tr_loss:>10.4f} | {tr_acc*100:>8.2f}% | "
            f"{vl_loss:>9.4f} | {vl_acc*100:>7.2f}% | {current_lr:>8.2e} | {elapsed:>5.1f}s"
        )

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "val_acc": vl_acc,
                },
                checkpoint_path,
            )

        if early_stop.step(vl_loss):
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    print(f"\nBest validation accuracy: {best_val_acc*100:.2f}%")
    _plot_history(history, results_dir)
    return history


def _plot_history(history: dict, results_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(history["val_loss"],   label="Val Loss",   linewidth=2, linestyle="--")
    axes[0].set_title("Loss Curve", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot([a * 100 for a in history["train_acc"]], label="Train Acc", linewidth=2)
    axes[1].plot([a * 100 for a in history["val_acc"]],   label="Val Acc",   linewidth=2, linestyle="--")
    axes[1].set_title("Accuracy Curve", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(results_dir, "training_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Training curves saved → {path}")
