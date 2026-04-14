"""
main.py
-------
Entry point for the Deep Learning-Based Network Intrusion Detection System.

Usage:
    # Run with synthetic data (no dataset required – for demo/testing):
    python main.py --mode synthetic

    # Run with real CIC-IDS2017 dataset:
    python main.py --mode real --data_dir data/

    # Evaluate a pre-trained model:
    python main.py --mode eval --checkpoint models/best_model.pt

    # Compare multiple architectures:
    python main.py --mode compare --data_dir data/

Architecture options: lstm | bilstm | cnn_lstm
"""

import argparse
import os
import json
import torch
import numpy as np

from src.preprocessing import load_and_preprocess, generate_synthetic_data
from src.model import build_model, count_parameters
from src.train import train, make_dataloaders
from src.evaluate import evaluate, print_comparison_table


# ──────────────────────────────────────────────────────────────────
# Hyperparameters (tuned via grid search, see report Section V)
# ──────────────────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    "architecture":   "lstm",
    "hidden_size":    128,
    "num_layers":     2,
    "dropout":        0.3,
    "window_size":    10,
    "batch_size":     256,
    "lr":             1e-3,
    "epochs":         50,
    "patience":       10,
    "n_features":     68,
    "random_seed":    42,
}


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_single(cfg, data_dir=None, checkpoint=None):
    """Train and evaluate one model configuration."""
    set_seed(cfg["random_seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Data ─────────────────────────────────────────────────
    if data_dir:
        X_tr, X_vl, X_te, y_tr, y_vl, y_te, le = load_and_preprocess(
            data_dir,
            window_size=cfg["window_size"],
            sample_frac=cfg["sample_frac"],
            max_rows_per_file=cfg["max_rows_per_file"],
        )
        class_names = list(le.classes_)
        n_features  = X_tr.shape[2]
    else:
        X_tr, X_vl, X_te, y_tr, y_vl, y_te, label_map = generate_synthetic_data(
            window_size=cfg["window_size"]
        )
        class_names = [label_map[i] for i in sorted(label_map)]
        n_features  = X_tr.shape[2]

    n_classes = len(class_names)
    cfg["n_features"] = n_features

    tr_loader, vl_loader, te_loader = make_dataloaders(
        X_tr, y_tr, X_vl, y_vl, X_te, y_te, batch_size=cfg["batch_size"]
    )

    # ── Model ────────────────────────────────────────────────
    model = build_model(
        cfg["architecture"],
        n_features=n_features,
        n_classes=n_classes,
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    )
    print(f"\nModel: {cfg['architecture'].upper()}  |  "
          f"Parameters: {count_parameters(model):,}")

    if checkpoint and os.path.isfile(checkpoint):
        ckpt = torch.load(checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"Loaded checkpoint from {checkpoint}")
    else:
        # ── Training ─────────────────────────────────────────
        history = train(
            model, tr_loader, vl_loader,
            n_classes=n_classes,
            y_train=y_tr,
            epochs=cfg["epochs"],
            lr=cfg["lr"],
            patience=cfg["patience"],
            checkpoint_path="models/best_model.pt",
            results_dir="results",
            device=device,
        )
        # Reload best checkpoint
        best = torch.load("models/best_model.pt", map_location=device)
        model.load_state_dict(best["model_state"])

    # ── Evaluation ───────────────────────────────────────────
    metrics = evaluate(model, te_loader, class_names, device, results_dir="results")
    print_comparison_table(
        our_acc=metrics["accuracy"] * 100,
        our_f1=metrics["f1"] * 100,
        our_fpr=metrics["fpr"] * 100,
    )

    # Save config + metrics
    summary = {
        "config": cfg,
        "accuracy":  round(metrics["accuracy"] * 100, 4),
        "precision": round(metrics["precision"] * 100, 4),
        "recall":    round(metrics["recall"] * 100, 4),
        "f1":        round(metrics["f1"] * 100, 4),
        "roc_auc":   round(metrics["roc_auc"], 4),
        "mcc":       round(metrics["mcc"], 4),
        "fpr":       round(metrics["fpr"] * 100, 4),
        "fnr":       round(metrics["fnr"] * 100, 4),
    }
    with open("results/final_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nFinal metrics saved → results/final_metrics.json")
    return metrics


def run_comparison(data_dir=None):
    """Compare LSTM vs BiLSTM vs CNN-LSTM."""
    architectures = ["lstm", "bilstm", "cnn_lstm"]
    comparison = []

    for arch in architectures:
        print(f"\n{'='*60}")
        print(f"  Architecture: {arch.upper()}")
        print(f"{'='*60}")
        cfg = DEFAULT_CONFIG.copy()
        cfg["architecture"] = arch
        metrics = run_single(cfg, data_dir=data_dir)
        comparison.append({
            "architecture": arch.upper(),
            "accuracy":  round(metrics["accuracy"] * 100, 2),
            "f1":        round(metrics["f1"] * 100, 2),
            "roc_auc":   round(metrics["roc_auc"], 4),
            "fpr":       round(metrics["fpr"] * 100, 2),
        })

    print("\n\nARCHITECTURE COMPARISON")
    print(f"{'Architecture':<15} {'Accuracy':>10} {'F1':>8} {'ROC-AUC':>9} {'FPR':>7}")
    print("-" * 55)
    for row in comparison:
        print(
            f"{row['architecture']:<15} {row['accuracy']:>9.2f}% "
            f"{row['f1']:>7.2f}% {row['roc_auc']:>9.4f} {row['fpr']:>6.2f}%"
        )


# ──────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="LSTM-based Network Intrusion Detection System"
    )
    p.add_argument(
        "--mode", choices=["synthetic", "real", "eval", "compare"],
        default="synthetic",
        help="Execution mode (default: synthetic)",
    )
    p.add_argument("--data_dir",    default=None, help="Path to CIC-IDS2017 CSV files")
    p.add_argument("--checkpoint",  default=None, help="Path to model checkpoint (.pt)")
    p.add_argument("--architecture",default="lstm", help="lstm | bilstm | cnn_lstm")
    p.add_argument("--hidden_size", type=int, default=128)
    p.add_argument("--num_layers",  type=int, default=2)
    p.add_argument("--dropout",     type=float, default=0.3)
    p.add_argument("--window_size", type=int, default=10)
    p.add_argument("--batch_size",  type=int, default=256)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--epochs",      type=int, default=50)
    p.add_argument("--patience",    type=int, default=10)
    p.add_argument("--sample_frac", type=float, default=1.0,
                   help="Use a fraction of cleaned data for faster training (e.g., 0.1)")
    p.add_argument("--max_rows_per_file", type=int, default=0,
                   help="Read only first N rows per CSV for quick runs (0 = no limit)")
    return p.parse_args()


def resolve_data_dir(user_data_dir: str | None) -> str | None:
    """Resolve dataset directory, defaulting to common local folder names."""
    if user_data_dir:
        return user_data_dir
    for candidate in ("Dataset", "data"):
        if os.path.isdir(candidate):
            return candidate
    return None


if __name__ == "__main__":
    args = parse_args()
    os.makedirs("models",  exist_ok=True)
    os.makedirs("results", exist_ok=True)
    data_dir = resolve_data_dir(args.data_dir)

    cfg = DEFAULT_CONFIG.copy()
    cfg.update({
        "architecture": args.architecture,
        "hidden_size":  args.hidden_size,
        "num_layers":   args.num_layers,
        "dropout":      args.dropout,
        "window_size":  args.window_size,
        "batch_size":   args.batch_size,
        "lr":           args.lr,
        "epochs":       args.epochs,
        "patience":     args.patience,
        "sample_frac":  args.sample_frac,
        "max_rows_per_file": args.max_rows_per_file if args.max_rows_per_file > 0 else None,
    })

    if args.mode == "compare":
        if not data_dir:
            raise ValueError("Dataset folder not found. Pass --data_dir explicitly.")
        run_comparison(data_dir=data_dir)
    elif args.mode == "real":
        if not data_dir:
            raise ValueError("Dataset folder not found. Pass --data_dir explicitly.")
        print(f"Using dataset directory: {data_dir}")
        run_single(cfg, data_dir=data_dir)
    elif args.mode == "eval":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for --mode eval")
        run_single(cfg, data_dir=data_dir, checkpoint=args.checkpoint)
    else:  # synthetic
        run_single(cfg, data_dir=None)
