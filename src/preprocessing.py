"""
preprocessing.py
----------------
Data loading, cleaning, and preprocessing pipeline for the
CIC-IDS2017 Network Intrusion Detection dataset.

Pipeline:
  1. Load CSV files (one per day in CIC-IDS2017)
  2. Drop irrelevant / high-NaN columns
  3. Handle missing / infinite values
  4. Encode labels
  5. Normalize features (MinMaxScaler)
  6. Build sliding-window sequences for LSTM input
  7. Return train / validation / test splits

Usage (real dataset):
    from src.preprocessing import load_and_preprocess
    X_train, X_val, X_test, y_train, y_val, y_test, label_encoder = \
        load_and_preprocess("data/", window_size=10)

Usage (synthetic demo):
    from src.preprocessing import generate_synthetic_data
    X_train, X_val, X_test, y_train, y_val, y_test = \
        generate_synthetic_data()
"""

import os
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings("ignore")


# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------
IRRELEVANT_COLS = [
    "Flow ID", "Source IP", "Destination IP",
    "Source Port", "Destination Port", "Timestamp",
]

LABEL_COL = "Label"

# Features selected based on mutual information analysis
SELECTED_FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min",
    "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std",
    "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std",
    "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags",
    "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length",
    "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length",
    "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count",
    "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size", "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    "act_data_pkt_fwd", "min_seg_size_forward",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

NUM_FEATURES = len(SELECTED_FEATURES)  # 68


# ------------------------------------------------------------------
# Real dataset loader
# ------------------------------------------------------------------
def load_and_preprocess(
    data_dir: str,
    window_size: int = 10,
    test_size: float = 0.15,
    val_size: float = 0.15,
    sample_frac: float = 1.0,
    max_rows_per_file: int | None = None,
    apply_smote: bool = False,
    save_scaler: bool = True,
    scaler_path: str = "models/scaler.pkl",
    encoder_path: str = "models/label_encoder.pkl",
    random_state: int = 42,
):
    """
    Full preprocessing pipeline for CIC-IDS2017 CSV files.

    Parameters
    ----------
    data_dir : str
        Directory containing the CIC-IDS2017 CSV files.
    window_size : int
        Number of consecutive flows per LSTM time-step window.
    test_size / val_size : float
        Fractions used for test and validation splits.
    apply_smote : bool
        Whether to apply SMOTE on the training set.
    save_scaler : bool
        Persist the fitted scaler and encoder to disk.

    Returns
    -------
    X_train, X_val, X_test : np.ndarray  shape (N, window_size, n_features)
    y_train, y_val, y_test : np.ndarray  shape (N,)
    label_encoder : LabelEncoder
    """
    print("[1/6] Loading CSV files …")
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in '{data_dir}'")

    df_list = []
    for f in csv_files:
        df_tmp = pd.read_csv(f, low_memory=False)
        df_tmp.columns = df_tmp.columns.str.strip()
        if max_rows_per_file is not None and max_rows_per_file > 0:
            df_tmp = df_tmp.head(max_rows_per_file)
        df_list.append(df_tmp)
    df = pd.concat(df_list, ignore_index=True)
    print(f"    Loaded {len(df):,} records from {len(csv_files)} files.")

    print("[2/6] Cleaning …")
    df.drop(columns=[c for c in IRRELEVANT_COLS if c in df.columns], inplace=True)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    # Keep only features that exist in this CSV version
    available = [f for f in SELECTED_FEATURES if f in df.columns]
    df = df[available + [LABEL_COL]]
    if 0 < sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=random_state).reset_index(drop=True)
        print(f"    Sampled {sample_frac:.0%} of cleaned rows for faster training.")
    print(f"    Using {len(available)} features, {len(df):,} clean records.")

    print("[3/6] Encoding labels …")
    le = LabelEncoder()
    df[LABEL_COL] = le.fit_transform(df[LABEL_COL].str.strip())
    print(f"    Classes: {list(le.classes_)}")

    print("[4/6] Normalizing features …")
    scaler = MinMaxScaler()
    X = scaler.fit_transform(df[available].values.astype(np.float32))
    y = df[LABEL_COL].values.astype(np.int64)

    if save_scaler:
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        joblib.dump(scaler, scaler_path)
        joblib.dump(le, encoder_path)
        print(f"    Scaler saved to {scaler_path}")

    print("[5/6] Building sliding-window sequences …")
    X_seq, y_seq = _build_sequences(X, y, window_size)
    print(f"    Sequences: {X_seq.shape}")

    print("[6/6] Splitting train / val / test …")
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_seq, y_seq, test_size=test_size, random_state=random_state, stratify=y_seq
    )
    relative_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val, random_state=random_state, stratify=y_temp
    )

    if apply_smote:
        print("    Applying SMOTE on training set …")
        n, w, f = X_train.shape
        X_flat = X_train.reshape(n, w * f)
        sm = SMOTE(random_state=random_state)
        X_flat, y_train = sm.fit_resample(X_flat, y_train)
        X_train = X_flat.reshape(-1, w, f)

    print(f"    Train={len(X_train):,}  Val={len(X_val):,}  Test={len(X_test):,}")
    return X_train, X_val, X_test, y_train, y_val, y_test, le


def _build_sequences(X: np.ndarray, y: np.ndarray, window_size: int):
    """Convert flat feature matrix to overlapping time-series windows."""
    X_out, y_out = [], []
    for i in range(len(X) - window_size + 1):
        X_out.append(X[i: i + window_size])
        y_out.append(y[i + window_size - 1])
    return np.array(X_out, dtype=np.float32), np.array(y_out, dtype=np.int64)


# ------------------------------------------------------------------
# Synthetic dataset (for testing without the real dataset)
# ------------------------------------------------------------------
def generate_synthetic_data(
    n_samples: int = 50_000,
    n_features: int = 68,
    n_classes: int = 8,
    window_size: int = 10,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
):
    """
    Generate a synthetic network traffic dataset for demonstration.

    The data is designed to mimic CIC-IDS2017 statistical properties:
      - Class 0  : BENIGN  (dominant, ~55 %)
      - Classes 1-7 : attack categories (minority classes)

    Returns
    -------
    X_train, X_val, X_test : np.ndarray  shape (N, window_size, n_features)
    y_train, y_val, y_test : np.ndarray  shape (N,)
    label_encoder : dict  {int -> str}
    """
    rng = np.random.default_rng(random_state)
    class_names = [
        "BENIGN", "DoS Hulk", "PortScan", "DDoS",
        "DoS GoldenEye", "FTP-Patator", "SSH-Patator", "Bot"
    ]
    class_weights = [0.55, 0.12, 0.10, 0.08, 0.06, 0.04, 0.03, 0.02]

    X_list, y_list = [], []
    for cls_idx, (name, weight) in enumerate(zip(class_names, class_weights)):
        n = int(n_samples * weight)
        if cls_idx == 0:          # BENIGN – low values, small variance
            mu = rng.uniform(0.0, 0.2, n_features)
            sigma = rng.uniform(0.01, 0.05, n_features)
        elif "DoS" in name or "DDoS" in name:  # DoS / DDoS – high packet rate
            mu = rng.uniform(0.6, 0.9, n_features)
            sigma = rng.uniform(0.05, 0.15, n_features)
        elif "Scan" in name:      # Port scan – elevated flag counts
            mu = rng.uniform(0.3, 0.6, n_features)
            sigma = rng.uniform(0.05, 0.10, n_features)
        else:                     # Brute-force / Bot – medium range
            mu = rng.uniform(0.2, 0.5, n_features)
            sigma = rng.uniform(0.03, 0.10, n_features)

        X_cls = rng.normal(mu, sigma, (n, n_features)).astype(np.float32)
        X_cls = np.clip(X_cls, 0.0, 1.0)
        X_list.append(X_cls)
        y_list.append(np.full(n, cls_idx, dtype=np.int64))

    X_flat = np.vstack(X_list)
    y_flat = np.concatenate(y_list)

    # Shuffle
    idx = rng.permutation(len(X_flat))
    X_flat, y_flat = X_flat[idx], y_flat[idx]

    # Build sequences
    X_seq, y_seq = _build_sequences(X_flat, y_flat, window_size)

    # Split
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_seq, y_seq, test_size=test_size, random_state=random_state, stratify=y_seq
    )
    relative_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val, random_state=random_state, stratify=y_temp
    )

    label_map = {i: name for i, name in enumerate(class_names)}
    print(f"Synthetic data — Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")
    return X_train, X_val, X_test, y_train, y_val, y_test, label_map
