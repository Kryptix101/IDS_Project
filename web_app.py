import os
import re
import tempfile
import subprocess
from collections import Counter

import numpy as np
from flask import Flask, render_template, request


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64 MB upload limit


def _lazy_ml_imports():
    """
    Import heavy ML modules only when needed.
    This keeps Flask startup fast on low-resource Windows machines.
    """
    import joblib  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from src.model import build_model  # noqa: PLC0415
    from src.preprocessing import IRRELEVANT_COLS, LABEL_COL, SELECTED_FEATURES  # noqa: PLC0415

    return joblib, pd, torch, build_model, IRRELEVANT_COLS, LABEL_COL, SELECTED_FEATURES


def _run_main_command(args: list[str]) -> tuple[int, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        ["python", "main.py"] + args,
        capture_output=True,
        text=True,
        env=env,
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, output.strip()


def _infer_model_config_from_checkpoint(checkpoint_path: str) -> dict:
    _, _, torch, _, _, _, _ = _lazy_ml_imports()
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt["model_state"]
    keys = set(state.keys())

    if any(k.startswith("conv1.") for k in keys):
        architecture = "cnn_lstm"
        n_features = int(state["conv1.weight"].shape[1])
        hidden_size = int(state["lstm.weight_ih_l0"].shape[0] // 4)
        n_classes = int(state["fc2.weight"].shape[0])
        num_layers = len(
            [k for k in state if re.match(r"^lstm\.weight_ih_l\d+$", k)]
        )
    else:
        architecture = "bilstm" if "lstm.weight_ih_l0_reverse" in keys else "lstm"
        n_features = int(state["lstm.weight_ih_l0"].shape[1])
        hidden_size = int(state["lstm.weight_ih_l0"].shape[0] // 4)
        n_classes = int(state["fc2.weight"].shape[0])
        layer_ids = set()
        for k in state:
            m = re.match(r"^lstm\.weight_ih_l(\d+)(?:_reverse)?$", k)
            if m:
                layer_ids.add(int(m.group(1)))
        num_layers = max(layer_ids) + 1 if layer_ids else 2

    return {
        "architecture": architecture,
        "n_features": n_features,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dropout": 0.3,
        "n_classes": n_classes,
    }


def _prepare_features_from_csv(path: str, scaler) -> tuple[np.ndarray, int]:
    _, pd, _, _, IRRELEVANT_COLS, LABEL_COL, SELECTED_FEATURES = _lazy_ml_imports()
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()

    for col in IRRELEVANT_COLS:
        if col in df.columns:
            df.drop(columns=col, inplace=True)

    if LABEL_COL in df.columns:
        df.drop(columns=LABEL_COL, inplace=True)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    expected = list(getattr(scaler, "feature_names_in_", []))
    if not expected:
        expected = [f for f in SELECTED_FEATURES if f in df.columns]

    for feat in expected:
        if feat not in df.columns:
            df[feat] = 0.0

    X = df[expected].astype(np.float32).values
    X = scaler.transform(X).astype(np.float32)
    return X, len(df)


def _build_windows(X: np.ndarray, window_size: int) -> np.ndarray:
    if len(X) < window_size:
        return np.empty((0, window_size, X.shape[1]), dtype=np.float32)
    windows = [X[i : i + window_size] for i in range(len(X) - window_size + 1)]
    return np.array(windows, dtype=np.float32)


def _predict_distribution(
    csv_path: str,
    checkpoint_path: str = "models/best_model.pt",
    scaler_path: str = "models/scaler.pkl",
    encoder_path: str = "models/label_encoder.pkl",
    window_size: int = 10,
) -> dict:
    joblib, _, torch, build_model, _, _, _ = _lazy_ml_imports()
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not os.path.isfile(scaler_path):
        raise FileNotFoundError(f"Scaler not found: {scaler_path}")
    if not os.path.isfile(encoder_path):
        raise FileNotFoundError(f"Label encoder not found: {encoder_path}")

    scaler = joblib.load(scaler_path)
    label_encoder = joblib.load(encoder_path)
    cfg = _infer_model_config_from_checkpoint(checkpoint_path)

    model = build_model(
        cfg["architecture"],
        n_features=cfg["n_features"],
        n_classes=cfg["n_classes"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    )
    state = torch.load(checkpoint_path, map_location="cpu")["model_state"]
    model.load_state_dict(state)
    model.eval()

    X, clean_rows = _prepare_features_from_csv(csv_path, scaler)
    X_seq = _build_windows(X, window_size)
    if len(X_seq) == 0:
        raise ValueError(
            f"Not enough rows after cleaning. Need at least {window_size} rows."
        )

    with torch.no_grad():
        logits = model(torch.tensor(X_seq, dtype=torch.float32))
        probs = torch.softmax(logits, dim=1).numpy()
        pred_idx = probs.argmax(axis=1)

    classes = list(label_encoder.classes_)
    pred_labels = [classes[i] if i < len(classes) else f"class_{i}" for i in pred_idx]
    counts = Counter(pred_labels)
    total = len(pred_labels)

    distribution = [
        {
            "label": label,
            "count": count,
            "percentage": round((count / total) * 100, 2),
        }
        for label, count in sorted(counts.items(), key=lambda x: x[1], reverse=True)
    ]
    preview = pred_labels[:20]

    return {
        "clean_rows": clean_rows,
        "windows": total,
        "distribution": distribution,
        "preview": preview,
    }


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", output="", error="", prediction=None)


@app.route("/train", methods=["POST"])
def train_route():
    epochs = request.form.get("epochs", "3")
    batch_size = request.form.get("batch_size", "1024")
    sample_frac = request.form.get("sample_frac", "0.1")
    max_rows = request.form.get("max_rows_per_file", "100000")

    args = [
        "--mode",
        "real",
        "--data_dir",
        "Dataset",
        "--epochs",
        epochs,
        "--patience",
        "2",
        "--batch_size",
        batch_size,
        "--sample_frac",
        sample_frac,
        "--max_rows_per_file",
        max_rows,
    ]
    code, output = _run_main_command(args)
    return render_template(
        "index.html",
        output=output,
        error="" if code == 0 else "Training failed. Check logs below.",
        prediction=None,
    )


@app.route("/evaluate", methods=["POST"])
def evaluate_route():
    args = [
        "--mode",
        "eval",
        "--data_dir",
        "Dataset",
        "--checkpoint",
        "models/best_model.pt",
    ]
    code, output = _run_main_command(args)
    return render_template(
        "index.html",
        output=output,
        error="" if code == 0 else "Evaluation failed. Check logs below.",
        prediction=None,
    )


@app.route("/predict", methods=["POST"])
def predict_route():
    uploaded = request.files.get("csv_file")
    if not uploaded or uploaded.filename == "":
        return render_template(
            "index.html",
            output="",
            error="Please upload a CSV file.",
            prediction=None,
        )

    suffix = os.path.splitext(uploaded.filename)[1] or ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        temp_path = tmp.name
        uploaded.save(temp_path)

    try:
        result = _predict_distribution(temp_path)
        return render_template(
            "index.html",
            output="Prediction completed successfully.",
            error="",
            prediction=result,
        )
    except Exception as ex:
        return render_template(
            "index.html",
            output="",
            error=f"Prediction failed: {ex}",
            prediction=None,
        )
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    print("Starting IDS web interface on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
