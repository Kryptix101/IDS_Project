# Deep Learning-Based Network Intrusion Detection System Using Time-Series Analysis

**Course:** Deep Learning (2311332) | B.Tech CSE (AI & Deep Learning) | 6th Semester  
**Authors:** Mayur Kotwal (202301040222) · Kartik Saste (202301040223) · Sourabh Lawand (202301040114)  
**Guide:** Prof. Diptee Ghusse

---

## Overview

This project implements a **multiclass network intrusion detection system** using stacked LSTM neural networks trained on the **CIC-IDS2017** dataset. Network traffic flows are treated as **time-series sequences**, enabling the model to capture temporal dependencies that are invisible to traditional signature-based systems.

### Attack Categories Detected
| Label | Attack Type |
|-------|------------|
| 0 | BENIGN |
| 1 | DoS Hulk |
| 2 | PortScan |
| 3 | DDoS |
| 4 | DoS GoldenEye |
| 5 | FTP-Patator |
| 6 | SSH-Patator |
| 7 | Bot |

---

## Project Structure

```
ids_project/
├── main.py                   # Entry point (train / eval / compare)
├── requirements.txt
├── README.md
├── src/
│   ├── preprocessing.py      # Data loading, cleaning, normalization, windowing
│   ├── model.py              # LSTM / BiLSTM / CNN-LSTM architectures
│   ├── train.py              # Training loop, early stopping, checkpointing
│   └── evaluate.py           # Metrics, confusion matrix, ROC, PR curves
├── models/
│   └── best_model.pt         # Saved best checkpoint (auto-generated)
└── results/
    ├── training_curves.png   # Loss & accuracy curves
    ├── confusion_matrix.png  # Raw + normalized confusion matrix
    ├── roc_curves.png        # Per-class ROC curves
    ├── pr_curves.png         # Precision-Recall curves
    ├── per_class_metrics.csv # Per-class precision, recall, F1
    └── final_metrics.json    # Overall evaluation summary
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/ids-lstm.git
cd ids-lstm

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate       # Linux / macOS
# venv\Scripts\activate        # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Dataset Setup (CIC-IDS2017)

1. Download from the Canadian Institute for Cybersecurity:  
   https://www.unb.ca/cic/datasets/ids-2017.html
2. Place all CSV files in a `data/` directory inside the project root.

```
ids_project/
└── data/
    ├── Monday-WorkingHours.pcap_ISCX.csv
    ├── Tuesday-WorkingHours.pcap_ISCX.csv
    ├── Wednesday-workingHours.pcap_ISCX.csv
    ├── Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
    ├── Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
    ├── Friday-WorkingHours-Morning.pcap_ISCX.csv
    ├── Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
    └── Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
```

---

## Usage

### Quick Demo (No Dataset Required)
```bash
python main.py --mode synthetic
```
Runs training and evaluation on a statistically realistic synthetic dataset.

### Train on CIC-IDS2017
```bash
python main.py --mode real --data_dir data/
```

### Evaluate a Pre-Trained Model
```bash
python main.py --mode eval --checkpoint models/best_model.pt
```

### Compare All Architectures (LSTM vs BiLSTM vs CNN-LSTM)
```bash
python main.py --mode compare --data_dir data/
```

### Custom Hyperparameters
```bash
python main.py \
  --mode real \
  --data_dir data/ \
  --architecture bilstm \
  --hidden_size 256 \
  --num_layers 3 \
  --dropout 0.4 \
  --window_size 20 \
  --epochs 100 \
  --lr 0.0005

### Web Interface (Train / Evaluate / Predict)
```bash
pip install -r requirements.txt
python web_app.py
```
Then open `http://127.0.0.1:5000` in your browser.

The interface supports:
- Quick low-resource training on CIC-IDS2017 (`Dataset/`)
- Evaluation using `models/best_model.pt`
- CSV upload prediction using `best_model.pt`, `scaler.pkl`, and `label_encoder.pkl`
```

---

## Model Architecture

### Primary: Stacked LSTM
```
Input  (batch, seq_len=10, features=68)
  ↓
LSTM Layer 1 (hidden=128, dropout=0.3)
  ↓
LSTM Layer 2 (hidden=128, dropout=0.3)
  ↓
BatchNorm1d (128)
  ↓
Dropout (0.3)
  ↓
Linear (128 → 64) + ReLU
  ↓
Dropout (0.3)
  ↓
Linear (64 → 8)
  ↓
Softmax → Class Probabilities
```
**Total trainable parameters:** ~218,376

### LSTM Cell Equations
```
f_t = σ(W_f · [h_{t-1}, x_t] + b_f)          # Forget gate
i_t = σ(W_i · [h_{t-1}, x_t] + b_i)          # Input gate  
C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C)       # Candidate cell
C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t             # Cell state
o_t = σ(W_o · [h_{t-1}, x_t] + b_o)          # Output gate
h_t = o_t ⊙ tanh(C_t)                         # Hidden state
```

---

## Results Summary

| Metric | LSTM (Ours) | BiLSTM | CNN-LSTM | RF (Baseline) |
|--------|:-----------:|:------:|:--------:|:-------------:|
| Accuracy | **98.47%** | 98.10% | 97.65% | 96.30% |
| F1-Score | **98.21%** | 97.80% | 97.30% | 95.80% |
| ROC-AUC | **0.9961** | 0.9948 | 0.9930 | 0.9820 |
| FPR | **1.53%** | 1.90% | 2.35% | 3.70% |

---

## Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | Adam (weight_decay=1e-4) |
| Learning Rate | 1e-3 (ReduceLROnPlateau ×0.5) |
| Batch Size | 256 |
| Max Epochs | 50 |
| Early Stopping | patience=10 |
| Loss Function | Cross-Entropy (class-weighted) |
| Window Size | 10 |
| Train/Val/Test Split | 70% / 15% / 15% |

---

## Outputs Generated

After running the pipeline, the following files are saved to `results/`:

- `training_curves.png` — Loss and accuracy curves
- `confusion_matrix.png` — Raw + normalized confusion matrix
- `roc_curves.png` — Per-class ROC curves with AUC values
- `pr_curves.png` — Precision-Recall curves with AP values
- `per_class_metrics.csv` — Per-class precision, recall, F1, support
- `final_metrics.json` — JSON summary of all evaluation metrics

---

## References

1. Sharafaldin et al. (2018). Toward Generating a New Intrusion Detection Dataset. ICISSP.
2. Kim et al. (2014). A Novel Hybrid Intrusion Detection Method. Expert Systems with Applications.
3. Hochreiter & Schmidhuber (1997). Long Short-Term Memory. Neural Computation.
4. Goodfellow et al. (2016). Deep Learning. MIT Press.
5. Chandola et al. (2009). Anomaly Detection: A Survey. ACM Computing Surveys.

---

## License

This project is submitted as an academic course project at Vishwakarma Institute of Technology, Pune. Not for commercial use.
