"""
model.py
--------
Deep learning model architectures for network intrusion detection.

Three architectures are provided:
  1. LSTMClassifier   – Stacked LSTM with dropout (primary model)
  2. BiLSTMClassifier – Bidirectional LSTM (higher accuracy, more compute)
  3. CNN_LSTM         – Conv1D feature extractor + LSTM (best for long windows)

Mathematical formulation:
  LSTM cell equations (Hochreiter & Schmidhuber, 1997):
    f_t = σ(W_f · [h_{t-1}, x_t] + b_f)   # forget gate
    i_t = σ(W_i · [h_{t-1}, x_t] + b_i)   # input gate
    C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C) # candidate cell state
    C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t       # cell state update
    o_t = σ(W_o · [h_{t-1}, x_t] + b_o)   # output gate
    h_t = o_t ⊙ tanh(C_t)                  # hidden state output

  Final classification:
    ŷ = softmax(W_fc · h_T + b_fc)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────
# 1.  Primary Model – Stacked LSTM
# ──────────────────────────────────────────────
class LSTMClassifier(nn.Module):
    """
    Stacked LSTM network for multiclass network intrusion detection.

    Architecture:
        Input  (batch, seq_len, n_features)
          → LSTM layer 1  (hidden_size, dropout)
          → LSTM layer 2  (hidden_size, dropout)
          → Dropout
          → BatchNorm1d
          → FC  hidden_size → 64
          → ReLU
          → Dropout
          → FC  64 → n_classes
          → (softmax applied by loss / prediction wrapper)
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        lstm_out_dim = hidden_size * self.num_directions

        self.bn = nn.BatchNorm1d(lstm_out_dim)
        self.dropout = nn.Dropout(dropout)

        self.fc1 = nn.Linear(lstm_out_dim, 64)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, features)
        out, _ = self.lstm(x)           # (batch, seq_len, hidden*dirs)
        out = out[:, -1, :]             # take last time-step
        out = self.bn(out)
        out = self.dropout(out)
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        return out                       # raw logits


# ──────────────────────────────────────────────
# 2.  Bidirectional LSTM
# ──────────────────────────────────────────────
class BiLSTMClassifier(LSTMClassifier):
    """Convenience subclass – bidirectional LSTM."""

    def __init__(self, n_features: int, n_classes: int, **kwargs):
        kwargs["bidirectional"] = True
        super().__init__(n_features, n_classes, **kwargs)


# ──────────────────────────────────────────────
# 3.  CNN + LSTM hybrid
# ──────────────────────────────────────────────
class CNN_LSTM(nn.Module):
    """
    Convolutional feature extractor followed by an LSTM classifier.

    Conv1D extracts local temporal patterns; LSTM captures long-range
    dependencies across the compressed feature maps.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        conv_filters: int = 64,
        kernel_size: int = 3,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(n_features, conv_filters, kernel_size, padding=1)
        self.conv2 = nn.Conv1d(conv_filters, conv_filters * 2, kernel_size, padding=1)
        self.pool = nn.MaxPool1d(2)

        self.lstm = nn.LSTM(
            input_size=conv_filters * 2,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.bn = nn.BatchNorm1d(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, features)
        x = x.permute(0, 2, 1)          # → (batch, features, seq_len)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        # only pool if seq_len >= 2
        if x.size(2) >= 2:
            x = self.pool(x)
        x = x.permute(0, 2, 1)          # → (batch, seq_len', filters*2)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.bn(out)
        out = self.dropout(out)
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        return out


# ──────────────────────────────────────────────
# Factory helper
# ──────────────────────────────────────────────
def build_model(
    architecture: str,
    n_features: int,
    n_classes: int,
    **kwargs,
) -> nn.Module:
    """
    Instantiate a model by name.

    Parameters
    ----------
    architecture : str
        One of 'lstm', 'bilstm', 'cnn_lstm'.
    n_features : int
        Number of input features per time-step.
    n_classes : int
        Number of output classes.
    **kwargs
        Forwarded to the model constructor.
    """
    arch = architecture.lower()
    if arch == "lstm":
        return LSTMClassifier(n_features, n_classes, **kwargs)
    elif arch == "bilstm":
        return BiLSTMClassifier(n_features, n_classes, **kwargs)
    elif arch == "cnn_lstm":
        return CNN_LSTM(n_features, n_classes, **kwargs)
    else:
        raise ValueError(f"Unknown architecture: {architecture!r}")


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
