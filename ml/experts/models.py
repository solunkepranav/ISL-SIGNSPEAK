from __future__ import annotations

import numpy as np
import torch
from torch import nn


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device when available and requested, otherwise CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class StaticMLPNet(nn.Module):
    """Lightweight MLP for static 63-dim MediaPipe landmarks (Router, Alphabet, Numbers)."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TemporalLSTMNet(nn.Module):
    """Bidirectional LSTM sequence classifier for dynamic ISL words and phrases."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 96,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_dim)
        out, _ = self.lstm(x)
        pooled = out.mean(dim=1)
        return self.head(pooled)


class TorchClassifierAdapter:
    """Sklearn-compatible inference wrapper (classes_ + predict_proba) backed by a CUDA PyTorch model."""

    def __init__(
        self,
        model: nn.Module,
        classes: tuple[str, ...] | list[str],
        device: str | torch.device | None = None,
    ) -> None:
        self.device = (
            torch.device(device)
            if device is not None
            else get_device(prefer_cuda=True)
        )
        self.model = model.to(self.device)
        self.model.eval()
        self.classes_ = np.array(list(classes))

    @torch.inference_mode()
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        tensor = torch.from_numpy(arr).to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=-1)
        return probs.detach().cpu().numpy().astype(np.float64)

    def to(self, device: str | torch.device) -> TorchClassifierAdapter:
        self.device = torch.device(device)
        self.model = self.model.to(self.device)
        self.model.eval()
        return self


class NumpyMLPAdapter:
    """Thread-safe, joblib-portable NumPy inference adapter exported from a CUDA-trained StaticMLPNet."""

    def __init__(self, net: StaticMLPNet, classes: tuple[str, ...] | list[str]) -> None:
        self.classes_ = np.array(list(classes))
        first_linear = next(m for m in net.net if isinstance(m, nn.Linear))
        self.n_features_in_ = int(first_linear.in_features)
        self._layers: list[tuple[str, dict[str, np.ndarray]]] = []
        net_cpu = net.cpu().eval()
        for mod in net_cpu.net:
            if isinstance(mod, nn.Linear):
                self._layers.append(
                    (
                        "linear",
                        {
                            "w": mod.weight.detach().numpy().T.copy(),
                            "b": mod.bias.detach().numpy().copy(),
                        },
                    )
                )
            elif isinstance(mod, nn.BatchNorm1d):
                mean = mod.running_mean.detach().numpy()
                var = mod.running_var.detach().numpy()
                gamma = mod.weight.detach().numpy()
                beta = mod.bias.detach().numpy()
                scale = gamma / np.sqrt(var + mod.eps)
                self._layers.append(
                    ("bn", {"scale": scale.copy(), "shift": (beta - mean * scale).copy()})
                )
            elif isinstance(mod, nn.GELU):
                self._layers.append(("gelu", {}))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, dtype=np.float32)
        inv_sqrt2 = np.float32(1.0 / np.sqrt(2.0))
        for kind, params in self._layers:
            if kind == "linear":
                h = h @ params["w"] + params["b"]
            elif kind == "bn":
                h = h * params["scale"] + params["shift"]
            elif kind == "gelu":
                # Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
                from scipy.special import erf  # local import keeps startup clean

                h = 0.5 * h * (1.0 + erf(h * inv_sqrt2))
        logits = h.astype(np.float64)
        logits -= np.max(logits, axis=-1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
