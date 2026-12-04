"""Point-wise autoencoder detector: compress each row, rebuild it, score the leftover.

How it detects anomalies
------------------------
A dense network squeezes a row of the plant (36 readings) through a narrow
bottleneck and rebuilds it. Trained only on normal rows, it can rebuild only
what normal rows have in common, so a row that breaks a learned relationship
rebuilds badly. Score = squared rebuild error averaged over the columns, as
in Fung et al. It is the nonlinear cousin of plain PCA: one row at a time, no
history.

Two published configurations (choose with `layers` / `hidden`):
  - Fung et al.'s (the AEED of Taormina & Galelli 2018, their SWaT/BATADAL
    reference): `layers` hidden layers in the encoder whose sizes shrink
    linearly from the input size to input / `cf` (5 and 2: 36 -> 32, 28, 25,
    21, 18), mirrored in the decoder; ReLU, linear output layer, no batch norm
    or dropout.
  - TSB-AD's tuned AutoEncoder (Liu & Paparrizos 2024; on SWaT it beat PCA,
    0.58 vs 0.45 VUS-PR): `hidden` = (128, 64), batch norm, dropout 0.2,
    weight decay 1e-5. Two of its choices are NOT copied: it min-max scales
    every row across its own features (mixing different sensors' scales;
    our rows are already standardised per column), and it trains with batch
    32 for a fixed 100 epochs (too slow on 386,000 rows); here it trains like
    every other network in this project.

Training is the CNN's (Fung et al.: Adam, learning rate 1e-3, Keras' epsilon,
batch 512, up to 100 epochs, mean squared error, stop when validation loss
has not improved for 3 epochs and keep the best weights), on the same
leak-free training and validation rows (history 0).
"""
import copy
import time

import numpy as np
import torch
from torch import nn


def fung_layer_sizes(n_inputs: int, layers: int, cf: float) -> list[int]:
    """Encoder sizes of Fung et al.'s autoencoder: np.linspace(nI, nI / cf,
    layers + 1).astype(int) without the input. 36, 5, 2 -> [32, 28, 25, 21, 18]."""
    return [int(s) for s in np.linspace(n_inputs, n_inputs / cf, layers + 1).astype(int)[1:]]


class DenseAutoencoder(nn.Module):
    """encoder sizes `hidden`, decoder the mirror image, linear output layer."""

    def __init__(self, n_inputs: int, hidden: list[int], batch_norm: bool = False, dropout: float = 0.0):
        super().__init__()
        sizes = [n_inputs, *hidden, *hidden[-2::-1], n_inputs]
        blocks = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            blocks.append(nn.Linear(a, b))
            if i < len(sizes) - 2:                 # every layer but the output
                if batch_norm:
                    blocks.append(nn.BatchNorm1d(b))
                blocks.append(nn.ReLU())
                if dropout:
                    blocks.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*blocks)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)    # Keras' glorot_uniform, as Fung's code
                nn.init.zeros_(m.bias)

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        return self.net(rows)


class AutoencoderDetector:
    """Usage:

        det = AutoencoderDetector(seed=0)                       # Fung et al.'s
        det = AutoencoderDetector(hidden=(128, 64), batch_norm=True, dropout=0.2,
                                  weight_decay=1e-5, seed=0)     # TSB-AD's
        train, val = split.anchors(det.history)
        det.fit(split.normal, train, val)
        test_scores = det.score_series(split.test, split.test_rows([det.history]))
    """
    history = 0

    def __init__(self, layers: int = 5, cf: float = 2.0, hidden=None, batch_norm: bool = False,
                 dropout: float = 0.0, weight_decay: float = 0.0, lr: float = 1e-3, batch_size: int = 512,
                 max_epochs: int = 100, patience: int = 3, seed: int = 0, device: str | None = None,
                 verbose: bool = True):
        self.layers, self.cf = layers, cf
        self.hidden = list(hidden) if hidden is not None else None
        self.batch_norm, self.dropout, self.weight_decay = batch_norm, dropout, weight_decay
        self.lr, self.batch_size = lr, batch_size
        self.max_epochs, self.patience = max_epochs, patience
        self.seed = seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.verbose = verbose

    def _build(self, n_inputs: int) -> DenseAutoencoder:
        hidden = self.hidden or fung_layer_sizes(n_inputs, self.layers, self.cf)
        return DenseAutoencoder(n_inputs, hidden, self.batch_norm, self.dropout).to(self.device)

    @torch.no_grad()
    def _errors(self, x_dev: torch.Tensor, anchors, batch_size: int = 65536,
                per_column: bool = False) -> np.ndarray:
        """Squared rebuild error per anchor, averaged over columns (or one per column)."""
        self.model_.eval()
        a_dev = torch.as_tensor(np.asarray(anchors), device=self.device)
        out = np.empty((len(anchors), x_dev.shape[1]) if per_column else len(anchors))
        for start in range(0, len(anchors), batch_size):
            rows = x_dev[a_dev[start:start + batch_size]]
            err = (self.model_(rows) - rows) ** 2
            out[start:start + len(err)] = (err if per_column else err.mean(dim=1)).cpu().numpy()
        return out

    def fit(self, x: np.ndarray, train_anchors: np.ndarray, val_anchors: np.ndarray) -> "AutoencoderDetector":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.model_ = self._build(x.shape[1])
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, eps=1e-7, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()
        x_dev = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        best_loss, best_state, waited = np.inf, None, 0
        self.history_ = []
        for epoch in range(1, self.max_epochs + 1):
            t0 = time.time()
            self.model_.train()
            order = torch.as_tensor(rng.permutation(np.asarray(train_anchors)), device=self.device)
            total, n = 0.0, 0
            for start in range(0, len(order), self.batch_size):
                rows = x_dev[order[start:start + self.batch_size]]
                if len(rows) < 2 and self.batch_norm:      # batch norm cannot train on one row
                    continue
                loss = loss_fn(self.model_(rows), rows)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(rows)
                n += len(rows)
            val_loss = float(self._errors(x_dev, val_anchors).mean())
            self.history_.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss,
                                  "seconds": time.time() - t0})
            if self.verbose:
                print(f"    epoch {epoch:3d}  train {total / n:.5f}  val {val_loss:.5f}  ({time.time() - t0:.1f} s)")
            if val_loss < best_loss:
                best_loss, best_state, waited = val_loss, copy.deepcopy(self.model_.state_dict()), 0
                self.best_epoch_ = epoch
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.model_.load_state_dict(best_state)
        return self

    def score(self, x: np.ndarray, anchors: np.ndarray) -> np.ndarray:
        return self._errors(torch.as_tensor(x, dtype=torch.float32, device=self.device), anchors)

    def score_series(self, x: np.ndarray, anchors: np.ndarray) -> np.ndarray:
        """One score per row of `x`: the score at each anchor, NaN elsewhere."""
        series = np.full(len(x), np.nan)
        series[anchors] = self.score(x, anchors)
        return series

    def sensor_errors(self, x: np.ndarray, anchors: np.ndarray) -> np.ndarray:
        """(len(anchors), n_columns); their mean over the columns is score()."""
        return self._errors(torch.as_tensor(x, dtype=torch.float32, device=self.device), anchors, per_column=True)

    def save(self, path) -> None:
        torch.save({"state_dict": self.model_.state_dict(), "config": self.config(),
                    "history": self.history_, "best_epoch": self.best_epoch_}, path)

    @classmethod
    def load(cls, path, n_columns: int, device: str | None = None) -> "AutoencoderDetector":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        det = cls(**ckpt["config"], device=device, verbose=False)
        det.model_ = det._build(n_columns)
        det.model_.load_state_dict(ckpt["state_dict"])
        det.history_, det.best_epoch_ = ckpt["history"], ckpt["best_epoch"]
        return det

    def config(self) -> dict:
        return {"layers": self.layers, "cf": self.cf, "hidden": self.hidden, "batch_norm": self.batch_norm,
                "dropout": self.dropout, "weight_decay": self.weight_decay, "lr": self.lr,
                "batch_size": self.batch_size, "max_epochs": self.max_epochs, "patience": self.patience,
                "seed": self.seed}
