"""One CNN per sensor, optionally with the sensor's own recent past hidden (Afjal's input-versus-architecture test).

The original CNN (detector.py) reads every column over the `history` rows
before row i and predicts the whole of row i, so each sensor's prediction
leans on that sensor's own last second, and a held spoof is copied forward
like a forecaster copies it. The cross-sensor detector W2 avoids this with
a gap: it never sees the judged sensor's last 29 seconds. Does the same gap
help a deep model? A gap belongs to one sensor ("hide LIT301's last 30 s"
only makes sense while predicting LIT301), so this detector predicts ONE
sensor, and the comparison is built in steps that each change one thing:

    original CNN       every column in, every column out (detector.py)
    min_age = 1        the same network, one sensor out, nothing hidden
    min_age = 30       the same, with the sensor's own values in the last 29
                       rows of the window hidden: its newest visible value is
                       30 rows old, as W2's own lag 30

Everything else is the original's: network, window (rows [i - history, i),
nothing at row i itself), training rules and early stopping. The hidden
values are set to 0, the sensor's training mean after scaling; the network
learns that those positions carry nothing.

Worked example, history 6, min_age 3, target column 1, row i = 10: the
window is rows 4-9 of every column; column 1's rows 8 and 9 are set to 0,
so the newest value of column 1 the network sees is row 7, 3 rows old.

now=True gives the network W2's view of time instead: the window runs to
row i itself, rows [i - history, i] (history + 1 rows), so the other
columns' values at the judged second are seen, like W2's lag 0. The target's
own row i is what is predicted, so it is always hidden: with now=True the
target's last min_age rows are hidden and its newest visible value is still
min_age rows old. W2's window is history 60, min_age 30, now=True: the other
columns over the last 60 s and at the judged second, the sensor's own values
30 to 60 s old (W2 reads them every 10 s, the network every second).

Worked example, history 6, min_age 3, target column 1, row i = 10, now=True:
the window is rows 4-10 of every column; column 1's rows 8, 9 and 10 are set
to 0, so its newest visible value is row 7, 3 rows old, while the other
columns' row 10 is seen.
"""
import numpy as np
import torch

from ics_tsfm.models.cnn.detector import CNNDetector
from ics_tsfm.models.cnn.network import ConvNet


class SensorCNNDetector(CNNDetector):
    """Usage:

        det = SensorCNNDetector(target=6, min_age=30, seed=0)
        train, val = split.anchors(det.history)
        det.fit(split.normal, train, val)
        errors = det.signed_errors(split.test, rows)   # actual - prediction, one per row
    """

    def __init__(self, target: int, min_age: int = 1, now: bool = False, **kwargs):
        super().__init__(**kwargs)
        if not 1 <= min_age <= self.history:
            raise ValueError(f"min_age must be between 1 and the history ({self.history}), got {min_age}")
        self.target, self.min_age, self.now = target, min_age, bool(now)

    def _build(self, n_columns: int) -> ConvNet:
        """A fresh network: reads every column over the window, predicts the one sensor."""
        return ConvNet(n_columns, self.history + self.now, self.layers, self.filters, self.kernel, n_outputs=1)

    def _gather(self, x_dev: torch.Tensor, anchors: torch.Tensor):
        """Windows rows [i - history, i), or [i - history, i] with now, with the
        target's values younger than min_age rows hidden, and the target's
        value at row i, (batch, 1)."""
        offsets = torch.arange(-self.history, int(self.now), device=self.device)
        windows = x_dev[anchors[:, None] + offsets]   # advanced indexing: a new tensor
        hidden = self.min_age - 1 + self.now          # with now, row i itself too
        if hidden:
            windows[:, -hidden:, self.target] = 0.0
        return windows, x_dev[anchors, self.target:self.target + 1]

    @torch.no_grad()
    def signed_errors(self, x: np.ndarray, anchors: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        """actual - prediction for each anchor, in the order given."""
        self.model_.eval()
        x_dev = self._to_device(x)
        a_dev = torch.as_tensor(np.asarray(anchors), device=self.device)
        out = np.empty(len(anchors))
        for start in range(0, len(anchors), batch_size):
            windows, targets = self._gather(x_dev, a_dev[start:start + batch_size])
            out[start:start + len(windows)] = (targets - self.model_(windows))[:, 0].cpu().numpy()
        return out

    def sensor_errors(self, x: np.ndarray, anchors: np.ndarray) -> np.ndarray:
        raise NotImplementedError("one sensor: use signed_errors")

    def config(self) -> dict:
        return {**super().config(), "target": self.target, "min_age": self.min_age, "now": self.now}
