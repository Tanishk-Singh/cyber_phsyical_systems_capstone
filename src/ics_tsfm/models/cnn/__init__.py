"""CNN baseline: a PyTorch port of Fung et al.'s ConvNN (see network.py and detector.py),
and its one-sensor version with an optional gap (sensor.py)."""
from ics_tsfm.models.cnn.detector import CNNDetector
from ics_tsfm.models.cnn.network import ConvNet
from ics_tsfm.models.cnn.sensor import SensorCNNDetector

__all__ = ["CNNDetector", "ConvNet", "SensorCNNDetector"]
