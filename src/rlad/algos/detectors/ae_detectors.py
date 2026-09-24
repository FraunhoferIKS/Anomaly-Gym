import numpy as np
import torch

from rlad.algos.detectors.base_detector import TorchModelDetector
from rlad.algos.models.autoencoders import PredAutoEncoder, RecAutoEncoder
from rldata.data_types import RLBatch


class RecAeDetector(TorchModelDetector):
    model_class = RecAutoEncoder

    def _predict_scores(self, batch: RLBatch):
        pred = self.model.predict_step(batch)
        targets = batch.observations
        scores = self._score_fn(pred, targets)
        return scores

    def _score_fn(self, predictions: torch.Tensor, targets: torch.Tensor) -> np.ndarray:
        assert predictions.shape == targets.shape
        return torch.mean((predictions - targets) ** 2, dim=(2, 3, 4)).cpu().numpy()


class PredAEDetector(RecAeDetector):
    model_class = PredAutoEncoder

    def _predict_scores(self, batch: RLBatch):
        pred = self.model.predict_step(batch)
        targets = batch.next_observations
        scores = self._score_fn(pred, targets)
        return scores
