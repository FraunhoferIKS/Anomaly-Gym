# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

from abc import abstractmethod

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM

from rlad.algos.detectors.base_detector import BaseDetector
from rldata.data_modules import RLDataModule
from rldata.data_types import RLBatch


class SkLearnDetector(BaseDetector):
    model_class: type

    def __init__(self, model_cfg: dict | None = None, **kwargs):
        super().__init__(**kwargs)
        self.model = self.model_class(**model_cfg or {})
        self._model_cfg = model_cfg

    def _predict_scores(self, batch: RLBatch) -> np.ndarray:
        assert batch.observations.ndim == 3, "Batch observations should be of shape (B, T, D)"
        B, T = batch.observations.shape[:2]
        x = batch.observations.reshape(B * T, -1).numpy()
        s = self._score_fn(x)
        scores = s.reshape(B, T)
        return scores

    @abstractmethod
    def _score_fn(self, x: np.ndarray) -> np.ndarray:
        pass

    def fit(self, data_module: RLDataModule, trainer_cfg=None) -> None:
        train_loader = data_module.get_dataloader("train", batch_size=64, device="cpu")
        x = torch.cat([x.observations.flatten(0, 1) for x in train_loader]).numpy()
        assert x.ndim == 2, f"{self.__class__.__name__} only supports vector observations."
        assert x.shape[1:] == data_module.observation_shape
        self.model.fit(x)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self._model_cfg})"


class OCSVMDetector(SkLearnDetector):
    model_class = OneClassSVM

    def _score_fn(self, x: np.ndarray) -> np.ndarray:
        s = self.model.decision_function(x)
        return -s


class IsoforestDetector(SkLearnDetector):
    model_class = IsolationForest

    def _score_fn(self, x: np.ndarray) -> np.ndarray:
        d = self.model.decision_function(x)
        return -d


class KnnDetector(SkLearnDetector):
    model_class = NearestNeighbors

    def __init__(self, model_cfg: dict | None = None, aggregation="none", **kwargs):
        super().__init__(model_cfg=model_cfg, **kwargs)
        self.aggregation = aggregation

    def _score_fn(self, x: np.ndarray) -> np.ndarray:
        dist, _ = self.model.kneighbors(x, return_distance=True)
        aggr = self._aggregate(dist)
        return aggr

    def _aggregate(self, dists: np.ndarray):
        k = self.model.n_neighbors
        if self.aggregation == "none":
            return dists[:, k - 1 : k]
        elif self.aggregation == "mean":
            return dists.mean(-1, keepdims=True)
        elif self.aggregation == "max":
            return dists.max(-1, keepdims=True)
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation}")
