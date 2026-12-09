# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch

from rlad.algos.models.dynamics_models import BaseModule
from rlad.algos.trainers.torch_trainer import TorchTrainer
from rldata.data_modules import RLDataModule
from rldata.data_types import RLBatch

logger = logging.getLogger(__name__)


class BaseDetector(ABC):
    def __init__(self, observation_shape: tuple[int, ...], action_shape: tuple[int, ...], device: str = "cpu"):
        self.observation_shape = observation_shape
        self.action_shape = action_shape
        requested_device = torch.device(device)
        if requested_device.type == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA is unavailable; falling back to CPU.")
            device = "cpu"
        self.device = device

    @abstractmethod
    def fit(self, data_module: RLDataModule, trainer_cfg: dict) -> None: ...

    @abstractmethod
    def _predict_scores(self, batch: RLBatch) -> np.ndarray: ...

    def predict_scores(self, batch: RLBatch) -> np.ndarray:
        scores = self._predict_scores(batch)
        assert scores.shape == batch.labels.shape
        return scores

    def post_train(self, data_module: RLDataModule) -> None:
        pass

    def save_model(self, path: str | Path) -> None:
        pass

    def load_model(self, path: str | Path) -> None:
        pass


class TorchModelDetector(BaseDetector):
    model_class: type[BaseModule]

    def __init__(
        self,
        observation_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        model_cfg: dict | None = None,
        device: str = "cuda",
    ):
        super().__init__(observation_shape=observation_shape, action_shape=action_shape, device=device)
        self.model = self.model_class(
            observation_shape=observation_shape, action_shape=action_shape, **(model_cfg or {})
        )
        self.model.to(self.device)

    def fit(self, data_module: RLDataModule, trainer_cfg: dict) -> None:
        cb_list = []

        trainer = TorchTrainer(**trainer_cfg)
        trainer.fit(
            model=self.model,
            train_loader=data_module.get_dataloader("train", device=self.device, shuffle=True),
            val_loader=data_module.get_dataloader("val", device=self.device),
        )

    def save_model(self, path: str | Path) -> None:
        torch.save(self.model.state_dict(), path)

    def predict_scores(self, batch: RLBatch) -> np.ndarray:
        self.model.to(self.device)
        self.model.eval()
        return super().predict_scores(batch)

    def load_model(self, path: str | Path) -> None:
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    def __repr__(self) -> str:
        class_name = self.__class__.__name__
        model_repr = self.model.__repr__().replace("\n", "\n  ")
        return f"{class_name}(\n (model): {model_repr} \n)"
