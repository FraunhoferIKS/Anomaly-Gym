# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from rlad.algos.detectors import TorchModelDetector
from rlad.algos.models.dynamics_models import LstmDynamicsModel, MlpDynamicsModel, Pedm
from rlad.algos.trainers.torch_trainer import TorchTrainer
from rldata.data_modules import RLDataModule
from rldata.data_types import RLBatch


class MlpDmDetector(TorchModelDetector):
    model_class = MlpDynamicsModel

    def _predict_scores(self, batch: RLBatch) -> np.ndarray:
        self.model.eval()
        preds = self.model.predict_step(batch)
        targets = batch.next_observations
        scores = torch.mean((preds - targets) ** 2, dim=-1).cpu().numpy()
        return scores


class LstmDmDetector(MlpDmDetector):
    model_class = LstmDynamicsModel


class PedmDetector(TorchModelDetector):
    model_class = Pedm

    def fit(self, data_module: RLDataModule, trainer_cfg: dict) -> None:
        trainer = TorchTrainer(**trainer_cfg)

        train_set = data_module.get_dataset("train")
        val_set = data_module.get_dataset("val")
        train_loader = EnsembleDataLoader(
            train_set, ens_size=5, batch_size=data_module._batch_size, collate_fn=data_module.get_collate_fn("cuda")
        )
        val_loader = EnsembleDataLoader(
            val_set, ens_size=5, batch_size=data_module._batch_size, collate_fn=data_module.get_collate_fn("cuda")
        )

        trainer.fit(model=self.model, train_loader=train_loader, val_loader=val_loader)

    def _predict_scores(self, batch: RLBatch) -> np.ndarray:
        self.model.eval()
        preds = self.model.predict_step(batch)
        targets = batch.next_observations
        scores = self._score_fn(preds, targets)
        return scores

    def _score_fn(self, predictions, targets):
        assert predictions.shape == (self.model.n_samples, self.model.ens_size, *targets.shape)
        err = torch.mean((predictions.flatten(0, 1) - targets) ** 2, dim=-1).cpu().numpy()  # -> (N*E,B,T)
        aggregate = err.min(0)
        return aggregate


class EnsembleDataLoader:
    def __init__(self, dataset: Dataset, ens_size: int, collate_fn: Callable | None = None, **loader_kwargs):
        self.loaders = []
        for e in range(ens_size):
            bootstrap_indices = torch.randint(0, len(dataset), (len(dataset),))
            subset = Subset(dataset, bootstrap_indices)
            self.loaders.append(DataLoader(subset, collate_fn=collate_fn, **loader_kwargs))

    def __len__(self):
        return len(self.loaders[0])

    def __iter__(self):
        self.iters = [iter(dl) for dl in self.loaders]
        return self

    def __next__(self):
        return [next(it) for it in self.iters]
