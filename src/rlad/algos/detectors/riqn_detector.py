# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

import numpy as np
import torch

from rlad.algos.detectors.base_detector import BaseDetector
from rlad.algos.models.riqn import RIQN_Predictor
from rldata.data_modules import RLDataModule
from rldata.data_types import RLBatch


class RiqnDetector(BaseDetector):
    def __init__(self, model_cfg=None, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.model = RIQN_Predictor(input_features=self.observation_shape[0], **model_cfg or {})

    def _predict_scores(self, batch: RLBatch) -> np.ndarray:
        X = torch.cat([batch.observations, batch.next_observations[:, -1:, :]], dim=1)
        scores = []
        for i in range(batch.observations.shape[0]):
            episode_obs = X[i]
            s = self.model.predict_episode(episode_obs)
            scores.append(s)
        scores = np.stack(scores, axis=0)
        return scores

    def fit(self, data_module: RLDataModule, trainer_cfg: dict):
        train_loader = data_module.get_dataloader(split_name="train", shuffle=True, device="cpu")
        X = torch.nn.utils.rnn.pad_sequence([b.observations.flatten(0, 1) for b in train_loader], batch_first=True)
        self.model.fit(train_ep_obs=X.numpy(), **trainer_cfg)
