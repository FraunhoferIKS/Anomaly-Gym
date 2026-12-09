# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rlad.algos.models.base_module import BaseModule
from rlad.algos.models.core_models import Lstm, Mlp, ProbMlp
from rldata.data_types import RLBatch


class MlpDynamicsModel(BaseModule):
    net_cls = Mlp

    def __init__(self, net_cfg: dict | None = None, **kwargs):
        super().__init__(**kwargs)
        self._init_net(net_cfg)

    def _init_net(self, net_cfg: dict | None = None):
        assert len(self.observation_shape) == len(self.action_shape) == 1
        input_dim = self.observation_shape[0] + self.action_shape[0]
        output_dim = self.observation_shape[0]
        self.net = self.net_cls(input_dim, output_dim, **(net_cfg or {}))

    def _forward(self, batch: RLBatch):
        assert batch.observations.shape[-1:] == self.observation_shape
        assert batch.actions.shape[-1:] == self.action_shape
        return self.net(self._process_input(batch))

    def _compute_loss(self, pred: torch.Tensor, target: torch.Tensor):
        return F.mse_loss(pred, target)

    def _process_input(self, batch: RLBatch):
        return torch.cat((batch.observations, batch.actions), dim=-1)

    def _process_predictions(self, batch: RLBatch, pred: torch.Tensor):
        return batch.observations + pred

    def _compute_target(self, batch: RLBatch):
        return batch.next_observations - batch.observations

    def training_step(self, batch: RLBatch):
        pred = self._forward(batch)
        target = self._compute_target(batch)
        loss = self._compute_loss(pred, target)
        return loss

    def validation_step(self, batch: RLBatch):
        loss = self.training_step(batch)
        return loss

    @torch.no_grad()
    def predict_step(self, batch: RLBatch):
        pred = self._forward(batch)
        output = self._process_predictions(batch, pred)
        assert output.shape == batch.observations.shape
        return output


class LstmDynamicsModel(MlpDynamicsModel):
    net_cls = Lstm


class GaussianNLLLoss(nn.Module):
    def __init__(self):
        """
        Compute the Negative Log-Likelihood (NLL) loss for a Gaussian distribution.
        NLL(x, μ, var) = 0.5 * [ log(var) + ((x - μ)^2 / var) + log(2π) ]

        where:
        - x: target
        - μ: Predicted mean
        - logvar: Predicted log variance (logvar = log(σ^2))

        """
        super().__init__()

    def forward(self, mean: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        inv_var = torch.exp(-log_var)
        nll_loss = 0.5 * log_var + 0.5 * ((target - mean) ** 2) * inv_var
        return nll_loss


def variance_penalty(log_var: torch.Tensor) -> torch.Tensor:
    # Penalize high variance (or log variance) predictions
    return log_var**2


def kl_divergence(mean: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    # Calculate KL divergence between predicted distribution and standard normal prior
    kl_loss = -0.5 * (1 + log_var - mean.pow(2) - torch.exp(log_var))
    return kl_loss


class Pedm(BaseModule):
    base_model_cls = ProbMlp

    def __init__(
        self,
        ens_size=5,
        n_samples=1_000,
        lambda_var=1e-4,
        lambda_kl=0.0,
        lambda_regu=0.001,
        net_cfg: dict | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.ens_size = ens_size
        self.n_samples = n_samples
        self.lambda_var = lambda_var
        self.lambda_kl = lambda_kl
        self.lambda_regu = lambda_regu
        self.loss_fn = GaussianNLLLoss()
        self._init_net(net_cfg)

    def _init_net(self, net_cfg: dict | None = None):
        assert len(self.observation_shape) == len(self.action_shape) == 1
        input_dim = self.observation_shape[0] + self.action_shape[0]
        output_dim = self.observation_shape[0]
        self.ensemble = nn.ModuleList(
            [self.base_model_cls(input_dim, output_dim, **net_cfg or {}) for _ in range(self.ens_size)]
        )

    def _process_input(self, batch: RLBatch) -> torch.Tensor:
        assert batch.observations.ndim == batch.actions.ndim == 3
        assert batch.observations.shape[-1:] == self.observation_shape
        assert batch.actions.shape[-1:] == self.action_shape
        return torch.cat((batch.observations, batch.actions), dim=-1)

    def _process_predictions(self, batch: RLBatch, pred: torch.Tensor) -> torch.Tensor:
        return batch.observations + pred

    def _compute_target(self, batch: RLBatch) -> torch.Tensor:
        return batch.next_observations - batch.observations

    def _ens_forward(self, batch: list[RLBatch]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        preds = []
        for i, m in enumerate(self.ensemble):
            x = self._process_input(batch[i])
            p = m(x)
            preds.append(p)

        pred_mean = [p for p, _ in preds]  # -> (E, B, T, D)
        pred_logvar = [l for _, l in preds]  # -> (E, B, T, D)
        return pred_mean, pred_logvar

    def _compute_targets(self, ens_batch: list[RLBatch]):
        return [self._compute_target(batch) for batch in ens_batch]

    def training_step(self, ens_batch: list[RLBatch]) -> torch.Tensor:  # type: ignore[override]
        pred_mean, pred_logvar = self._ens_forward(ens_batch)
        targets = self._compute_targets(ens_batch)
        loss = self._compute_loss(pred_mean, pred_logvar, targets)
        return loss

    def validation_step(self, ens_batch: list[RLBatch]) -> torch.Tensor:  # type: ignore[override]
        loss = self.training_step(ens_batch)
        return loss

    def _compute_loss(
        self, pred_mean: list[torch.Tensor], pred_logvar: list[torch.Tensor], targets: list[torch.Tensor]
    ) -> torch.Tensor:
        total_loss = 0.0
        for i, m in enumerate(self.ensemble):
            nll_loss = self.loss_fn(pred_mean[i], pred_logvar[i], targets[i]).mean()
            var_loss = variance_penalty(pred_logvar[i]).mean() * self.lambda_var
            kl_loss = kl_divergence(pred_mean[i], pred_logvar[i]).sum() * self.lambda_kl
            regu_loss = self.lambda_regu * (m.max_logvar.sum() - m.min_logvar.sum())

            total_loss += nll_loss + var_loss + kl_loss + regu_loss
        total_loss /= self.ens_size
        return total_loss

    def _draw_samples(self, pred_mean, pred_logvar) -> torch.Tensor:
        std = pred_logvar.exp().sqrt()
        eps = torch.randn((self.n_samples, *std.shape), device=std.device, dtype=std.dtype)
        samples = pred_mean.unsqueeze(0) + std.unsqueeze(0) * eps
        return samples

    @torch.no_grad()
    def predict_step(self, batch: RLBatch) -> torch.Tensor:
        ens_batch = [batch] * self.ens_size
        pred_mean, pred_logvar = self._ens_forward(ens_batch)
        samples = self._draw_samples(torch.stack(pred_mean), torch.stack(pred_logvar))
        output = self._process_predictions(batch, samples)  # -> (n_samples, ens_size, batch_size, seq_len, obs_dim)
        return output
