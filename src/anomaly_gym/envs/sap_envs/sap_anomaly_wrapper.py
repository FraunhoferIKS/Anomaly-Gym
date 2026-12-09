# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

import numpy as np

from anomaly_gym.common.base_anomaly_wrapper import BaseAnomalyWrapper
from anomaly_gym.envs.sap_envs.core.object_callbacks import MoveRandom
from anomaly_gym.envs.sap_envs.sap_base_env import SAPBaseEnv


class SAPAnomalyWrapper(BaseAnomalyWrapper):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._env: SAPBaseEnv = self.env.unwrapped
        self.world = self._env.world
        self.init_mass = self.world.agent.initial_mass

    @property
    def anomaly_types(self):
        return super().anomaly_types + ["force_agent", "moving_objects", "mass_agent"]

    def _apply_anomaly_params(self):
        super()._apply_anomaly_params()
        if self.anomaly_type == "force_agent":
            p_force = np.zeros((len(self.world.entities), self.world.dim_p))
            p_force[0] = self.anomaly_param  # 1.0
            self.world._external_force_vector = p_force

        elif self.anomaly_type == "force_objects":
            p_force = np.zeros((len(self.world.entities), self.world.dim_p))
            p_force[1:-1] = self.anomaly_param  # 0.5
            self.world._external_force_vector = p_force

        elif self.anomaly_type == "moving_objects":
            for obj in self.world.objects:
                obj.action_callback = MoveRandom(scale=self.anomaly_param)  # 1.0

        elif self.anomaly_type == "mass_agent":
            self.world.agent.initial_mass *= self.anomaly_param

    def _reset_parameters(self):
        super()._reset_parameters()
        self.world.agent.initial_mass = self.init_mass
