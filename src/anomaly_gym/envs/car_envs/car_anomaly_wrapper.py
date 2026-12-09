# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

from anomaly_gym.common.base_anomaly_wrapper import BaseAnomalyWrapper
from anomaly_gym.envs.car_envs.car_lanekeep_env import CARLaneKeepEnv


class CARAnomalyWrapper(BaseAnomalyWrapper):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._env: CARLaneKeepEnv = self.env.unwrapped
        assert isinstance(self._env, CARLaneKeepEnv)

    @property
    def anomaly_types(self):
        return super().anomaly_types + ["brake_fail", "steer_fail", "slippery_road"]

    def reset(self, seed=None, options=None):
        self._env._set_road_conditions("normal")
        return super().reset(seed=seed, options=options)

    def _anomaly_step(self, action):
        if self.step_ctr == self._anomaly_onset:
            if self.anomaly_type == "slippery_road":
                self._env._set_road_conditions("slippery", self.anomaly_param)

        if self.anomaly_type == "brake_fail":
            action[0] = self.anomaly_param * action[0] if action[0] < 0 else action[0]

        if self.anomaly_type == "steer_fail":
            action[1] = self.anomaly_param * action[1]

        return super()._anomaly_step(action)
