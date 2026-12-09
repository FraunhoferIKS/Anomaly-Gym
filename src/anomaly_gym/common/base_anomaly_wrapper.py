# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

from collections import deque
from pathlib import Path

import gymnasium
import numpy as np
import yaml
from gymnasium.core import Env, Wrapper

from anomaly_gym.common.metrics import EXPERT_EP_LENGTHS


def quantize(arr: np.ndarray, step: float) -> np.ndarray:
    if step <= 1e-8:
        return arr
    return np.round(arr / step) * step


def temporal_noise(arr, prev_noise, phi=0.95, sigma=0.1):
    eps = np.random.normal(0, sigma, size=arr.shape)
    if prev_noise is None:
        return eps  # no history at t=0
    return phi * prev_noise + eps


class BaseAnomalyWrapper(Wrapper):
    def __init__(
        self,
        env: Env,
        anomaly_type=None,
        anomaly_param: float | None = None,
        anomaly_strength: str | None = None,
        anomaly_onset: str = "random",
        **kwargs,
    ):
        super().__init__(env=env, **kwargs)
        assert anomaly_onset in ("start", "random"), f"Invalid anomaly onset: {anomaly_onset}"
        if anomaly_type is not None:
            assert anomaly_type in self.anomaly_types, f"Invalid anomaly type: {anomaly_type}"
            assert (anomaly_param is None) ^ (anomaly_strength is None), (
                f"Either anomaly_param or anomaly_strength must be provided (but not both). "
                f"Got: anomaly_param={anomaly_param}, anomaly_strength={anomaly_strength}"
            )
            if anomaly_strength is not None:
                anomaly_param = self._get_anomaly_param(anomaly_type, anomaly_strength)
            else:
                assert isinstance(anomaly_param, float), "anomaly_param must be a float"
        else:
            assert anomaly_param is None, "anomaly_param must be None if anomaly_type is None"
            assert anomaly_strength is None, "anomaly_strength must be None if anomaly_type is None"

        self.anomaly_type = anomaly_type
        self.anomaly_param = anomaly_param
        self.anomaly_onset = anomaly_onset
        self.anomaly_strength = anomaly_strength

    def _get_anomaly_param(self, anomaly_type, anomaly_strength) -> float:
        anomaly_params_path = Path(__file__).parents[1] / f"anomaly_parameters/{self.base_env_id}.yaml"
        with open(anomaly_params_path) as file:
            anomaly_params = yaml.safe_load(file)

        if anomaly_type not in anomaly_params:
            raise ValueError(f"Anomaly type {anomaly_type} not found")
        if anomaly_strength not in anomaly_params[anomaly_type]:
            raise ValueError(f"Anomaly strength {anomaly_strength} not found for type {anomaly_type}")
        if anomaly_params[anomaly_type][anomaly_strength] == "n/a":
            raise ValueError(f"Anomaly strength {anomaly_strength} is not applicable for type {anomaly_type}")

        return anomaly_params[anomaly_type][anomaly_strength]["param"]

    @property
    def anomaly_types(self):
        return [
            "action_offset",
            "action_factor",
            "action_noise",
            "obs_offset",
            "obs_factor",
            "obs_noise",
            "action_delay",
            "action_tempnoise",
            "action_drift",
            "obs_tempnoise",
            "obs_quantization",
            "obs_drift",
        ]

    @property
    def base_env_id(self):
        return self.env.unwrapped.spec.id.replace("Anom_", "")

    def _reset_parameters(self):
        self._drift_rate = 0
        self._obs_noise = None
        self._act_noise = None
        self._obs_copy = None
        self._act_copy = None
        if self.anomaly_type == "action_delay":
            self._act_buffer = deque(maxlen=int(self.anomaly_param) + 1)
        if self.anomaly_type == "obs_delay":
            self._obs_buffer = deque(maxlen=int(self.anomaly_param) + 1)

    def _apply_anomaly_params(self):
        pass

    def _freeze_action(self, act, duration: float):
        "Freeze the action for the duration of the anomaly --> leads to very extreme anomalies"
        if self._act_copy is None:
            self._act_copy = act.copy()
        D = min(int(duration), act.shape[0])
        ids = list(range(D))
        act[ids] = self._act_copy[ids]
        return act

    def _freeze_observation(self, obs, duration: float):
        "Freeze the observation for the duration of the anomaly --> leads to very extreme anomalies"
        if self._obs_copy is None:
            self._obs_copy = obs.copy()
        D = min(int(duration), obs.shape[0])
        ids = list(range(D))
        obs[ids] = self._obs_copy[ids]
        return obs

    def _delay_action(self, action, duration: float):
        self._act_buffer.append(action.copy())
        i = min(len(self._act_buffer), int(duration + 1))
        return self._act_buffer[-i]

    def _delay_observation(self, observation, duration: float):
        self._obs_buffer.append(observation.copy())
        i = min(len(self._obs_buffer), int(duration + 1))
        return self._obs_buffer[-i]

    def _perturb_action(self, action: np.ndarray, param: float) -> np.ndarray:
        if self.anomaly_type == "action_offset":
            perturbed = action + param
        elif self.anomaly_type == "action_factor":
            perturbed = action * param
        elif self.anomaly_type == "action_noise":
            perturbed = self.np_random.normal(action, param)
        elif self.anomaly_type == "action_tempnoise":
            self._act_noise = temporal_noise(action, self._act_noise, sigma=param)
            perturbed = action + self._act_noise
        elif self.anomaly_type == "action_quantization":
            perturbed = quantize(action, param)
        elif self.anomaly_type == "action_drift":
            self._drift_rate += 1
            perturbed = action + (self._drift_rate * param)
        elif self.anomaly_type == "action_freeze":
            perturbed = self._freeze_action(action, duration=param)
        elif self.anomaly_type == "action_delay":
            perturbed = self._delay_action(action, duration=param)
        else:
            raise ValueError(f"Unknown action anomaly type: {self.anomaly_type}")

        return perturbed

    def _perturb_observation(self, observation: np.ndarray, param: float) -> np.ndarray:
        if observation.dtype == np.uint8:
            obs = observation.astype(np.float32) / 255.0
        else:
            obs = observation

        assert obs.dtype == np.float32, f"Observation must be float32, got {obs.dtype}"
        if self.anomaly_type == "obs_offset":
            perturbed = obs + param
        elif self.anomaly_type == "obs_factor":
            perturbed = obs * param
        elif self.anomaly_type == "obs_noise":
            perturbed = self.np_random.normal(obs, param)
        elif self.anomaly_type == "obs_tempnoise":
            self._obs_noise = temporal_noise(obs, self._obs_noise, sigma=param)
            perturbed = obs + self._obs_noise
        elif self.anomaly_type == "obs_quantization":
            perturbed = quantize(obs, param)
        elif self.anomaly_type == "obs_drift":
            self._drift_rate += 1
            perturbed = obs + (self._drift_rate * param)
        else:
            raise ValueError(f"Unknown observation anomaly type: {self.anomaly_type}")

        # ensure valid pixel range after perturbation for image observations
        if observation.dtype == np.uint8:
            perturbed = np.clip(perturbed, 0.0, 1.0)
            perturbed = (perturbed * 255.0).astype(np.uint8)
        else:
            perturbed = perturbed.astype(np.float32)

        return perturbed

    def _anomaly_step(self, action):
        if self.anomaly_type is None:
            return super().step(action)

        if self.step_ctr == self._anomaly_onset:
            self._apply_anomaly_params()

        if "action" in self.anomaly_type:
            action = self._perturb_action(action, self.anomaly_param)  # type: ignore

        obs, reward, term, trunc, info = super().step(action)

        if "obs" in self.anomaly_type:
            obs = self._perturb_observation(obs, self.anomaly_param)  # type: ignore

        return obs, reward, term, trunc, info

    def step(self, action):
        if self.step_ctr < self._anomaly_onset:
            obs, reward, term, trunc, info = super().step(action)
            info["is_anomaly"] = False

        else:
            obs, reward, term, trunc, info = self._anomaly_step(action)
            info["is_anomaly"] = True

        self.step_ctr += 1
        return obs, reward, term, trunc, info

    def reset(self, **kwargs):
        self.step_ctr = 0
        if self.anomaly_onset == "random":
            self._anomaly_onset = self.np_random.integers(2, EXPERT_EP_LENGTHS[self.base_env_id])
        else:
            self._anomaly_onset = 0
        self._reset_parameters()
        return super().reset(**kwargs)
