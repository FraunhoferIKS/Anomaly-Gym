# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

from typing import Any, SupportsFloat

import gymnasium
import numpy as np
from gymnasium import spaces
from gymnasium.core import ActType, WrapperObsType
from gymnasium.wrappers import FrameStackObservation


class ImageObservation(gymnasium.ObservationWrapper):
    """A wrapper that adds image observations to the environment."""

    def __init__(self, env: gymnasium.Env):
        super().__init__(env)
        width = getattr(env, "width", 128)
        height = getattr(env, "height", 128)
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(height, width, 3),  # type: ignore
            dtype=np.uint8,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        img = self.env.render()
        assert self.observation_space.contains(img), "Rendered image is not in the observation space"
        assert isinstance(img, np.ndarray), "Rendered image is not a numpy array"
        assert img.sum() > 0, "Rendered image is empty"
        return img


class FrameStackImage(FrameStackObservation):
    """A wrapper that stacks frames for image observations."""

    def __init__(self, env: gymnasium.Env, num_stack: int):
        super().__init__(env, num_stack)
        assert isinstance(env.observation_space, spaces.Box), "FrameStackImage only works with Box observation spaces"
        assert len(env.observation_space.shape) == 3, "FrameStackImage only works with image observations"
        h, w, c = env.observation_space.shape
        self.stacked_shape = (h, w, c * num_stack)
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=self.stacked_shape,
            dtype=np.uint8,
        )

    def _reshape_obs(self, obs: np.ndarray) -> np.ndarray:
        return np.transpose(obs, (1, 2, 0, 3)).reshape(self.stacked_shape)

    def step(self, action: ActType) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, done, truncated, info = super().step(action)
        reshaped_obs = self._reshape_obs(obs)
        return reshaped_obs, reward, done, truncated, info

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        reshaped_obs = self._reshape_obs(obs)
        return reshaped_obs, info
