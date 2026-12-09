# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

import anomaly_gym
import gymnasium
import numpy as np
from gymnasium.spaces import Box
from gymnasium.wrappers import AddRenderObservation, FrameStackObservation, TransformObservation
from stable_baselines3.common.env_util import is_wrapped, make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack


def make_env(env_id, env_kwargs, n_envs=1, frame_stack=1, monitor_wrapper=True, render_obs=False):
    def _make():
        env = gymnasium.make(env_id, **env_kwargs)

        if render_obs:
            env = AddRenderObservation(env)

        if frame_stack > 1:
            h, w, c = env.observation_space.shape
            env = FrameStackObservation(env, frame_stack)
            observation_space = Box(low=0, high=255, shape=(h, w, c * frame_stack), dtype=np.uint8)
            env = TransformObservation(
                env, lambda x: np.array(x).reshape(h, w, c * frame_stack), observation_space=observation_space
            )

        if not is_wrapped(env, Monitor) and monitor_wrapper:
            print("Wrapping the env with a `Monitor` wrapper")
            env = Monitor(env)
        return env

    if n_envs > 1:
        env = DummyVecEnv([_make for _ in range(n_envs)])
    else:
        env = _make()

    return env
