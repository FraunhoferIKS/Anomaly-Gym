# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

from typing import Any, Protocol

import gymnasium
import numpy as np
from tqdm import trange

from rldata.data_buffer import RLDataBuffer, build_buffer


class PolicyProtocol(Protocol):
    def predict(self, observation: np.ndarray, deterministic: bool = True) -> np.ndarray | Any: ...


class RandomPolicy:
    def __init__(self, action_space: gymnasium.Space, seed: int | None = None):
        self.action_space = action_space
        self.action_space.seed(seed)

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> np.ndarray | Any:
        return self.action_space.sample(), None


class CollectDataWrapper(gymnasium.Wrapper):
    def __init__(self, env: gymnasium.Env, buffer: RLDataBuffer):
        super().__init__(env)
        self.buffer = buffer

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.buffer.add_initial_step(obs, info)

        return obs, info

    def step(self, action: np.ndarray):
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        self.buffer.add_step(next_obs, action, reward, done, info)

        return next_obs, reward, terminated, truncated, info


class CollectFramesWrapper(gymnasium.Wrapper):
    def __init__(self, env: gymnasium.Env):
        super().__init__(env)
        self.frames = []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        frame = self.env.render()
        self.frames.append(frame)
        return obs, info

    def step(self, action: np.ndarray):
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        frame = self.env.render()
        self.frames.append(frame)
        return next_obs, reward, terminated, truncated, info


def collect_data(
    env: gymnasium.Env,
    policy: PolicyProtocol,
    n_episodes: int | None = None,
    n_steps: int | None = None,
    buffer: RLDataBuffer | None = None,
    verbose: bool = True,
    seed: int | None = None,
    store_info_keys: dict = None,
) -> RLDataBuffer:
    if buffer is None:
        buffer = build_buffer(env, store_info_keys=store_info_keys)

    wrapped_env = CollectDataWrapper(env, buffer)

    rollout_policy(
        env=wrapped_env,
        policy=policy,
        n_episodes=n_episodes,
        n_steps=n_steps,
        verbose=verbose,
        seed=seed,
    )

    return buffer


def collect_data_with_frames(env: gymnasium.Env, **kwargs) -> tuple[RLDataBuffer, list[np.ndarray]]:
    wrapped_env = CollectFramesWrapper(env)
    buffer = collect_data(wrapped_env, **kwargs)
    return buffer, wrapped_env.frames


def rollout_policy(
    env: gymnasium.Env,
    policy: PolicyProtocol,
    n_episodes: int | None = None,
    n_steps: int | None = None,
    verbose: bool = True,
    seed: int | None = None,
    deterministic: bool = True,
) -> list[float]:
    if n_episodes is not None:
        assert n_steps is None
        pbar = trange(n_episodes, desc="episodes", disable=not verbose)
    elif n_steps is not None:
        assert n_episodes is None
        pbar = trange(n_steps, desc="steps", disable=not verbose)
    else:
        raise ValueError("Either n_episodes or n_steps must be specified.")

    total_steps = 0
    total_episodes = 0
    cum_rewards = []
    with pbar:
        while True:
            pbar.set_postfix(steps=total_steps, episodes=total_episodes)

            if n_episodes is not None:
                pbar.update(1)
                if total_episodes >= n_episodes:
                    return cum_rewards

            obs, info = env.reset(seed=seed + total_episodes if seed is not None else None)
            cum_rewards.append(0.0)
            while True:
                action, _ = policy.predict(obs, deterministic=deterministic)
                next_obs, reward, terminated, truncated, info = env.step(action)
                obs = next_obs
                cum_rewards[-1] += reward
                total_steps += 1
                if n_steps is not None:
                    pbar.update(1)
                    if total_steps >= n_steps:
                        return cum_rewards

                if terminated or truncated:
                    break

            total_episodes += 1
