# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

import importlib
import os
from pathlib import Path
from typing import Callable, Optional

import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

NET_ARCHS_DICT = {
    "ac_small": dict(pi=[64, 64], vf=[64, 64]),
    "ac_medium": dict(pi=[256, 256], vf=[256, 256]),
    "ac_large": dict(pi=[512, 512], vf=[512, 512]),
    "pg_small": [64, 64],
    "pg_medium": [256, 256],
    "pg_big": [400, 300],
    "pg_large": [256, 256, 256],
    "pg_verybig": [512, 512, 512],
}

ACTIVATION_FN_DICT = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU, "leaky_relu": nn.LeakyReLU}


# from https://stable-baselines3.readthedocs.io/en/master/guide/examples.html#learning-rate-schedule
def linear_schedule(initial_value: float) -> Callable[[float], float]:
    """
    Linear learning rate schedule.

    :param initial_value: Initial learning rate.
    :return: schedule that computes
      current learning rate depending on remaining progress
    """

    def func(progress_remaining: float) -> float:
        """
        Progress will decrease from 1 (beginning) to 0.

        :param progress_remaining:
        :return: current learning rate
        """
        return progress_remaining * initial_value

    return func


def get_schedule(initial_value: float, schedule_type: str) -> Callable[[float], float]:
    if schedule_type == "linear":
        return linear_schedule(initial_value)
    else:
        raise ValueError("learning rate schedule not known")


def create_agent(agent_name, agent_module, agent_kwargs=None):
    """function to create agent from class name

    -> does not use gymnasium.make which does not work with ray multiprocessing

    """
    if agent_kwargs is None:
        agent_kwargs = {}
    m = importlib.import_module(agent_module)
    agent_cls = getattr(m, agent_name)
    agent = agent_cls(**agent_kwargs)
    return agent


def build_agent(
    agent_name,
    agent_module,
    agent_kwargs: dict | DictConfig | None = None,
    env=None,
    device="cuda",
    tb_log=None,
    seed=None,
    verbose=True,
):
    if isinstance(agent_kwargs, DictConfig):
        agent_kwargs = OmegaConf.to_container(agent_kwargs)

    if agent_kwargs is None:
        agent_kwargs = {}

    if "replay_buffer_class" in agent_kwargs:
        from stable_baselines3 import HerReplayBuffer

        agent_kwargs["replay_buffer_class"] = eval(agent_kwargs["replay_buffer_class"])

    if "learning_rate_schedule" in agent_kwargs:
        agent_kwargs["learning_rate"] = get_schedule(
            agent_kwargs["learning_rate"], agent_kwargs.pop("learning_rate_schedule")
        )

    policy_kwargs = agent_kwargs.get("policy_kwargs", {})
    if isinstance(policy_kwargs.get("net_arch"), str):
        policy_kwargs["net_arch"] = NET_ARCHS_DICT[policy_kwargs.pop("net_arch")]

    if "activation_fn" in policy_kwargs:
        policy_kwargs["activation_fn"] = ACTIVATION_FN_DICT[policy_kwargs.pop("activation_fn")]

    agent_kwargs.update(
        dict(env=env, device=device, verbose=verbose, seed=seed, tensorboard_log=tb_log, policy_kwargs=policy_kwargs)
    )

    agent = create_agent(agent_name, agent_module, agent_kwargs)
    return agent


def load_agent(agent_name, path, module_name=None, env=None, device="cpu"):
    if module_name is None:
        if agent_name in ["PPO", "SAC", "TD3", "DQN", "A2C", "DDPG"]:
            module_name = "stable_baselines3"
        elif agent_name in ["TQC"]:
            module_name = "sb3_contrib"
        else:
            raise ValueError(f"agent {agent_name} not recognized")

    m = importlib.import_module(module_name)
    agent_cls = getattr(m, agent_name)
    agent = agent_cls.load(path, env=env, device=device)
    return agent


def load_best_agent(agent_name, env_id, checkpoints_dir=None, device="cpu"):
    if checkpoints_dir is None:
        checkpoints_dir = os.environ["CHECKPOINTS_DIR"]
    agent_path = Path(checkpoints_dir, "agents", env_id, agent_name, "best_model.zip")
    return load_agent(agent_name=agent_name, path=agent_path, device=device)
