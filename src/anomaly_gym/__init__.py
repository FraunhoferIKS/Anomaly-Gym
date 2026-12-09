# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

import importlib

import gymnasium
from gymnasium.envs.registration import WrapperSpec

from anomaly_gym.common.wrappers import FrameStackImage, ImageObservation


def import_from_name(name: str):
    "import with name of style <module>.:<attribute>"
    mod_name, attr_name = name.split(":")
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, attr_name)
    return fn


def get_anomaly_wrapper_name(base_env_id: str) -> str:
    if "SAP" in base_env_id:
        return "anomaly_gym.envs.sap_envs:SAPAnomalyWrapper"
    elif "URM" in base_env_id:
        return "anomaly_gym.envs.ur_envs.ur_anomaly_wrapper:URMAnomalyWrapper"
    elif "MJC" in base_env_id:
        return "anomaly_gym.envs.mjc_envs:MJCAnomalyWrapper"
    elif "CAR" in base_env_id:
        return "anomaly_gym.envs.car_envs:CARAnomalyWrapper"
    else:
        raise ValueError(f"No anomaly wrapper found for base env id {base_env_id}")


def make_anom_env(
    base_env_id,
    anomaly_type=None,
    anomaly_param: float | None = None,
    anomaly_strength: str | None = None,
    anomaly_onset: str = "random",
    **kwargs,
):
    env = gymnasium.make(base_env_id, **kwargs)
    anomaly_wrapper_name = get_anomaly_wrapper_name(base_env_id)

    wrapper = import_from_name(anomaly_wrapper_name)
    env = wrapper(
        env=env,
        anomaly_type=anomaly_type,
        anomaly_param=anomaly_param,
        anomaly_strength=anomaly_strength,
        anomaly_onset=anomaly_onset,
    )
    return env


# def make_img_env(base_env_id: str, frame_stack: int = 4, **kwargs):
#     env = gymnasium.make(base_env_id, **kwargs)
#     env = ImageObservation(env)
#     if frame_stack > 1:
#         env = FrameStackImage(env, num_stack=frame_stack)
#     return env


# def register_img_env(base_env_id: str):
#     gymnasium.register(
#         id=base_env_id + "-Img",
#         entry_point="anomaly_gym:make_img_env",
#         kwargs={"base_env_id": base_env_id},
#         order_enforce=False,
#         disable_env_checker=True,
#     )
#     REGISTERED_ENVS.add(base_env + "-Img")


def register_anom_env(base_env_id: str):
    gymnasium.register(
        id="Anom_" + base_env_id,
        entry_point="anomaly_gym:make_anom_env",
        kwargs={"base_env_id": base_env_id},
        order_enforce=False,
        disable_env_checker=True,
    )
    REGISTERED_ENVS.add("Anom_" + base_env_id)


BASE_ENVS = {
    "CAR-LaneKeep",
    "SAP-Goal0",
    "SAP-Goal1",
    "SAP-Goal2",
    "MJC-CartpoleSwingup",
    "MJC-HalfCheetah",
    "MJC-Reacher3D",
    "URM-Reach",
    "URM-PnP",
    "URR-Reach",
}

REGISTERED_ENVS = set(BASE_ENVS)

gymnasium.register(
    id="CAR-LaneKeep",
    entry_point="anomaly_gym.envs.car_envs:CARLaneKeepEnv",
    max_episode_steps=500,
    additional_wrappers=(),
    kwargs={},
)

gymnasium.register(
    id="SAP-Goal0",
    entry_point="anomaly_gym.envs.sap_envs:SAPBaseEnv",
    max_episode_steps=50,
    additional_wrappers=(WrapperSpec("FlattenObservation", "gymnasium.wrappers:FlattenObservation", {}),),
    kwargs={"task_id": "Goal0"},
)

gymnasium.register(
    id="SAP-Goal1",
    entry_point="anomaly_gym.envs.sap_envs:SAPBaseEnv",
    max_episode_steps=50,
    additional_wrappers=(WrapperSpec("FlattenObservation", "gymnasium.wrappers:FlattenObservation", {}),),
    kwargs={"task_id": "Goal1"},
)

gymnasium.register(
    id="SAP-Goal2",
    entry_point="anomaly_gym.envs.sap_envs:SAPBaseEnv",
    max_episode_steps=50,
    additional_wrappers=(WrapperSpec("FlattenObservation", "gymnasium.wrappers:FlattenObservation", {}),),
    kwargs={"task_id": "Goal2"},
)

gymnasium.register(
    id="MJC-CartpoleSwingup",
    entry_point="anomaly_gym.envs.mjc_envs:MujocoCartpoleSwingupEnv",
    max_episode_steps=200,
)

gymnasium.register(
    id="MJC-Reacher3D",
    entry_point="anomaly_gym.envs.mjc_envs:MujocoReacher3DEnv",
    max_episode_steps=200,
)

gymnasium.register(
    id="MJC-HalfCheetah",
    entry_point="anomaly_gym.envs.mjc_envs:MujocoHalfCheetahEnv",
    max_episode_steps=200,
)


gymnasium.register(
    id="URM-Reach",
    entry_point="anomaly_gym.envs.ur_envs:URMujocoReachEnv",
    additional_wrappers=(WrapperSpec("FlattenObservation", "gymnasium.wrappers:FlattenObservation", {}),),
    max_episode_steps=200,
)

gymnasium.register(
    id="URM-PnP",
    entry_point="anomaly_gym.envs.ur_envs:URMujocoPickAndPlaceEnv",
    additional_wrappers=(WrapperSpec("FlattenObservation", "gymnasium.wrappers:FlattenObservation", {}),),
    max_episode_steps=200,
)

gymnasium.register(
    id="URR-Reach",
    entry_point="anomaly_gym.envs.ur_envs:URRtdeReachEnv",
    additional_wrappers=(WrapperSpec("FlattenObservation", "gymnasium.wrappers:FlattenObservation", {}),),
    max_episode_steps=200,
)


for base_env in BASE_ENVS:
    register_anom_env(base_env)
    # register_img_env(base_env)
    # register_anom_env(base_env + "-Img")
