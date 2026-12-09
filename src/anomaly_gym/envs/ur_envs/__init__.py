# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

from anomaly_gym.envs.ur_envs.mujoco_pick_and_place_env import URMujocoPickAndPlaceEnv
from anomaly_gym.envs.ur_envs.mujoco_reach_env import URMujocoReachEnv
from anomaly_gym.envs.ur_envs.ur_anomaly_wrapper import URMAnomalyWrapper

try:
    import cv2
    import pyrealsense2
    import rtde_control

    from anomaly_gym.envs.ur_envs.rtde_env import URRtdeReachEnv
    # from anomaly_gym.envs.ur_envs.rtde_env import URRtdePickAndPlaceEnv # FIMXE

except Exception as e:
    print("RTDE environments could not be imported")
    print(e)
    pass
