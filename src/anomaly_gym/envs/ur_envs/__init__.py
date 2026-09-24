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
