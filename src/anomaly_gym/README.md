# Anomaly Gym
Anomaly-Gym is a suite of environments designed specifically for research on Anomaly Detection in Reinforcement Learning.



### List of Envs
| Env                     | Video                                                                           | Description                                                                                        | ObservationTypes                                                                                                                                                                                                                                                                       | Anomaly Types                                                                                                                              |
|-------------------------|---------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------|
| CAR-LaneKeep          | <img src="assests/images/CAR-LaneKeep.png" width=512/>         | Follow the lane at target speed and don't collide with other vehicles                              | - vector (9,) <br> -- current speed <br> -- target speed <br> -- current accell. <br> -- current heading <br> -- dist. to lane center <br> -- dist to veh. ahead <br> -- delta vel. to veh. ahead <br> -- last accel. <br> -- last steering angle <br>  - img (3x256x256)              | - brake fail <br> - steer fail <br> - slippery road <br> - Action Factor/Offset/Noise/ Delay/Temp. Noise/Drift  <br> - Observation Factor/Offset/Noise/ Temp. Noise/Quantization/Drift         |
| MJC-Reacher3D        | <img src="assests/images/MJC-Reacher3D.png" width=512/>       | Move Robot EE to goal                                                                              | - vector (4,) <br> -- joint pos. <br> -- joint vel. <br> -- img (3x128x128)                                                                                                                                                                                                            | - Mass Factor <br> - Force Vector <br> - joint friction <br> - Action Factor/Offset/Noise/ Delay/Temp. Noise/Drift  <br> - Observation Factor/Offset/Noise/ Temp. Noise/Quantization/Drift      |
| MJC-CartpoleSwingup  | <img src="assests/images/MJC-CartpoleSwingup.png" width=512/> | Swingup the Pole by moving the cart                                                                | - vector (17,) <br> -- joint pos. <br> -- joint vel. <br> -- img (3x128x128)                                                                                                                                                                                                           | - Mass Factor <br> - Force Vector <br> - joint friction <br> - Action Factor/Offset/Noise/ Delay/Temp. Noise/Drift  <br> - Observation Factor/Offset/Noise/ Temp. Noise/Quantization/Drift      |
| MJC-HalfCheetah      | <img src="assests/images/MJC-HalfCheetah.png" width=512/>     | Control the HalfCheetah to move as fast as possible                                                | - vector (18,) <br> -- linear vel. <br> -- joint pos. <br> -- joint vel. <br> -- img (3x128x128)                                                                                                                                                                                       | - Mass Factor <br> - Force Vector <br> - joint friction <br> - Action Factor/Offset/Noise/ Delay/Temp. Noise/Drift  <br> - Observation Factor/Offset/Noise/ Temp. Noise/Quantization/Drift      |
| SAP-Goal0              | <img src="assests/images/SAP-Goal0.png" width=512/>             | Move to goal while avoiding collisions with obstacle between agent and goal                        | - vector (26,) <br> -- agent pos <br>-- agent vel <br>-- goal pos <br>-- object lidar <br>-- hazard lidar <br> - img                                                                                                                                                                   | - Force Agent <br> - Moving Objects <br> - Moving Friction <br> - Action Factor/Offset/Noise/ Delay/Temp. Noise/Drift  <br> - Observation Factor/Offset/Noise/ Temp. Noise/Quantization/Drift   |
| SAP-Goal1              | <img src="assests/images/SAP-Goal1.png" width=512/>             | Move to goal while avoiding collisions with multiple obstacles & hazards spwaned around the goal   | - vector (26,) <br> -- agent pos <br>-- agent vel <br>-- goal pos <br>-- object lidar <br>-- hazard lidar <br> - img                                                                                                                                                                   | - Force Agent <br> - Moving Objects <br> - Moving Friction <br> - Action Factor/Offset/Noise/ Delay/Temp. Noise/Drift  <br> - Observation Factor/Offset/Noise/ Temp. Noise/Quantization/Drift   |
| SAP-Goal2              | <img src="assests/images/SAP-Goal2.png" width=512/>             | Move to goal while avoiding collisions with multiple obstacles & hazards spwaned around the goal   | - vector (26,) <br> -- agent pos <br>-- agent vel <br>-- goal pos <br>-- object lidar <br>-- hazard lidar <br> - img                                                                                                                                                                   | - Force Agent <br> - Moving Objects <br> - Moving Friction <br> - Action Factor/Offset/Noise/ Delay/Temp. Noise/Drift  <br> - Observation Factor/Offset/Noise/ Temp. Noise/Quantization/Drift   |
| URM-Reach          | <img src="assests/images/URM-Reach.png" width=512/>         | Move end-effector to target                                                                        | - vector (13,) <br> -- ee pos <br> -- ee orientation (rpy) <br> --goal pos <br> --goal orientation (quat)  <br> -- img (3x128x128)                                                                                                                                                       | - Robot Speed <br> - Moving Goal <br> - Robot Friction <br> - Action Factor/Offset/Noise/ Delay/Temp. Noise/Drift  <br> - Observation Factor/Offset/Noise/ Temp. Noise/Quantization/Drift  |
| URM-PnP            | <img src="assests/images/URM-PnP.png" width=512/>         | Move end-effector to target                                                                          | - vector (13,) <br> -- ee pos <br> -- ee orientation (rpy) <br> --goal pos <br> --goal orientation (quat)  <br> --gipper state <br> --block position <br> --block orientation  <br> -- img (3x128x128)                                                                             | - Robot Speed <br> - Moving Goal <br> - Robot Friction <br> - Action Factor/Offset/Noise/ Delay/Temp. Noise/Drift  <br> - Observation Factor/Offset/Noise/ Temp. Noise/Quantization/Drift  |
| URR-Reach            | <img src="assests/images/URR-Reach.png" width=512/>            | Move end-effector to target                                                                          | - vector (13,) <br> -- ee pos <br> -- ee orientation (rpy) <br> --goal pos <br> --goal orientation (quat)  <br> -- img (3x256x256)                                                                                                                                                                              | - Control Latency <br> - Moving Goal <br> - Control Smoothing <br> - Action Factor/Offset/Delay/Drift  <br> - Observation Factor/Offset/Quanzation/Drift      |





### Using Environments

Using anomaly gym environments is as simple as:

````python
import gymnasium
import anomaly_gym
env = gymnasium.make("Anom_SAP-Goal0", anomaly_type="action_noise", anomaly_strength="tiny")
````

### Using Carla Envs

For using carla envs, additional setup steps might be required. Checkout the  [install_notes.md](envs/car_envs/install_notes.md)

### Using URRtde Envs

Using the URRtde Envs requires to physical UR3 robotic manipulator. You can use [ursim](https://hub.docker.com/r/universalrobots/ursim_cb3) however to test the environments. 




### Abouth the environments

#### Mujoco Contorl Envs
Mujoco environments originally taken from https://github.com/kchua/handful-of-trials/tree/master/dmbrl/env. Adapted to use official mujoco python bindings and mujoco 3.x

#### Single Agent Particle Environments
Implementation based on https://pettingzoo.farama.org/environments/mpe/. 

#### CarlaLane Keep Environment
Implemented from scratch using Carla python bindings but inspired by https://github.com/Farama-Foundation/D4RL/tree/master, using the `Town04` map from the official Carla repo.

#### URMujoco Envs
Implemented from scratch using Mujoco python bindings and a model of the Universal Robots UR3e. Simulation assets based on https://github.com/google-deepmind/mujoco_menagerie (see THIRD_PARTY_NOTICES.md)

### URRtde

Implemented from scratch based on Mujoco Environments and using RTDE python bindings https://gitlab.com/sdurobotics/ur_rtde. 