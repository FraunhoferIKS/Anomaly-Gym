# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

import numpy as np

from anomaly_gym.common.base_anomaly_wrapper import BaseAnomalyWrapper
from anomaly_gym.envs.ur_envs.mujoco_env import URMujocoEnv


class URMAnomalyWrapper(BaseAnomalyWrapper):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        assert isinstance(self.env.unwrapped, URMujocoEnv)
        self._env: URMujocoEnv = self.env.unwrapped
        self.init_body_mass = self._env._model.body_mass.copy()
        self.init_dof_frictionloss = self._env._model.dof_frictionloss.copy()
        self.init_dof_damping = self._env._model.dof_damping.copy()
        self.init_robot_speed = self._env._action_setter.clip_delta

    @property
    def anomaly_types(self):
        anomaly_types = super().anomaly_types
        if self.env.unwrapped.type == "rtde":
            anomaly_types.extend(["moving_goal", "control_latency", "control_smoothing"])
            anomaly_types.remove("action_noise")
            anomaly_types.remove("obs_noise")
        if self.env.unwrapped.type == "mujoco":
            anomaly_types.extend(["moving_goal", "robot_speed", "robot_friction"])
        return anomaly_types

    def _reset_parameters(self):
        super()._reset_parameters()
        self._rtde_time = 0.005
        self._rtde_lookahead_time = 0.06
        self._env._model.body_mass[:] = self.init_body_mass[:]

        if self.anomaly_type == "robot_force":
            body_id = self._env._ur_interface._model_names.body_name2id["ur3/end_effector"]
            self._env._data.xfrc_applied[body_id][:] *= 0

        if self.anomaly_type == "robot_friction":
            self._env._model.dof_damping[:] = self.init_dof_damping[:]
            self._env._model.dof_frictionloss[:] = self.init_dof_frictionloss[:]

        if self.anomaly_type == "robot_speed":
            self._env._action_setter.clip_delta = self.init_robot_speed

    def _apply_anomaly_params(self):
        super()._apply_anomaly_params()
        if self.anomaly_type == "control_latency":
            self._rtde_time = self.anomaly_param

        if self.anomaly_type == "control_smoothing":
            self._rtde_lookahead_time = self.anomaly_param

        if self.anomaly_type == "box_mass":
            body_id = self._env._ur_interface._model_names.body_name2id["block"]
            anom_body_mass = self.init_body_mass.copy()
            anom_body_mass[body_id] *= self.anomaly_param
            self._env._model.body_mass[:] = anom_body_mass[:]

        if self.anomaly_type == "robot_force":
            body_id = self._env._ur_interface._model_names.body_name2id["ur3/end_effector"]
            f_vec = np.array([self.anomaly_param, self.anomaly_param, self.anomaly_param, 0, 0, 0])
            self._env._data.xfrc_applied[body_id][:] = f_vec[:]

        if self.anomaly_type == "robot_friction":
            self._env._model.dof_damping[:] = self.init_dof_damping[:] * self.anomaly_param
            self._env._model.dof_frictionloss[:] = self.init_dof_frictionloss[:] + self.anomaly_param

        if self.anomaly_type == "robot_speed":
            self._env._action_setter.clip_delta = self.anomaly_param

    def _anomaly_step(self, action):
        if self.anomaly_type == "moving_goal":
            if not hasattr(self, "goal_direction"):
                self.goal_direction = 1

            goal_pos = self._env._ur_interface.goal_position
            if not self._env.limits.goal_min[0] < goal_pos[0] < self._env.limits.goal_max[0]:
                self.goal_direction = -self.goal_direction

            new_goal_pos = goal_pos + (self.anomaly_param * np.array([1, 0, 0]) * self.goal_direction)
            self._env._ur_interface.set_goal(new_goal_pos, self._env._ur_interface.goal_quaternion)

        return super()._anomaly_step(action)
