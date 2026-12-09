# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

from collections import deque

import numpy as np

from anomaly_gym.common.base_anomaly_wrapper import BaseAnomalyWrapper


class MJCAnomalyWrapper(BaseAnomalyWrapper):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # body_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(self.model.nbody)]
        # geom_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(self.model.ngeom)]

        self.model = self.env.unwrapped.model
        self.data = self.env.unwrapped.data

        self.init_body_mass = self.model.body_mass.copy()
        self.init_dof_frictionloss = self.model.dof_frictionloss.copy()

        if "CartpoleSwingup" in self.base_env_id:
            self.anom_force_body_name = "pole"
            self.anom_force_vec = np.array([-1, 0, 0, 0, 0, 0])
        elif "HalfCheetah" in self.base_env_id:
            self.anom_force_body_name = "ffoot"
            self.anom_force_vec = np.array([-1, 0, 0, 0, 0, 0])
        elif "Reacher3D" in self.base_env_id:
            self.anom_force_body_name = "r_forearm_link"
            self.anom_force_vec = np.array([0, 0, -1, 0, 0, 0])
        else:
            raise NotImplementedError(f"Anomaly wrapper not implemented for {self.base_env_id}")

    @property
    def anomaly_types(self):
        return super().anomaly_types + ["robot_mass", "robot_force", "robot_friction"]

    def _reset_parameters(self):
        super()._reset_parameters()
        if self.anomaly_type == "robot_mass":
            self.model.body_mass[:] = self.init_body_mass[:]

        if self.anomaly_type == "robot_force":
            body_id = self.model.body(self.anom_force_body_name).id
            self.data.xfrc_applied[body_id][:] = np.zeros_like(self.anom_force_vec)

        if self.anomaly_type == "robot_friction":
            self.model.dof_frictionloss[:] = self.init_dof_frictionloss[:]

    def _apply_anomaly_params(self):
        super()._apply_anomaly_params()
        if self.anomaly_type == "robot_mass":
            self.model.body_mass[:] = self.init_body_mass[:] * self.anomaly_param

        if self.anomaly_type == "robot_force":
            body_id = self.model.body(self.anom_force_body_name).id
            self.data.xfrc_applied[body_id][:] = self.anom_force_vec[:] * self.anomaly_param

        if self.anomaly_type == "robot_friction":
            self.model.dof_frictionloss[:] = self.init_dof_frictionloss[:] + self.anomaly_param
