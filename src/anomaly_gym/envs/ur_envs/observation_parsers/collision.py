# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

"""Collision observation parser."""

import gymnasium as gym
from typing_extensions import override

from anomaly_gym.envs.ur_envs.observation_parsers import ObservationParser


class CollisionObservationParser(ObservationParser):
    """ObservationParser used to check collisions within the robot."""

    def __init__(self, **observation_parser_config):
        """Initialize the CollisionObservationParser."""
        super().__init__(**observation_parser_config)

    @override
    def is_ready(self):
        return True

    @override
    def get_observation(self):
        self._latest_observation = int(self._ur_interface.body_collision)
        return self._latest_observation

    @override
    def get_observation_space(self):
        return gym.spaces.Discrete(n=2)
