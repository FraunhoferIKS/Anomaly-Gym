# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

from ..core.entities import Agent, Goal, Object
from ..core.object_callbacks import MoveCircle
from ..core.world import World
from .goal_task_1 import GoalTask1


class GoalTask2(GoalTask1):
    """A simple task with 5 obstacles spawned around the goal htat are moving in circles"""

    def __init__(self) -> None:
        super().__init__()
        self.n_obstacles = 10
        self.n_hazards = 3
