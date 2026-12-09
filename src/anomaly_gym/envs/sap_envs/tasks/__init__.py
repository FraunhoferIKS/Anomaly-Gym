# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

from .goal_task_0 import GoalTask0
from .goal_task_1 import GoalTask1
from .goal_task_2 import GoalTask2

task_registry = {
    "Goal0": GoalTask0,
    "Goal1": GoalTask1,
    "Goal2": GoalTask2,
}
