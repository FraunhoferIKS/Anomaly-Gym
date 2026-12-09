# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

"""Create a simple arena."""

from pathlib import Path
from typing import Literal

import mujoco


class Arena:
    """Create a simple arena."""

    def __init__(
        self,
        task: Literal["simple", "goal", "pick"] = "simple",
    ):
        """Initialize the UR3 specification."""
        description_package = Path(__file__).parent
        self.model_path = f"{description_package}/mjcf/arena.xml"

        self.spec = mujoco.MjSpec.from_file(self.model_path)

    def compile(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        """Compile the model."""
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        return self.model, self.data
