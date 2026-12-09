# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

import numpy as np


def linear_map(
    x: float | np.ndarray,
    a_low: float,
    a_high: float,
    b_low: float,
    b_high: float,
):
    """Map x linearly from the interval [a_low, a_high] to [b_low, b_high]."""
    return (b_high - b_low) / (a_high - a_low) * (x - a_low) + b_low


def min_max_norm(x: float | np.ndarray, min: float, max: float, new_min: float = -1.0, new_max: float = 1.0):
    """Normalize the value x based on the min and max."""
    return linear_map(x, min, max, new_min, new_max)
