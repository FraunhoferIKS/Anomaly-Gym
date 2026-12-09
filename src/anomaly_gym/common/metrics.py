# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

import warnings

import numpy as np

EXPERT_REWARDS = {
    "CAR-LaneKeep": -47.263,
    "MJC-CartpoleSwingup": 182.664,
    "MJC-CartpoleSwingup-Img": 177.720,
    "MJC-HalfCheetah": 2618.671,
    "MJC-Reacher3D": -55.806,
    "SAP-Goal0": -2.923,
    "SAP-Goal1": -6.328,
    "SAP-Goal2": -9.338,
    "URM-Reach": -143.98,
    "URM-PnP": -4.931494,
    "URR-Reach": -150.976,
}


RANDOM_REWARDS = {
    "CAR-LaneKeep": -220.78,
    "MJC-CartpoleSwingup": -4.111,
    "MJC-CartpoleSwingup-Img": -4.217,
    "MJC-HalfCheetah": -56.528,
    "MJC-Reacher3D": -224.855,
    "SAP-Goal0": -122.551,
    "SAP-Goal1": -151.246,
    "SAP-Goal2": -177.359,
    "URM-Reach": -248.341,
    "URM-PnP": -71.087654,
    "URR-Reach": -244.91,
}

EXPERT_EP_LENGTHS = {
    "CAR-LaneKeep": 500,
    "MJC-CartpoleSwingup": 200,
    "MJC-CartpoleSwingup-Img": 200,
    "MJC-HalfCheetah": 200,
    "MJC-Reacher3D": 200,
    "SAP-Goal0": 13,
    "SAP-Goal1": 14,
    "SAP-Goal2": 15,
    "URM-Reach": 200,
    "URM-PnP": 200,
    "URR-Reach": 200,
}


def compute_normalized_score(reward_avg, expert_score, random_score):
    return (reward_avg - random_score) / (expert_score - random_score)


def get_normalized_score(env_id, reward_avg):
    expert_score = EXPERT_REWARDS.get(env_id, np.nan)
    random_score = RANDOM_REWARDS.get(env_id, np.nan)
    if np.isnan(expert_score) or np.isnan(random_score):
        warnings.warn(f"Expert or random score not found for env_id: {env_id}", UserWarning)
        return np.nan
    return compute_normalized_score(reward_avg, expert_score, random_score)
