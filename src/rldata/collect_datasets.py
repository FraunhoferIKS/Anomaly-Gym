# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

import os
from pathlib import Path

import dotenv
import gymnasium
import numpy as np
import torch

import anomaly_gym
from rldata.data_collectors import CollectFramesWrapper, collect_data
from rldata.video import save_video_cv2
from rltraining import agent_utils

dotenv.load_dotenv(override=True)


def run(cfg, agent, save_dir: Path, record_img_obs=False):

    torch.set_num_threads(1)

    if record_img_obs:
        cfg["env_kwargs"]["render_mode"] = "rgb_array"

    print(f"Collecting dataset for: {cfg}")
    env = gymnasium.make(cfg["env_id"], **cfg["env_kwargs"])

    if record_img_obs:
        cfg["env_kwargs"]["render_mode"] = "rgb_array"
        env = CollectFramesWrapper(env)

    buffer = collect_data(
        env=env, policy=agent, n_episodes=cfg["n_episodes"], seed=cfg["seed"], store_info_keys={"is_anomaly": False}
    )

    print("Saving dataset to ", save_dir)

    buffer.save(save_dir)

    if record_img_obs:
        save_video_cv2(np.array(env.frames), str(save_dir / "image_observations.mp4"), fps=30)


def make_cfgs(env_id: str, save_dir: Path, n_episodes: int = 100, seed: int = 10000):

    cfgs = [
        {"env_id": env_id, "env_kwargs": {}, "tag": "train", "seed": seed + 1000, "n_episodes": n_episodes},
        {"env_id": env_id, "env_kwargs": {}, "tag": "val", "seed": seed + 2000, "n_episodes": n_episodes // 10},
        {"env_id": env_id, "env_kwargs": {}, "tag": "test", "seed": seed + 3000, "n_episodes": n_episodes},
    ]

    strengths = ["tiny", "strong"]
    anomaly_types = gymnasium.make("Anom_" + env_id, anomaly_param=None, anomaly_type=None).anomaly_types

    for strength in strengths:
        for a_type in anomaly_types:
            cfgs.append(
                {
                    "env_id": "Anom_" + env_id,
                    "env_kwargs": dict(anomaly_type=a_type, anomaly_strength=strength),
                    "tag": f"{a_type}-{strength}",
                    "seed": seed + 4000,
                    "n_episodes": n_episodes,
                }
            )
    return cfgs


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--env_id", type=str, required=True)
    parser.add_argument("--agent", type=str, default="TQC")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--data_tag", type=str, default="expX")
    parser.add_argument("--agent_path", type=str, default=None)
    parser.add_argument("--anomaly_onset", type=str, default="random")
    parser.add_argument("--record_img_obs", action="store_true")
    parser.add_argument("--n_episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10000)
    args = parser.parse_args()

    if args.save_dir is None:
        save_dir = Path(os.environ["DATASETS_DIR"]) / f"{args.agent}-{args.data_tag}-{args.seed}/{args.env_id}"
    else:
        save_dir = Path(args.save_dir)

    if args.agent_path is None:
        agent = agent_utils.load_best_agent(args.agent, args.env_id)
    else:
        agent = agent_utils.load_agent(args.agent, args.agent_path)

    cfgs = make_cfgs(args.env_id, save_dir, args.n_episodes, args.seed)

    for cfg in cfgs:
        try:
            run(cfg, agent, save_dir / cfg["tag"], record_img_obs=args.record_img_obs)
        except Exception as e:
            print(f"Error occurred while processing cfg {cfg}: \n {e}")


if __name__ == "__main__":
    main()
