# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------

import dotenv
import hydra
import mlflow
from omegaconf import DictConfig, OmegaConf
from stable_baselines3.common.callbacks import EvalCallback

from rltraining.agent_utils import build_agent
from rltraining.env_utils import make_env

dotenv.load_dotenv(override=True)
OmegaConf.register_new_resolver("eval", lambda s: eval(s))


def train_run(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    mlflow.log_params(OmegaConf.to_object(cfg))

    train_env = make_env(**cfg.env)

    agent = build_agent(
        agent_name=cfg.agent.name,
        agent_module=cfg.agent.module,
        agent_kwargs=cfg.agent.kwargs,
        env=train_env,
        device=cfg.device,
        seed=cfg.seed,
    )

    agent.learn(
        total_timesteps=cfg.n_train_steps,
        progress_bar=True,
        callback=EvalCallback(eval_env=train_env, best_model_save_path=cfg.paths.best_model_save_path),
        log_interval=25,
    )

    train_env.close()


@hydra.main(version_base=None, config_path="cfgs", config_name="train_agent_cfg")
def main(cfg: DictConfig) -> None:
    OmegaConf.resolve(cfg)
    mlflow.set_tracking_uri(uri=cfg.mlflow.tracking_uri)
    mlflow.set_experiment(experiment_name=cfg.mlflow.experiment_name)
    train_run(cfg)


if __name__ == "__main__":
    main()
