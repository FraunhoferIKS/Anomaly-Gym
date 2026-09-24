# Anomaly Detection in Reinforcement Learning

This repository contains the training, dataset, detector and environment code used for anomaly detection in reinforcement learning built on top of **Anomaly-Gym**. It is organized into 4 main packages:

## Package Overview

- [src/rltraining](src/rltraining): RL agent training utilities and Hydra configs
- [src/rldata](src/rldata): Dataset collection, storage, and dataloading
- [src/rlad](src/rlad): Anomaly detection models, trainers, and evaluation
- [src/anomaly_gym](src/anomaly_gym): Anomaly-Gym environments

## Requirements

- Python 3.10
- Ubuntu 24.04 (recommended)
- NVIDIA GPU (recommended with >20GB VRAM for image-based detectors)



## Installation

We recommend using [uv](https://docs.astral.sh/uv/).

Install uv if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then sync with 
```bash
uv sync --all-extras
```


Some environments in anomaly-gym have extra system dependencies. For environment-specific setup notes, see the Anomaly-Gym enviornments [README](src/anomaly_gym/README.md) and  documentation there.

## Environment Variables
add `PROJECT_ROOT` to the [`.env`](.env) file (path to this repository)


## Quick Start: Use Existing Datasets

If you simply want to load our pre-generated datasets, you can skip agent training and dataset collection.

Download the published dataset archive:
```bash
curl -L -o ./data/anomaly-gym.zip \
  https://www.kaggle.com/api/v1/datasets/download/anonymous31459/anomaly-gym
unzip ./data/anomaly-gym.zip -d ./data/
```

Load data in Python:

```python
from rldata import RLDataModule

data_module = RLDataModule(
    env_id="URM-Reach",
    data_id="TQC-onset_random-seed_10000",
    data_dir="./data/anomaly_gym_datasets",
    observation_type="Vector",
)

train_loader = data_module.get_dataloader("train", batch_size=4)
for batch in train_loader:
    print(batch)
    break

```

Each batch is an `RLBatch` with the fields below:

```text
observations:      torch.Tensor[B, T, *O]
actions:           torch.Tensor[B, T, *A]
next_observations: torch.Tensor[B, T, *O]
labels:            torch.Tensor[B, T]
mask:              torch.BoolTensor[B, T]
```

Normal splits are `train`, `val`, and `test`. Anomalous splits follow the naming pattern `<anomaly_type>-<strength>`, for example `obs_noise-strong`.

## End-to-End Workflow

The full anomaly detection workflow has three stages.

### 1. Train an agent

Use Hydra overrides with [src/rltraining/train_agent.py](src/rltraining/train_agent.py). See cfgs at [src/rltraining/cfgs](src/rltraining/cfgs).

```bash
uv run train_agent agent=tqc env=sap_goal0
```

If you do not want to train from scratch, you can instead use pre-trained checkpoints from `data/checkpoints/agents` or pass a specific checkpoint path during dataset collection.

### 2. Collect a dataset

Collect `train`, `val`, `test`, and `anomaly` splits in one pass with [src/rldata/collect_datasets.py](src/rldata/collect_datasets.py):

```bash
uv run collect_datasets \
   --agent TQC \
   --env_id SAP-Goal0 \
   --data_tag my_data \
   --record_img_obs
```

This willl use the TQC checkpoint under `data/checkpoints/agents/<env_id>/TQC/best_model.zip` by default. You can also specify a custom checkpoint with `--agent_path`.

Dataset is saved under `data/datasets` unless you override `--save_dir`.



### 3. Train and evaluate a detector

Run detector training and evaluation through with [src/rlad/train_eval_detector.py](src/rlad/train_eval_detector.py). See cfgs at [src/rlad/cfgs](src/rlad/cfgs).

```bash
uv run train_eval_detector \
  detector=vector/knn \
  data.env_id=SAP-Goal0 \
  data.data_id=TQC-my_data-10000
```

For image-based detectors, use an image preset instead:

```bash
uv run train_eval_detector \
  detector=image/ldm \
  data.env_id=SAP-Goal0 \
  data.data_id=my-data
```

Available detector preset groups in [src/rlad/cfgs/detector](src/rlad/cfgs/detector):

## Implementing a Custom Detector

Custom detectors should implement `BaseDetector` from [src/rlad/algos/detectors/base_detector.py](src/rlad/algos/detectors/base_detector.py).

```python
import numpy as np

from rlad.algos.detectors.base_detector import BaseDetector
from rldata import RLBatch, RLDataModule


class MyDetector(BaseDetector):
    def __init__(self, observation_shape, action_shape, device="cpu"):
        super().__init__(
            observation_shape=observation_shape,
            action_shape=action_shape,
            device=device,
        )

    def fit(self, data_module: RLDataModule, trainer_cfg: dict) -> None:
        train_loader = data_module.get_dataloader("train", batch_size=trainer_cfg["batch_size"])
        val_loader = data_module.get_dataloader("val", batch_size=trainer_cfg["batch_size"])
        for batch in train_loader:
            ...
        for batch in val_loader:
            ...

    def _predict_scores(self, batch: RLBatch) -> np.ndarray:
        return np.zeros(batch.labels.shape, dtype=np.float32)
```


## Notes

- The repository is currently configured around Python 3.10.
- Image-based workflows require datasets collected with `--record_img_obs`.
- Some anomaly-gym environments require extra external setup beyond Python package installation.


## Disclaimer

This codebase is a research prototype and is not optimized for production use. It is intended for research and educational purposes only. Use at your own risk.
This codebase is intended for double-blind submission. Distribution is prohibited without permission. 