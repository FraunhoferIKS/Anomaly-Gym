# Anomaly-Gym

This repository contains the training, dataset, detector, and environment code for the benchmark introduced in **Anomaly-Gym: A Benchmark for Anomaly Detection in Reinforcement Learning Environments (TMLR 2026)** : [📄](https://openreview.net/forum?id=fDUb0A1DBA)

The project is organized into four main packages:

- [src/rltraining](src/rltraining): training utilities and Hydra configs
- [src/rldata](src/rldata): dataset collection and dataloading
- [src/rlad](src/rlad): detector training and evaluation
- [src/anomaly_gym](src/anomaly_gym): environment implementations

## Requirements

- Python: 3.10.x
- OS: Ubuntu 24.04 recommended
- Hardware: NVIDIA GPU strongly recommended for training and image-based detectors
- Package manager: [uv](https://docs.astral.sh/uv/) is recommended

Install uv if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then install the project and all extras:

```bash
uv sync --all-extras
```

## Download datasets

The benchmark datasets are hosted on Hugging Face. Download them with:

```bash
hf download Fraunhofer-IKS/Anomaly-Gym --repo-type dataset --local-dir data/datasets/Anomaly-Gym-Datasets
```

After download, the expected structure is:

```text
./data/datasets/
└── Anomaly-Gym-Datasets/
    ├── CAR-LaneKeep/
    └── ...
```

Some environments have additional system dependencies. For environment-specific notes, see [src/anomaly_gym/README.md](src/anomaly_gym/README.md).

## Data model

The dataset API is built around `RLDataModule` and `RLBatch`.

Example:

```python
from rldata import RLDataModule

data_module = RLDataModule(
    env_id="URM-Reach",
    data_id="Anomaly-Gym-Datasets",
    data_dir="./data/datasets",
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

Normal splits are `train`, `val`, and `test`. Anomalous splits follow the pattern `<anomaly_type>-<strength>`, for example `obs_noise-strong`.

## End-to-end workflow

The full anomaly detection pipeline has three stages.

### 1. Train an agent

The training entry point is [src/rltraining/train_agent.py](src/rltraining/train_agent.py). The Hydra configs live in [src/rltraining/cfgs](src/rltraining/cfgs).

Example:

```bash
uv run train_agent agent=tqc env.env_id=SAP-Goal0
```

If you do not want to train from scratch, you can use the checkpoints already stored under `data/checkpoints/` or pass a custom checkpoint path during dataset collection.

### 2. Collect a dataset

The data collection script is [src/rldata/collect_datasets.py](src/rldata/collect_datasets.py).

Example:

```bash
uv run collect_datasets \
  --env_id SAP-Goal0 \
  --agent TQC \
  --data_tag my_data \
  --record_img_obs
```

This uses the best TQC checkpoint for the env by default and saves the generated splits under `data/datasets/` unless `--save_dir` is provided.

### 3. Train and evaluate a detector

The detector workflow is implemented in [src/rlad/train_eval_detector.py](src/rlad/train_eval_detector.py). Hydra configs are under [src/rlad/cfgs](src/rlad/cfgs).

Vector-based detector example:

```bash
uv run train_eval_detector \
  detector=vector/knn \
  data.env_id=SAP-Goal0 \
  data.data_id=Anomaly-Gym-Datasets
```

Image-based detector example:

```bash
uv run train_eval_detector \
  detector=image/ldm \
  data.env_id=SAP-Goal0 \
  data.data_id=Anomaly-Gym-Datasets
```

The available detector preset groups are under [src/rlad/cfgs/detector](src/rlad/cfgs/detector).

## Implementing a custom detector

Custom detectors should inherit from `BaseDetector` defined in [src/rlad/algos/detectors/base_detector.py](src/rlad/algos/detectors/base_detector.py).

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

- Image-based workflows usually require datasets collected with `--record_img_obs`.
- Some environments need extra external dependencies or runtime setup beyond the Python package install.
- The benchmark is research-oriented and is not optimized for production deployment.

## Citation

If you use this benchmark in your work, please cite:

```bibtex
@article{haider2026anomaly,
  author  = {Haider, Tom and Gronauer, Sven and Roscher, Karsten and G{"u}nnemann, Stephan},
  title   = {Anomaly-Gym: A Benchmark for Anomaly Detection in Reinforcement Learning Environments},
  journal = {Transactions on Machine Learning Research},
  year    = {2026}
}
```
