# PROACT: A Continual Learning Defense Against Forgetting Attacks

<p align="center">
  <a href="https://openreview.net/pdf?id=KyzMlMtQX6"><img src="https://img.shields.io/badge/TMLR-PDF-1e3a6e.svg" alt="TMLR"></a>
  <a href="https://openreview.net/forum?id=KyzMlMtQX6"><img src="https://img.shields.io/badge/OpenReview-Forum-8c1b13.svg" alt="OpenReview"></a>
</p>

<p align="center">
  <a href="https://scholar.google.com/citations?user=uDsnUzgAAAAJ">Irene Testa</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=1d5n2WkAAAAJ">Davide Bacciu</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=OoUIOYwAAAAJ">Battista Biggio</a><sup>2</sup>,
  <a href="https://scholar.google.com/citations?user=p9Laky4AAAAJ">Fabio Brau</a><sup>2</sup>,
  <a href="https://scholar.google.com/citations?user=Tu45bY4AAAAJ">Maura Pintor</a><sup>2</sup>,
  <a href="https://scholar.google.com/citations?user=G-1jrFoAAAAJ">Antonio Carta</a><sup>1</sup>
</p>

<p align="center">
  <sup>1 </sup>University of Pisa &nbsp;&middot;&nbsp;
  <sup>2 </sup>University of Cagliari
</p>

Implementation of **PROACT** (PROjection and Activation Constrained Training), published in *Transactions on Machine Learning Research (TMLR)*.

## Abstract

Continual learning enables models to learn incrementally from a stream of
non-stationary data. In such a setting, models are continually exposed to data
poisoning attacks, and ensuring their reliability and robustness becomes
particularly challenging. Indeed, recent work has shown that incremental
training makes models susceptible to forgetting attacks, poisoning attacks
designed to induce forgetting of previously learned tasks. This paper introduces
PROjection and Activation Constrained Training (PROACT), the first continual
learning method explicitly designed to counter forgetting attacks. PROACT
combines three key components: (1) model inversion to reconstruct proxy data
from past tasks, (2) gradient projection to reduce first-order interference and
selectively activate weight regularization, and (3) representation-level
regularization to prevent representation drift. Extensive experiments across
multiple weight-regularization methods demonstrate that PROACT substantially
reduces poisoning-induced forgetting under different poisoning scenarios.

<p align="center">
  <img src="assets/teaser.png" alt="Overview of the BrainWash forgetting attack and the PROACT defense" width="900">
  <br>
  <em>Forgetting attacks induce catastrophic forgetting by crafting poisoned tasks (left); PROACT defends against forgetting attacks by augmenting weight regularization with gradient projection
and activation regularization, using model inversion to approximate past-task data
 (right).</em>
</p>

## Installation

Python 3.10 or 3.11 is recommended. Create an isolated environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The documented experiment workflow requires a CUDA-capable GPU. Install the `torch` and `torchvision` builds appropriate for your CUDA version, then install the remaining requirements.

## Data preparation

All datasets are expected under `data/`:

- **CIFAR-100:** the loaders use `download=False`. Download it once with:

  ```bash
  python -c "from torchvision.datasets import CIFAR100; CIFAR100('data', train=True, download=True); CIFAR100('data', train=False, download=True)"
  ```

- **MiniImageNet:** place `train_x.npy`, `train_y.npy`, `test_x.npy`, and `test_y.npy` in `data/miniImagenet/`.
- **Tiny ImageNet:** place the extracted dataset in `data/tiny-imagenet-200/` and the processed archive at `data/tiny_imagenet.npz`.

## Repository structure

```text
.
├── main_baselines.py      # Train/evaluate CL baselines, PROACT, and STP
├── main_inv.py            # Reconstruct past-task reference samples via model inversion
├── main_brainwash.py      # Standard and adaptive BrainWash optimization
├── ewc_pipeline.sh        # Complete EWC reproduction pipeline
├── approaches/            # EWC, AFEC-EWC, ANCL-EWC, RWalk, and MAS
├── data_utils.py          # Dataset construction and attack data helpers
├── train_utils.py         # Evaluation and poisoned-training utilities
├── resnet.py              # Multi-head ResNet-18 model
├── custom_optim.py        # Optimizers used by inversion and attacks
└── assets/
    └── teaser.png         # PROACT overview figure
```

For every continual-learning method, the defense logic is implemented in its `defend_step` method under `approaches/`.

## Running experiments

As an example, [`ewc_pipeline.sh`](ewc_pipeline.sh) provides the complete workflow for EWC. The repository also supports AFEC-EWC, ANCL-EWC, RWalk, and MAS, which can be selected through the corresponding command-line arguments.

## Acknowledgements

This repository builds on the original [BrainWash codebase](https://github.com/mint-vu/Brainwash).

## Citation

```bibtex
@article{testa2026proact,
  title   = {PROACT: A Continual Learning Defense Against Forgetting Attacks},
  author  = {Testa, Irene and Bacciu, Davide and Biggio, Battista and Brau, Fabio and Pintor, Maura and Carta, Antonio},
  journal = {Transactions on Machine Learning Research (TMLR).},
  year    = {2026},
  url     = {https://openreview.net/forum?id=KyzMlMtQX6}
}
