# StateBridge

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

StateBridge is a **stateful dual-model memory architecture** built on Qwen3.5-4B.

Instead of relying on Mamba for memory compression, StateBridge uses two Qwen3.5-4B models with distinct roles:

- **Updater**: Compresses continuous input streams and updates a fixed-length `state_t`
- **Executor**: Reads the current `state_t` and answers queries

The core loop is:

```
state_t + chunk_t → Updater → state_{t+1}
state_t + query   → Executor → answer
```

Here `state_t` is **not** a KV cache — it's a set of fixed-length continuous memory tokens.

## Key Features

- **Explicit state**: State exists as a concrete tensor, not implicit KV cache
- **Division of labor**: Update and answer are handled by separate models
- **Bounded memory**: Input history doesn't grow indefinitely
- **Trainable semantics**: State can be trained to retain valid facts, overwrite outdated ones, and ignore noise

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    StateBridge                           │
├──────────────────────┬──────────────────────────────────┤
│      Updater         │           Executor               │
│  (Qwen3.5-4B)        │        (Qwen3.5-4B)              │
│                      │                                  │
│  Input: state_t      │   Input: state_t + query         │
│        + chunk_t     │                                  │
│                      │   Output: answer                 │
│  Output: state_{t+1} │                                  │
└──────────────────────┴──────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- CUDA 12.x (for GPU support)

### Installation

```bash
# Clone the repository
git clone https://github.com/ZXXZ1000/StateBridge.git
cd StateBridge

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

### Usage

Run the smoke test to verify the pipeline:

```bash
python scripts/pipeline/run_smoke.py --config configs/pipeline/smoke.yaml
```

## Project Structure

```
StateBridge/
├── configs/                  # Configuration files
│   ├── pipeline/             # Pipeline configurations
│   ├── prepare/              # Data preparation configs
│   └── train/                # Training configurations
├── data/                     # Dataset storage (git-ignored)
├── docs/                     # Documentation
├── models/                   # Model weights (git-ignored)
├── scripts/                  # Executable scripts
│   ├── eval/                 # Evaluation scripts
│   ├── prepare/              # Data preparation scripts
│   ├── setup/                # Environment setup
│   └── train/                # Training scripts
├── src/statebridge/          # Main source code
│   ├── data/                 # Data loading utilities
│   ├── executor/             # Executor model
│   ├── training/             # Training utilities
│   └── updater/              # Updater model
├── artifacts/                # Training artifacts (git-ignored)
├── pyproject.toml            # Project configuration
└── requirements.txt          # Python dependencies
```

## Available Scripts

### Environment Setup

```bash
bash scripts/setup/bootstrap_env.sh
source .venv/bin/activate
```

### Data Preparation

```bash
python scripts/prepare/migrate_resources.py
python scripts/prepare/prepare_personamem.py
python scripts/prepare/extract_updater_states.py
```

### Training

```bash
python scripts/train/train_updater.py --config configs/train/updater_smoke.yaml
python scripts/train/train_executor.py --config configs/train/executor_smoke.yaml
```

### Evaluation

```bash
python scripts/eval/eval_updater.py
python scripts/eval/eval_executor.py
```

### Full Pipeline

```bash
python scripts/pipeline/run_smoke.py --config configs/pipeline/smoke.yaml
```

## Current Status

- [x] Resource migration to `models/` and `data/`
- [x] PersonaMem-v2 trajectory / update task restructuring
- [x] Updater smoke training
- [x] Updater state extraction
- [x] Executor smoke training

## Training Data

This project uses **PersonaMem-v2** as the primary training source. See [docs/03_personamem_training.md](docs/03_personamem_training.md) for details.

## Documentation

Comprehensive documentation is available in the `docs/` directory:

- [Path Layout](docs/01_path_layout.md)
- [Architecture](docs/02_architecture.md)
- [Training Strategy](docs/07_training_strategy.md)
- [State Interface](docs/08_state_interface.md)

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{statebridge2026,
  title = {StateBridge: A Stateful Dual-Model Memory Architecture},
  year = {2026},
  url = {https://github.com/ZXXZ1000/StateBridge}
}
```
