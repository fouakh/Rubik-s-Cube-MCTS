# DeepCube

Python implementation of a Rubik's Cube solver using deep reinforcement learning, based on [McAleer et al. (2018) — *Solving the Rubik's Cube Without Human Knowledge*](https://arxiv.org/abs/1805.07470), with training stability improvements from Goldenchtein et al. (2026).

Port of [Ktakuya332C/deepcube](https://github.com/Ktakuya332C/deepcube) (C++).

## Features

- **ADI** (Autodidactic Iteration) with replay buffer and target network
- **Supervised pretraining** — warm-start with `value = 1/(1+d)` before ADI
- **Bounded Bellman targets** — values in `[0, 1]` via `v/(1+v)`
- **MCTS solver** (PUCT) with BFS solution extraction
- **Variable scramble depth** `[4, 15]` and MCTS trajectory injection during training
- Dual-head network (value + policy), BF16 + `torch.compile` on CUDA

## Installation

```bash
# Recommended: micromamba env with PyTorch CUDA 12.4
micromamba create -n deepcube python=3.11 pytorch pytorch-cuda=12.4 numpy matplotlib pytest \
    -c pytorch -c nvidia -c conda-forge -y
```

> `pip install torch` may install a CUDA version incompatible with your driver. Use the micromamba env above.

## Usage

### Training

```bash
micromamba run -n deepcube python exec/train_cube.py --device cuda \
    --iterations 2000000 --k 100 --l 25 --pretrain-epochs 1000 \
    --checkpoint-every 10000 --log-csv data/run.csv
```

Key options:

| Flag | Default | Description |
|------|---------|-------------|
| `--k` | 100 | Cubes per iteration |
| `--l` | 25 | Max scramble depth |
| `--l-min` | 4 | Min scramble depth |
| `--pretrain-epochs` | 0 | Supervised pretraining epochs (recommended: 1000) |
| `--buffer-size` | 25000 | Replay buffer size |
| `--target-update-every` | 100 | Target network sync frequency |
| `--mcts-every` | 0 | Inject MCTS trajectories every N iters (0 = off) |

Quick test run (~12 s):

```bash
micromamba run -n deepcube python exec/train_cube.py \
    --device cuda --iterations 200 --k 10 --l 10 \
    --checkpoint-every 100 --pretrain-epochs 20
```

Checkpoints are saved to `data/` (created automatically).

### Solving

```bash
micromamba run -n deepcube python exec/search_cube.py \
    --checkpoint data/model_XXXXXXXX.pt --scramble 6 --device cpu
```

> Use `--device cpu` — MCTS runs batch=1, GPU is inefficient here.

### Benchmarks

```bash
# Training speed (CPU vs GPU)
micromamba run -n deepcube python exec/benchmark.py

# Solve rate by scramble depth
micromamba run -n deepcube python exec/benchmark_solve.py \
    --checkpoint data/model_XXXXXXXX.pt --max-depth 20 --n-cubes 100 \
    --output data/benchmark.csv
```

## Architecture

```
Input(480) → Linear(4096) → ELU → Linear(2048) → ELU
  ├── Value head  : Linear(2048→512) → ELU → Linear(512→1)
  └── Policy head : Linear(2048→512) → ELU → Linear(512→12)
```

- **State**: 480-dim one-hot vector (20 cubies × 24 orientations)
- **Moves**: 12 (U/D/F/B/R/L × CW/CCW)
- **Optimizer**: RMSProp

## Tests

```bash
micromamba run -n deepcube python -m pytest tests/ -v
```

## References

- McAleer et al. (2018) — [*Solving the Rubik's Cube Without Human Knowledge*](https://arxiv.org/abs/1805.07470)
- Goldenchtein et al. (2026) — training stability improvements (replay buffer, target network, bounded Bellman targets)
- Original C++ implementation: [Ktakuya332C/deepcube](https://github.com/Ktakuya332C/deepcube)
