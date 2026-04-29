# Shooter Environment

Shooter is a small PufferLib environment for testing fast RL iteration on a 2D aiming task. The agent moves around a normalized arena, turns toward a target, and decides when to shoot. Obstacles can block line of sight.

The main implementation is the C environment in `ocean/shooter/shooter.h`. The Python/NumPy implementation in `ocean/shooter_pybench/` is a readable baseline for benchmarking the same design at a higher level.

## Files

- `ocean/shooter/shooter.h`: core C state, reset, step, observation, reward, geometry, and render logic.
- `ocean/shooter/binding.c`: PufferLib vector-env binding.
- `ocean/shooter/shooter.py`: Python metadata and helper commands.
- `ocean/shooter_pybench/env.py`: batched Python/NumPy baseline environment.
- `ocean/shooter_pybench/benchmark.py`: benchmark runner for the Python baseline.
- `tests/test_shooter_env.py`: focused C tests through a small ctypes shim.
- `config/shooter.ini`: default training and environment configuration.

## Setup

From the repo root:

```bash
uv sync
```

If the local virtualenv is missing or stale, rebuild it with:

```bash
uv sync --reinstall
```

## Build

Build the CPU-compatible PufferLib extension:

```bash
./build.sh shooter --cpu
```

Build the native CUDA/PufferLib extension:

```bash
./build.sh shooter --float
```

The build script prefers `.venv/bin/python` when it exists. To force a specific interpreter:

```bash
PYTHON=/path/to/python ./build.sh shooter --cpu
```

## Tests

Run the focused shooter test suite:

```bash
uv run pytest -q tests/test_shooter_env.py
```

Expected result:

```text
7 passed
```

## Python Baseline Benchmark

Run the Python/NumPy environment-only benchmark using the same default workload as `config/shooter.ini`:

```bash
uv run python -m ocean.shooter_pybench.benchmark \
  --mode env \
  --num-envs 8192 \
  --steps 1000 \
  --warmup-steps 100 \
  --num-obstacles 2 \
  --target-mode 0 \
  --progress 2
```

A shorter smoke version:

```bash
uv run python -m ocean.shooter_pybench.benchmark \
  --mode env \
  --num-envs 4096 \
  --steps 100 \
  --warmup-steps 10 \
  --num-obstacles 2 \
  --target-mode 0 \
  --progress 0
```

For the simplified stationary/no-obstacle workload:

```bash
uv run python -m ocean.shooter_pybench.benchmark \
  --mode env \
  --num-envs 4096 \
  --steps 100 \
  --warmup-steps 10 \
  --num-obstacles 0 \
  --target-mode 3 \
  --progress 0
```

On this machine, the simplified Python baseline is about `90K-100K` steps per second.

## PufferLib Training Smoke Runs

After building the CPU extension:

```bash
./build.sh shooter --cpu
uv run puffer train shooter \
  --slowly \
  --train.total-timesteps 8192 \
  --vec.total-agents 128 \
  --train.minibatch-size 1024 \
  --train.horizon 32 \
  --checkpoint-interval 999999
```

After building the native CUDA extension:

```bash
./build.sh shooter --float
uv run puffer train shooter \
  --train.total-timesteps 1048576 \
  --checkpoint-interval 999999
```

The native path is the performance path used for the fast C environment comparison. The dashboard reports `SPS`; on the benchmark workload this is intended to be compared against the Python baseline above. On the current development machine, the native C/PufferLib path reaches roughly `2M` steps per second.

## Evaluate Or Render

Run evaluation with the PyTorch backend:

```bash
uv run puffer eval shooter --slowly
```

Run the standalone local renderer:

```bash
./build.sh shooter --local
./shooter
```

Controls in the standalone renderer:

- Hold `Left Ctrl` for manual control.
- `A`/`D` or arrow keys turn.
- Hold `Left Shift` while turning for soft turns.
- `Space` shoots.
- `W`/`S` move up/down.
- `Q`/`E` move left/right.
- `Esc` exits.

## Notes

- The Python benchmark is a baseline and presentation aid, not the source of truth for training.
- The C implementation is the env used by PufferLib.
