# kart496: the Python side of PROJECT496

CSC 496 (Fall 2026) RL project. The game (`../Game`) and its training build (`../Builds/Training`) are a
hover-kart racer whose cars are ML-Agents agents. This package is everything outside Unity: training runs,
evaluation and log reading. It compares three rewards (sparse, naive dense, potential-based shaping), so the
reward mode is a parameter and every reward term is logged separately.

## Setup

Run `setup_python.bat` in the folder above. By hand, from this folder, with Python 3.10.1 to 3.10.12:
`py -3.10 -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`, `pip install -e .`.
Versions are pinned because `mlagents` 1.1.0 limits numpy, protobuf, grpcio and onnx (see `requirements.txt`).

## Contents

| Path | What it is |
|---|---|
| `kart496/run_experiments.py` | Expands an experiment file into `mlagents-learn` runs, records each one, resumes or skips |
| `kart496/evaluate.py` | Runs a policy (`random`, `scripted` or `onnx:<path>`) and writes one CSV row per race |
| `kart496/final_evals.py` | Reruns the report's evaluations and compares them with the shipped CSVs |
| `kart496/envs.py`, `side_channel.py` | Start the game and receive its per-race statistics |
| `kart496/policies.py`, `scripted_driver.py` | The policy types, and the waypoint-follower baseline |
| `kart496/obs_layout.py`, `env_params.py` | The 223-value observation layout, and every environment parameter with its default |
| `kart496/plots.py` | Reads TensorBoard logs for the figure scripts |
| `kart496/mdp/` | A reading copy of the game's C# environment: each file matches the C# file of the same name; visuals, menus and human input are left out; `unity.py` and `mlagents.py` stand in for the engine and ML-Agents |
| `configs/trainer/`, `matrices/`, `eval/` | PPO settings; one experiment file per phase; evaluation suites |
| `results/`, `eval/` | Each run's final model, logs and recorded settings; every evaluation race |
| `tests/` | 41 `pytest` tests that check the shipped runs and results against the report |

## Commands (from this folder with the environment active; every script has `--help`)

```
python -m kart496.run_experiments configs/matrices/final_stage3.yaml --num-envs 4 --dry-run
python -m kart496.evaluate --policy onnx:results/final_pbrs_s1/Kart.onnx --stage 3 --track hook --episodes 10
python -m kart496.final_evals --quick
pytest -q
```

`run_experiments` drives `../Builds/Training/PROJECT496.exe` and takes `--seeds`, `--only`, `--parallel-runs`,
`--list` and `--overwrite`; interrupted runs resume and finished ones are skipped. `reproduce.bat` in the
folder above wraps the figures, tests and evaluations.

## Reproducibility

Each run leaves `results/<run>/` (logs, `Kart.onnx`, ML-Agents' `configuration.yaml`) and `results/_kart496/<run>/`
(the resolved trainer config, and a snapshot of seed, parameters, package versions and command line).
Every switch and reward weight is an environment parameter listed in `kart496/env_params.py`; unknown keys
are rejected before anything launches, and `gamma` always equals the trainer's discount, since PBRS pays
F = γΦ(s′) − Φ(s). Evaluation repeats exactly on the same PC. Training does not: several Unity processes
feed the learner in a timing-dependent order, so same-seed runs are similar, not identical; hence three seeds.
