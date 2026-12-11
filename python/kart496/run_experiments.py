"""
    File: run_experiments.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program turns an experiment matrix (a YAML file in
    configs/matrices/ listing run variants and seeds) into mlagents-learn
    training runs. For each run it builds the full trainer YAML (base
    config, environment parameters, curriculum, step budget), saves a
    record for reproducing it (config, seed, git commit, package versions,
    command line), starts mlagents-learn, skips runs that already finished
    and resumes interrupted ones. --parallel-runs runs several at once.
"""
import argparse
import concurrent.futures
import copy
import datetime
import json
import platform
import queue
import subprocess
import sys
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

import yaml

from . import env_params, paths
from .obs_layout import BEHAVIOR_NAME

# Packages whose versions are saved in every run's record
SNAPSHOT_PACKAGES = [
    "mlagents", "mlagents-envs", "torch", "numpy", "onnx", "onnxruntime",
    "tensorboard", "protobuf", "grpcio", "kart496",
]

# Extra ports kept free for each run going at once, beyond its num_envs
PORT_MARGIN = 10

# mlagents-learn prints this warning every time an episode ends, because
# Unity sends episode statistics on the kart496 side channel and plain
# mlagents-learn does not listen to it (only this package's Python
# environments read it; the learning curves come from TensorBoard instead).
# It comes hundreds of times a second, so it is filtered out.
NOISY_LINE = "Unknown side channel data received"


@dataclass
class RunSpec:
    """
    A class representing one training run: a matrix variant with one seed.
    """

    run_id: str
    matrix: str
    variant: str
    seed: int
    trainer_config: Path
    max_steps: int
    env_params: dict = field(default_factory=dict)
    curriculum: dict = None
    trainer_overrides: dict = field(default_factory=dict)
    # The run id whose model this run starts from
    initialize_from: str = None


def deep_merge(base, extra):
    """
    Merges two dictionaries; nested dictionaries are merged, not replaced.

    [base]: The starting dictionary (not changed).
    [extra]: The values to merge in (may be None).

    Returns: A new merged dictionary.
    """
    merged = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_matrix(path):
    """
    Reads a matrix YAML file and checks its basic shape.

    [path]: The matrix file.

    Returns: The matrix as a dictionary.
    """
    with open(path, "r", encoding="utf-8") as handle:
        matrix = yaml.safe_load(handle)
    if not isinstance(matrix, dict) or "runs" not in matrix:
        raise ValueError("%s is not an experiment matrix (no 'runs' list)."
                         % path)
    matrix.setdefault("name", Path(path).stem)
    matrix.setdefault("defaults", {})
    return matrix


def expand_matrix(matrix, matrix_dir):
    """
    Expands a matrix into one RunSpec per variant and seed. A run's own
    settings override the matrix defaults; env_params and
    trainer_overrides are merged key by key.

    [matrix]: The matrix dictionary from load_matrix.
    [matrix_dir]: The matrix file's folder (relative paths start here).

    Returns: A list of RunSpec.
    """
    defaults = matrix.get("defaults", {})
    specs = []
    for run in matrix["runs"]:
        if "name" not in run:
            raise ValueError("Every run in a matrix needs a 'name'.")
        settings = deep_merge(defaults, run)
        if "trainer_config" not in settings:
            raise ValueError("Run %r has no trainer_config (set it in "
                             "defaults)." % run["name"])
        trainer_config = Path(settings["trainer_config"])
        if not trainer_config.is_absolute():
            trainer_config = (matrix_dir / trainer_config).resolve()
        # Check the parameter names now, so a typo fails before anything
        # is started
        env_params.resolve(settings.get("env_params", {}))
        for seed in settings.get("seeds", [1]):
            specs.append(
                RunSpec(
                    run_id="%s_%s_s%d" % (matrix["name"], run["name"],
                                          int(seed)),
                    matrix=matrix["name"],
                    variant=run["name"],
                    seed=int(seed),
                    trainer_config=trainer_config,
                    max_steps=settings.get("max_steps"),
                    env_params=dict(settings.get("env_params", {})),
                    curriculum=settings.get("curriculum"),
                    trainer_overrides=dict(
                        settings.get("trainer_overrides", {})),
                    initialize_from=(
                        str(settings["initialize_from"]).format(
                            seed=int(seed))
                        if settings.get("initialize_from") else None),
                )
            )
    ids = [spec.run_id for spec in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate run ids in matrix %s." % matrix["name"])
    return specs


def build_curriculum(curriculum):
    """
    Builds the ML-Agents curriculum block for one environment parameter.
    The input (from a matrix file) looks like:

        curriculum:
          parameter: stage
          measure: progress          # "progress" (default) or "reward"
          min_lesson_length: 0
          signal_smoothing: false
          lessons:
            - {value: 0, threshold: 0.15}
            - {value: 1, threshold: 0.35}
            - {value: 2, threshold: 0.60}
            - {value: 3}             # the last lesson has no threshold

    With measure: progress, a lesson ends when steps / max_steps passes its
    threshold, so after a fixed number of steps. That is the default
    because a reward threshold means different things under different
    reward modes (they pay different amounts for the same driving), so it
    would not be a fair rule for comparing them. measure: reward can be
    used for runs with a single mode.

    [curriculum]: The curriculum dictionary from the matrix.

    Returns: The block for environment_parameters.
    """
    lessons = curriculum.get("lessons", [])
    if not lessons:
        raise ValueError("A curriculum needs at least one lesson.")
    parameter = curriculum.get("parameter", "stage")
    measure = curriculum.get("measure", "progress")
    block = []
    for index, lesson in enumerate(lessons):
        entry = {
            "name": "%s_%s" % (parameter, lesson["value"]),
            "value": env_params.to_float(parameter, lesson["value"]),
        }
        is_last = index == len(lessons) - 1
        # Every lesson but the last needs a rule for when it ends
        if not is_last:
            if "threshold" not in lesson:
                raise ValueError("Lesson %d needs a threshold (only the last "
                                 "one may omit it)." % index)
            entry["completion_criteria"] = {
                "measure": measure,
                "behavior": BEHAVIOR_NAME,
                "signal_smoothing": bool(curriculum.get("signal_smoothing",
                                                        False)),
                "min_lesson_length": int(curriculum.get("min_lesson_length",
                                                        0)),
                "threshold": float(lesson["threshold"]),
            }
        block.append(entry)
    return {parameter: {"curriculum": block}}


def resolve_trainer_config(spec, options):
    """
    Builds the complete trainer YAML content for one run.

    [spec]: The RunSpec.
    [options]: The parsed command-line options.

    Returns: The config as a dictionary.
    """
    with open(spec.trainer_config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if BEHAVIOR_NAME not in config.get("behaviors", {}):
        raise ValueError("%s has no behavior named %r."
                         % (spec.trainer_config, BEHAVIOR_NAME))

    behavior = deep_merge(config["behaviors"][BEHAVIOR_NAME],
                          spec.trainer_overrides)
    max_steps = (options.max_steps if options.max_steps is not None
                 else spec.max_steps)
    if max_steps is not None:
        behavior["max_steps"] = int(max_steps)
    config["behaviors"][BEHAVIOR_NAME] = behavior

    # Environment parameters: whatever the trainer file has, then the
    # matrix's values
    parameters = dict(config.get("environment_parameters") or {})
    requested = dict(spec.env_params)
    if options.num_areas is not None:
        requested["num_areas"] = options.num_areas
    parameters.update(env_params.resolve(requested))
    if spec.curriculum:
        parameters.update(build_curriculum(spec.curriculum))
    # The potential-based shaping in Unity must use the trainer's discount
    gamma = behavior.get("reward_signals", {}).get("extrinsic", {}).get(
        "gamma", 0.99)
    parameters.setdefault("gamma", float(gamma))
    config["environment_parameters"] = parameters

    env_path = paths.resolve_env_path(options.env)
    config["env_settings"] = {
        "env_path": env_path or None,
        "num_envs": options.num_envs if env_path else 1,
        "base_port": options.base_port,
        "seed": spec.seed,
        "timeout_wait": options.timeout_wait,
    }
    config["engine_settings"] = {
        "time_scale": options.time_scale,
        "no_graphics": bool(env_path) and not options.graphics,
    }
    config["torch_settings"] = {"device": options.device}
    return config


def git_info(repo):
    """
    Finds the current commit and whether there are uncommitted changes.

    [repo]: The repository folder.

    Returns: {"commit": ..., "dirty": ...} ("unknown" outside git).
    """

    def _git(*args):
        return subprocess.run(
            ["git", "-C", str(repo)] + list(args), capture_output=True,
            text=True, check=True
        ).stdout.strip()

    try:
        return {"commit": _git("rev-parse", "HEAD"),
                "dirty": bool(_git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def package_versions():
    """
    Looks up the installed version of each package in SNAPSHOT_PACKAGES.

    Returns: A dictionary of package -> version.
    """
    versions = {}
    for name in SNAPSHOT_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def build_snapshot(spec, config, command):
    """
    Builds the record of a run: everything needed to reproduce it, and to
    label it later.

    [spec]: The RunSpec.
    [config]: The complete trainer config.
    [command]: The command line that starts it.

    Returns: The record as a dictionary.
    """
    resolved_params = {
        key: value
        for key, value in config["environment_parameters"].items()
        if not isinstance(value, dict)
    }
    return {
        "run_id": spec.run_id,
        "matrix": spec.matrix,
        "variant": spec.variant,
        "seed": spec.seed,
        "algorithm": str(config["behaviors"][BEHAVIOR_NAME].get(
            "trainer_type", "ppo")).upper(),
        "reward_mode": env_params.reward_mode_name(resolved_params),
        "stage": final_stage_label(spec, resolved_params),
        "env_params": resolved_params,
        "curriculum": spec.curriculum,
        "max_steps": config["behaviors"][BEHAVIOR_NAME].get("max_steps"),
        "trainer_config_source": str(spec.trainer_config),
        "resolved_config": config,
        "command": command,
        "git": git_info(paths.PROJECT_ROOT),
        "packages": package_versions(),
        "python": sys.version,
        "platform": platform.platform(),
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def final_stage_label(spec, resolved_params):
    """
    Finds the stage a run ends in: the last curriculum lesson if there is
    one, otherwise the fixed stage.

    [spec]: The RunSpec.
    [resolved_params]: The run's environment parameters.

    Returns: The stage label, e.g. "3" or "4a".
    """
    if spec.curriculum and spec.curriculum.get("parameter",
                                               "stage") == "stage":
        last = spec.curriculum["lessons"][-1]["value"]
        return env_params.stage_label({"stage": last})
    return env_params.stage_label(resolved_params)


def run_status(results_dir, run_id):
    """
    Finds how far a run got:
        completed: ML-Agents wrote <results>/<run_id>/Kart.onnx, which it
                   does when a run reaches its step budget (or is stopped
                   cleanly).
        partial:   the run folder has a training checkpoint, so it can be
                   resumed.
        stale:     the run folder exists but holds no checkpoint and no
                   TensorBoard log (it died at start-up); it is restarted
                   from scratch, since nothing can be lost.
        blocked:   the run folder holds TensorBoard logs but no checkpoint
                   to resume from. Restarting would delete those logs, so
                   it needs --overwrite.
        new:       there is no run folder yet.

    [results_dir]: The results folder.
    [run_id]: The run's name.

    Returns: One of the statuses above.
    """
    run_dir = results_dir / run_id
    if (run_dir / (BEHAVIOR_NAME + ".onnx")).exists():
        return "completed"
    if (run_dir / BEHAVIOR_NAME / "checkpoint.pt").exists():
        return "partial"
    if run_dir.exists():
        has_logs = any(run_dir.rglob("events.out.tfevents.*"))
        return "blocked" if has_logs else "stale"
    return "new"


def build_command(spec, config_path, options, status, base_port):
    """
    Builds the mlagents-learn command line for one run. The YAML already
    has every setting; the important ones are repeated as flags so the
    command is readable in the logs (flags win over the YAML).
    "python -m mlagents.trainers.learn" is the same program as
    mlagents-learn but always uses this Python environment.

    [spec]: The RunSpec.
    [config_path]: The run's complete YAML file.
    [options]: The parsed command-line options.
    [status]: The run's status from run_status.
    [base_port]: The first port this run may use.

    Returns: The command as a list of strings.
    """
    env_path = paths.resolve_env_path(options.env)
    command = [
        sys.executable, "-m", "mlagents.trainers.learn", str(config_path),
        "--run-id", spec.run_id,
        "--seed", str(spec.seed),
        "--results-dir", str(options.results_dir),
        "--base-port", str(base_port),
        "--time-scale", str(options.time_scale),
        "--torch-device", options.device,
        "--timeout-wait", str(options.timeout_wait),
    ]
    if env_path:
        command += ["--env", env_path, "--num-envs", str(options.num_envs)]
        if not options.graphics:
            command.append("--no-graphics")
    if options.force or status == "stale":
        command.append("--force")
    elif status == "partial":
        command.append("--resume")
    if spec.initialize_from and "--resume" not in command:
        # A fine-tune starts from another run's model; a resumed run
        # continues from its own
        command += ["--initialize-from", spec.initialize_from]
    return command


def launch_run(spec, options, base_port, quiet):
    """
    Prepares and runs one training run.

    [spec]: The RunSpec.
    [options]: The parsed command-line options.
    [base_port]: The first port this run may use.
    [quiet]: True to send the output to a log file instead of the screen.

    Returns: The process's exit code (0 = ok).
    """
    results_dir = options.results_dir
    status = run_status(results_dir, spec.run_id)
    if status == "completed" and not options.force:
        print("[skip] %s is already complete." % spec.run_id)
        return 0
    if status == "blocked" and not options.force:
        # Never delete results without being told to
        print("[refuse] %s has TensorBoard logs but no checkpoint to resume "
              "from. Restarting would "
              "delete them. Use a new run name, or pass --overwrite to "
              "restart it." % spec.run_id)
        return 1

    # A fine-tune needs the run it starts from to be finished
    if spec.initialize_from and (status != "partial" or options.force):
        source = run_status(results_dir, spec.initialize_from)
        if source != "completed":
            print("[wait] %s fine-tunes %s, which is %s, not completed. Run "
                  "it first."
                  % (spec.run_id, spec.initialize_from, source))
            return 1

    config = resolve_trainer_config(spec, options)
    config["env_settings"]["base_port"] = base_port
    snapshot_dir = paths.snapshot_dir(results_dir, spec.run_id)
    config_path = snapshot_dir / "resolved_config.yaml"
    command = build_command(spec, config_path, options, status, base_port)

    action = "resume" if (status == "partial" and not options.force) \
        else "start"
    print("[%s] %s\n       %s" % (action, spec.run_id, " ".join(command)))
    if options.dry_run:
        return 0

    # Save the YAML and the run's record before starting
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    with open(snapshot_dir / "snapshot.json", "w",
              encoding="utf-8") as handle:
        json.dump(build_snapshot(spec, config, command), handle, indent=2)

    if quiet:
        # Runs going at once would mix their output, so each gets its own
        # log file
        with open(snapshot_dir / "console.log", "a",
                  encoding="utf-8") as log:
            returncode = run_filtered(command, log)
    else:
        returncode = run_filtered(command, sys.stdout)

    print("[done] %s exit code %d" % (spec.run_id, returncode))
    return returncode


def run_filtered(command, out):
    """
    Runs mlagents-learn and copies its output to out, minus the NOISY_LINE
    warnings.

    [command]: The command as a list of strings.
    [out]: Where to write the output (a file or sys.stdout).

    Returns: The process's exit code.
    """
    process = subprocess.Popen(command, cwd=str(paths.PYTHON_ROOT),
                               stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace")
    for line in process.stdout:
        if NOISY_LINE not in line:
            out.write(line)
            out.flush()
    return process.wait()


def run_all(specs, options):
    """
    Runs every RunSpec, one at a time or a few at once.

    [specs]: The list of RunSpec.
    [options]: The parsed command-line options.

    Returns: The number of runs that failed.
    """
    env_path = paths.resolve_env_path(options.env)
    parallel = max(1, options.parallel_runs)
    if not env_path and parallel > 1:
        print("[kart496] Editor mode runs one training at a time; ignoring "
              "--parallel-runs.")
        parallel = 1
    if not env_path and not options.dry_run:
        print("[kart496] Editor mode: when mlagents-learn says it is "
              "listening, press Play in Unity "
              "(Training scene). Press Play again for each run.")

    if parallel == 1:
        return sum(1 for spec in specs
                   if launch_run(spec, options, options.base_port,
                                 quiet=False) != 0)

    # Each run going at once gets its own block of ports: one per Unity
    # copy, plus a margin
    block = options.num_envs + PORT_MARGIN
    free_ports = queue.Queue()
    for slot in range(parallel):
        free_ports.put(options.base_port + slot * block)

    def _job(spec):
        # Borrow a block of ports for this run and give it back after
        port = free_ports.get()
        try:
            return launch_run(spec, options, port, quiet=True)
        finally:
            free_ports.put(port)

    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
        codes = list(pool.map(_job, specs))
    return sum(1 for code in codes if code != 0)


def build_parser():
    """
    Builds the command-line parser.

    Returns: An argparse.ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        description="Expand an experiment matrix into mlagents-learn runs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("matrix", type=Path,
                        help="experiment matrix YAML "
                             "(configs/matrices/*.yaml)")
    parser.add_argument("--env", default="build",
                        help="'build' = Builds/Training/PROJECT496.exe, "
                             "'editor' = connect to the Unity Editor, "
                             "or a path to another build")
    parser.add_argument("--results-dir", type=Path,
                        default=paths.DEFAULT_RESULTS_DIR,
                        help="where ML-Agents writes run folders")
    parser.add_argument("--num-envs", type=int, default=2,
                        help="Unity instances per run (CPU-bound; raise it "
                             "if cores are free)")
    parser.add_argument("--num-areas", type=int, default=None,
                        help="training areas inside each Unity instance "
                             "(overrides the matrix)")
    parser.add_argument("--parallel-runs", type=int, default=1,
                        help="runs executed at the same time")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="override the step budget of every run")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="run only these seeds")
    parser.add_argument("--only", default=None,
                        help="run only run ids containing this text")
    parser.add_argument("--time-scale", type=float, default=20.0,
                        help="simulation speed-up")
    parser.add_argument("--base-port", type=int, default=5005,
                        help="first port used for Unity builds")
    parser.add_argument("--timeout-wait", type=int, default=120,
                        help="seconds to wait for Unity to connect")
    parser.add_argument("--device", default="cpu",
                        help="torch device for the trainer (cpu or cuda)")
    parser.add_argument("--graphics", action="store_true",
                        help="render the build (slower; default is "
                             "--no-graphics)")
    parser.add_argument("--overwrite", "--force", dest="force",
                        action="store_true",
                        help="restart runs from scratch, DELETING their "
                             "earlier results (without it, finished "
                             "runs are skipped and interrupted ones "
                             "resumed)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the commands without running them")
    parser.add_argument("--list", action="store_true",
                        help="list the runs of the matrix with their status "
                             "and exit")
    return parser


def main(argv=None):
    """
    The main entry point: expands the matrix and runs (or lists) its runs.

    [argv]: The command-line arguments (None = sys.argv).

    Returns: 0 if every run succeeded, otherwise 1.
    """
    options = build_parser().parse_args(argv)
    options.results_dir = Path(options.results_dir).resolve()
    matrix_path = Path(options.matrix).resolve()
    specs = expand_matrix(load_matrix(matrix_path), matrix_path.parent)

    # Keep only the runs asked for
    if options.seeds is not None:
        specs = [spec for spec in specs if spec.seed in options.seeds]
    if options.only:
        specs = [spec for spec in specs if options.only in spec.run_id]
    if not specs:
        print("No runs selected.")
        return 1

    if options.list:
        for spec in specs:
            print("%-10s %s" % (run_status(options.results_dir, spec.run_id),
                                spec.run_id))
        return 0

    env_path = paths.resolve_env_path(options.env)
    if env_path and not Path(env_path).exists() and not options.dry_run:
        print("Build not found: %s\nMake it from the PROJECT496 menu in "
              "Unity (training build) "
              "or use --env editor." % env_path)
        return 1

    failures = run_all(specs, options)
    if failures:
        print("%d run(s) failed. See the console output or "
              "results/_kart496/<run_id>/console.log." % failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
