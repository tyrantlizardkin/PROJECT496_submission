"""
    File: evaluate.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program runs a policy (a trained model, onnx:<path>, or
    the random or scripted baseline) for K episodes on the training build
    and writes one CSV row per episode to
    eval/<label>_stage<S>_<track>_<mode>.csv. Every policy goes through
    the same loop and the same metrics, which the game measures and sends
    over a side channel: laps, lap time, falls, place, charge-zone steps,
    pickups, overtakes and each reward term.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from mlagents_envs.base_env import ActionTuple

from . import env_params, obs_layout, paths
from .envs import UnityHandle, find_behaviors, launch_unity
from .policies import Policy, make_policy
from .side_channel import derived_metrics

# The controller name Unity reports for cars driven through ML-Agents
LEARNING_CONTROLLER = "learning"

def parse_param_overrides(pairs):
    """
    Turns ["paint_cliff=1", "laps_per_episode=3"] into a dictionary.

    [pairs]: A list of "key=value" strings, or None.

    Returns: A dictionary of key -> value (as text).
    """
    overrides = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError("--param expects key=value, got %r" % pair)
        key, value = pair.split("=", 1)
        overrides[key.strip()] = value.strip()
    return overrides



def run_episodes(handle, policy, episodes, max_decisions,
                 controller=LEARNING_CONTROLLER):
    """
    Steps the environment until enough episode rows have arrived. Every
    agent of every "Kart" behavior (one in solo stages, four in self-play)
    gets its action from the policy. Rows only count for cars whose
    controller matches, so scripted opponents in stage 4a are not counted.

    [handle]: The running UnityHandle.
    [policy]: The Policy that chooses actions.
    [episodes]: How many episode rows to collect.
    [max_decisions]: A safety limit on steps, in case no episode ends.
    [controller]: Count only cars with this controller ("" = all cars).

    Returns: A list of episode dictionaries.
    """
    env = handle.env
    env.reset()
    policy.reset()
    rows = []
    wanted = controller.lower()

    for _ in range(max_decisions):
        # Every agent waiting for a decision gets one from the policy
        for behavior in find_behaviors(env):
            decision_steps, _ = env.get_steps(behavior)
            if len(decision_steps) == 0:
                continue
            obs = np.asarray(decision_steps.obs[0], dtype=np.float32)
            actions = policy.act(obs)
            env.set_actions(behavior,
                            ActionTuple(discrete=actions.astype(np.int32)))
        env.step()

        # Keep the finished episodes of the cars we are measuring
        for row in handle.stats_channel.pop_rows():
            if "parse_error" in row:
                print("[kart496] could not parse a stats line: %s"
                      % row["parse_error"])
                continue
            if wanted and str(row.get("controller", "")).lower() != wanted:
                continue
            rows.append(row)
        if len(rows) >= episodes:
            break
    else:
        print("[kart496] stopped after %d decisions with %d of %d episodes."
              % (max_decisions, len(rows), episodes))
    return rows[:episodes]


def rows_to_frame(rows, extra):
    """
    Builds the per-episode table: Unity's fields, the farming metrics
    computed from them, and labels for the run.

    [rows]: A list of episode dictionaries.
    [extra]: Labels added to every row (policy, stage, track, ...).

    Returns: A pandas DataFrame with one row per episode.
    """
    records = []
    for index, row in enumerate(rows):
        record = dict(extra)
        record["episode"] = index
        record.update(row)
        derived = derived_metrics(row)
        record["lap_completion"] = derived["Kart/LapCompletion"]
        record["zone_steps_per_lap"] = derived["Kart/ZoneStepsPerLap"]
        record["pickups_per_lap"] = derived["Kart/PickupsPerLap"]
        records.append(record)
    return pd.DataFrame.from_records(records)


def summarize(frame):
    """
    Makes a one-line console summary of an evaluation.

    [frame]: The per-episode table.

    Returns: The summary string.
    """
    if frame.empty:
        return "no episodes"
    finished_laps = frame[frame["laps"] > 0]
    lap_time = (finished_laps["lap_time"].mean() if not finished_laps.empty
                else float("nan"))
    return (
        "episodes=%d  return=%.2f  laps=%.2f  completion=%.0f%%  "
        "lap_time=%.1fs  fell=%.0f%%  "
        "zone_steps/lap=%.0f  pickups/lap=%.2f"
        % (
            len(frame), frame["return"].mean(), frame["laps"].mean(),
            100.0 * frame["lap_completion"].mean(), lap_time,
            100.0 * frame["fell"].mean(),
            frame["zone_steps_per_lap"].mean(),
            frame["pickups_per_lap"].mean(),
        )
    )


def race_params(options):
    """
    Builds the environment parameters for the evaluation races (before
    defaults are filled in).

    [options]: The parsed command-line options.

    Returns: A dictionary of readable parameters.
    """
    params = {
        "stage": options.stage,
        "track": options.track,
        "reward_mode": options.reward_mode,
        # One area, so episodes arrive one at a time
        "num_areas": 1,
        # Each race starts at a random checkpoint (Unity's random generator
        # is seeded with --seed), so a deterministic policy does not replay
        # the same race every time. Laps are counted from the start point,
        # so a lap is still one full loop and lap times stay comparable
        "random_start_checkpoint": 1,
        "random_grid_slot": 0,
        "laps_per_episode": options.laps,
    }
    params.update(parse_param_overrides(options.param))
    return params


def evaluate(options):
    """
    Runs the evaluation described by the command-line options.

    [options]: The parsed command-line options.

    Returns: The path of the CSV that was written.
    """
    params = race_params(options)
    resolved = env_params.resolve(params)

    policy = make_policy(options.policy, deterministic=not options.stochastic,
                         seed=options.seed)
    label = options.label or policy.name
    stage = env_params.stage_label(params)
    track = env_params.track_name(params)
    mode = env_params.reward_mode_name(params)

    # Enough decisions for every episode to hit the time limit, plus slack
    time_limit = resolved.get("episode_time_limit",
                              env_params.DEFAULTS["episode_time_limit"])
    decisions_per_episode = int(
        time_limit / (obs_layout.DECISION_PERIOD * obs_layout.FIXED_DT)) + 50
    max_decisions = options.episodes * decisions_per_episode * 2

    handle = launch_unity(
        env_path=paths.resolve_env_path(options.env), params=params,
        worker_id=options.worker_id, base_port=options.base_port,
        seed=options.seed, no_graphics=not options.graphics,
        time_scale=options.time_scale,
    )
    try:
        rows = run_episodes(handle, policy, options.episodes, max_decisions,
                            options.controller)
    finally:
        handle.close()

    frame = rows_to_frame(rows, {
        "policy": label, "policy_spec": options.policy, "eval_stage": stage,
        "eval_track": track, "eval_reward_mode": mode,
        "eval_seed": options.seed,
    })
    out_dir = Path(options.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / ("%s_stage%s_%s_%s.csv" % (label, stage, track, mode))
    frame.to_csv(out_path, index=False)
    print("[eval] %s: %s" % (label, summarize(frame)))
    print("[eval] wrote %s" % out_path)
    return out_path


def build_parser():
    """
    Builds the command-line parser.

    Returns: An argparse.ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate a policy for K episodes and write per-episode "
                    "metrics to CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--policy", default=None,
                        help="random | scripted | onnx:<path>")
    parser.add_argument("--suite", type=Path, default=None,
                        help="YAML file listing several evaluations to run "
                             "one after another "
                             "(configs/eval/baselines.yaml); replaces "
                             "--policy")
    parser.add_argument("--label", default=None,
                        help="name used in the CSV and plots (default: from "
                             "the policy)")
    parser.add_argument("--env", default="build",
                        help="'build', 'editor' or a path to a training "
                             "build")
    parser.add_argument("--stage", default="0",
                        choices=sorted(env_params.STAGES),
                        help="stage to evaluate on")
    parser.add_argument("--track", default="circuit",
                        choices=[t for t in env_params.TRACKS if t != "mix"],
                        help="circuit to evaluate on (hook is held out: "
                             "never trained on)")
    parser.add_argument("--reward-mode", default="naive_dense",
                        choices=sorted(env_params.REWARD_MODES),
                        help="reward mode used for the logged reward terms "
                             "(does not change behaviour)")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--laps", type=int, default=2,
                        help="laps per episode")
    parser.add_argument("--param", action="append", metavar="KEY=VALUE",
                        help="extra environment parameter")
    parser.add_argument("--seed", type=int, default=100,
                        help="evaluation seed (different from training "
                             "seeds)")
    parser.add_argument("--stochastic", action="store_true",
                        help="sample actions instead of taking the arg-max")
    parser.add_argument("--controller", default=LEARNING_CONTROLLER,
                        help="count only episodes of cars with this "
                             "controller ('' = all cars)")
    parser.add_argument("--out-dir", type=Path,
                        default=paths.DEFAULT_EVAL_DIR)
    parser.add_argument("--time-scale", type=float, default=20.0)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--base-port", type=int, default=None)
    parser.add_argument("--graphics", action="store_true",
                        help="render the build (to watch the policy)")
    return parser


def run_suite(options):
    """
    Runs every entry of a suite file, one after another. Settings in an
    entry override the command-line options.

    [options]: The parsed command-line options (options.suite is the file).
    """
    with open(options.suite, "r", encoding="utf-8") as handle:
        suite = yaml.safe_load(handle)
    defaults = suite.get("defaults", {})
    for entry in suite.get("entries", []):
        settings = dict(defaults)
        settings.update(entry)
        entry_options = copy.copy(options)
        for key, value in settings.items():
            name = key.replace("-", "_")
            if not hasattr(entry_options, name):
                raise KeyError("Unknown suite setting %r in %s"
                               % (key, options.suite))
            # Stage, track and reward mode are text on the command line, so
            # keep them as text here too
            setattr(entry_options, name,
                    str(value) if name in ("stage", "track", "reward_mode",
                                           "policy", "label")
                    else value)
        evaluate(entry_options)


def main(argv=None):
    """
    The main entry point: runs one evaluation (--policy) or a suite
    (--suite).

    [argv]: The command-line arguments (None = sys.argv).

    Returns: 0 on success.
    """
    parser = build_parser()
    options = parser.parse_args(argv)
    if options.suite is not None:
        run_suite(options)
    elif options.policy:
        evaluate(options)
    else:
        parser.error("give --policy or --suite")
    return 0


if __name__ == "__main__":
    sys.exit(main())
