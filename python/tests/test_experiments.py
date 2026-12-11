"""
    File: test_experiments.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program checks that the shipped training runs came from
    the shipped settings. The four final phases in configs/matrices are
    expanded into their runs, and each run's own record, written by
    ML-Agents when it trained (results/<run>/configuration.yaml), must
    show the same seed, step budget and starting model. It also checks
    the race settings the evaluation sends to the game.
"""
import argparse

import pytest
import yaml

from kart496 import evaluate, paths
from kart496.run_experiments import expand_matrix, load_matrix

# The phases behind the report, in training order
PHASES = ["final_stage3", "rivals_4a", "fights_4a", "selfplay_final"]


def expand(name):
    """
    Expands one experiment matrix into its runs.

    [name]: The matrix's file name in configs/matrices, without .yaml.

    Returns: A list of run specs (run_id, seed, max_steps, ...).
    """
    path = paths.CONFIG_DIR / "matrices" / (name + ".yaml")
    return expand_matrix(load_matrix(path), path.parent)


def final_runs():
    # Every run of the four final phases
    return [spec for name in PHASES for spec in expand(name)]


def test_the_phases_make_the_reported_runs():
    expected = ["%s_%s_s%d" % (phase, mode, seed)
                for phase in ("final", "rivals", "fights")
                for mode in ("naive", "pbrs") for seed in (1, 2, 3)]
    expected += ["selfplay_naive_s1", "selfplay_pbrs_s1"]
    assert sorted(spec.run_id for spec in final_runs()) == sorted(expected)


def test_each_phase_starts_from_the_same_seed_of_the_last():
    for spec in final_runs():
        if spec.initialize_from is not None:
            assert spec.initialize_from.endswith("_s%d" % spec.seed)


@pytest.mark.parametrize("spec", final_runs(), ids=lambda s: s.run_id)
def test_the_shipped_run_matches_its_settings(spec):
    folder = paths.DEFAULT_RESULTS_DIR / spec.run_id
    record = yaml.safe_load((folder / "configuration.yaml").read_text())
    assert record["env_settings"]["seed"] == spec.seed
    assert record["behaviors"]["Kart"]["max_steps"] == spec.max_steps
    started_from = record["checkpoint_settings"]["initialize_from"]
    assert started_from == spec.initialize_from
    assert (folder / "Kart.onnx").exists()


def test_every_shipped_matrix_expands():
    for path in sorted((paths.CONFIG_DIR / "matrices").glob("*.yaml")):
        specs = expand_matrix(load_matrix(path), path.parent)
        assert specs, path.name
        for spec in specs:
            assert spec.trainer_config.exists(), spec.run_id


def test_evaluation_races():
    options = argparse.Namespace(stage="3", track="hook", laps=2, param=[],
                                 reward_mode="pbrs_dense")
    race = evaluate.race_params(options)
    # One race at a time, from a random checkpoint chosen by the seed
    assert race["num_areas"] == 1
    assert race["random_start_checkpoint"] == 1
    assert race["track"] == "hook"
    assert race["laps_per_episode"] == 2
    options.param = ["episode_time_limit=150"]
    assert float(evaluate.race_params(options)["episode_time_limit"]) == 150
