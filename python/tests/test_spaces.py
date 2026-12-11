"""
    File: test_spaces.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program checks the state and action spaces the report
    describes: 223 observations in six sections, and five discrete action
    branches (120 joint actions). The game's layout (kart496/mdp) and the
    learner's copy of it (kart496/obs_layout.py) must agree, and the
    shipped trained models must take and give exactly these shapes.
"""
import math

import numpy as np
import onnxruntime
import pytest

from kart496 import obs_layout, paths
from kart496.mdp.agent.observation_layout import (ActionLayout,
                                                  ObservationLayout)

# The report's split of the 223 observations
SECTIONS = {"SELF_SIZE": 23, "UNDER_SIZE": 7, "RAYS_SIZE": 91,
            "PROBES_SIZE": 84, "OPPONENTS_SIZE": 15, "ITEM_SIZE": 3}

# One shipped model from each training phase
MODELS = ["final_naive_s1", "final_pbrs_s1", "rivals_pbrs_s1",
          "fights_naive_s1", "selfplay_pbrs_s1"]


def constants(source):
    """
    Collects the whole-number constants of a layout (its UPPER_CASE
    names).

    [source]: A module or a class.

    Returns: A dict from each name to its value.
    """
    return {name: value for name, value in vars(source).items()
            if name.isupper() and isinstance(value, int)}


def test_observations_add_up_to_223():
    for name, size in SECTIONS.items():
        assert getattr(ObservationLayout, name) == size, name
    assert sum(SECTIONS.values()) == ObservationLayout.TOTAL == 223


def test_the_learner_reads_what_the_game_writes():
    # Every index and size the two layouts share must be the same
    game = constants(ObservationLayout)
    learner = constants(obs_layout)
    shared = set(game) & set(learner)
    assert len(shared) > 40
    for name in shared:
        assert learner[name] == game[name], name


def test_five_action_branches_make_120_actions():
    assert list(ActionLayout.BRANCH_SIZES) == [5, 3, 2, 2, 2]
    assert list(obs_layout.BRANCH_SIZES) == [5, 3, 2, 2, 2]
    assert math.prod(ActionLayout.BRANCH_SIZES) == 120


@pytest.mark.parametrize("run", MODELS)
def test_the_trained_models_use_these_spaces(run):
    model = paths.DEFAULT_RESULTS_DIR / run / "Kart.onnx"
    session = onnxruntime.InferenceSession(str(model))
    shapes = {each.name: each.shape for each in session.get_inputs()}
    assert shapes["obs_0"][1] == 223
    # One mask value per option of every branch
    assert shapes["action_masks"][1] == 14

    feed = {"obs_0": np.zeros((1, 223), np.float32),
            "action_masks": np.ones((1, 14), np.float32)}
    names = [each.name for each in session.get_outputs()]
    outputs = dict(zip(names, session.run(None, feed)))
    branches = outputs["discrete_action_output_shape"].ravel()
    assert [int(size) for size in branches] == [5, 3, 2, 2, 2]
    assert outputs["deterministic_discrete_actions"].shape == (1, 5)
