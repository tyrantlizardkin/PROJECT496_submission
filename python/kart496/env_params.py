"""
    File: env_params.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This module lists every environment parameter: its name,
    default, stage presets and reward mode names. Every switch and reward
    weight of the game is an ML-Agents environment parameter, a named
    float that Unity reads at the start of each episode. This module lets
    the code use readable values (reward_mode: pbrs_dense, stage: 4a) and
    converts them to floats. It copies EnvSettings.cs and StagePresets.cs.
"""

# Reward modes (RewardMode in EnvSettings.cs)
REWARD_MODES = {"sparse": 0, "naive_dense": 1, "pbrs_dense": 2}
REWARD_MODE_NAMES = {v: k for k, v in REWARD_MODES.items()}

# Opponent modes (OpponentMode in EnvSettings.cs)
OPPONENT_MODES = {"none": 0, "scripted": 1, "self_play": 2,
                  "frozen_model": 3}

# Stages (StagePresets.cs); Unity is sent the number
STAGES = {"0": 0, "1": 1, "2": 2, "3": 3, "4a": 4, "4b": 5}
STAGE_LABELS = {v: k for k, v in STAGES.items()}

# Circuits (TrackCatalog.cs). "mix" spreads the training circuits over the
# areas; hook is held out to test driving a circuit never trained on
TRACKS = {"mix": -1, "circuit": 0, "kidney": 1, "esses": 2, "delta": 3,
          "hook": 4}
TRACK_NAMES = {v: k for k, v in TRACKS.items()}
TRAINING_TRACKS = ["circuit", "kidney", "esses", "delta"]
HELD_OUT_TRACKS = ["hook"]

# The default value of every environment parameter, as in EnvSettings.cs.
# Feature switches use -1 for "decide from the stage preset"
DEFAULTS = {
    "stage": 0,
    "track": 0,
    "feature_tight_turns": -1,
    "feature_cliffs": -1,
    "feature_jump": -1,
    "feature_items": -1,
    "opponent_mode": -1,
    "paint_charge": 0,
    "paint_cliff": 0,
    "paint_jump": 0,
    "paint_horizon": 40.0,
    "laps_per_episode": 2,
    "episode_time_limit": 120.0,
    "random_grid_slot": 1,
    "random_start_checkpoint": 1,
    "decision_period": 5,
    "num_areas": 8,
    "cache_respawn_delay": 3.0,
    "item_weight_boost": 1.0,
    "item_weight_shot": 1.0,
    "item_weight_pulse": 1.0,
    "scripted_use_items": 1,
    "reward_mode": 1,
    "gamma": 0.99,
    "r_lap_bonus": 1.0,
    "r_place_bonus": 1.0,
    "r_elimination_penalty": -10.0,
    "r_time_penalty_per_sec": -0.01,
    "r_progress_per_m": 0.002,
    "r_charge_zone_per_sec": 0.1,
    "r_item_pickup": 0.5,
    "r_overtake": 0.5,
    "r_wall_per_sec": -0.05,
    "r_knockout": 0.0,
    "r_spin_out": 0.0,
    "knockout_window": 3.0,
    "pbrs_w_progress": 0.002,
    "pbrs_w_meter": 0.2,
    "pbrs_w_item": 0.2,
    "pbrs_w_rank": 0.2,
}

# Reward term names in the order of RewardTerm in RewardCalculator.cs. The
# TensorBoard tags are "Reward/<name>" and the JSON keys are "r_<name>"
REWARD_TERMS = [
    "Lap", "Place", "Elimination", "Time",
    "Progress", "ChargeZone", "Item", "Overtake", "Wall",
    "PbrsProgress", "PbrsMeter", "PbrsItem", "PbrsRank",
    "Knockout", "SpinOut",
]


def stage_features(stage):
    """
    Lists what a stage switches on by itself (StagePresets.ForStage).

    [stage]: The stage number (4 = 4a, 5 = 4b).

    Returns: A dictionary of feature name -> True/False.
    """
    return {
        "tight_turns": stage >= 1,
        "cliffs": stage >= 2,
        "jump": stage >= 2,
        "items": stage >= 3,
        "scripted_opponents": stage == 4,
        "self_play": stage >= 5,
    }


def is_solo_stage(stage):
    """
    Checks whether a stage has one car per area (stages 0 to 3).

    [stage]: The stage number.

    Returns: True for a solo stage.
    """
    return stage < STAGES["4a"]


def to_float(key, value):
    """
    Converts one readable parameter value to the float Unity expects.
    Accepts numbers, True/False, and the names used in the config files
    (reward_mode: pbrs_dense, stage: 4a, opponent_mode: scripted).

    [key]: The parameter name.
    [value]: The readable value.

    Returns: The value as a float.
    """
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str):
        text = value.strip().lower()
        if key == "reward_mode" and text in REWARD_MODES:
            return float(REWARD_MODES[text])
        if key == "stage" and text in STAGES:
            return float(STAGES[text])
        if key == "opponent_mode" and text in OPPONENT_MODES:
            return float(OPPONENT_MODES[text])
        if key == "track" and text in TRACKS:
            return float(TRACKS[text])
        if text in ("true", "on", "yes"):
            return 1.0
        if text in ("false", "off", "no"):
            return 0.0
        try:
            return float(text)
        except ValueError:
            raise ValueError("Cannot convert environment parameter %s=%r "
                             "to a number" % (key, value))
    return float(value)


def resolve(params, strict=True):
    """
    Converts a dictionary of readable parameters to floats. With strict on
    (the default) an unknown key is an error, which catches typos in config
    files before a long training run silently ignores a setting.

    [params]: A dictionary of parameter name -> readable value.
    [strict]: True to reject unknown parameter names.

    Returns: A dictionary of parameter name -> float.
    """
    resolved = {}
    for key, value in params.items():
        if strict and key not in DEFAULTS:
            raise KeyError(
                "Unknown environment parameter %r. Known keys: %s"
                % (key, ", ".join(sorted(DEFAULTS)))
            )
        resolved[key] = to_float(key, value)
    return resolved


def reward_mode_name(params):
    """
    Finds the reward mode in a parameter dictionary.

    [params]: A dictionary of parameters.

    Returns: The reward mode name (the default if it is not set).
    """
    value = int(round(to_float(
        "reward_mode", params.get("reward_mode", DEFAULTS["reward_mode"]))))
    return REWARD_MODE_NAMES.get(value, str(value))


def stage_label(params):
    """
    Finds the stage in a parameter dictionary.

    [params]: A dictionary of parameters.

    Returns: The stage label ("0".."3", "4a", "4b"; default if not set).
    """
    value = int(round(to_float("stage",
                               params.get("stage", DEFAULTS["stage"]))))
    return STAGE_LABELS.get(value, str(value))


def track_name(params):
    """
    Finds the circuit in a parameter dictionary.

    [params]: A dictionary of parameters.

    Returns: The circuit name ("circuit", "hook", "mix", ...; default if
             not set).
    """
    value = int(round(to_float("track",
                               params.get("track", DEFAULTS["track"]))))
    return TRACK_NAMES.get(value, str(value))
