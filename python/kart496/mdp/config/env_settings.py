"""
    File: env_settings.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program holds every switch and weight of the environment
    in one place. Each field is also an ML-Agents environment parameter,
    whose name is in EnvKeys (and next to the field). The defaults live in
    the EnvDefaults asset, so the game runs with no trainer; a trainer YAML
    or the Python side channel overrides any of them (see env_config.py).
    Feature switches use -1 to mean "decide from the stage preset", 0 for
    off and 1 for on.
"""
import copy


class RewardMode:
    """
    A class listing which reward scheme is active. The number is what
    Python sends.
    """

    # Base terms only: laps, place, elimination, time
    SPARSE = 0
    # Base terms plus per-event bonuses that can be farmed
    NAIVE_DENSE = 1
    # Base terms plus potential-based shaping (Ng, Harada and Russell, 1999)
    PBRS_DENSE = 2


class OpponentMode:
    """
    A class listing who drives the other cars in a training area.
    """

    # Solo: one car per area
    NONE = 0
    # Stage 4a: three waypoint followers
    SCRIPTED = 1
    # Stage 4b: four learning agents on four teams
    SELF_PLAY = 2
    # Fallback for 4b: three cars running a fixed ONNX model
    FROZEN_MODEL = 3


class EnvSettings:
    """
    A class representing every switch and weight of the environment. The
    environment parameter name of each field is in the comment next to it.
    """

    def __init__(self):
        # Stage (curriculum preset): 0, 1, 2, 3, 4 = 4a, 5 = 4b
        self.stage = 0  # "stage"
        # Circuit (TrackCatalog): 0 CIRCUIT, 1 KIDNEY, 2 ESSES, 3 DELTA,
        # 4 HOOK (held out) in every area; -1 = training mix, each area
        # drives one of the circuits that are not held out
        self.track = 0  # "track"

        # Feature switches: -1 = from stage, 0 = off, 1 = on
        self.feature_tight_turns = -1  # "feature_tight_turns"
        self.feature_cliffs = -1  # "feature_cliffs"
        self.feature_jump = -1  # "feature_jump"
        self.feature_items = -1  # "feature_items"
        # An OpponentMode value, -1 = from stage
        self.opponent_mode = -1  # "opponent_mode"

        # Gradient paint channels
        self.paint_charge = False  # "paint_charge"
        self.paint_cliff = False  # "paint_cliff"
        self.paint_jump = False  # "paint_jump"
        # Metres before a feature at which its paint starts fading in
        self.paint_horizon = 40.0  # "paint_horizon"

        # Episodes
        self.laps_per_episode = 2  # "laps_per_episode"
        # Episode time limit in seconds of simulated time (a truncation,
        # not a failure)
        self.episode_time_limit = 120.0  # "episode_time_limit"
        self.random_grid_slot = True  # "random_grid_slot"
        # Solo stages only: start at a random checkpoint so the whole lap
        # is seen early
        self.random_start_checkpoint = True  # "random_start_checkpoint"
        # Physics steps between agent decisions; the action is held in
        # between
        self.decision_period = 5  # "decision_period"
        # Training areas created in the Training scene
        self.num_areas = 8  # "num_areas"

        # Items
        self.cache_respawn_delay = 3.0  # "cache_respawn_delay"
        # Relative chance of each item at a pickup; 0 takes it out of the
        # mix
        self.item_weight_boost = 1.0  # "item_weight_boost"
        self.item_weight_shot = 1.0  # "item_weight_shot"
        self.item_weight_pulse = 1.0  # "item_weight_pulse"
        # Scripted cars use their items: boost on a straight, shot when a
        # car is ahead, pulse when one is close
        self.scripted_use_items = True  # "scripted_use_items"

        # Reward mode: 0 sparse, 1 naive dense, 2 potential-based dense
        self.reward_mode = RewardMode.NAIVE_DENSE  # "reward_mode"
        # Discount used by the potential-based shaping. Must equal the
        # trainer's gamma
        self.gamma = 0.99  # "gamma"

        # Base reward terms (all modes)
        self.lap_bonus = 1.0  # "r_lap_bonus"
        # Bonus for first place; lower places get a linear share, last
        # place gets 0
        self.place_bonus = 1.0  # "r_place_bonus"
        # Reward for falling off. Deliberately far below any other outcome
        self.elimination_penalty = -10.0  # "r_elimination_penalty"
        self.time_penalty_per_second = -0.01  # "r_time_penalty_per_sec"
        # Penalty per second touching a wall. A base term: the same in
        # every reward mode
        self.wall_penalty_per_second = -0.05  # "r_wall_per_sec"

        # Naive dense terms (the farmable ones)
        self.progress_per_meter = 0.002  # "r_progress_per_m"
        self.charge_zone_per_second = 0.1  # "r_charge_zone_per_sec"
        self.item_pickup_bonus = 0.5  # "r_item_pickup"
        self.overtake_bonus = 0.5  # "r_overtake"

        # Aggression incentives (all modes; 0 = off)
        # Paid to a car when a rival it hit (nose-first contact, shot or
        # pulse) falls off within the knockout window
        self.knockout_bonus = 0.0  # "r_knockout"
        # Paid to a car each time it spins a rival out (hard nose-first
        # contact or a shot)
        self.spin_out_bonus = 0.0  # "r_spin_out"
        # Seconds after a hit during which a fall still counts as that
        # hit's knockout
        self.knockout_window = 3.0  # "knockout_window"

        # Potential-based shaping weights: Phi = sum of these terms
        self.pbrs_progress_per_meter = 0.002  # "pbrs_w_progress"
        self.pbrs_meter = 0.2  # "pbrs_w_meter"
        self.pbrs_item = 0.2  # "pbrs_w_item"
        self.pbrs_rank = 0.2  # "pbrs_w_rank"

    def clone(self):
        # A field-by-field copy (every field is a plain value)
        return copy.copy(self)


class EnvKeys:
    """
    A class holding the environment parameter names. Python and the
    trainer YAMLs use exactly these strings.
    """

    STAGE = "stage"
    TRACK = "track"
    FEATURE_TIGHT_TURNS = "feature_tight_turns"
    FEATURE_CLIFFS = "feature_cliffs"
    FEATURE_JUMP = "feature_jump"
    FEATURE_ITEMS = "feature_items"
    OPPONENT_MODE = "opponent_mode"
    PAINT_CHARGE = "paint_charge"
    PAINT_CLIFF = "paint_cliff"
    PAINT_JUMP = "paint_jump"
    PAINT_HORIZON = "paint_horizon"
    LAPS_PER_EPISODE = "laps_per_episode"
    EPISODE_TIME_LIMIT = "episode_time_limit"
    RANDOM_GRID_SLOT = "random_grid_slot"
    RANDOM_START_CHECKPOINT = "random_start_checkpoint"
    DECISION_PERIOD = "decision_period"
    NUM_AREAS = "num_areas"
    CACHE_RESPAWN_DELAY = "cache_respawn_delay"
    ITEM_WEIGHT_BOOST = "item_weight_boost"
    ITEM_WEIGHT_SHOT = "item_weight_shot"
    ITEM_WEIGHT_PULSE = "item_weight_pulse"
    SCRIPTED_USE_ITEMS = "scripted_use_items"
    KNOCKOUT_BONUS = "r_knockout"
    SPIN_OUT_BONUS = "r_spin_out"
    KNOCKOUT_WINDOW = "knockout_window"
    REWARD_MODE = "reward_mode"
    GAMMA = "gamma"
    LAP_BONUS = "r_lap_bonus"
    PLACE_BONUS = "r_place_bonus"
    ELIMINATION_PENALTY = "r_elimination_penalty"
    TIME_PENALTY_PER_SECOND = "r_time_penalty_per_sec"
    PROGRESS_PER_METER = "r_progress_per_m"
    CHARGE_ZONE_PER_SECOND = "r_charge_zone_per_sec"
    ITEM_PICKUP_BONUS = "r_item_pickup"
    OVERTAKE_BONUS = "r_overtake"
    WALL_PENALTY_PER_SECOND = "r_wall_per_sec"
    PBRS_PROGRESS = "pbrs_w_progress"
    PBRS_METER = "pbrs_w_meter"
    PBRS_ITEM = "pbrs_w_item"
    PBRS_RANK = "pbrs_w_rank"
