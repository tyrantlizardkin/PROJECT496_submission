"""
    File: env_config.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program reads the environment parameters. For every
    setting: if a trainer (the YAML's environment_parameters, a curriculum
    lesson) or Python (the EnvironmentParametersChannel) has sent a value,
    that value is used; otherwise the default from the EnvDefaults asset
    is. It is called at every episode start, so a curriculum lesson change
    takes effect on the next reset.
"""
from ..mlagents import Academy
from ..unity import Mathf
from .env_settings import EnvKeys


class EnvConfig:
    """
    A class holding the function that turns the defaults plus the
    trainer's environment parameters into the settings of an episode.
    """

    @staticmethod
    def resolve(defaults, use_academy):
        """
        Makes a fresh copy of the defaults with every value the Academy
        knows about overridden. With use_academy False (menu races and
        demos) the defaults are returned unchanged.

        [defaults]: The EnvSettings to start from.
        [use_academy]: True to apply the trainer's environment parameters.

        Returns: A new EnvSettings.
        """
        s = defaults.clone()
        if not use_academy:
            return s

        p = Academy.instance.environment_parameters

        s.stage = EnvConfig._int(p, EnvKeys.STAGE, s.stage)
        s.track = EnvConfig._int(p, EnvKeys.TRACK, s.track)
        s.feature_tight_turns = EnvConfig._int(
            p, EnvKeys.FEATURE_TIGHT_TURNS, s.feature_tight_turns)
        s.feature_cliffs = EnvConfig._int(p, EnvKeys.FEATURE_CLIFFS,
                                          s.feature_cliffs)
        s.feature_jump = EnvConfig._int(p, EnvKeys.FEATURE_JUMP,
                                        s.feature_jump)
        s.feature_items = EnvConfig._int(p, EnvKeys.FEATURE_ITEMS,
                                         s.feature_items)
        s.opponent_mode = EnvConfig._int(p, EnvKeys.OPPONENT_MODE,
                                         s.opponent_mode)

        s.paint_charge = EnvConfig._bool(p, EnvKeys.PAINT_CHARGE,
                                         s.paint_charge)
        s.paint_cliff = EnvConfig._bool(p, EnvKeys.PAINT_CLIFF,
                                        s.paint_cliff)
        s.paint_jump = EnvConfig._bool(p, EnvKeys.PAINT_JUMP, s.paint_jump)
        s.paint_horizon = p.get_with_default(EnvKeys.PAINT_HORIZON,
                                             s.paint_horizon)

        s.laps_per_episode = EnvConfig._int(p, EnvKeys.LAPS_PER_EPISODE,
                                            s.laps_per_episode)
        s.episode_time_limit = p.get_with_default(
            EnvKeys.EPISODE_TIME_LIMIT, s.episode_time_limit)
        s.random_grid_slot = EnvConfig._bool(p, EnvKeys.RANDOM_GRID_SLOT,
                                             s.random_grid_slot)
        s.random_start_checkpoint = EnvConfig._bool(
            p, EnvKeys.RANDOM_START_CHECKPOINT, s.random_start_checkpoint)
        s.decision_period = EnvConfig._int(p, EnvKeys.DECISION_PERIOD,
                                           s.decision_period)
        s.num_areas = EnvConfig._int(p, EnvKeys.NUM_AREAS, s.num_areas)
        s.cache_respawn_delay = p.get_with_default(
            EnvKeys.CACHE_RESPAWN_DELAY, s.cache_respawn_delay)
        s.item_weight_boost = p.get_with_default(EnvKeys.ITEM_WEIGHT_BOOST,
                                                 s.item_weight_boost)
        s.item_weight_shot = p.get_with_default(EnvKeys.ITEM_WEIGHT_SHOT,
                                                s.item_weight_shot)
        s.item_weight_pulse = p.get_with_default(EnvKeys.ITEM_WEIGHT_PULSE,
                                                 s.item_weight_pulse)
        s.scripted_use_items = EnvConfig._bool(
            p, EnvKeys.SCRIPTED_USE_ITEMS, s.scripted_use_items)
        s.knockout_bonus = p.get_with_default(EnvKeys.KNOCKOUT_BONUS,
                                              s.knockout_bonus)
        s.spin_out_bonus = p.get_with_default(EnvKeys.SPIN_OUT_BONUS,
                                              s.spin_out_bonus)
        s.knockout_window = p.get_with_default(EnvKeys.KNOCKOUT_WINDOW,
                                               s.knockout_window)

        # The reward mode is a RewardMode number
        s.reward_mode = EnvConfig._int(p, EnvKeys.REWARD_MODE,
                                       s.reward_mode)
        s.gamma = p.get_with_default(EnvKeys.GAMMA, s.gamma)
        s.lap_bonus = p.get_with_default(EnvKeys.LAP_BONUS, s.lap_bonus)
        s.place_bonus = p.get_with_default(EnvKeys.PLACE_BONUS,
                                           s.place_bonus)
        s.elimination_penalty = p.get_with_default(
            EnvKeys.ELIMINATION_PENALTY, s.elimination_penalty)
        s.time_penalty_per_second = p.get_with_default(
            EnvKeys.TIME_PENALTY_PER_SECOND, s.time_penalty_per_second)
        s.progress_per_meter = p.get_with_default(
            EnvKeys.PROGRESS_PER_METER, s.progress_per_meter)
        s.charge_zone_per_second = p.get_with_default(
            EnvKeys.CHARGE_ZONE_PER_SECOND, s.charge_zone_per_second)
        s.item_pickup_bonus = p.get_with_default(EnvKeys.ITEM_PICKUP_BONUS,
                                                 s.item_pickup_bonus)
        s.overtake_bonus = p.get_with_default(EnvKeys.OVERTAKE_BONUS,
                                              s.overtake_bonus)
        s.wall_penalty_per_second = p.get_with_default(
            EnvKeys.WALL_PENALTY_PER_SECOND, s.wall_penalty_per_second)
        s.pbrs_progress_per_meter = p.get_with_default(
            EnvKeys.PBRS_PROGRESS, s.pbrs_progress_per_meter)
        s.pbrs_meter = p.get_with_default(EnvKeys.PBRS_METER, s.pbrs_meter)
        s.pbrs_item = p.get_with_default(EnvKeys.PBRS_ITEM, s.pbrs_item)
        s.pbrs_rank = p.get_with_default(EnvKeys.PBRS_RANK, s.pbrs_rank)
        return s

    # Environment parameters are always floats on the wire; these two
    # helpers convert them

    @staticmethod
    def _int(p, key, fallback):
        """
        Reads a parameter as a whole number (rounded, halves to even).

        [p]: The Academy's EnvironmentParameters.
        [key]: The parameter's name.
        [fallback]: The value to use if it was not sent.

        Returns: The number.
        """
        # The C# passes the int fallback as a float
        return Mathf.round_to_int(p.get_with_default(key, float(fallback)))

    @staticmethod
    def _bool(p, key, fallback):
        """
        Reads a parameter as on/off (on when above 0.5).

        [p]: The Academy's EnvironmentParameters.
        [key]: The parameter's name.
        [fallback]: The value to use if it was not sent.

        Returns: True or False.
        """
        return p.get_with_default(key, 1.0 if fallback else 0.0) > 0.5
