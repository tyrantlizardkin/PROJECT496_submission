"""
    File: reward_calculator.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program computes the reward for one decision interval in
    each reward mode, keeping every term separate for logging. Sparse pays
    only the base terms (laps, place, falls, time, walls); naive dense also
    pays per event, which can be farmed on purpose; PBRS instead pays
    F = gamma * Phi(s') - Phi(s) with Phi(terminal) = 0, which telescopes
    over an episode, so circling earns nothing (Ng et al., 1999). Knockout
    and spin-out pay in every mode but default to 0.
"""
from ..config.env_settings import RewardMode


class RewardTerm:
    """
    A class listing the separately logged pieces of the reward. The order
    here is the order used in the logs and in Python.
    """

    # Base terms: present in every mode
    LAP = 0
    PLACE = 1
    ELIMINATION = 2
    TIME = 3
    # Naive dense terms: paid per event, so they can be farmed
    PROGRESS = 4
    CHARGE_ZONE = 5
    ITEM = 6
    OVERTAKE = 7
    # Wall contact: a base term (every mode pays it); it keeps index 8 so
    # the log column order does not change
    WALL = 8
    # Potential-based shaping terms: F = gamma * Phi(s') - Phi(s), one per
    # part of Phi
    PBRS_PROGRESS = 9
    PBRS_METER = 10
    PBRS_ITEM = 11
    PBRS_RANK = 12
    # Aggression incentives (any mode; their weights default to 0, so they
    # are off)
    KNOCKOUT = 13
    SPIN_OUT = 14


class IntervalEvents:
    """
    A class representing what happened to one car between two agent
    decisions.
    """

    def __init__(self):
        # Simulated time covered by the interval
        self.seconds = 0.0
        # Signed distance moved along the centerline
        self.progress_meters = 0.0
        # Time spent on the charge surface
        self.charge_zone_seconds = 0.0
        # Time spent touching a wall
        self.wall_seconds = 0.0
        # Item caches collected
        self.pickups = 0
        # Race positions gained (gains only; losses are not subtracted)
        self.positions_gained = 0
        # Laps finished in this interval
        self.laps_completed = 0
        # The car completed its last lap
        self.finished = False
        # Finishing place (1 = first), valid when finished
        self.place = 0
        # Cars in the race
        self.num_cars = 0
        # The car fell off
        self.eliminated = False
        # Rivals this car hit that then fell off within the knockout window
        self.knockouts = 0
        # Rivals this car spun out (hard nose-first contact or a shot)
        self.spin_outs = 0


class PotentialState:
    """
    A class representing the quantities the shaping potential Phi depends
    on.
    """

    def __init__(self):
        # Metres travelled along the track this episode
        self.distance = 0.0
        # Boost meter 0..1
        self.meter = 0.0
        # Item slot full
        self.has_item = False
        # 1 = leading; 0 in solo stages (no rank term)
        self.race_position = 0


class RewardCalculator:
    """
    A class that scores decision intervals for one car in the reward mode
    of its EnvSettings.
    """

    TERM_COUNT = 15

    TERM_NAMES = [
        "Lap", "Place", "Elimination", "Time",
        "Progress", "ChargeZone", "Item", "Overtake", "Wall",
        "PbrsProgress", "PbrsMeter", "PbrsItem", "PbrsRank",
        "Knockout", "SpinOut",
    ]

    def __init__(self, settings):
        self._settings = settings
        # Phi(s) of the previous decision point, kept per part so each can
        # be logged
        self._prev_phi_progress = 0.0
        self._prev_phi_meter = 0.0
        self._prev_phi_item = 0.0
        self._prev_phi_rank = 0.0

    @property
    def mode(self):
        return self._settings.reward_mode

    def reset(self, start):
        """
        Starts an episode from the car's starting state.

        [start]: The PotentialState at the start.
        """
        self._prev_phi_progress = self._phi_progress(start)
        self._prev_phi_meter = self._phi_meter(start)
        self._prev_phi_item = self._phi_item(start)
        self._prev_phi_rank = self._phi_rank(start)

    # ---- The potential Phi, split into its four parts ----
    def _phi_progress(self, s):
        return self._settings.pbrs_progress_per_meter * s.distance

    def _phi_meter(self, s):
        return self._settings.pbrs_meter * s.meter

    def _phi_item(self, s):
        return self._settings.pbrs_item if s.has_item else 0.0

    def _phi_rank(self, s):
        return (-self._settings.pbrs_rank * s.race_position
                if s.race_position > 0 else 0.0)

    def potential(self, s):
        """
        Finds the total potential of a state (the sum of the four parts).

        [s]: The PotentialState.

        Returns: Phi(s).
        """
        return (self._phi_progress(s) + self._phi_meter(s)
                + self._phi_item(s) + self._phi_rank(s))

    def score(self, ev, now, terminal, terms):
        """
        Scores one decision interval.

        [ev]: The IntervalEvents: what happened since the previous
              decision.
        [now]: The car's PotentialState at the end of the interval.
        [terminal]: True when the episode really ended here (finished or
                    eliminated). A time-limit cut-off is NOT terminal: the
                    potential is not zeroed for it.
        [terms]: A list of length TERM_COUNT that receives each term
                 (indexed by RewardTerm).

        Returns: The total reward for the interval (the sum of the terms).
        """
        if terms is None or len(terms) != RewardCalculator.TERM_COUNT:
            raise ValueError(
                "terms must have length RewardCalculator.TermCount")
        # Clear the terms
        for i in range(RewardCalculator.TERM_COUNT):
            terms[i] = 0.0

        s = self._settings

        # ---- Base terms (all modes) ----
        terms[RewardTerm.LAP] = s.lap_bonus * ev.laps_completed
        if ev.finished:
            terms[RewardTerm.PLACE] = self.place_bonus(ev.place, ev.num_cars)
        if ev.eliminated:
            terms[RewardTerm.ELIMINATION] = s.elimination_penalty
        terms[RewardTerm.TIME] = s.time_penalty_per_second * ev.seconds

        # Aggression incentives: any mode, 0 unless a run turns them on
        terms[RewardTerm.KNOCKOUT] = s.knockout_bonus * ev.knockouts
        terms[RewardTerm.SPIN_OUT] = s.spin_out_bonus * ev.spin_outs

        # The wall penalty is the same in every mode, so naive and pbrs
        # differ only in the dense / shaping terms (when it was naive-only,
        # crawling along a wall was free in pbrs mode)
        terms[RewardTerm.WALL] = s.wall_penalty_per_second * ev.wall_seconds

        # ---- Naive dense: pay per event ----
        if s.reward_mode == RewardMode.NAIVE_DENSE:
            terms[RewardTerm.PROGRESS] = (s.progress_per_meter
                                          * ev.progress_meters)
            terms[RewardTerm.CHARGE_ZONE] = (s.charge_zone_per_second
                                             * ev.charge_zone_seconds)
            terms[RewardTerm.ITEM] = s.item_pickup_bonus * ev.pickups
            terms[RewardTerm.OVERTAKE] = (s.overtake_bonus
                                          * ev.positions_gained)

        # ---- Potential-based shaping: F = gamma * Phi(s') - Phi(s) ----
        # The previous potentials are tracked in every mode so switching
        # mode is safe
        phi_progress = 0.0 if terminal else self._phi_progress(now)
        phi_meter = 0.0 if terminal else self._phi_meter(now)
        phi_item = 0.0 if terminal else self._phi_item(now)
        phi_rank = 0.0 if terminal else self._phi_rank(now)
        if s.reward_mode == RewardMode.PBRS_DENSE:
            terms[RewardTerm.PBRS_PROGRESS] = (s.gamma * phi_progress
                                               - self._prev_phi_progress)
            terms[RewardTerm.PBRS_METER] = (s.gamma * phi_meter
                                            - self._prev_phi_meter)
            terms[RewardTerm.PBRS_ITEM] = (s.gamma * phi_item
                                           - self._prev_phi_item)
            terms[RewardTerm.PBRS_RANK] = (s.gamma * phi_rank
                                           - self._prev_phi_rank)
        self._prev_phi_progress = phi_progress
        self._prev_phi_meter = phi_meter
        self._prev_phi_item = phi_item
        self._prev_phi_rank = phi_rank

        total = 0.0
        for i in range(RewardCalculator.TERM_COUNT):
            total += terms[i]
        return total

    def place_bonus(self, place, num_cars):
        """
        Finds the finishing bonus: the full bonus for first place, a linear
        share for lower places, zero for last. Zero in solo stages (there
        is no place to compete for).

        [place]: The finishing place (1 = first).
        [num_cars]: The cars in the race.

        Returns: The bonus.
        """
        if num_cars <= 1 or place < 1:
            return 0.0
        share = (num_cars - place) / (num_cars - 1)
        return self._settings.place_bonus * max(0.0, share)
