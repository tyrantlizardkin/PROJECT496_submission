"""
    File: test_rewards.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program checks the reward rules the experiment compares,
    using the game's reward code (kart496/mdp/agent/reward_calculator.py):
    the naive bonuses can be farmed; the potential-based shaping follows
    F = gamma * Phi(s') - Phi(s) and cannot be farmed; and the wall
    penalty is the same in every mode, so the modes differ only in their
    dense terms.
"""
from kart496.mdp.agent.reward_calculator import (IntervalEvents,
                                                 PotentialState,
                                                 RewardCalculator,
                                                 RewardTerm)
from kart496.mdp.config.env_settings import EnvSettings, RewardMode


def calculator(mode, gamma=0.99, start=None):
    """
    Makes a reward calculator with the default settings, a reward mode
    and a discount, at the start of an episode.

    [mode]: A RewardMode value.
    [gamma]: The discount of the potential-based shaping.
    [start]: The PotentialState the episode starts in (distance 0 if
    None).

    Returns: The RewardCalculator.
    """
    settings = EnvSettings()
    settings.reward_mode = mode
    settings.gamma = gamma
    # No time penalty, so only the terms under test add up
    settings.time_penalty_per_second = 0.0
    result = RewardCalculator(settings)
    result.reset(start if start is not None else state(0.0))
    return result


def state(distance, meter=0.0, item=False, position=0):
    """
    Makes the state the shaping potential is computed from.

    [distance]: Metres travelled along the track.
    [meter]: The boost meter, 0 to 1.
    [item]: True when the item slot is full.
    [position]: The race position (0 when racing alone).

    Returns: The PotentialState.
    """
    s = PotentialState()
    s.distance = distance
    s.meter = meter
    s.has_item = item
    s.race_position = position
    return s


def events(seconds=0.1, charge=0.0, pickups=0, wall=0.0):
    """
    Makes the events of one decision interval.

    [seconds]: The length of the interval.
    [charge]: Seconds spent in the charge zone.
    [pickups]: Items picked up.
    [wall]: Seconds spent touching a wall.

    Returns: The IntervalEvents.
    """
    ev = IntervalEvents()
    ev.seconds = seconds
    ev.charge_zone_seconds = charge
    ev.pickups = pickups
    ev.wall_seconds = wall
    return ev


def new_terms():
    # One slot per reward term, filled in by score()
    return [0.0] * RewardCalculator.TERM_COUNT


def test_naive_pays_for_parking_and_for_circling_a_cache():
    calc = calculator(RewardMode.NAIVE_DENSE)
    terms = new_terms()
    # 10 seconds parked in the charge zone, not moving
    parked = sum(calc.score(events(charge=0.1), state(0.0, 1.0), False,
                            terms) for step in range(100))
    # The same cache collected 10 times as it respawns
    circling = sum(calc.score(events(seconds=3.0, pickups=1),
                              state(0.0, 0.0, True), False, terms)
                   for lap in range(10))
    assert parked > 0.0
    assert circling > 0.0


def test_pbrs_follows_the_formula():
    before = state(100.0, 0.4, False, 3)
    after = state(104.0, 0.5, True, 2)
    calc = calculator(RewardMode.PBRS_DENSE, 0.9, before)
    terms = new_terms()
    calc.score(events(charge=0.1, pickups=1), after, False, terms)
    shaped = (terms[RewardTerm.PBRS_PROGRESS] + terms[RewardTerm.PBRS_METER]
              + terms[RewardTerm.PBRS_ITEM] + terms[RewardTerm.PBRS_RANK])
    expected = 0.9 * calc.potential(after) - calc.potential(before)
    assert abs(shaped - expected) <= 1e-5
    # The naive per-event bonuses are not paid in this mode
    assert terms[RewardTerm.CHARGE_ZONE] == 0.0
    assert terms[RewardTerm.ITEM] == 0.0


def test_pbrs_cannot_be_farmed():
    # With gamma = 1 the shaping of a whole episode adds up to
    # Phi(end) - Phi(start) = -Phi(start), whatever happened in between:
    # charging, grabbing items and swapping places earn nothing overall
    start = state(0.0, 0.25, False, 4)
    calc = calculator(RewardMode.PBRS_DENSE, 1.0, start)
    path = [state(10.0, 1.0, False, 4), state(10.0, 0.2, True, 3),
            state(4.0, 0.9, False, 4), state(30.0, 1.0, True, 1),
            state(12.0, 0.0, False, 2)]
    total = 0.0
    for i, s in enumerate(path):
        terminal = i == len(path) - 1
        total += calc.score(events(charge=1.0, pickups=int(s.has_item)), s,
                            terminal, new_terms())
    assert abs(total + calc.potential(start)) <= 1e-4


def test_pbrs_never_pays_for_a_loop_back_to_the_same_state():
    # With gamma < 1, going up in potential and back down again costs a
    # little every time: there is no free cycle to farm
    low = state(50.0, 0.0, False)
    high = state(50.0, 1.0, True)
    calc = calculator(RewardMode.PBRS_DENSE, 0.99, low)
    total = 0.0
    for cycle in range(20):
        total += calc.score(IntervalEvents(), high, False, new_terms())
        total += calc.score(IntervalEvents(), low, False, new_terms())
    assert total < 0.0


def test_the_wall_penalty_is_the_same_in_every_mode():
    for mode in (RewardMode.SPARSE, RewardMode.NAIVE_DENSE,
                 RewardMode.PBRS_DENSE):
        calc = calculator(mode)
        terms = new_terms()
        calc.score(events(seconds=1.0, wall=1.0), state(0.0), False, terms)
        expected = EnvSettings().wall_penalty_per_second
        assert abs(terms[RewardTerm.WALL] - expected) <= 1e-6, mode
