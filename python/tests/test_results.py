"""
    File: test_results.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program recomputes the report's headline result from the
    shipped evaluation CSVs (eval/night_1208/solo). Over 5 circuits x 3
    seeds x 10 races per mode, the naive models finished 150 of 150 races
    (Wilson 95%: 97.5-100%) and the PBRS models 101 of 150 (59.5-74.3%);
    every PBRS failure was a fall; Fisher's exact test gives p of about
    3e-17.
"""
import math

import pandas as pd

from kart496 import paths

SOLO = paths.DEFAULT_EVAL_DIR / "night_1208" / "solo"


def races(mode):
    """
    Reads every solo evaluation race of the final models of one mode.

    [mode]: "naive" or "pbrs".

    Returns: A DataFrame with one row per race.
    """
    files = sorted(SOLO.glob("final_%s_s[123]_stage3_*.csv" % mode))
    frame = pd.concat([pd.read_csv(path) for path in files])
    return frame[frame.controller == "Learning"]


def wilson(k, n, z=1.96):
    """
    The Wilson 95% interval of a success rate.

    [k]: Successes.
    [n]: Trials.
    [z]: The normal quantile (1.96 for 95%).

    Returns: (low, high), as percentages rounded to one decimal.
    """
    p = k / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return (round(100 * max(0.0, centre - half), 1),
            round(100 * min(1.0, centre + half), 1))


def fisher_exact(a, b, c, d):
    """
    Two-sided Fisher exact test of the 2 x 2 table [[a, b], [c, d]].

    Returns: The p-value.
    """
    n, row, column = a + b + c + d, a + b, a + c

    def chance(x):
        # Probability of x in the top-left cell with the margins fixed
        return (math.comb(row, x) * math.comb(n - row, column - x)
                / math.comb(n, column))

    observed = chance(a)
    cells = range(max(0, column - (n - row)), min(row, column) + 1)
    return sum(chance(x) for x in cells
               if chance(x) <= observed * (1 + 1e-7))


def test_every_race_was_run():
    for mode in ("naive", "pbrs"):
        frame = races(mode)
        assert len(frame) == 150
        assert (frame.groupby(["policy", "eval_track"]).size() == 10).all()


def test_naive_finished_every_race():
    naive = races("naive")
    assert (naive.end == "finished").sum() == 150
    assert wilson(150, 150) == (97.5, 100.0)


def test_pbrs_finished_101_and_every_failure_was_a_fall():
    pbrs = races("pbrs")
    finished = (pbrs.end == "finished").sum()
    assert finished == 101
    assert wilson(101, 150) == (59.5, 74.3)
    failed = pbrs[pbrs.end != "finished"]
    assert (failed.fell == 1).all()


def test_the_difference_is_significant():
    p = fisher_exact(150, 0, 101, 49)
    assert 2e-17 < p < 4e-17
