"""
    File: stage_presets.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program holds the curriculum: each stage switches on one
    more difficulty. Stages are presets over the same scene, never separate
    scenes, and the agent is never told the stage: it only perceives the
    consequences. FeatureSwitches is the resolved on/off state of every
    track feature for one area.
"""
import math
import struct

from .env_settings import OpponentMode


class FeatureSwitches:
    """
    A class representing the resolved on/off state of every track feature
    for one area. It is a plain value (a struct in C#), so two sets of
    switches can be compared to decide whether the track must be rebuilt.
    """

    def __init__(self):
        self.tight_turns = False
        self.cliffs = False
        self.jump = False
        self.items = False
        self.opponents = OpponentMode.NONE
        self.paint_charge = False
        self.paint_cliff = False
        self.paint_jump = False
        self.paint_horizon = 0.0

    def equals(self, o):
        """
        Checks whether two sets of switches are the same.

        [o]: The other FeatureSwitches.

        Returns: True if every field matches.
        """
        return (self.tight_turns == o.tight_turns and self.cliffs == o.cliffs
                and self.jump == o.jump and self.items == o.items
                and self.opponents == o.opponents
                and self.paint_charge == o.paint_charge
                and self.paint_cliff == o.paint_cliff
                and self.paint_jump == o.paint_jump
                and _float_equals(self.paint_horizon, o.paint_horizon))

    def __eq__(self, obj):
        return isinstance(obj, FeatureSwitches) and self.equals(obj)

    def get_hash_code(self):
        """
        Makes the hash code the C# struct gives: one bit per switch, the
        opponent mode above them, mixed with the paint horizon's hash.

        Returns: The hash code.
        """
        bits = ((1 if self.tight_turns else 0) | (2 if self.cliffs else 0)
                | (4 if self.jump else 0) | (8 if self.items else 0)
                | (16 if self.paint_charge else 0)
                | (32 if self.paint_cliff else 0)
                | (64 if self.paint_jump else 0)
                | (int(self.opponents) << 8))
        return bits ^ _float_hash_code(self.paint_horizon)

    def __hash__(self):
        return self.get_hash_code()


def _float_equals(a, b):
    # C#'s float.Equals: like ==, except that NaN equals NaN
    if a == b:
        return True
    return math.isnan(a) and math.isnan(b)


def _float_hash_code(value):
    # C#'s float.GetHashCode: 0 for zero (and minus zero), otherwise the
    # 32-bit pattern of the float read as an int
    if value == 0:
        return 0
    return struct.unpack("<i", struct.pack("<f", value))[0]


class StagePresets:
    """
    A class holding the curriculum stages and what each one switches on.
    """

    # Wide loop, walls, charge detour, boost, drift
    STAGE0 = 0
    # + tight turns and chicane
    STAGE1 = 1
    # + cliffs and the jump
    STAGE2 = 2
    # + item caches (headline experiment)
    STAGE3 = 3
    # + three scripted opponents
    STAGE4A = 4
    # + self-play opponents
    STAGE4B = 5
    COUNT = 6

    LABELS = ["0", "1", "2", "3", "4a", "4b"]

    @staticmethod
    def for_stage(stage):
        """
        Lists the features a stage turns on by itself, before any
        individual override.

        [stage]: The stage number (4 = 4a, 5 = 4b).

        Returns: A new FeatureSwitches.
        """
        f = FeatureSwitches()
        f.tight_turns = stage >= StagePresets.STAGE1
        f.cliffs = stage >= StagePresets.STAGE2
        f.jump = stage >= StagePresets.STAGE2
        f.items = stage >= StagePresets.STAGE3
        if stage == StagePresets.STAGE4A:
            f.opponents = OpponentMode.SCRIPTED
        elif stage >= StagePresets.STAGE4B:
            f.opponents = OpponentMode.SELF_PLAY
        else:
            f.opponents = OpponentMode.NONE
        return f

    @staticmethod
    def resolve(s):
        """
        Applies the stage preset, then the individual overrides and the
        paint switches from the settings.

        [s]: The EnvSettings.

        Returns: A new FeatureSwitches.
        """
        f = StagePresets.for_stage(s.stage)
        f.tight_turns = StagePresets._override(s.feature_tight_turns,
                                               f.tight_turns)
        f.cliffs = StagePresets._override(s.feature_cliffs, f.cliffs)
        f.jump = StagePresets._override(s.feature_jump, f.jump)
        f.items = StagePresets._override(s.feature_items, f.items)
        if s.opponent_mode >= 0:
            f.opponents = s.opponent_mode
        f.paint_charge = s.paint_charge
        f.paint_cliff = s.paint_cliff
        f.paint_jump = s.paint_jump
        f.paint_horizon = s.paint_horizon
        return f

    @staticmethod
    def _override(value, from_stage):
        """
        Applies one feature switch: -1 keeps the stage's value, 0 forces
        it off, anything else forces it on.

        [value]: The switch from the settings.
        [from_stage]: The stage's value.

        Returns: Whether the feature is on.
        """
        if value < 0:
            return from_stage
        return value != 0

    @staticmethod
    def describe(f):
        """
        Makes the short feature list for the audience card, e.g.
        "CHARGE ZONES + CLIFFS + JUMP".

        [f]: The FeatureSwitches.

        Returns: The text.
        """
        text = "CHARGE ZONES"
        if f.tight_turns:
            text += " + TIGHT TURNS"
        if f.cliffs:
            text += " + CLIFFS"
        if f.jump:
            text += " + JUMP"
        if f.items:
            text += " + ITEMS"
        return text
