"""
    File: race_setup.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program lists who can drive a car slot and the game
    modes, and holds a RaceSetup: everything the setup screen configures
    for a menu race (mode, stage, circuit, feature overrides, laps, seed
    and the four car slots). A RaceSetup turns into the environment
    settings of that race with to_env_settings. Training does not use it;
    training reads its settings from the trainer (see
    config/env_config.py).
"""
import copy
import re

from ..config.env_settings import OpponentMode
from ..config.stage_presets import StagePresets
from ..track.track_catalog import TrackCatalog
from ..unity import Mathf

# The characters C#'s string.Trim removes (char.IsWhiteSpace)
_CSHARP_WHITESPACE = ("\t\n\v\f\r \x85\xa0\u1680\u2000\u2001\u2002"
                      "\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
                      "\u2028\u2029\u202f\u205f\u3000")

# What C#'s int.TryParse accepts once the text is trimmed: an optional
# sign, ASCII digits, then optional white space and NUL characters
_WHOLE_NUMBER = re.compile(r"([+-]?[0-9]+)[\t\n\v\f\r ]*\x00*")

# The range of a C# int
_INT_MIN = -2147483648
_INT_MAX = 2147483647


class ControllerKind:
    """
    A class listing who or what drives a car slot.
    """

    # An agent a trainer is training (Training scene)
    LEARNING = 0
    # Keyboard or gamepad
    HUMAN = 1
    # The waypoint-following driver
    SCRIPTED = 2
    # Uniformly random actions (baseline)
    RANDOM = 3
    # A trained ONNX model run in inference
    MODEL = 4
    # No car in this slot
    EMPTY = 5


class GameMode:
    """
    A class listing the kinds of menu race.
    """

    # A human plus others, collisions on
    RACE = 0
    # Cars pass through each other; compares checkpoints
    GHOST_DEMO = 1
    # All-AI race with collisions
    SPECTATE = 2


class SlotSetup:
    """
    A class representing one car slot as chosen on the setup screen.
    """

    def __init__(self):
        self.controller = ControllerKind.SCRIPTED
        # Id of a model library entry (for controller = MODEL)
        self.model_id = ""
        # 0 Sentinel, 1 Bulwark, 2 Swarm
        self.body = 0
        # accent left out (an index into VisualTuning's colours): it only
        # changes the looks
        # About 6 characters
        self.plate_label = ""

    def clone(self):
        # A field-by-field copy
        return copy.copy(self)


class RaceSetup:
    """
    A class representing everything the setup screen configures for a
    menu race. It can be saved as a named preset so a demo can be re-run
    exactly.
    """

    SLOT_COUNT = 4

    def __init__(self):
        self.name = "Untitled"
        self.mode = GameMode.RACE
        self.stage = StagePresets.STAGE3
        # Catalog index of the circuit (TrackCatalog). Presets saved
        # before tracks existed load as 0, the original circuit
        self.track = TrackCatalog.CIRCUIT
        # Advanced overrides: -1 = follow the stage preset, 0 = off,
        # 1 = on
        self.feature_tight_turns = -1
        self.feature_cliffs = -1
        self.feature_jump = -1
        self.feature_items = -1
        self.paint_charge = False
        self.paint_cliff = False
        self.paint_jump = False
        self.laps = 4
        # Model cars take their policy's single most likely action instead
        # of sampling one. Smoother and repeatable, but an early model can
        # get stuck in a loop (for example pinned against a wall); that is
        # real behaviour, not a bug. Never affects training
        self.deterministic_ai = True
        # Integer seed for every random choice of the race (blank =
        # random), so a demo can be re-run exactly
        self.seed = ""
        self.slots = [None] * RaceSetup.SLOT_COUNT

        # Fill the slots with scripted cars on the three bodies in turn
        for i in range(RaceSetup.SLOT_COUNT):
            self.slots[i] = SlotSetup()
            self.slots[i].body = i % 3
            # slots[i].accent = i left out: it only changes the looks

    @property
    def is_ghost(self):
        return self.mode == GameMode.GHOST_DEMO

    def try_get_seed(self):
        """
        Reads the seed as a number (C#'s int.TryParse on the trimmed
        text).

        Returns: A tuple (found, value): found is False when the field is
                 blank or not a whole number, and value is then 0.
        """
        value = 0
        if self.seed is None or self.seed == "":
            return False, value
        match = _WHOLE_NUMBER.fullmatch(self.seed.strip(_CSHARP_WHITESPACE))
        if match is None:
            return False, value
        number = int(match.group(1))
        # A number outside the 32-bit int range does not parse
        if number < _INT_MIN or number > _INT_MAX:
            return False, value
        return True, number

    @staticmethod
    def deterministic_by_default(mode):
        """
        Gives the deterministic-AI default for a mode: on for the
        repeatable all-AI modes, off when a human races.

        [mode]: A GameMode value.

        Returns: True for deterministic AI.
        """
        return mode != GameMode.RACE

    def clone(self):
        """
        Makes a copy of the setup with its own copies of the slots.

        Returns: The new RaceSetup.
        """
        duplicate = copy.copy(self)
        duplicate.slots = [None] * RaceSetup.SLOT_COUNT
        for i in range(RaceSetup.SLOT_COUNT):
            duplicate.slots[i] = self.slots[i].clone()
        return duplicate

    def to_env_settings(self, defaults):
        """
        Makes the environment settings this setup implies, starting from
        the project defaults.

        [defaults]: The default EnvSettings.

        Returns: A new EnvSettings.
        """
        s = defaults.clone()
        s.stage = self.stage
        # A menu race always names one circuit
        s.track = Mathf.clamp(self.track, 0, TrackCatalog.count() - 1)
        s.feature_tight_turns = self.feature_tight_turns
        s.feature_cliffs = self.feature_cliffs
        s.feature_jump = self.feature_jump
        s.feature_items = self.feature_items
        s.paint_charge = self.paint_charge
        s.paint_cliff = self.paint_cliff
        s.paint_jump = self.paint_jump
        s.laps_per_episode = Mathf.max(1, self.laps)
        # The slots, not the stage, decide who drives in a menu race
        s.opponent_mode = OpponentMode.NONE
        # Slot 1 starts on pole so viewers can find it
        s.random_grid_slot = False
        s.random_start_checkpoint = False
        # No time limit in game races: the race ends when every car has
        # finished or is out. Training keeps its own limit (EnvConfig)
        s.episode_time_limit = float("inf")
        return s

    def count_of(self, kind):
        """
        Counts the slots with a given controller.

        [kind]: A ControllerKind value.

        Returns: The number of slots.
        """
        n = 0
        for i in range(len(self.slots)):
            if self.slots[i].controller == kind:
                n += 1
        return n

    def validate(self):
        """
        Checks whether the setup can start.

        Returns: None when it can, otherwise a message for the setup
                 screen.
        """
        if self.count_of(ControllerKind.EMPTY) == len(self.slots):
            return "At least one slot needs a car."
        if self.count_of(ControllerKind.HUMAN) > 1:
            return "Only one slot can be Human."
        if (self.mode == GameMode.GHOST_DEMO
                and self.count_of(ControllerKind.HUMAN) > 0):
            return "Ghost demo has no human driver."
        if (self.mode == GameMode.SPECTATE
                and self.count_of(ControllerKind.HUMAN) > 0):
            return "Spectate has no human driver; use Race."
        if (self.mode == GameMode.RACE
                and self.count_of(ControllerKind.HUMAN) == 0):
            return "Race needs one Human slot; use Spectate for all-AI."
        # Every model slot must name a model
        for i in range(len(self.slots)):
            if (self.slots[i].controller == ControllerKind.MODEL
                    and (self.slots[i].model_id is None
                         or self.slots[i].model_id == "")):
                return "Slot " + str(i + 1) + " needs a model."
        return None

    @staticmethod
    def default_race():
        """
        Makes the default for the Race scene: the human against three
        scripted cars.

        Returns: The RaceSetup.
        """
        setup = RaceSetup()
        setup.name = "Quick race"
        setup.mode = GameMode.RACE
        setup.deterministic_ai = RaceSetup.deterministic_by_default(
            GameMode.RACE)
        setup.slots[0].controller = ControllerKind.HUMAN
        setup.slots[0].plate_label = "YOU"
        for i in range(1, RaceSetup.SLOT_COUNT):
            setup.slots[i].controller = ControllerKind.SCRIPTED
            setup.slots[i].plate_label = "CPU" + str(i)
        return setup

    @staticmethod
    def default_ghost_demo():
        """
        Makes the default for the Demo scene: a ghost run. Scripted cars
        stand in until models are exported.

        Returns: The RaceSetup.
        """
        setup = RaceSetup()
        setup.name = "Ghost demo"
        setup.mode = GameMode.GHOST_DEMO
        setup.slots[0].controller = ControllerKind.SCRIPTED
        setup.slots[0].plate_label = "SCRIPT"
        setup.slots[1].controller = ControllerKind.RANDOM
        setup.slots[1].plate_label = "RANDOM"
        setup.slots[2].controller = ControllerKind.EMPTY
        setup.slots[3].controller = ControllerKind.EMPTY
        return setup

    @staticmethod
    def attract_mode():
        """
        Makes the attract mode behind the title screen: four scripted cars
        lapping.

        Returns: The RaceSetup.
        """
        setup = RaceSetup()
        setup.name = "Attract"
        setup.mode = GameMode.SPECTATE
        setup.laps = 99
        for i in range(RaceSetup.SLOT_COUNT):
            setup.slots[i].controller = ControllerKind.SCRIPTED
            setup.slots[i].plate_label = "CPU" + str(i + 1)
        return setup