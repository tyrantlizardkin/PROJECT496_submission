"""
    File: race_area.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: A race area is one self-contained copy of the game world: its
    track, cars, item caches and RaceManager. The Training scene holds
    many far apart; the other scenes hold one. Each race the area re-reads
    its settings and rebuilds the track or cars if a switch changed.
    AreaConfig says how an area behaves; SlotSpec, what fills a car slot.
"""
from ..mlagents import Academy
from ..unity import (Debug, GameObject, MonoBehaviour, Random,
                     SphereCollider)
from ..agent.episode_stats_channel import EpisodeStatsChannel
from ..config.env_config import EnvConfig
from ..config.env_settings import OpponentMode
from ..config.game_layers import GameLayers
from ..config.stage_presets import FeatureSwitches, StagePresets
from ..items.item_cache import ItemCache
from ..track.track_builder import TrackBuilder
from ..track.track_math import TrackMath
from . import kart_factory, race_manager
from .race_setup import ControllerKind, RaceSetup


def _wrap_int32(value):
    # Wrap a Python int the way a C# int overflows (C#'s unchecked)
    return (value + 2 ** 31) % 2 ** 32 - 2 ** 31


class AreaConfig:
    """
    A class representing how an area should behave. The scene bootstraps
    build it in code.
    """

    def __init__(self):
        # True in the Training scene: the settings come from the ML-Agents
        # environment parameters and races restart automatically
        self.training = False
        # The menu's choices for a race or demo (a RaceSetup); None while
        # training
        self.setup = None
        # Create renderers (False when running headless)
        self.visuals = False
        # Create effects, plates and scenery (False while training)
        self.effects = False
        # Show the render-in and the 3-2-1 countdown before the race
        self.presentation = False


class SlotSpec:
    """
    A class representing what goes in one car slot, worked out from either
    the stage (training) or the setup screen. It is a struct in C#, so a
    copy is made with copy.copy before it is changed.
    """

    def __init__(self):
        self.slot = 0
        # C#'s default for the enum is 0, Learning
        self.kind = ControllerKind.LEARNING
        # The ONNX model a Model car runs (a model asset)
        self.model = None
        self.model_id = None
        self.label = None
        self.description = None
        self.body = 0
        # The accent colour is left out: it only changes the looks
        self.is_player_body = False
        self.team_id = 0
        # Model cars only: take the most likely action instead of sampling
        # one (never set while training)
        self.deterministic = False

    def same_driver(self, other):
        """
        Checks whether another slot spec has the same driver, so the car
        can be kept as it is.

        [other]: The other SlotSpec.

        Returns: True if the driver is the same.
        """
        return (self.slot == other.slot and self.kind == other.kind
                and self.model == other.model
                and self.team_id == other.team_id
                and self.body == other.body
                and self.is_player_body == other.is_player_body
                and self.deterministic == other.deterministic)


class RaceArea(MonoBehaviour):
    """
    A class representing one self-contained copy of the game world: its
    own track, cars, item caches and RaceManager.
    """

    def __init__(self):
        super().__init__()
        self.area_index = 0
        self.assets = None
        self.config = None
        self.settings = None
        # A struct in C#: all off until the first race
        self.switches = FeatureSwitches()
        # Catalog index of the circuit this area drives (TrackCatalog);
        # -1 before the first race
        self.track_index = -1
        self.track = None
        self.race = None
        self.track_root = None

        # Events (lists of functions to call): after the track (and its
        # caches) has been rebuilt, and after the set of cars has changed
        self.track_rebuilt = []
        self.cars_rebuilt = []

        self._racers = []
        self._specs = []
        self._caches = []
        self._initialized = False
        self._listening_for_reset = False

    @property
    def track_name(self):
        # The circuit's name, e.g. "KIDNEY"
        if self.track_index >= 0:
            return self.assets.track_at(self.track_index).display_name
        return ""

    @property
    def racers(self):
        return self._racers

    @property
    def caches(self):
        return self._caches

    @property
    def ghost_mode(self):
        return (self.config is not None and self.config.setup is not None
                and self.config.setup.is_ghost)

    def initialize(self, assets, config, area_index):
        """
        Sets the area up: its assets, its config, its index and its race
        manager.

        [assets]: The GameAssets.
        [config]: The AreaConfig.
        [area_index]: The area's number, 0 upward.
        """
        self.assets = assets
        self.config = config
        self.area_index = area_index
        self.race = self.game_object.add_component(race_manager.RaceManager)
        self._initialized = True

        if config.training:
            # The trainer resets the environment when it connects and at
            # every new lesson
            Academy.instance.on_environment_reset.append(
                self._handle_environment_reset)
            self._listening_for_reset = True
            EpisodeStatsChannel.ensure_registered()

    def on_destroy(self):
        # Stop listening for resets (C#'s -= does nothing when the
        # function is not in the list)
        if self._listening_for_reset and Academy.is_initialized:
            handlers = Academy.instance.on_environment_reset
            if self._handle_environment_reset in handlers:
                handlers.remove(self._handle_environment_reset)

    def _handle_environment_reset(self):
        self.race.abandon_race()
        self.begin_race()

    def fixed_update(self):
        if self._initialized and self.race.restart_requested:
            self.begin_race()

    def begin_race(self):
        """
        Re-reads the settings, rebuilds whatever changed, and starts a race.
        """
        if self.config.training:
            self.settings = EnvConfig.resolve(self.assets.env, True)
        else:
            self.settings = self.config.setup.to_env_settings(
                self.assets.env)

        # Repeatable demos: a menu race with a seed starts every random
        # choice from it, on every (re)start. Training is seeded by the
        # trainer's --seed and never here
        seed = 0
        seeded = False
        if not self.config.training and self.config.setup is not None:
            seeded, seed = self.config.setup.try_get_seed()
        if seeded:
            Random.init_state(seed)

        switches = StagePresets.resolve(self.settings)
        track_index = self.assets.resolve_track(self.settings.track,
                                                self.area_index)
        if (self.track is None or not switches.equals(self.switches)
                or track_index != self.track_index):
            self._rebuild_track(switches, track_index)
        self._rebuild_cars_if_needed()

        # The random driver gets its own generator, so effects that also
        # draw random numbers (at frame rate, which varies between takes)
        # cannot change its choices
        if seeded:
            for i in range(len(self._racers)):
                if self._racers[i].agent is not None:
                    self._racers[i].agent.seed_actions(
                        _wrap_int32(seed * 7919 + self._racers[i].slot))

        GameLayers.apply_collision_rules(self.ghost_mode)
        self.race.auto_restart = self.config.training
        self.race.observe_opponents = not self.ghost_mode
        # The render-in and the 3-2-1 countdown only show the start to
        # viewers (the cars wait and no episode has begun). The game takes
        # their lengths from VisualTuning (with presentation and effects
        # on) and ControlTuning (with presentation on), which are left
        # out; with presentation off, as always in training, both are 0
        self.race.render_in_seconds = 0.0
        self.race.countdown_seconds = 0.0
        self.race.configure(self.track, self.assets.kart, self._racers,
                            self._caches)
        self.race.start_race(self.settings)

    # ---- Track --------------------------------------------------------

    def _rebuild_track(self, switches, track_index):
        """
        Throws the old track away and builds the new one with its item
        caches.

        [switches]: The FeatureSwitches of the new track.
        [track_index]: The catalog index of the circuit.
        """
        self.switches = switches
        self.track_index = track_index
        if self.track_root is not None:
            self.destroy(self.track_root)
        for i in range(len(self._caches)):
            if self._caches[i] is not None:
                self.destroy(self._caches[i].game_object)
        self._caches.clear()

        self.track = TrackMath.build(self.assets.track_at(track_index),
                                     switches)
        self.track.origin = self.transform.position
        # The art library and the visual tuning arguments are left out
        # (ArtLibrary, VisualTuning): they only change the looks
        self.track_root = TrackBuilder.build(self.track, self.transform,
                                             visuals=self.config.visuals)

        for i in range(len(self.track.item_cache_positions)):
            go = GameObject("ItemCache_" + str(i))
            go.transform.set_parent(self.track_root.transform, False)
            go.transform.local_position = self.track.item_cache_positions[i]
            # Add the cache's trigger sphere first (in the game Unity adds
            # it by itself, because ItemCache requires one)
            go.add_component(SphereCollider)
            cache = go.add_component(ItemCache)
            cache.set_radius(self.track.item_cache_radius)
            self._caches.append(cache)
            # Visual set-up left out (VisualsInstaller): it only changes
            # the looks

        # Visual set-up left out (VisualsInstaller): it only changes the
        # looks
        for handler in self.track_rebuilt:
            handler()

    # ---- Cars ---------------------------------------------------------

    def _rebuild_cars_if_needed(self):
        # Keep the cars whose driver is unchanged; replace the others
        if self.config.training:
            wanted = self._training_slots()
        else:
            wanted = self._setup_slots()
        changed = len(wanted) != len(self._specs)

        for i in range(len(wanted)):
            if i < len(self._specs) and self._specs[i].same_driver(wanted[i]):
                self._racers[i].label = wanted[i].label
                self._racers[i].description = wanted[i].description
                continue
            changed = True
            if i < len(self._racers):
                self.destroy(self._racers[i].car.game_object)
            racer = kart_factory.KartFactory.create(self, wanted[i])
            if i < len(self._racers):
                self._racers[i] = racer
                self._specs[i] = wanted[i]
            else:
                self._racers.append(racer)
                self._specs.append(wanted[i])
        # Remove the cars beyond the wanted number
        for i in range(len(self._racers) - 1, len(wanted) - 1, -1):
            self.destroy(self._racers[i].car.game_object)
            del self._racers[i]
            del self._specs[i]
        if changed:
            for handler in self.cars_rebuilt:
                handler()

    def _training_slots(self):
        """
        Works out the cars of a training race: the stage's opponent mode
        decides who is on track.

        Returns: A list of SlotSpecs.
        """
        specs = []
        # The visual tuning (accent colours) is left out: looks only
        mode = self.switches.opponents
        # The frozen opponent is a model asset from the model library
        # (ModelLibrary, the game's model asset registry, is left out);
        # here there is none, as in a game whose library has no frozen
        # opponent set
        frozen = None
        if mode == OpponentMode.FROZEN_MODEL and frozen is None:
            Debug.log_warning(
                "[PROJECT496] opponent_mode = 3 (frozen model) but "
                "ModelLibrary.frozenOpponent is empty; using scripted "
                "opponents.")
            mode = OpponentMode.SCRIPTED

        cars = 1 if mode == OpponentMode.NONE else RaceSetup.SLOT_COUNT
        for slot in range(cars):
            spec = SlotSpec()
            spec.slot = slot
            spec.body = slot % 3
            # The accent colour is left out: it only changes the looks
            learner = slot == 0 or mode == OpponentMode.SELF_PLAY
            if learner:
                spec.kind = ControllerKind.LEARNING
                spec.label = "PPO"
                spec.description = "learning agent"
                # Self-play: each car is its own team, so ML-Agents trains
                # one and plays the others from past snapshots
                # (free-for-all)
                spec.team_id = slot if mode == OpponentMode.SELF_PLAY else 0
            elif mode == OpponentMode.FROZEN_MODEL:
                spec.kind = ControllerKind.MODEL
                spec.model = frozen
                spec.label = "FROZEN"
                spec.description = "frozen checkpoint"
            else:
                spec.kind = ControllerKind.SCRIPTED
                spec.label = "SCRIPT"
                spec.description = "scripted waypoint driver"
            specs.append(spec)
        return specs

    def _setup_slots(self):
        """
        Works out the cars of a race, demo or menu scene: the setup
        screen's slots decide.

        Returns: A list of SlotSpecs.
        """
        specs = []
        # The visual tuning (accent colours) is left out: looks only
        setup = self.config.setup
        for slot in range(len(setup.slots)):
            chosen = setup.slots[slot]
            if chosen.controller == ControllerKind.EMPTY:
                continue

            spec = SlotSpec()
            spec.slot = slot
            spec.kind = chosen.controller
            spec.body = chosen.body
            # The accent colour is left out: it only changes the looks
            spec.label = chosen.plate_label
            spec.model_id = chosen.model_id

            if chosen.controller == ControllerKind.HUMAN:
                spec.is_player_body = True
                # The player colour is left out: it only changes the looks
                spec.description = "human driver"
                if not spec.label:
                    spec.label = "YOU"
            elif chosen.controller == ControllerKind.MODEL:
                # The model is looked up in the model library (ModelLibrary,
                # the game's model asset registry, is left out); here it is
                # never found, as in a game whose library lacks it
                entry = None
                if entry is None or entry.model is None:
                    Debug.log_warning(
                        "[PROJECT496] Slot " + str(slot + 1) + ": model '"
                        + chosen.model_id + "' is not in the Model Library; "
                        "using the scripted driver.")
                    spec.kind = ControllerKind.SCRIPTED
                    spec.description = (
                        "scripted waypoint driver (model missing)")
                    if not spec.label:
                        spec.label = "SCRIPT"
                else:
                    spec.model = entry.model
                    spec.deterministic = setup.deterministic_ai
                    spec.description = entry.describe()
                    if not spec.label:
                        spec.label = entry.plate_label
            elif chosen.controller == ControllerKind.RANDOM:
                spec.description = "random actions"
                if not spec.label:
                    spec.label = "RANDOM"
            else:
                spec.kind = ControllerKind.SCRIPTED
                spec.description = "scripted waypoint driver"
                if not spec.label:
                    spec.label = "SCRIPT"
            specs.append(spec)
        return specs
