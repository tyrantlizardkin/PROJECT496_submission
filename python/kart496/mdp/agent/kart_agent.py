"""
    File: kart_agent.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program is the ML-Agents bridge for one car. It holds no
    game rules: it turns the car's state into observations
    (KartPerception), actions into a KartInput, and each decision interval
    into a reward (RewardCalculator). Every car has one, whether a trainer,
    a model, a human or a script drives it, so all drivers use the same
    five action branches. The agent decides every "decision period"
    physics steps and holds its action in between; the RaceManager, not
    ML-Agents, starts and ends episodes.
"""
from ..car.kart_input import ActionMapping
from ..config.env_settings import RewardMode
from ..dotnet_random import INT_MAX, INT_MIN, DotNetRandom
from ..items.held_item import ItemType
from ..mlagents import Academy, Agent
from ..race.race_setup import ControllerKind
from ..race.ranking import RacerStatus
from ..unity import Mathf, Random, Time
from .episode_stats import EpisodeEnd, EpisodeStats
from .episode_stats_channel import EpisodeStatsChannel
from .kart_perception import KartPerception
from .observation_layout import ActionLayout, ObservationLayout
from .reward_calculator import (IntervalEvents, PotentialState,
                                RewardCalculator)
from .scripted_driver import ScriptedDriver

# The text C#'s ToString() gives each ControllerKind (its member name)
CONTROLLER_KIND_NAMES = {
    ControllerKind.LEARNING: "Learning",
    ControllerKind.HUMAN: "Human",
    ControllerKind.SCRIPTED: "Scripted",
    ControllerKind.RANDOM: "Random",
    ControllerKind.MODEL: "Model",
    ControllerKind.EMPTY: "Empty",
}


class KartAgent(Agent):
    """
    A class representing the agent of one car.
    """

    def __init__(self):
        super().__init__()
        # ---- Wiring, set by KartFactory before the object is activated ----
        self._racer = None
        self._race = None
        self._kart = None
        # The human control settings (ControlTuning); only read for a
        # human driver
        self._controls = None
        self._perception = None
        self._area_index = 0
        # The random driver's own generator (see seed_actions)
        self._action_random = None

        # ---- Per-episode state ----
        self._settings = None
        self._rewards = None
        self._episode_running = False
        # False until the first decision of the episode
        self._has_decided = False
        self._steps_until_decision = 0
        self._decision_period = 5
        self._interval_start_time = 0.0

        # Racer totals at the previous decision, to turn running totals
        # into per-interval events
        self._prev_distance = 0.0
        self._prev_zone_steps = 0
        self._prev_wall_steps = 0
        self._prev_pickups = 0
        self._prev_overtakes = 0
        self._prev_laps = 0
        self._prev_knockouts = 0
        self._prev_spin_outs = 0

        # ---- What the AI vision panel reads: exactly what the policy
        # received and chose ----
        self._observation = [0.0] * ObservationLayout.TOTAL
        self._actions = [0] * ActionLayout.BRANCH_COUNT
        self._step_terms = [0.0] * RewardCalculator.TERM_COUNT
        self._stats = EpisodeStats()
        self.last_step_reward = 0.0

    @property
    def last_observation(self):
        # The observation vector sent at the latest decision
        return self._observation

    @property
    def last_actions(self):
        # The five action branches chosen at the latest decision
        return self._actions

    @property
    def last_reward_terms(self):
        # Each reward term for the latest decision interval (index =
        # RewardTerm)
        return self._step_terms

    @property
    def stats(self):
        # Per-episode sums of each reward term, and the other episode
        # metrics so far
        return self._stats

    @property
    def racer(self):
        return self._racer

    @property
    def reward_mode(self):
        if self._settings is not None:
            return self._settings.reward_mode
        return RewardMode.SPARSE

    @property
    def episode_running(self):
        return self._episode_running

    def setup(self, racer, race, kart, sensors, controls, area_index):
        """
        Wires the agent to its car. Called once by the factory, before the
        GameObject is activated.

        [racer]: The car's Racer.
        [race]: The RaceManager of its area.
        [kart]: The KartTuning.
        [sensors]: The SensorTuning.
        [controls]: The ControlTuning (human controls, which are left out
                    of this translation; None here).
        [area_index]: The index of the training area.
        """
        self._racer = racer
        self._race = race
        self._kart = kart
        self._controls = controls
        self._area_index = area_index
        self._perception = KartPerception(racer, race, kart, sensors)

    def seed_actions(self, seed):
        """
        Restarts the random driver's generator from a seed (menu races
        with a seed). It is separate from UnityEngine.Random because
        effects draw from that one at frame rate, which differs between
        takes. Only the Random controller uses it.

        [seed]: The seed.
        """
        self._action_random = DotNetRandom(seed)

    # ---- ML-Agents lifecycle ----

    def initialize(self):
        # Decide when to ask for a decision ourselves (instead of a
        # DecisionRequester component) so the reward for the interval can
        # be added just before it
        Academy.instance.agent_pre_step.append(self._on_academy_pre_step)

    def on_destroy(self):
        # Stop listening to the Academy's steps (C#'s -= removes the
        # handler if it is there)
        if Academy.is_initialized:
            handlers = Academy.instance.agent_pre_step
            if self._on_academy_pre_step in handlers:
                handlers.remove(self._on_academy_pre_step)

    def on_episode_begin(self):
        # ML-Agents calls this right after end_episode(). Nothing to do
        # here: the race manager repositions cars and calls begin_episode
        # when the race restarts
        pass

    def begin_episode(self, settings):
        """
        Starts a new episode for this car. Called by the race manager at
        GO.

        [settings]: The EnvSettings of the race.
        """
        self._settings = settings
        self._rewards = RewardCalculator(settings)
        self._rewards.reset(self._current_potential_state())

        # A human driver may decide every physics step (a ControlTuning
        # option); every other car uses the decision period
        every_step = (self._racer.kind == ControllerKind.HUMAN
                      and self._controls is not None
                      and self._controls.apply_every_physics_step)
        self._decision_period = (1 if every_step
                                 else Mathf.max(1, settings.decision_period))
        # Decide on the very next step
        self._steps_until_decision = 1
        self._has_decided = False
        self._interval_start_time = self._race.race_time
        self._snapshot_totals()

        self._stats.clear()
        self._stats.area_index = self._area_index
        self._stats.slot = self._racer.slot
        self._stats.controller = CONTROLLER_KIND_NAMES.get(
            self._racer.kind, "%d" % self._racer.kind)
        self._stats.stage = settings.stage
        self._stats.reward_mode = int(settings.reward_mode)
        self._stats.num_cars = self._race.racer_count
        self._stats.laps_target = settings.laps_per_episode
        self._stats.start_position = self._racer.start_position
        for i in range(len(self._step_terms)):
            self._step_terms[i] = 0.0
        self.last_step_reward = 0.0
        self._episode_running = True

    def _on_academy_pre_step(self, academy_step_count):
        """
        Runs once per physics step, before ML-Agents collects
        observations: every decision period, pays for the interval that
        just ended and asks for the next action.

        [academy_step_count]: The Academy's step count.
        """
        if not self._episode_running:
            return
        self._steps_until_decision -= 1
        if self._steps_until_decision > 0:
            return
        self._steps_until_decision = self._decision_period

        # Pay for the interval that just ended, then ask for the next
        # action
        if self._has_decided:
            self._score_interval(False)
        self._has_decided = True
        self.request_decision()

    def collect_observations(self, sensor):
        """
        Writes the observation vector and hands it to ML-Agents.

        [sensor]: The VectorSensor.
        """
        if self._perception is not None:
            self._perception.write(self._observation)
        sensor.add_observation(self._observation)

    def on_action_received(self, actions):
        """
        Applies a decision: the five branches become the car's input, and
        a use-item press fires the held item.

        [actions]: The ActionBuffers of the decision.
        """
        discrete = actions.discrete_actions
        for i in range(ActionLayout.BRANCH_COUNT):
            self._actions[i] = discrete[i]
        if self._racer is None or not self._episode_running:
            return

        self._racer.car.input = ActionMapping.to_input(
            self._actions[ActionLayout.BRANCH_STEER],
            self._actions[ActionLayout.BRANCH_THROTTLE],
            self._actions[ActionLayout.BRANCH_DRIFT],
            self._actions[ActionLayout.BRANCH_BOOST], self._kart)

        # Use item: fires whatever is held (BOOST, SHOT, PULSE; see
        # ItemArena)
        if (self._actions[ActionLayout.BRANCH_USE_ITEM] == 1
                and self._race is not None):
            self._race.use_item(self._racer)

    def heuristic(self, actions_out):
        """
        Chooses actions without a neural network: the human's input, the
        scripted waypoint driver, or random actions, depending on what
        drives this car.

        [actions_out]: The ActionBuffers to fill.
        """
        discrete = actions_out.discrete_actions
        # Reused as scratch; on_action_received overwrites it with the same
        # values
        branches = self._actions
        for i in range(len(branches)):
            branches[i] = 0
        branches[ActionLayout.BRANCH_STEER] = ActionLayout.STEER_STRAIGHT
        branches[ActionLayout.BRANCH_THROTTLE] = ActionLayout.THROTTLE_COAST

        source = (self._racer.kind if self._racer is not None
                  else ControllerKind.SCRIPTED)
        if (source == ControllerKind.LEARNING
                or source == ControllerKind.MODEL):
            # A Learning or Model car with no trainer falls back to the
            # keyboard when a human input exists (area 0, slot 0), so any
            # agent car can be tested by hand in the Editor. Human input is
            # left out (HumanInput), so it falls back to the scripted
            # driver
            source = ControllerKind.SCRIPTED

        if source == ControllerKind.HUMAN:
            # Human input is left out (HumanInput): the branches stay at
            # straight and coast
            pass
        elif source == ControllerKind.RANDOM:
            if self._action_random is None:
                self._action_random = DotNetRandom(
                    Random.range(INT_MIN, INT_MAX))
            for i in range(len(branches)):
                branches[i] = self._action_random.next(
                    0, ActionLayout.BRANCH_SIZES[i])
        else:
            if self._race is not None and self._race.track is not None:
                ScriptedDriver.decide(
                    self._race.track, self._racer.point,
                    self._racer.car.transform.position,
                    self._racer.car.transform.forward,
                    self._racer.car.forward_speed, self._racer.car.meter,
                    self._racer.slot, self._kart, branches,
                    self._sense_items())
        for i in range(ActionLayout.BRANCH_COUNT):
            discrete[i] = branches[i]

    def _sense_items(self):
        """
        Finds what the scripted driver needs to decide whether to use its
        item.

        Returns: A ScriptedDriver.ItemSense.
        """
        sense = ScriptedDriver.ItemSense()
        enabled = (self._race.settings is None
                   or self._race.settings.scripted_use_items)
        sense.held = self._racer.item.type if enabled else ItemType.NONE
        if sense.held == ItemType.SHOT:
            sense.has_lock_target = (
                self._race.items.find_lock_target(self._racer) is not None)
        if sense.held == ItemType.PULSE:
            sense.cars_in_pulse_range = (
                self._race.items.count_in_pulse_range(self._racer))
        return sense

    # ---- Rewards ----

    def _current_potential_state(self):
        """
        Reads the quantities the shaping potential depends on.

        Returns: A PotentialState.
        """
        state = PotentialState()
        state.distance = self._racer.distance_covered
        state.meter = self._racer.car.meter
        state.has_item = self._racer.item.has_item
        state.race_position = (self._racer.position
                               if (self._race.racer_count > 1
                                   and self._race.observe_opponents)
                               else 0)
        return state

    def _snapshot_totals(self):
        # Remember the racer's running totals at this decision
        self._prev_distance = self._racer.distance_covered
        self._prev_zone_steps = self._racer.zone_steps
        self._prev_wall_steps = self._racer.wall_steps
        self._prev_pickups = self._racer.pickups
        self._prev_overtakes = self._racer.overtakes
        self._prev_laps = self._racer.laps
        self._prev_knockouts = self._racer.knockouts
        self._prev_spin_outs = self._racer.spin_outs_caused

    def _score_interval(self, terminal):
        """
        Computes and adds the reward for everything since the previous
        decision.

        [terminal]: True only for a real ending (finished or eliminated).
        """
        step_seconds = Time.fixed_delta_time
        ev = IntervalEvents()
        ev.seconds = self._race.race_time - self._interval_start_time
        ev.progress_meters = (self._racer.distance_covered
                              - self._prev_distance)
        ev.charge_zone_seconds = ((self._racer.zone_steps
                                   - self._prev_zone_steps) * step_seconds)
        ev.wall_seconds = ((self._racer.wall_steps - self._prev_wall_steps)
                           * step_seconds)
        ev.pickups = self._racer.pickups - self._prev_pickups
        ev.positions_gained = self._racer.overtakes - self._prev_overtakes
        ev.laps_completed = self._racer.laps - self._prev_laps
        ev.finished = self._racer.status == RacerStatus.FINISHED
        ev.place = self._racer.finish_order
        ev.num_cars = self._race.racer_count
        ev.eliminated = self._racer.status == RacerStatus.ELIMINATED
        ev.knockouts = self._racer.knockouts - self._prev_knockouts
        ev.spin_outs = self._racer.spin_outs_caused - self._prev_spin_outs

        reward = self._rewards.score(ev, self._current_potential_state(),
                                     terminal, self._step_terms)
        self.add_reward(reward)
        self.last_step_reward = reward
        for i in range(len(self._step_terms)):
            self._stats.reward_sums[i] += self._step_terms[i]
        self._stats.total_reward += reward

        self._interval_start_time = self._race.race_time
        self._snapshot_totals()

    # ---- Episode end ----

    def finish_episode(self, end):
        """
        Ends this car's episode. Called by the race manager when the car
        finishes, falls, or the race's time limit is reached.

        [end]: An EpisodeEnd value.
        """
        if not self._episode_running:
            return
        terminal = end != EpisodeEnd.TIMEOUT
        self._score_interval(terminal)
        self._fill_stats(end)
        self._episode_running = False

        # Only cars controlled through ML-Agents' trainer/Python interface
        # report metrics
        if (self._racer.kind == ControllerKind.LEARNING
                and Academy.instance.is_communicator_on):
            self._stats.record(Academy.instance.stats_recorder)
            EpisodeStatsChannel.send(self._stats)

        # A time limit is a truncation: tell the trainer the episode was
        # cut short, not failed
        if terminal:
            self.end_episode()
        else:
            self.episode_interrupted()

    def abandon_episode(self):
        # Drop the running episode without reporting it (the trainer reset
        # the whole environment)
        self._episode_running = False

    def _fill_stats(self, end):
        """
        Copies the racer's episode totals into the stats.

        [end]: An EpisodeEnd value.
        """
        self._stats.end = end
        self._stats.episode_seconds = self._race.race_time
        self._stats.distance = self._racer.distance_covered
        self._stats.laps = self._racer.laps
        self._stats.lap_time_sum = self._racer.lap_time_sum
        self._stats.best_lap = self._racer.best_lap_time
        self._stats.place = (self._racer.finish_order
                             if self._racer.status == RacerStatus.FINISHED
                             else 0)
        self._stats.end_position = self._racer.position
        self._stats.zone_steps = self._racer.zone_steps
        self._stats.zone_entries = self._racer.zone_entries
        self._stats.pickups = self._racer.pickups
        self._stats.overtakes = self._racer.overtakes
        self._stats.wall_steps = self._racer.wall_steps
        self._stats.boost_seconds = self._racer.car.boost_seconds_total
        self._stats.drift_seconds = self._racer.car.drift_seconds_total
        self._stats.items_used = self._racer.items_used
        self._stats.shot_hits = self._racer.shot_hits
        self._stats.spin_outs_caused = self._racer.spin_outs_caused
        self._stats.knockouts = self._racer.knockouts

    def refresh_live_stats(self):
        # Refresh the live (unfinished) episode metrics for the AI vision
        # panel
        if self._episode_running:
            self._fill_stats(EpisodeEnd.TIMEOUT)
