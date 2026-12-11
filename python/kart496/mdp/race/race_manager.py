"""
    File: race_manager.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program runs one area's race or training episode: the
    grid, the countdown, progress and laps (counted from distance, so
    checkpoints are always passed in order), race positions, elimination
    after a fall, and the finish. Areas never interact. It also owns the
    area's ItemArena and records who hit whom, to credit spin-outs and
    knockouts (a car that falls soon after another car hit it).
"""
from ..dotnet_random import INT_MAX, INT_MIN
from ..unity import Mathf, MonoBehaviour, Random, Time
from ..agent.episode_stats import EpisodeEnd
from ..items.item_arena import ItemArena
from ..track.track_data import SurfaceType
from .race_setup import ControllerKind, RaceSetup
from .ranking import RacerStatus, RankEntry, Ranking


class RacePhase:
    """
    A class listing the phases of a race.
    """

    IDLE = 0
    # The cars appear on the grid
    RENDER_IN = 1
    # 3-2-1; the cars cannot move
    COUNTDOWN = 2
    RACING = 3
    FINISHED = 4


class RaceManager(MonoBehaviour):
    """
    A class representing the referee of one area's race: it places the
    cars, counts progress and laps, ranks the cars and ends episodes.
    """

    def __init__(self):
        super().__init__()
        # Set by RaceArea before each race
        self.render_in_seconds = 0.0
        self.countdown_seconds = 0.0
        # Training: start the next race immediately when one ends
        self.auto_restart = False
        # False in ghost mode: cars neither observe nor are ranked against
        # each other for rewards
        self.observe_opponents = True

        self.track = None
        self.settings = None
        self.phase = RacePhase.IDLE
        self.race_time = 0.0
        # Seconds left in the render-in or countdown phase
        self.phase_time_left = 0.0
        self.finished_count = 0

        # Events for the UI and effects (lists of functions to call)
        self.phase_changed = []
        # Called with 3, 2, 1, then 0 for GO
        self.countdown_tick = []
        self.racer_finished = []
        self.racer_eliminated = []
        self.lap_completed = []
        # Called when the cars have been placed on the grid for a new race
        self.race_reset = []
        self.race_ended = []
        # Called when a car is knocked off the track: with the attacker,
        # then the car that fell
        self.knockout = []

        self._racers = []
        self._caches = []
        self._items = ItemArena()
        self._listening = []
        self._kart = None
        self._rank_entries = [RankEntry()
                              for i in range(RaceSetup.SLOT_COUNT)]
        self._positions = [0] * RaceSetup.SLOT_COUNT
        self._last_countdown_number = 0
        self._restart_requested = False

    @property
    def items(self):
        # The area's items: rolls, shots in flight, pulses
        return self._items

    @property
    def racer_count(self):
        return len(self._racers)

    @property
    def restart_requested(self):
        return self._restart_requested

    def get_racer(self, index):
        return self._racers[index]

    def find_slot(self, slot):
        """
        Finds the racer in a car slot.

        [slot]: The car slot, 0 to 3.

        Returns: The Racer, or None if that slot is empty.
        """
        for i in range(len(self._racers)):
            if self._racers[i].slot == slot:
                return self._racers[i]
        return None

    def configure(self, track, kart, racers, caches):
        """
        Gives the manager its track, cars and item caches. RaceArea calls
        this whenever they are (re)built.

        [track]: The area's TrackData.
        [kart]: The KartTuning.
        [racers]: The list of Racers.
        [caches]: The list of ItemCaches.
        """
        self.track = track
        self._kart = kart
        # Stop listening to the old cars (C#'s -= does nothing when the
        # function is not in the list)
        for i in range(len(self._listening)):
            if self._listening[i] is not None:
                handlers = self._listening[i].attacked
                if self._on_attacked in handlers:
                    handlers.remove(self._on_attacked)
        self._listening.clear()
        self._racers.clear()
        self._racers.extend(racers)
        # Listen to each car's hits, and let its item slot roll items
        # from this area
        for i in range(len(self._racers)):
            self._racers[i].car.attacked.append(self._on_attacked)
            self._listening.append(self._racers[i].car)
            self._racers[i].item.roller = self._items.roll
        self._caches.clear()
        self._caches.extend(caches)
        # Grow the ranking buffers if there are more cars than slots
        if len(self._rank_entries) < len(self._racers):
            self._rank_entries = [RankEntry()
                                  for i in range(len(self._racers))]
            self._positions = [0] * len(self._racers)

    # ---- Starting a race ----------------------------------------------

    def start_race(self, settings):
        """
        Places every car, resets all state and begins the render-in, the
        countdown or the race.

        [settings]: The EnvSettings for this race.
        """
        self.settings = settings
        self.race_time = 0.0
        self.finished_count = 0
        self._restart_requested = False

        self._place_cars()
        # Drawn after the grid order, so a seeded race places the cars as
        # before
        self._items.reset(self._racers, self._kart, settings,
                          Random.range(INT_MIN, INT_MAX),
                          self.observe_opponents)
        for i in range(len(self._caches)):
            self._caches[i].respawn_delay = settings.cache_respawn_delay
            self._caches[i].reset_cache()
        self._update_positions(False)
        for i in range(len(self._racers)):
            self._racers[i].start_position = self._racers[i].position
        for handler in self.race_reset:
            handler()

        if self.render_in_seconds > 0.0:
            self._enter_phase(RacePhase.RENDER_IN, self.render_in_seconds)
        elif self.countdown_seconds > 0.0:
            self._begin_countdown()
        else:
            self._begin_racing()

    def _place_cars(self):
        # Put every car on the grid (or, alone, at a random checkpoint)
        solo = len(self._racers) == 1
        grid_order = [0, 1, 2, 3]
        if self.settings.random_grid_slot:
            self._shuffle(grid_order)

        for i in range(len(self._racers)):
            racer = self._racers[i]
            racer.reset_for_race()
            racer.item.reset_state()

            if solo and self.settings.random_start_checkpoint:
                # Start somewhere random on the lap; laps are then counted
                # from that point
                checkpoint = self._random_start_checkpoint()
                position, rotation = self.track.get_checkpoint_pose(
                    checkpoint, self._kart.hover_height)
                racer.track_distance = self.track.checkpoint_distance(
                    checkpoint)
                racer.lap_origin = racer.track_distance
            else:
                # Grid start: the car sits a few metres behind the line,
                # so its distance is negative
                grid_slot = grid_order[i % len(grid_order)]
                position, rotation = self.track.get_grid_pose(
                    grid_slot, self._kart.hover_height)
                racer.track_distance = (self.track.grid_distance[grid_slot]
                                        - self.track.length)
                racer.lap_origin = 0.0

            racer.car.reset_state(position, rotation)
            racer.car.controls_locked = True
            racer.point = self.track.locate(position, -1)
            racer.surface = self.track.surface_at(racer.point.index,
                                                  racer.point.lateral)

    def _random_start_checkpoint(self):
        # A random checkpoint that is fair to start from (the first fair
        # one from a random place)
        count = len(self.track.checkpoints)
        # Unity's generator is seeded by the trainer's --seed
        first = Random.range(0, count)
        for k in range(count):
            candidate = (first + k) % count
            if self.track.checkpoint_valid_start[candidate]:
                return candidate
        return 0

    def _shuffle(self, values):
        # Shuffle the list in place (Fisher-Yates, from the end)
        for i in range(len(values) - 1, 0, -1):
            j = Random.range(0, i + 1)
            swap = values[i]
            values[i] = values[j]
            values[j] = swap

    def _enter_phase(self, phase, seconds):
        self.phase = phase
        self.phase_time_left = seconds
        for handler in self.phase_changed:
            handler(phase)

    def _begin_countdown(self):
        self._last_countdown_number = (
            Mathf.ceil_to_int(self.countdown_seconds) + 1)
        self._enter_phase(RacePhase.COUNTDOWN, self.countdown_seconds)

    def _begin_racing(self):
        # Unlock the cars and start every agent's episode: GO
        for i in range(len(self._racers)):
            self._racers[i].car.controls_locked = False
            self._racers[i].lap_start_time = 0.0
            if self._racers[i].agent is not None:
                self._racers[i].agent.begin_episode(self.settings)
        self._enter_phase(RacePhase.RACING, 0.0)
        for handler in self.countdown_tick:
            handler(0)

    def request_restart(self):
        # Restart the race at the next physics step (pause menu, results)
        self._restart_requested = True

    # ---- Items and hits -----------------------------------------------

    def use_item(self, racer):
        """
        Uses the racer's held item, if it has one and the race is on. The
        agent's Use Item action calls this.

        [racer]: The Racer using its item.

        Returns: True if an item was used.
        """
        if (self.phase != RacePhase.RACING or racer is None
                or not racer.is_running):
            return False
        return self._items.use(racer)

    def _racer_of(self, car):
        # The racer driving a car, or None
        for i in range(len(self._racers)):
            if self._racers[i].car is car:
                return self._racers[i]
        return None

    def _on_attacked(self, victim_car, attacker_car, spin_out):
        """
        Remembers who hit a car (with its nose, a shot or a pulse), and
        credits a spin-out.

        [victim_car]: The KartController that was hit.
        [attacker_car]: The KartController that hit it.
        [spin_out]: True if the hit spun the car out.
        """
        if self.phase != RacePhase.RACING:
            return
        victim = self._racer_of(victim_car)
        attacker = self._racer_of(attacker_car)
        if (victim is None or attacker is None or victim is attacker
                or not victim.is_running):
            return
        victim.last_attacker = attacker
        victim.last_attack_time = self.race_time
        if spin_out:
            attacker.spin_outs_caused += 1

    @staticmethod
    def is_knockout(attack_time, last_grounded_time, window):
        """
        Decides whether a fall counts as a knockout for the last car that
        hit the faller: it does if that hit came no more than
        knockout_window seconds before the faller last touched the ground
        (or while it was in the air), so a long fall from the jump still
        counts.

        [attack_time]: The race time of the last hit.
        [last_grounded_time]: The race time the faller last touched the
                              ground.
        [window]: The knockout window in seconds.

        Returns: True if the fall is a knockout.
        """
        return last_grounded_time - attack_time <= window

    # ---- The physics-step loop ----------------------------------------

    def fixed_update(self):
        """
        Runs one physics step: counts down the render-in and the countdown,
        or steps the race.
        """
        if self.track is None or self.settings is None:
            return
        dt = Time.fixed_delta_time

        if self.phase == RacePhase.RENDER_IN:
            self.phase_time_left -= dt
            if self.phase_time_left <= 0.0:
                if self.countdown_seconds > 0.0:
                    self._begin_countdown()
                else:
                    self._begin_racing()

        elif self.phase == RacePhase.COUNTDOWN:
            self.phase_time_left -= dt
            number = Mathf.ceil_to_int(self.phase_time_left)
            if number != self._last_countdown_number and number >= 1:
                self._last_countdown_number = number
                for handler in self.countdown_tick:
                    handler(number)
            if self.phase_time_left <= 0.0:
                self._begin_racing()

        elif self.phase == RacePhase.RACING:
            self._step_race(dt)

    def _step_race(self, dt):
        """
        Moves the race on by one physics step: updates every running car,
        re-ranks the field, ends finished episodes, and ends the race when
        it is over.

        [dt]: The step length in seconds.
        """
        self.race_time += dt
        self._items.step(dt)

        for i in range(len(self._racers)):
            if self._racers[i].is_running:
                self._update_racer(self._racers[i])

        self._update_positions(True)

        # Anyone who finished or fell this step ends their episode now
        # (after the ranking, so the places are right)
        for i in range(len(self._racers)):
            racer = self._racers[i]
            if racer.is_running or racer.car.is_parked:
                continue
            racer.car.park()
            if racer.agent is not None:
                racer.agent.finish_episode(
                    EpisodeEnd.FINISHED
                    if racer.status == RacerStatus.FINISHED
                    else EpisodeEnd.ELIMINATED)

        any_running = False
        any_learner = False
        any_learner_running = False
        for i in range(len(self._racers)):
            racer = self._racers[i]
            any_running |= racer.is_running
            if racer.kind != ControllerKind.LEARNING:
                continue
            any_learner = True
            any_learner_running |= racer.is_running
        time_up = self.race_time >= self.settings.episode_time_limit
        # While training there is no point simulating scripted opponents
        # after every learner is done
        learners_done = (self.auto_restart and any_learner
                         and not any_learner_running)
        if not any_running or time_up or learners_done:
            self._end_race()

    def _update_racer(self, racer):
        """
        Updates one running car: its progress, the surface under it, its
        laps, and whether it finished or fell off.

        [racer]: The Racer to update.
        """
        car = racer.car
        position = car.transform.position

        # 1. Progress: the signed distance moved along the centerline
        # since the last step
        previous = racer.point
        racer.point = self.track.locate(position, previous.index)
        moved = self.track.delta_distance(previous.distance,
                                          racer.point.distance)
        racer.track_distance += moved
        racer.distance_covered += moved

        # 2. The surface under the car and the charge zone (from the
        # track data)
        racer.surface = (self.track.surface_at(racer.point.index,
                                               racer.point.lateral)
                         if car.is_grounded else SurfaceType.NONE)
        if car.is_grounded:
            racer.last_grounded_time = self.race_time
        in_zone = racer.surface == SurfaceType.CHARGE
        if in_zone and not racer.in_charge_zone:
            racer.zone_entries += 1
        racer.in_charge_zone = in_zone
        car.in_charge_zone = in_zone
        if in_zone:
            racer.zone_steps += 1
        if car.is_touching_wall:
            racer.wall_steps += 1

        # 3. Laps: every full track length beyond the lap origin is one lap
        laps_now = Mathf.max(0, Mathf.floor_to_int(
            (racer.track_distance - racer.lap_origin) / self.track.length))
        while racer.laps < laps_now:
            racer.laps += 1
            racer.last_lap_time = self.race_time - racer.lap_start_time
            racer.lap_start_time = self.race_time
            racer.lap_time_sum += racer.last_lap_time
            if (racer.best_lap_time <= 0.0
                    or racer.last_lap_time < racer.best_lap_time):
                racer.best_lap_time = racer.last_lap_time
            for handler in self.lap_completed:
                handler(racer)
        if racer.laps >= self.settings.laps_per_episode:
            racer.status = RacerStatus.FINISHED
            self.finished_count += 1
            racer.finish_order = self.finished_count
            racer.finish_time = self.race_time
            for handler in self.racer_finished:
                handler(racer)
            return

        # 4. Falling off the track is the only way to be eliminated
        if position.y - self.track.origin.y < self.track.kill_height:
            racer.status = RacerStatus.ELIMINATED
            attacker = racer.last_attacker
            if attacker is not None and RaceManager.is_knockout(
                    racer.last_attack_time, racer.last_grounded_time,
                    self.settings.knockout_window):
                attacker.knockouts += 1
                for handler in self.knockout:
                    handler(attacker, racer)
            for handler in self.racer_eliminated:
                handler(racer)

    def _update_positions(self, count_overtakes):
        """
        Re-ranks the field.

        [count_overtakes]: True to add every position a running car gained
                           to its overtake total.
        """
        count = len(self._racers)
        for i in range(count):
            racer = self._racers[i]
            self._rank_entries[i].status = racer.status
            self._rank_entries[i].finish_order = racer.finish_order
            self._rank_entries[i].track_distance = racer.track_distance
            self._rank_entries[i].distance_covered = racer.distance_covered
        Ranking.compute(self._rank_entries, count, self._positions)
        for i in range(count):
            racer = self._racers[i]
            if (count_overtakes and racer.is_running
                    and self._positions[i] < racer.position):
                racer.overtakes += racer.position - self._positions[i]
            racer.position = self._positions[i]

    def _end_race(self):
        # Cars still running were cut off by the time limit: a
        # truncation, not a failure
        for i in range(len(self._racers)):
            racer = self._racers[i]
            if not racer.is_running:
                continue
            racer.car.controls_locked = True
            if racer.agent is not None:
                racer.agent.finish_episode(EpisodeEnd.TIMEOUT)
        self._items.clear_shots()
        self._enter_phase(RacePhase.FINISHED, 0.0)
        for handler in self.race_ended:
            handler()
        if self.auto_restart:
            self._restart_requested = True

    def abandon_race(self):
        # Stop the current race without reporting episodes (the trainer
        # reset the environment)
        for i in range(len(self._racers)):
            if self._racers[i].agent is not None:
                self._racers[i].agent.abandon_episode()
        self._items.clear_shots()
        self.phase = RacePhase.IDLE
