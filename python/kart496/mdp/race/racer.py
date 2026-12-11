"""
    File: racer.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: A Racer is one car's race state: where it is on the track, its
    laps and position, and the running totals behind the behaviour metrics.
    The RaceManager owns and updates it; the agent reads it for its
    observations and reward.
"""
from ..track.track_data import SurfaceType, TrackPoint
from .race_setup import ControllerKind
from .ranking import RacerStatus


class Racer:
    """
    A class representing one car's race state.
    """

    def __init__(self):
        # ---- Identity (set once when the car is created) ----
        # 0..3
        self.slot = 0
        self.kind = ControllerKind.LEARNING
        # Plate text, e.g. "PPO", "5K", "2M"
        self.label = ""
        # Longer line for the audience card and the vision panel
        self.description = ""
        # bodyIndex, accent, isPlayerBody and visualRoot left out: they
        # only choose and hold how the car looks
        # The car's KartController, HeldItem and KartAgent
        self.car = None
        self.item = None
        self.agent = None

        # ---- Progress ----
        # Current track coordinates
        self.point = TrackPoint()
        # Race distance in metres measured from the start line; negative
        # on the grid, grows by one lap length per lap
        self.track_distance = 0.0
        # Metres driven along the track since this race or episode began
        # (backing up subtracts)
        self.distance_covered = 0.0
        # track_distance at which lap counting starts: 0 for grid starts,
        # the start point for random-checkpoint starts
        self.lap_origin = 0.0
        self.laps = 0
        self.lap_start_time = 0.0
        self.last_lap_time = 0.0
        self.best_lap_time = 0.0
        self.lap_time_sum = 0.0

        # ---- Standing ----
        self.status = RacerStatus.RUNNING
        # 1 = leading
        self.position = 1
        self.start_position = 1
        # Set when finished
        self.finish_order = 0
        self.finish_time = 0.0
        self.in_charge_zone = False
        self.surface = SurfaceType.ROAD

        # ---- Running totals for the behaviour metrics ----
        # Physics steps on the charge surface
        self.zone_steps = 0
        self.zone_entries = 0
        self.wall_steps = 0
        # Positions gained, gross
        self.overtakes = 0
        # Rivals this car hit that fell off within the knockout window
        self.knockouts = 0
        # Rivals this car spun out
        self.spin_outs_caused = 0
        self.items_used = 0
        # Shots this car fired that hit a car
        self.shot_hits = 0

        # ---- Who last hit this car (for crediting knockouts) ----
        self.last_attacker = None
        self.last_attack_time = 0.0
        # Race time the car last touched the ground
        self.last_grounded_time = 0.0

    @property
    def is_running(self):
        return self.status == RacerStatus.RUNNING

    @property
    def pickups(self):
        # Items picked up so far (0 if the car has no item holder)
        return self.item.pickup_count if self.item is not None else 0

    def lap_fraction(self, track):
        """
        Finds the fraction of the current lap completed (by track
        position).

        [track]: The TrackData.

        Returns: The fraction, 0..1.
        """
        return (self.point.distance / track.length if track.length > 0.0
                else 0.0)

    def reset_for_race(self):
        """
        Clears the race state for a new race or episode (the identity
        stays).
        """
        self.track_distance = 0.0
        self.distance_covered = 0.0
        self.lap_origin = 0.0
        self.laps = 0
        self.lap_start_time = 0.0
        self.last_lap_time = 0.0
        self.best_lap_time = 0.0
        self.lap_time_sum = 0.0
        self.status = RacerStatus.RUNNING
        self.position = 1
        self.start_position = 1
        self.finish_order = 0
        self.finish_time = 0.0
        self.in_charge_zone = False
        self.surface = SurfaceType.ROAD
        self.zone_steps = 0
        self.zone_entries = 0
        self.wall_steps = 0
        self.overtakes = 0
        self.knockouts = 0
        self.spin_outs_caused = 0
        self.items_used = 0
        self.shot_hits = 0
        self.last_attacker = None
        self.last_attack_time = 0.0
        self.last_grounded_time = 0.0
