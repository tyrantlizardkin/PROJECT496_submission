"""
    File: sensor_tuning.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program holds the ranges and angles of the agent's
    sensors and the scales that bring the observations to about [-1, 1].
    The numbers of rays and probes are fixed in ObservationLayout, because
    they set the network's input size. Changing a value here changes what a
    trained model perceives, so the models must be retrained after an edit.
    The game loads these from the settings asset
    Assets/Settings/SensorTuning.asset.
"""
from ..unity import Mathf, ScriptableObject


class SensorTuning(ScriptableObject):
    """
    A class representing the sensor settings asset.
    """

    def __init__(self):
        super().__init__()
        # ---- Forward tagged rays: a horizontal fan ahead of the car ----
        # Total angle covered by the fan, degrees (180 = from hard left to
        # hard right)
        self.ray_fan_degrees = 180.0
        self.ray_length = 45.0
        # Height of the ray origin relative to the car's centre
        self.ray_height_offset = 0.0

        # ---- Ground probes: rays angled down at the road ahead
        # (3 lanes x 4 distances) ----
        # Distance ahead of the car of each probe row, metres (4 entries)
        self.probe_distances = [5.0, 10.0, 17.0, 26.0]
        # Sideways spacing of the left and right probe lanes, metres
        self.probe_lane_offset = 3.5
        # Probes start this far above the car's centre
        self.probe_origin_height = 1.2
        # How far below the car's ground level a probe still counts as
        # hitting ground, metres
        self.probe_depth_tolerance = 1.0

        # ---- Normalisation scales ----
        # Yaw rate that maps to 1.0, degrees per second
        self.yaw_rate_scale = 180.0
        # Checkpoint vectors are divided by this distance, metres
        self.checkpoint_range = 80.0
        # Opponents further than this are not observed, metres
        self.opponent_range = 40.0
        # The centerline offset observation is clamped to +- this many
        # half widths (the charge lane lies beyond 1)
        self.lateral_offset_clamp = 2.5

    def probe_distance(self, row):
        """
        Finds how far ahead of the car a probe row aims.

        [row]: The probe row, 0 (near) to 3 (far).

        Returns: The distance in metres.
        """
        if self.probe_distances is None or len(self.probe_distances) == 0:
            return 5.0 * (row + 1)
        return self.probe_distances[Mathf.min(row,
                                              len(self.probe_distances) - 1)]
