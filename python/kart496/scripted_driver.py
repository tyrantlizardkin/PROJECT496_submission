"""
    File: scripted_driver.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This module is the scripted baseline, a hand-written waypoint
    follower with no learning: the Python twin of the C# ScriptedDriver.
    From the 223-value observation it reads only the next checkpoints in
    the car's frame, the forward speed and the heading; it aims a little
    way ahead, turns harder at larger angles, slows when the road bends
    and boosts on straights.
"""
import math
from dataclasses import dataclass

import numpy as np

from . import obs_layout as L


@dataclass
class ScriptedDriverConfig:
    """
    A class holding the tunable numbers of the scripted driver. Angles are
    in degrees and speeds are fractions of top speed.
    """

    lookahead_checkpoint: int = 1     # which checkpoint to aim at (0 = next)
    steer_deadband_deg: float = 4.0   # below this angle: go straight
    hard_steer_deg: float = 22.0      # above this angle: hard turn
    center_gain: float = 0.15         # pull back toward the centerline
    straight_speed: float = 0.95      # target speed on a straight
    corner_speed: float = 0.45        # target speed in the sharpest bends
    sharp_bend_deg: float = 60.0      # bend angle counted as "sharpest"
    brake_margin: float = 0.15        # brake when this far over the target
    boost_min_meter: float = 0.30     # boost only with this much meter
    boost_max_bend_deg: float = 8.0   # ... and only when the road is straight
    drift_bend_deg: float = 45.0      # drift in bends sharper than this
    drift_min_speed: float = 0.5      # ... when going at least this fast


class ScriptedDriver:
    """
    A class representing the scripted driver. It maps one observation
    vector to one action (five discrete branches).
    """

    def __init__(self, config=ScriptedDriverConfig()):
        """
        Initializes the driver.

        [config]: The ScriptedDriverConfig with the driver's numbers.
        """
        self.config = config

    @staticmethod
    def _angle_deg(vec):
        """
        Finds the signed angle to a point in the car's frame.

        [vec]: An (x, z) point in the car's frame.

        Returns: The angle in degrees (0 = dead ahead, positive = right).
        """
        return math.degrees(math.atan2(float(vec[0]), float(vec[1])))

    def bend_angle_deg(self, obs):
        """
        Measures how much the road ahead bends: the angle between the
        directions to the nearest and the farthest observed checkpoint.

        [obs]: One observation vector.

        Returns: The bend angle in degrees.
        """
        near = self._angle_deg(obs[L.checkpoint_slice(0)])
        far = self._angle_deg(
            obs[L.checkpoint_slice(L.CHECKPOINT_COUNT - 1)])
        return abs(far - near)

    def act(self, obs):
        """
        Chooses the action for one observation.

        [obs]: One observation vector.

        Returns: An array [steer, throttle, drift, boost, use_item].
        """
        c = self.config
        target = obs[L.checkpoint_slice(
            min(c.lookahead_checkpoint, L.CHECKPOINT_COUNT - 1))]
        angle = self._angle_deg(target)

        # Pull gently toward the centerline: right of centre -> steer left
        angle -= (c.center_gain * float(obs[L.LATERAL_OFFSET])
                  * c.hard_steer_deg)

        # Facing the wrong way: turn hard until the track is ahead again
        facing_backwards = float(obs[L.HEADING_COS]) < 0.0

        if facing_backwards:
            steer = L.STEER_HARD_RIGHT if angle >= 0 else L.STEER_HARD_LEFT
        elif abs(angle) < c.steer_deadband_deg:
            steer = L.STEER_STRAIGHT
        elif abs(angle) < c.hard_steer_deg:
            steer = L.STEER_RIGHT if angle > 0 else L.STEER_LEFT
        else:
            steer = L.STEER_HARD_RIGHT if angle > 0 else L.STEER_HARD_LEFT

        # Speed target: fast on straights, slower the more the road bends
        bend = self.bend_angle_deg(obs)
        sharpness = min(1.0, bend / max(1e-6, c.sharp_bend_deg))
        target_speed = (c.straight_speed
                        + (c.corner_speed - c.straight_speed) * sharpness)
        speed = float(obs[L.FORWARD_SPEED])

        if speed > target_speed + c.brake_margin:
            throttle = L.THROTTLE_BRAKE
        elif speed > target_speed:
            throttle = L.THROTTLE_COAST
        else:
            throttle = L.THROTTLE_ACCELERATE

        # Drift through sharp bends at speed; boost only on straights
        drift = int(bend > c.drift_bend_deg and speed > c.drift_min_speed
                    and steer != L.STEER_STRAIGHT)
        boost = int(
            float(obs[L.METER]) > c.boost_min_meter
            and bend < c.boost_max_bend_deg
            and steer == L.STEER_STRAIGHT
            and not facing_backwards
        )
        # The scripted driver never uses items
        use_item = 0

        return np.array([steer, throttle, drift, boost, use_item],
                        dtype=np.int32)

    def act_batch(self, obs_batch):
        """
        Chooses one action per row of a batch of observations.

        [obs_batch]: An array with one observation per row.

        Returns: An array with one action per row.
        """
        obs_batch = np.atleast_2d(obs_batch)
        return np.stack([self.act(row) for row in obs_batch], axis=0)
