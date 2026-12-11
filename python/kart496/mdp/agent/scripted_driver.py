"""
    File: scripted_driver.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program is the non-learning baseline driver, a waypoint
    follower: it steers toward a look-ahead point on the centerline and
    slows enough for the tightest corner ahead, using the same five action
    branches as the agent. The game uses it for the scripted baseline and
    the stage 4a rivals. (kart496/scripted_driver.py is the Python-side
    driver that works from observations.)
"""
from ..items.held_item import ItemType
from ..unity import Mathf, Vector3
from .observation_layout import ActionLayout


class ScriptedDriverSettings:
    """
    A class holding the tunable numbers of the scripted waypoint follower.
    It lives inside KartTuning (KartTuning.scripted).
    """

    def __init__(self):
        # The driver aims at a point this far ahead on the centerline,
        # metres...
        self.look_ahead_base = 7.0
        # ...plus this many seconds of travel at the current speed
        self.look_ahead_seconds = 0.35
        # Aim errors smaller than this are 'straight', degrees
        self.steer_dead_angle = 2.5
        # Aim errors larger than this use the hard steering level, degrees
        self.steer_hard_angle = 14.0
        # How far ahead the driver scans for corners when choosing its
        # speed, metres
        self.brake_scan_distance = 45.0
        # Sideways acceleration the driver is willing to pull in a corner,
        # m/s^2 (higher = faster cornering)
        self.cornering_acceleration = 13.0
        # Braking the driver assumes when deciding how early to slow down,
        # m/s^2
        self.planned_braking = 16.0
        self.min_corner_speed = 9.0
        # Brake when this much faster than the target speed, m/s; coast in
        # between
        self.brake_margin = 2.5
        # Boost on straights when the meter is above this (below the 0.5
        # refill cap, so the scripted cars use the refill)
        self.boost_above_meter = 0.4
        # A stretch counts as straight when its tightest radius ahead is
        # larger than this, metres
        self.straight_radius = 150.0
        # If the aim point is further off the nose than this (the car is
        # facing a wall or the wrong way), reverse and turn. Degrees
        self.reverse_angle = 75.0
        # Per-slot speed factors so scripted opponents are not identical
        self.slot_skill = [1.0, 0.95, 0.9, 0.85]
        # Per-slot sideways line offsets as a fraction of the half width
        self.slot_line = [0.0, 0.25, -0.25, 0.4]

    def skill(self, slot):
        # The speed factor of a grid slot
        if self.slot_skill is not None and len(self.slot_skill) > 0:
            return self.slot_skill[Mathf.abs(slot) % len(self.slot_skill)]
        return 1.0

    def line(self, slot):
        # The sideways line offset of a grid slot
        if self.slot_line is not None and len(self.slot_line) > 0:
            return self.slot_line[Mathf.abs(slot) % len(self.slot_line)]
        return 0.0


class ScriptedDriver:
    """
    A class holding the scripted driver's decision rule.
    """

    class ItemSense:
        """
        A class representing what the driver knows about its item. The
        default is nothing held.
        """

        def __init__(self):
            self.held = ItemType.NONE
            # A SHOT fired now would lock onto a car
            self.has_lock_target = False
            # Cars a PULSE fired now would shove
            self.cars_in_pulse_range = 0

    @staticmethod
    def decide(track, point, world_position, forward, forward_speed, meter,
               slot, tuning, branches, items=None):
        """
        Fills branches with the scripted driver's choice. Items: a BOOST is
        used on a straight, a SHOT as soon as it would lock onto a car, a
        PULSE as soon as a car is within reach. Without items, it never
        uses an item.

        [track]: The TrackData.
        [point]: The car's TrackPoint.
        [world_position]: The car's world position.
        [forward]: The car's forward direction.
        [forward_speed]: The car's forward speed, m/s.
        [meter]: The car's boost meter, 0..1.
        [slot]: The car's grid slot.
        [tuning]: The KartTuning (its scripted settings are used).
        [branches]: The list of 5 action branches to fill.
        [items]: An ItemSense (None = nothing held).
        """
        if items is None:
            items = ScriptedDriver.ItemSense()
        s = tuning.scripted
        skill = s.skill(slot)

        # ---- Steering: aim at a point ahead on the (slightly offset)
        # centerline ----
        look_ahead = (s.look_ahead_base
                      + Mathf.max(0.0, forward_speed) * s.look_ahead_seconds)
        aim_index = track.index_at_distance(point.distance + look_ahead)
        line_offset = s.line(slot) * track.half_width[aim_index]
        aim = track.world_point(point.distance + look_ahead, line_offset)
        to_aim = aim - world_position
        to_aim = to_aim.with_y(0.0)
        # + = aim is to the right
        angle = Vector3.signed_angle(forward, to_aim, Vector3.UP)

        steer = ActionLayout.STEER_STRAIGHT
        if Mathf.abs(angle) > s.steer_hard_angle:
            steer = (ActionLayout.STEER_HARD_RIGHT if angle > 0.0
                     else ActionLayout.STEER_HARD_LEFT)
        elif Mathf.abs(angle) > s.steer_dead_angle:
            steer = (ActionLayout.STEER_RIGHT if angle > 0.0
                     else ActionLayout.STEER_LEFT)

        # ---- Speed: slow for the tightest corner coming up ----
        # For each sample ahead, the cornering speed is
        # sqrt(a_lat / curvature); the car may be faster now as long as it
        # can brake down to that speed in the distance available
        target_speed = tuning.top_speed * tuning.boost_top_speed_multiplier
        tightest = 0.0
        scan_samples = Mathf.ceil_to_int(s.brake_scan_distance
                                         / track.spacing)
        for k in range(scan_samples + 1):
            index = track.wrap(point.index + k)
            curvature = Mathf.abs(track.curvature[index])
            if curvature > tightest:
                tightest = curvature
            if curvature < 1e-4:
                continue
            corner_speed = Mathf.max(
                s.min_corner_speed,
                Mathf.sqrt(s.cornering_acceleration / curvature)) * skill
            distance = k * track.spacing
            allowed_now = Mathf.sqrt(corner_speed * corner_speed
                                     + 2.0 * s.planned_braking * distance)
            if allowed_now < target_speed:
                target_speed = allowed_now
        target_speed = Mathf.min(target_speed,
                                 tuning.top_speed
                                 * tuning.boost_top_speed_multiplier * skill)

        if forward_speed > target_speed + s.brake_margin:
            throttle = ActionLayout.THROTTLE_BRAKE
        elif forward_speed > target_speed:
            throttle = ActionLayout.THROTTLE_COAST
        else:
            throttle = ActionLayout.THROTTLE_ACCELERATE

        # ---- Boost on straights; no drifting (keeps the baseline simple
        # and safe) ----
        straight_ahead = tightest < 1.0 / Mathf.max(1.0, s.straight_radius)
        clear_straight = (straight_ahead
                          and throttle == ActionLayout.THROTTLE_ACCELERATE
                          and Mathf.abs(angle) < s.steer_hard_angle)
        boost = clear_straight and meter > s.boost_above_meter

        use_item = False
        if items.held == ItemType.BOOST:
            use_item = clear_straight
        elif items.held == ItemType.SHOT:
            use_item = items.has_lock_target
        elif items.held == ItemType.PULSE:
            use_item = items.cars_in_pulse_range > 0

        # ---- Recovery: pointing badly wrong (after a spin or a wall hit)
        # -> back up and turn ----
        # While reversing the kart steers like a car, so turning the wheel
        # AWAY from the aim point swings the nose toward it
        if Mathf.abs(angle) > s.reverse_angle:
            steer = (ActionLayout.STEER_HARD_LEFT if angle > 0.0
                     else ActionLayout.STEER_HARD_RIGHT)
            throttle = ActionLayout.THROTTLE_BRAKE
            boost = False
            use_item = False

        branches[ActionLayout.BRANCH_STEER] = steer
        branches[ActionLayout.BRANCH_THROTTLE] = throttle
        branches[ActionLayout.BRANCH_DRIFT] = 0
        branches[ActionLayout.BRANCH_BOOST] = 1 if boost else 0
        branches[ActionLayout.BRANCH_USE_ITEM] = 1 if use_item else 0


# C# nests ItemSense inside ScriptedDriver; it can be imported from here too
ItemSense = ScriptedDriver.ItemSense
