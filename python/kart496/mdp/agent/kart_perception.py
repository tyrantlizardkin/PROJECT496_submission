"""
    File: kart_perception.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program fills the observation vector in the layout of
    ObservationLayout: the car's own state, the surface under it, forward
    rays that report what they hit, a grid of ground probes ahead (a probe
    that hits nothing is a drop, which is how cliffs are seen), the
    nearest opponents and the held item. The stage is never observed;
    switched-off features leave their slots at zero.
"""
from ..config.game_layers import GameLayers
from ..track.track_data import SurfaceType
from ..unity import (Mathf, Physics, Quaternion, QueryTriggerInteraction,
                     Vector3)
from .observation_layout import ObservationLayout

# C#'s float.MaxValue
FLOAT_MAX_VALUE = 3.4028234663852886e+38


class KartPerception:
    """
    A class that writes one car's observations.
    """

    def __init__(self, racer, race, kart, sensors):
        """
        Connects the perception to its car.

        [racer]: The car's Racer.
        [race]: The RaceManager of its area.
        [kart]: The KartTuning.
        [sensors]: The SensorTuning.
        """
        self._racer = racer
        self._race = race
        self._kart = kart
        self._sensors = sensors

        # Scratch lists for picking the nearest opponents
        self._nearest_sqr = [0.0] * ObservationLayout.OPPONENT_COUNT
        self._nearest = [None] * ObservationLayout.OPPONENT_COUNT

    def write(self, obs):
        """
        Writes all ObservationLayout.TOTAL values into obs.

        [obs]: The observation list to fill (changed in place).
        """
        for i in range(len(obs)):
            obs[i] = 0.0
        track = self._race.track
        if track is None:
            return

        self._write_self(obs, track)
        self._write_surface_under_car(obs, track)
        self._write_forward_rays(obs)
        self._write_ground_probes(obs, track)
        self._write_opponents(obs)
        self._write_item(obs)

    # ---- Section 6: held item type ----

    def _write_item(self, obs):
        # Set the one-hot slot of the held item, if any
        slot = ObservationLayout.item_slot(self._racer.item.type)
        if slot >= 0:
            obs[slot] = 1.0

    # ---- Section 1: self state ----

    def _write_self(self, obs, track):
        """
        Writes the car's own state.

        [obs]: The observation list.
        [track]: The TrackData.
        """
        car = self._racer.car
        body = car.transform
        point = self._racer.point

        obs[ObservationLayout.FORWARD_SPEED] = KartPerception._clamp(
            car.forward_speed / self._kart.top_speed, 2.0)
        obs[ObservationLayout.LATERAL_SPEED] = KartPerception._clamp(
            car.lateral_speed / self._kart.top_speed, 2.0)
        obs[ObservationLayout.YAW_RATE] = KartPerception._clamp(
            car.yaw_rate_degrees / self._sensors.yaw_rate_scale, 3.0)
        obs[ObservationLayout.SLIDE_ANGLE] = KartPerception._clamp(
            car.slide_angle / 90.0, 1.0)
        obs[ObservationLayout.AIRBORNE] = 0.0 if car.is_grounded else 1.0
        obs[ObservationLayout.DRIFTING] = 1.0 if car.is_drifting else 0.0
        obs[ObservationLayout.METER] = car.meter
        obs[ObservationLayout.HELD_ITEM] = (1.0 if self._racer.item.has_item
                                            else 0.0)
        obs[ObservationLayout.IN_CHARGE_ZONE] = (
            1.0 if self._racer.in_charge_zone else 0.0)

        # Heading relative to the track direction, as sine and cosine of
        # the angle (+ sine = pointing right of the track)
        tangent = track.tangent[point.index]
        forward = body.forward
        obs[ObservationLayout.HEADING_SIN] = (tangent.z * forward.x
                                              - tangent.x * forward.z)
        obs[ObservationLayout.HEADING_COS] = (tangent.x * forward.x
                                              + tangent.z * forward.z)

        obs[ObservationLayout.LATERAL_OFFSET] = KartPerception._clamp(
            point.lateral / Mathf.max(0.1, track.half_width[point.index]),
            self._sensors.lateral_offset_clamp)

        # The next three checkpoints, as (x, z) in the car's own frame
        next_checkpoint = track.next_checkpoint(point.distance)
        for k in range(ObservationLayout.CHECKPOINT_COUNT):
            checkpoint = (next_checkpoint + k) % len(track.checkpoints)
            local = body.inverse_transform_point(
                track.world_position(track.checkpoints[checkpoint]))
            at = (ObservationLayout.CHECKPOINTS
                  + k * ObservationLayout.CHECKPOINT_VALUES)
            obs[at] = KartPerception._clamp(
                local.x / self._sensors.checkpoint_range, 1.0)
            obs[at + 1] = KartPerception._clamp(
                local.z / self._sensors.checkpoint_range, 1.0)

        obs[ObservationLayout.LAP_PROGRESS] = self._racer.lap_fraction(track)

        # Race position one-hot; all zeros when driving alone or as a ghost
        if self._race.observe_opponents and self._race.racer_count > 1:
            index = Mathf.clamp(self._racer.position - 1, 0,
                                ObservationLayout.MAX_CARS - 1)
            obs[ObservationLayout.POSITION_ONE_HOT + index] = 1.0

    # ---- Section 2: surface under the car ----

    def _write_surface_under_car(self, obs, track):
        """
        Writes the surface one-hot and the paint values under the car.

        [obs]: The observation list.
        [track]: The TrackData.
        """
        surface = (self._racer.surface if self._racer.car.is_grounded
                   else SurfaceType.NONE)
        if surface == SurfaceType.NONE and self._racer.car.is_grounded:
            surface = SurfaceType.ROAD
        obs[ObservationLayout.UNDER_START + int(surface)] = 1.0

        at = ObservationLayout.UNDER_START + ObservationLayout.SURFACE_TYPES
        for channel in range(ObservationLayout.PAINT_CHANNELS):
            obs[at + channel] = track.paint(channel, self._racer.point.index)

    # ---- Section 3: forward tagged rays ----

    def _write_forward_rays(self, obs):
        """
        Casts the fan of forward rays and writes what each one hit.

        [obs]: The observation list.
        """
        body = self._racer.car.transform
        origin = body.position + Vector3.UP * self._sensors.ray_height_offset
        mask = GameLayers.forward_ray_mask(self._race.observe_opponents)
        half_fan = self._sensors.ray_fan_degrees * 0.5

        for r in range(ObservationLayout.RAY_COUNT):
            # Ray 0 points furthest left, the middle ray straight ahead,
            # the last furthest right
            fraction = (r / (ObservationLayout.RAY_COUNT - 1)
                        if ObservationLayout.RAY_COUNT > 1 else 0.5)
            angle = Mathf.lerp(-half_fan, half_fan, fraction)
            direction = Quaternion.angle_axis(angle, Vector3.UP) * body.forward

            at = (ObservationLayout.RAYS_START
                  + r * ObservationLayout.RAY_VALUES)
            # Triggers are included: caches, the charge zone and the ramp
            # are trigger volumes
            hit = Physics.raycast(origin, direction, self._sensors.ray_length,
                                  mask, QueryTriggerInteraction.COLLIDE)
            if hit is not None:
                # Hit flag, then the distance fraction
                obs[at] = 1.0
                obs[at + 1] = hit.distance / self._sensors.ray_length
                tag = KartPerception._tag_for_layer(
                    hit.collider.game_object.layer)
                if tag >= 0:
                    obs[at + 2 + tag] = 1.0
            else:
                # Nothing within range
                obs[at + 1] = 1.0

    @staticmethod
    def _tag_for_layer(layer):
        """
        Finds the forward-ray tag of a physics layer.

        [layer]: The layer of the object a ray hit.

        Returns: The tag index, or -1 for a layer with no tag.
        """
        if layer == GameLayers.WALL:
            return ObservationLayout.TAG_WALL
        elif layer == GameLayers.CAR:
            return ObservationLayout.TAG_CAR
        elif layer == GameLayers.ITEM_CACHE:
            return ObservationLayout.TAG_ITEM_CACHE
        elif layer == GameLayers.CHARGE_ZONE:
            return ObservationLayout.TAG_CHARGE_ZONE
        elif layer == GameLayers.RAMP:
            return ObservationLayout.TAG_RAMP
        else:
            return -1

    # ---- Section 4: ground probes ahead ----

    def _write_ground_probes(self, obs, track):
        """
        Casts the grid of ground probes and writes the surface each one
        found.

        [obs]: The observation list.
        [track]: The TrackData.
        """
        body = self._racer.car.transform
        origin = (body.position
                  + Vector3.UP * self._sensors.probe_origin_height)
        # Height of the probe origin above the road the car is hovering
        # over
        origin_above_ground = (self._sensors.probe_origin_height
                               + self._kart.hover_height)

        for row in range(ObservationLayout.PROBE_DISTANCES):
            for lane in range(ObservationLayout.PROBE_LANES):
                lateral = ((lane - (ObservationLayout.PROBE_LANES - 1) * 0.5)
                           * self._sensors.probe_lane_offset)
                # Aim at the point on the car's ground level, 'distance'
                # ahead and 'lateral' to the side...
                target = (body.position
                          + body.forward * self._sensors.probe_distance(row)
                          + body.right * lateral
                          + Vector3.DOWN * self._kart.hover_height)
                to_target = target - origin
                # ...and let the ray continue a little below that level
                # before giving up
                reach = (to_target.magnitude
                         * (origin_above_ground
                            + self._sensors.probe_depth_tolerance)
                         / origin_above_ground)

                at = (ObservationLayout.PROBES_START
                      + (row * ObservationLayout.PROBE_LANES + lane)
                      * ObservationLayout.PROBE_VALUES)
                hit = Physics.raycast(origin, to_target.normalized, reach,
                                      GameLayers.ground_mask(),
                                      QueryTriggerInteraction.IGNORE)
                if hit is None:
                    # No ground there: a drop ahead. All of this probe's
                    # values stay 0
                    continue

                # Hit flag
                obs[at] = 1.0
                # Surface type and paint come from the track data at the
                # hit point, not from pixels
                where = track.locate(hit.point, self._racer.point.index, 60)
                surface = track.surface_at(where.index, where.lateral)
                if surface == SurfaceType.NONE:
                    # The ray did hit ground
                    surface = SurfaceType.ROAD
                obs[at + 1 + int(surface)] = 1.0
                paint_at = at + 1 + ObservationLayout.PROBE_SURFACE_TYPES
                for channel in range(ObservationLayout.PAINT_CHANNELS):
                    obs[paint_at + channel] = track.paint(channel,
                                                          where.index)

    # ---- Section 5: nearest opponents ----

    def _write_opponents(self, obs):
        """
        Writes the three nearest running opponents within range, nearest
        first.

        [obs]: The observation list.
        """
        # Solo or ghost: all zeros
        if not self._race.observe_opponents or self._race.racer_count <= 1:
            return

        body = self._racer.car.transform
        range_sqr = self._sensors.opponent_range * self._sensors.opponent_range
        for i in range(len(self._nearest)):
            self._nearest[i] = None
            self._nearest_sqr[i] = FLOAT_MAX_VALUE

        # Keep the three closest running cars, nearest first (a small
        # insertion sort)
        for i in range(self._race.racer_count):
            other = self._race.get_racer(i)
            if other is self._racer or not other.is_running:
                continue
            sqr = (other.car.transform.position
                   - body.position).sqr_magnitude
            if sqr > range_sqr:
                continue
            for k in range(len(self._nearest)):
                if sqr >= self._nearest_sqr[k]:
                    continue
                for m in range(len(self._nearest) - 1, k, -1):
                    self._nearest[m] = self._nearest[m - 1]
                    self._nearest_sqr[m] = self._nearest_sqr[m - 1]
                self._nearest[k] = other
                self._nearest_sqr[k] = sqr
                break

        for k in range(len(self._nearest)):
            other = self._nearest[k]
            if other is None:
                continue
            relative_position = body.inverse_transform_point(
                other.car.transform.position)
            relative_velocity = body.inverse_transform_direction(
                other.car.velocity - self._racer.car.velocity)
            at = (ObservationLayout.OPPONENTS_START
                  + k * ObservationLayout.OPPONENT_VALUES)
            # Present
            obs[at] = 1.0
            obs[at + 1] = KartPerception._clamp(
                relative_position.x / self._sensors.opponent_range, 1.0)
            obs[at + 2] = KartPerception._clamp(
                relative_position.z / self._sensors.opponent_range, 1.0)
            obs[at + 3] = KartPerception._clamp(
                relative_velocity.x / self._kart.top_speed, 2.0)
            obs[at + 4] = KartPerception._clamp(
                relative_velocity.z / self._kart.top_speed, 2.0)

    @staticmethod
    def _clamp(value, limit):
        return Mathf.clamp(value, -limit, limit)
