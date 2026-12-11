"""
    File: track_math.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program turns a TrackLayout and the feature switches
    into a TrackData, with pure math and no scene objects: it samples the
    closed Catmull-Rom spline evenly, marks the detour, jump, cliffs and
    item zone, derives the walls, computes the paint fields, and places
    the checkpoints, grid and item caches.
"""
import copy

from ..unity import Mathf, Vector3
from .track_data import (FLOAT_MAX_VALUE, PaintChannel, RoadTintChannel,
                         TrackData)


class TrackMath:
    """
    A class holding the track generation math.
    """

    # Fine steps (about 0.2 m) used to measure the spline before
    # resampling
    DENSE_STEPS_PER_SEGMENT = 200
    GRID_SLOTS = 4
    # Metres of road tint before a feature when paint_horizon is unset
    DEFAULT_TINT_HORIZON = 40.0

    @staticmethod
    def build(layout, switches):
        """
        Builds the track samples from a layout.

        [layout]: The TrackLayout.
        [switches]: The FeatureSwitches (which features are on).

        Returns: The TrackData.
        """
        steps = TrackMath.DENSE_STEPS_PER_SEGMENT
        t = TrackData()
        # FeatureSwitches is a struct in C#: the track keeps its own copy
        t.switches = copy.copy(switches)
        n = len(layout.points)

        # ---- 1. Dense evaluation of the spline ----
        # With the cumulative length at each step
        dense_count = n * steps
        dense = [Vector3.ZERO] * dense_count
        for i in range(n):
            p0 = layout.point_position((i - 1 + n) % n, switches.tight_turns)
            p1 = layout.point_position(i, switches.tight_turns)
            p2 = layout.point_position((i + 1) % n, switches.tight_turns)
            p3 = layout.point_position((i + 2) % n, switches.tight_turns)
            for j in range(steps):
                dense[i * steps + j] = TrackMath.catmull_rom(
                    p0, p1, p2, p3, j / steps)
        cumulative = [0.0] * (dense_count + 1)
        for i in range(dense_count):
            cumulative[i + 1] = cumulative[i] + Vector3.distance(
                dense[i], dense[(i + 1) % dense_count])
        total = cumulative[dense_count]

        # ---- 2. Resample at even spacing ----
        count = Mathf.max(8, Mathf.round_to_int(
            total / Mathf.max(0.1, layout.sample_spacing)))
        t.count = count
        t.length = total
        t.spacing = total / count
        TrackMath._allocate(t, count)

        # The control-point coordinate of each sample
        param = [0.0] * count
        d = 0
        for k in range(count):
            s = k * t.spacing
            while d < dense_count - 1 and cumulative[d + 1] < s:
                d += 1
            span = Mathf.max(1e-6, cumulative[d + 1] - cumulative[d])
            u = (s - cumulative[d]) / span
            t.position[k] = Vector3.lerp(dense[d],
                                         dense[(d + 1) % dense_count], u)
            param[k] = (d + u) / steps

            segment = Mathf.min(n - 1, Mathf.floor_to_int(param[k]))
            fraction = param[k] - segment
            next_point = (segment + 1) % n
            t.half_width[k] = Mathf.lerp(
                layout.point_half_width(segment, switches.tight_turns),
                layout.point_half_width(next_point, switches.tight_turns),
                fraction)
            cp = layout.points[segment]
            t.cliff_left[k] = switches.cliffs and cp.cliff_left
            t.cliff_right[k] = switches.cliffs and cp.cliff_right
            t.item_zone[k] = cp.item_zone
            t.has_road[k] = True

        # Tangent, right vector and curvature from neighbouring samples
        for k in range(count):
            ahead = (t.position[(k + 1) % count]
                     - t.position[(k - 1 + count) % count])
            ahead = ahead.with_y(0.0)
            t.tangent[k] = ahead.normalized
            t.right[k] = Vector3.cross(Vector3.UP, t.tangent[k])
        for k in range(count):
            a = t.tangent[(k - 1 + count) % count]
            b = t.tangent[(k + 1) % count]
            # y of cross(a, b): positive when turning right
            sin_angle = a.z * b.x - a.x * b.z
            t.curvature[k] = (Mathf.asin(Mathf.clamp(sin_angle, -1.0, 1.0))
                              / (2.0 * t.spacing))

        # ---- 3. Charge detour lane ----
        t.detour_side = 1 if layout.detour_side >= 0 else -1
        t.detour_lane_width = layout.detour_lane_width
        t.detour_divider_width = layout.detour_divider_width
        detour_begin = TrackMath._distance_at_param(
            cumulative, layout.detour_start, n)
        detour_finish = TrackMath._distance_at_param(
            cumulative, layout.detour_end, n)
        detour_length = detour_finish - detour_begin
        full_extra = layout.detour_lane_width + layout.detour_divider_width
        taper = Mathf.min(layout.detour_taper, detour_length * 0.4)
        for k in range(count):
            into = k * t.spacing - detour_begin
            if detour_length <= 0.0 or into < 0.0 or into > detour_length:
                continue
            opening = Mathf.min(1.0, Mathf.min(into, detour_length - into)
                                / Mathf.max(0.01, taper))
            t.extra[k] = full_extra * Mathf.smooth_step(0.0, 1.0, opening)
            t.charge_lane[k] = opening >= 1.0
            if t.detour_first < 0:
                t.detour_first = k
            t.detour_last = k

        # ---- 4. Jump ----
        # Ramp, gap, landing
        in_jump = [False] * count
        if switches.jump:
            ramp_begin = TrackMath._distance_at_param(
                cumulative, layout.jump_start, n)
            ramp_finish = ramp_begin + layout.ramp_length
            gap_finish = ramp_finish + layout.gap_length
            for k in range(count):
                s = k * t.spacing
                if s >= ramp_begin and s <= ramp_finish:
                    t.is_ramp[k] = True
                    in_jump[k] = True
                    t.position[k] = t.position[k].with_y(
                        layout.ramp_height * (s - ramp_begin)
                        / Mathf.max(0.01, layout.ramp_length))
                    if t.ramp_first < 0:
                        t.ramp_first = k
                    t.ramp_last = k
                elif s > ramp_finish and s < gap_finish:
                    t.has_road[k] = False
                    in_jump[k] = True
                    t.gap_last = k

        # ---- 5. Walls ----
        # Everywhere there is road, except along open (cliff) edges
        for k in range(count):
            t.wall_left[k] = t.has_road[k] and not t.cliff_left[k]
            t.wall_right[k] = t.has_road[k] and not t.cliff_right[k]
        t.wall_height = layout.wall_height
        t.wall_thickness = layout.wall_thickness
        t.kill_height = -Mathf.abs(layout.kill_depth)
        t.item_cache_height = layout.item_cache_height
        t.item_cache_radius = layout.item_cache_radius
        t.sensor_volume_height = layout.sensor_volume_height

        # ---- 6. Gradient paint ----
        in_detour = [False] * count
        in_cliff = [False] * count
        for k in range(count):
            in_detour[k] = t.extra[k] > 0.0
            in_cliff[k] = t.cliff_left[k] or t.cliff_right[k]
        t.paint_values = [None] * PaintChannel.COUNT
        t.paint_values[PaintChannel.CHARGE] = TrackMath.compute_paint(
            in_detour, switches.paint_charge, switches.paint_horizon,
            t.spacing)
        t.paint_values[PaintChannel.CLIFF] = TrackMath.compute_paint(
            in_cliff, switches.paint_cliff, switches.paint_horizon,
            t.spacing)
        t.paint_values[PaintChannel.JUMP] = TrackMath.compute_paint(
            in_jump, switches.paint_jump, switches.paint_horizon, t.spacing)

        # Road tint (display only): the same gradient for every feature
        # the track has, whatever the paint switches say, so people
        # watching can see what is coming. Nothing observes it. The item
        # channel is filled in at step 9
        if switches.paint_horizon > 0.0:
            tint_horizon = switches.paint_horizon
        else:
            tint_horizon = TrackMath.DEFAULT_TINT_HORIZON
        t.road_tint_values = [None] * RoadTintChannel.COUNT
        t.road_tint_values[RoadTintChannel.CHARGE] = TrackMath.compute_paint(
            in_detour, True, tint_horizon, t.spacing)
        t.road_tint_values[RoadTintChannel.CLIFF] = TrackMath.compute_paint(
            in_cliff, True, tint_horizon, t.spacing)
        t.road_tint_values[RoadTintChannel.JUMP] = TrackMath.compute_paint(
            in_jump, True, tint_horizon, t.spacing)

        # ---- 7. Checkpoints ----
        # Checkpoint 0 is the start line at sample 0
        checkpoint_count = Mathf.max(4, Mathf.round_to_int(
            total / Mathf.max(1.0, layout.checkpoint_spacing)))
        t.checkpoints = [0] * checkpoint_count
        t.checkpoint_valid_start = [False] * checkpoint_count
        for j in range(checkpoint_count):
            index = (Mathf.round_to_int(j * count / checkpoint_count)
                     % count)
            t.checkpoints[j] = index
            t.checkpoint_valid_start[j] = True
            if t.ramp_first >= 0:
                s = index * t.spacing
                no_start_from = (t.ramp_first * t.spacing
                                 - layout.no_start_before_jump)
                no_start_to = (Mathf.max(t.ramp_last, t.gap_last)
                               * t.spacing + layout.no_start_after_jump)
                if s >= no_start_from and s <= no_start_to:
                    t.checkpoint_valid_start[j] = False

        # ---- 8. Starting grid ----
        # Two columns, staggered, behind the line
        t.grid_distance = [0.0] * TrackMath.GRID_SLOTS
        t.grid_lateral = [0.0] * TrackMath.GRID_SLOTS
        for slot in range(TrackMath.GRID_SLOTS):
            row = slot // 2
            column = slot % 2
            back = (layout.grid_first_row_behind_line
                    + row * layout.grid_row_spacing
                    + column * layout.grid_stagger)
            t.grid_distance[slot] = t.wrap_distance(total - back)
            index = t.index_at_distance(t.grid_distance[slot])
            t.grid_lateral[slot] = ((-1.0 if column == 0 else 1.0)
                                    * layout.grid_lateral_fraction
                                    * t.half_width[index])

        # ---- 9. Item caches ----
        # Spread along the item zone, alternating sides
        in_items = [False] * count
        if switches.items:
            t.item_cache_positions = TrackMath._place_item_caches(
                t, layout, in_items)
        else:
            t.item_cache_positions = []
        t.road_tint_values[RoadTintChannel.ITEM] = TrackMath.compute_paint(
            in_items, True, tint_horizon, t.spacing)
        return t

    @staticmethod
    def _allocate(t, count):
        # Make every per-sample list, filled with C#'s default values
        t.position = [Vector3.ZERO] * count
        t.tangent = [Vector3.ZERO] * count
        t.right = [Vector3.ZERO] * count
        t.half_width = [0.0] * count
        t.extra = [0.0] * count
        t.curvature = [0.0] * count
        t.has_road = [False] * count
        t.is_ramp = [False] * count
        t.charge_lane = [False] * count
        t.wall_left = [False] * count
        t.wall_right = [False] * count
        t.cliff_left = [False] * count
        t.cliff_right = [False] * count
        t.item_zone = [False] * count

    @staticmethod
    def catmull_rom(p0, p1, p2, p3, t):
        """
        Evaluates a uniform Catmull-Rom spline, which passes through p1
        (t = 0) and p2 (t = 1).

        [p0]: The control point before p1.
        [p1]: The start of the segment.
        [p2]: The end of the segment.
        [p3]: The control point after p2.
        [t]: How far along the segment, 0 to 1.

        Returns: The point on the spline.
        """
        t2 = t * t
        t3 = t2 * t
        return 0.5 * ((2.0 * p1) + (-p0 + p2) * t
                      + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                      + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)

    @staticmethod
    def _distance_at_param(cumulative, param, point_count):
        """
        Finds the distance along the track of a control-point coordinate
        such as 3.5.

        [cumulative]: The cumulative length at each dense step.
        [param]: The control-point coordinate.
        [point_count]: The number of control points.

        Returns: The distance in metres.
        """
        clamped = Mathf.clamp(param, 0.0, point_count)
        dense_index = clamped * TrackMath.DENSE_STEPS_PER_SEGMENT
        lower = Mathf.min(len(cumulative) - 2,
                          Mathf.floor_to_int(dense_index))
        return Mathf.lerp(cumulative[lower], cumulative[lower + 1],
                          dense_index - lower)

    @staticmethod
    def compute_paint(in_feature, channel_on, horizon, spacing):
        """
        Computes one paint channel: 1 on the feature itself, fading
        linearly to 0 at horizon metres BEFORE it, measured along the
        track. After the feature the value drops straight to 0. All zeros
        when the channel is off.

        [in_feature]: For each sample, True on the feature.
        [channel_on]: Whether the channel is switched on.
        [horizon]: How many metres before the feature the paint starts.
        [spacing]: The distance between samples.

        Returns: The paint value of each sample.
        """
        count = len(in_feature)
        values = [0.0] * count
        if not channel_on or horizon <= 0.0:
            return values

        # Walk backwards twice round the loop carrying "metres until the
        # next feature"
        distance_ahead = FLOAT_MAX_VALUE
        for pass_number in range(2):
            for k in range(count - 1, -1, -1):
                if in_feature[k]:
                    distance_ahead = 0.0
                elif distance_ahead < FLOAT_MAX_VALUE:
                    distance_ahead += spacing
                if pass_number == 1 and distance_ahead < FLOAT_MAX_VALUE:
                    values[k] = Mathf.clamp01(1.0 - distance_ahead / horizon)
        return values

    @staticmethod
    def _place_item_caches(t, layout, cache_stretch):
        """
        Places the caches, shared out over the item zones in order round
        the lap from the start line (earlier zones take any remainder). A
        layout with one zone puts every cache in it. Also marks
        cache_stretch from the first cache to the last in each zone, for
        the display-only road tint; the cache positions are unchanged by
        that.

        [t]: The TrackData being built.
        [layout]: The TrackLayout.
        [cache_stretch]: For each sample, set to True between the first
                         and last cache of a zone.

        Returns: The list of cache positions (local space).
        """
        # A zone may wrap across the start line, so a zone begins at a
        # zone sample whose predecessor is not in the zone
        starts = []
        for k in range(t.count):
            if t.item_zone[k] and not t.item_zone[t.wrap(k - 1)]:
                starts.append(k)
        caches = []
        if len(starts) == 0 or layout.item_cache_count <= 0:
            return caches

        margin = Mathf.round_to_int(layout.item_zone_margin / t.spacing)
        for zone in range(len(starts)):
            first = starts[zone]
            run = 0
            while run < t.count and t.item_zone[t.wrap(first + run)]:
                run += 1

            in_zone = (layout.item_cache_count // len(starts)
                       + (1 if zone < layout.item_cache_count % len(starts)
                          else 0))
            usable = Mathf.max(1, run - 2 * margin)
            first_offset = -1
            last_offset = -1
            for c in range(in_zone):
                fraction = (c + 0.5) / in_zone
                offset = margin + Mathf.round_to_int(fraction * usable)
                if first_offset < 0:
                    first_offset = offset
                last_offset = offset
                index = t.wrap(first + offset)
                # Alternate right, left, right... round the whole lap
                side = 1.0 if len(caches) % 2 == 0 else -1.0
                lateral = (side * layout.item_cache_lateral_fraction
                           * t.half_width[index])
                caches.append(t.position[index] + t.right[index] * lateral
                              + Vector3.UP * layout.item_cache_height)
            offset = first_offset
            while offset >= 0 and offset <= last_offset:
                cache_stretch[t.wrap(first + offset)] = True
                offset += 1
        return caches
