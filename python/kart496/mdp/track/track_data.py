"""
    File: track_data.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program holds the generated track as plain lists, one
    entry per centerline sample (about 1 m apart), and answers every
    "where am I" question: progress and laps, the charge zone, the paint
    the agent observes, the surface under a probe. It also lists the
    surface, paint and tint channel numbers. The C# fields and methods
    both named paint and roadTint become paint_values / paint() and
    road_tint_values / road_tint().
"""
import math

from ..config.stage_presets import FeatureSwitches
from ..unity import Mathf, Quaternion, Vector3

# C#'s float.MaxValue, the start value of "nearest so far" searches
FLOAT_MAX_VALUE = 3.4028234663852886e38


class SurfaceType:
    """
    A class listing what the ground is at a point. The order is the
    one-hot order in the observations.
    """

    ROAD = 0
    CHARGE = 1
    RAMP = 2
    # Nothing below: off the road, or over the jump gap
    NONE = 3


class PaintChannel:
    """
    A class listing the three gradient-paint channels, in observation
    order.
    """

    CHARGE = 0
    CLIFF = 1
    JUMP = 2
    COUNT = 3


class RoadTintChannel:
    """
    A class listing the road tint channels: the colour on the road ahead
    of each feature, for people watching. Display only: no car observes
    them, so the tint never changes how a trained model drives. The first
    three match PaintChannel; items have no observed channel.
    """

    CHARGE = PaintChannel.CHARGE
    CLIFF = PaintChannel.CLIFF
    JUMP = PaintChannel.JUMP
    ITEM = 3
    COUNT = 4


class TrackPoint:
    """
    A class representing a position in track coordinates (a struct in
    C#).
    """

    def __init__(self, index=0, distance=0.0, lateral=0.0):
        # Nearest centerline sample
        self.index = index
        # Metres along the centerline from the start line, in [0, length)
        self.distance = distance
        # Metres to the right of the centerline (negative = left)
        self.lateral = lateral


class TrackData:
    """
    A class representing the generated track, made by TrackMath.build.
    The lists are in the area's local space; methods taking or returning
    "world" positions add origin (areas are only ever moved, never
    rotated).
    """

    def __init__(self):
        # World position of the area this track belongs to
        self.origin = Vector3.ZERO
        self.switches = FeatureSwitches()

        # Number of samples
        self.count = 0
        # Lap length in metres
        self.length = 0.0
        # Exact distance between samples (length / count)
        self.spacing = 0.0

        # Centerline point (y includes the ramp's rise)
        self.position = None
        # Horizontal unit vector pointing along the track
        self.tangent = None
        # Horizontal unit vector pointing to the right of the track
        self.right = None
        # Half width of the main road
        self.half_width = None
        # Extra width on the detour side (the lane plus divider)
        self.extra = None
        # Signed turn rate in radians per metre (+ = right turn)
        self.curvature = None

        # False over the jump gap
        self.has_road = None
        self.is_ramp = None
        # The detour lane is fully open here and carries the charge
        # surface
        self.charge_lane = None
        self.wall_left = None
        self.wall_right = None
        # Open edge (only when cliffs are switched on)
        self.cliff_left = None
        self.cliff_right = None
        self.item_zone = None

        # paint[channel][sample] in C#, already zero for channels that are
        # switched off
        self.paint_values = None
        # roadTint[channel][sample] in C#: the same 0-to-1 gradient for
        # every feature the track has, whatever the paint switches say.
        # Display only (RoadTintChannel)
        self.road_tint_values = None

        # Sample index of each checkpoint; checkpoint 0 is the start line
        self.checkpoints = None
        # False where a random start would be unfair (just before the
        # jump)
        self.checkpoint_valid_start = None
        # Local positions for the item caches (empty when items are off)
        self.item_cache_positions = None
        # Starting grid: distance along the track of each of the 4 slots
        self.grid_distance = None
        # ...and its sideways offset
        self.grid_lateral = None

        # +1 right, -1 left
        self.detour_side = 0
        self.detour_lane_width = 0.0
        self.detour_divider_width = 0.0
        # First and last sample of the whole detour (tapers included)
        self.detour_first = -1
        self.detour_last = -1
        # Jump sample ranges; -1 when the jump is off
        self.ramp_first = -1
        self.ramp_last = -1
        self.gap_last = -1

        self.wall_height = 0.0
        self.wall_thickness = 0.0
        # Local y below which a car has fallen
        self.kill_height = 0.0
        self.item_cache_height = 0.0
        self.item_cache_radius = 0.0
        # Height of the ray-visible charge and ramp volumes
        self.sensor_volume_height = 0.0

    # ---- Index helpers ----

    def wrap(self, index):
        """
        Wraps a sample index into 0..count-1.

        [index]: Any sample index, possibly negative or past the end.

        Returns: The wrapped index.
        """
        # C#'s % keeps the sign of the left side, so a negative remainder
        # is moved up by count
        m = int(math.fmod(index, self.count))
        return m + self.count if m < 0 else m

    def index_at_distance(self, distance):
        return self.wrap(Mathf.round_to_int(distance / self.spacing))

    def wrap_distance(self, distance):
        """
        Wraps a distance along the track into one lap.

        [distance]: Any distance in metres.

        Returns: The wrapped distance.
        """
        # C#'s % on floats keeps the sign of the left side, like fmod
        m = math.fmod(distance, self.length)
        return m + self.length if m < 0.0 else m

    def delta_distance(self, from_distance, to_distance):
        """
        Finds the signed distance from one track position to another
        along the loop, taking the short way round: the result is in
        (-length/2, +length/2]. This is what makes progress continuous
        across the start line.

        [from_distance]: The distance along the track to start from.
        [to_distance]: The distance along the track to go to.

        Returns: The signed distance in metres.
        """
        delta = to_distance - from_distance
        if delta > self.length * 0.5:
            delta -= self.length
        elif delta <= -self.length * 0.5:
            delta += self.length
        return delta

    # ---- Locating a point on the track ----

    def locate(self, world, hint, window=30):
        """
        Finds the track coordinates of a world position.

        [world]: The position to locate.
        [hint]: The sample index the point was at recently. Only samples
                within window of it are searched, which is fast and stops
                the search from jumping to a different part of the loop.
                Pass -1 to search everything.
        [window]: How many samples either side of hint to search.

        Returns: A TrackPoint.
        """
        p = world - self.origin
        best = 0
        best_sqr = FLOAT_MAX_VALUE

        if hint < 0 or window * 2 + 1 >= self.count:
            for i in range(self.count):
                d = TrackData._sqr_distance_xz(p, self.position[i])
                if d < best_sqr:
                    best_sqr = d
                    best = i
        else:
            for k in range(-window, window + 1):
                i = self.wrap(hint + k)
                d = TrackData._sqr_distance_xz(p, self.position[i])
                if d < best_sqr:
                    best_sqr = d
                    best = i

        offset = p - self.position[best]
        result = TrackPoint()
        result.index = best
        result.lateral = (offset.x * self.right[best].x
                          + offset.z * self.right[best].z)
        along = (offset.x * self.tangent[best].x
                 + offset.z * self.tangent[best].z)
        result.distance = self.wrap_distance(best * self.spacing + along)
        return result

    @staticmethod
    def _sqr_distance_xz(a, b):
        # Squared distance on the ground plane (height ignored)
        dx = a.x - b.x
        dz = a.z - b.z
        return dx * dx + dz * dz

    # ---- Road bounds and surface ----

    def left_bound(self, index):
        """
        Finds the lateral position of the left edge of the drivable
        surface.

        [index]: The sample index.

        Returns: The lateral position (a negative number).
        """
        return (-self.half_width[index]
                - (self.extra[index] if self.detour_side < 0 else 0.0))

    def right_bound(self, index):
        """
        Finds the lateral position of the right edge of the drivable
        surface.

        [index]: The sample index.

        Returns: The lateral position.
        """
        return (self.half_width[index]
                + (self.extra[index] if self.detour_side > 0 else 0.0))

    def in_charge_lane(self, index, lateral):
        """
        Checks whether a lateral position is inside the charge lane at a
        sample.

        [index]: The sample index.
        [lateral]: Metres to the right of the centerline.

        Returns: True inside the charge lane.
        """
        if not self.charge_lane[index]:
            return False
        # Distance toward the detour side
        side = lateral * self.detour_side
        return (side >= self.half_width[index] + self.detour_divider_width
                and side <= self.half_width[index] + self.extra[index])

    def surface_at(self, index, lateral):
        """
        Finds the surface at a track position, straight from the
        generated data (not from pixels).

        [index]: The sample index.
        [lateral]: Metres to the right of the centerline.

        Returns: A SurfaceType value.
        """
        if not self.has_road[index]:
            return SurfaceType.NONE
        if (lateral < self.left_bound(index)
                or lateral > self.right_bound(index)):
            return SurfaceType.NONE
        if self.is_ramp[index]:
            return SurfaceType.RAMP
        if self.in_charge_lane(index, lateral):
            return SurfaceType.CHARGE
        return SurfaceType.ROAD

    def paint(self, channel, index):
        return self.paint_values[channel][index]

    def road_tint(self, channel, index):
        # The road's display tint; never part of what a car observes
        if self.road_tint_values is not None:
            return self.road_tint_values[channel][index]
        return 0.0

    # ---- World-space helpers ----

    def world_position(self, index):
        return self.origin + self.position[index]

    def world_point(self, distance, lateral):
        """
        Finds the world position at a distance along the track and a
        sideways offset.

        [distance]: Metres along the track.
        [lateral]: Metres to the right of the centerline.

        Returns: The world position.
        """
        wrapped = self.wrap_distance(distance)
        index = self.wrap(Mathf.floor_to_int(wrapped / self.spacing))
        along = wrapped - index * self.spacing
        return (self.origin + self.position[index]
                + self.tangent[index] * along + self.right[index] * lateral)

    def checkpoint_distance(self, checkpoint):
        return self.checkpoints[checkpoint] * self.spacing

    def next_checkpoint(self, distance):
        """
        Finds the first checkpoint strictly ahead of a distance.

        [distance]: Metres along the track.

        Returns: The index into checkpoints.
        """
        wrapped = self.wrap_distance(distance)
        for j in range(len(self.checkpoints)):
            if self.checkpoint_distance(j) > wrapped + 0.001:
                return j
        # Past the last checkpoint: the next one is the start line
        return 0

    def get_grid_pose(self, slot, hover_height):
        """
        Finds the position and facing for a car on starting-grid slot
        0..3.

        [slot]: The grid slot.
        [hover_height]: How high above the road the car floats.

        Returns: A tuple (world_position, rotation).
        """
        index = self.index_at_distance(self.grid_distance[slot])
        world_position = (self.world_point(self.grid_distance[slot],
                                           self.grid_lateral[slot])
                          + Vector3.UP * hover_height)
        rotation = Quaternion.look_rotation(self.tangent[index], Vector3.UP)
        return world_position, rotation

    def get_checkpoint_pose(self, checkpoint, hover_height):
        """
        Finds the position and facing for a car placed on the centerline
        at a checkpoint.

        [checkpoint]: The checkpoint index.
        [hover_height]: How high above the road the car floats.

        Returns: A tuple (world_position, rotation).
        """
        index = self.checkpoints[checkpoint]
        world_position = (self.origin + self.position[index]
                          + Vector3.UP * hover_height)
        rotation = Quaternion.look_rotation(self.tangent[index], Vector3.UP)
        return world_position, rotation
