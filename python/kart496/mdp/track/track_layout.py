"""
    File: track_layout.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program holds a track as data: a closed centerline
    through control points, plus where the charge detour, jump, cliffs and
    item caches go (3.5 means half way between control points 3 and 4).
    TrackMath turns it into samples and TrackBuilder into meshes. The C#
    control point has a field and a method both named tight; here the
    method is tight() and the field tight_position.
"""
from ..unity import ScriptableObject, Vector2, Vector3


class TrackControlPoint:
    """
    A class representing one control point of the centerline. The
    attributes describe the stretch of track from this point to the next
    one.
    """

    def __init__(self, x=None, z=None, half_width=None):
        """
        Makes a control point. With no arguments every field keeps its
        default; with x, z and half_width the point sits at (x, z) with
        that half width whether tight turns are on or off.

        [x]: The x position in metres.
        [z]: The z position in metres.
        [half_width]: The half width of the road in metres.
        """
        # Position (x, z) in metres when tight turns are OFF (wide,
        # gentle layout)
        self.gentle = Vector2(0.0, 0.0)
        # Position (x, z) when tight turns are ON. Equal to gentle for
        # points that do not move
        self.tight_position = Vector2(0.0, 0.0)
        self.half_width_gentle = 7.0
        self.half_width_tight = 7.0
        # With cliffs ON, the left wall is missing along this stretch
        self.cliff_left = False
        # With cliffs ON, the right wall is missing along this stretch
        self.cliff_right = False
        # Item caches are placed along this stretch when items are ON
        self.item_zone = False

        if x is not None:
            self.gentle = Vector2(x, z)
            self.tight_position = self.gentle
            self.half_width_gentle = float(half_width)
            self.half_width_tight = float(half_width)

    def tight(self, x, z, half_width):
        """
        Sets where this point moves to, and how narrow it gets, with
        tight turns on.

        [x]: The x position in metres with tight turns on.
        [z]: The z position in metres with tight turns on.
        [half_width]: The half width with tight turns on.

        Returns: This control point, so calls can be chained.
        """
        self.tight_position = Vector2(x, z)
        self.half_width_tight = float(half_width)
        return self

    def cliffs(self, left, right):
        """
        Sets which edges are open (no wall) with cliffs on.

        [left]: True to open the left edge.
        [right]: True to open the right edge.

        Returns: This control point, so calls can be chained.
        """
        self.cliff_left = left
        self.cliff_right = right
        return self

    def items(self):
        # Marks this stretch as an item zone; returns this point for
        # chaining
        self.item_zone = True
        return self


class TrackLayout(ScriptableObject):
    """
    A class representing a track layout asset (a ScriptableObject in
    Unity).
    """

    def __init__(self):
        # The asset's name (Unity's Object.name)
        self.name = ""

        # Catalog (see TrackCatalog)
        # Name shown on the setup screen, the audience card and the HUD
        self.display_name = "CIRCUIT"
        # Held-out tracks are never trained on (environment parameter
        # track = -1 skips them). They test whether a policy can drive a
        # circuit it has never seen
        self.held_out = False

        # Centerline (a closed Catmull-Rom spline through these points)
        self.points = []
        # Distance between generated samples along the centerline, metres
        self.sample_spacing = 1.0
        # Distance between checkpoints, metres
        self.checkpoint_spacing = 25.0

        # Charge-zone detour: an extra lane on one side with a charge
        # surface. Start and end are control-point coordinates
        self.detour_start = 3.6
        self.detour_end = 6.4
        # +1 = lane on the right of the road, -1 = on the left. Put it on
        # the outside of a bend so it costs time
        self.detour_side = 1
        # Length over which the lane widens in and narrows out, metres
        self.detour_taper = 18.0
        self.detour_lane_width = 6.0
        # Width of the wall separating the lane from the road, metres
        self.detour_divider_width = 0.8

        # Jump: ramp, gap over the void, flat landing
        # Control-point coordinate where the ramp begins
        self.jump_start = 8.4
        self.ramp_length = 12.0
        # Raised from 1.2 for more air
        self.ramp_height = 1.8
        self.gap_length = 7.0
        # Random checkpoint starts are not allowed this many metres before
        # the ramp (cars need a run-up)
        self.no_start_before_jump = 60.0
        # ...or this many metres after the gap
        self.no_start_after_jump = 15.0

        # Walls and the void
        self.wall_height = 1.0
        self.wall_thickness = 0.6
        # A car this far below the road counts as fallen (the kill volume)
        self.kill_depth = 10.0
        # Height of the invisible volumes over the charge lane and the
        # ramp that forward rays detect, metres
        self.sensor_volume_height = 1.6

        # Starting grid (behind the start line, which is at control
        # point 0)
        self.grid_rows = 2
        self.grid_first_row_behind_line = 6.0
        self.grid_row_spacing = 7.0
        # Sideways position of the two grid columns as a fraction of the
        # half width
        self.grid_lateral_fraction = 0.4
        # The second column starts this far behind the first (staggered
        # grid), metres
        self.grid_stagger = 3.0

        # Item caches (placed along stretches marked as item zones)
        self.item_cache_count = 3
        # Sideways position as a fraction of the half width: off the
        # racing line
        self.item_cache_lateral_fraction = 0.6
        self.item_cache_height = 0.9
        # Pickup radius of an item cache, metres (also how large it looks
        # to the forward rays)
        self.item_cache_radius = 1.3
        # Caches keep this distance from the ends of the item zone, metres
        self.item_zone_margin = 12.0

    def point_position(self, index, tight_turns):
        """
        Finds the position of a control point for the tight-turn switch.

        [index]: The control point's index.
        [tight_turns]: True when tight turns are on.

        Returns: The position as a Vector3 (y = 0).
        """
        p = self.points[index]
        v = p.tight_position if tight_turns else p.gentle
        return Vector3(v.x, 0.0, v.y)

    def point_half_width(self, index, tight_turns):
        """
        Finds the half width of a control point for the tight-turn switch.

        [index]: The control point's index.
        [tight_turns]: True when tight turns are on.

        Returns: The half width in metres.
        """
        p = self.points[index]
        return p.half_width_tight if tight_turns else p.half_width_gentle

    def reset_to_default_circuit(self):
        """
        Fills this layout with the project's first circuit ("the test
        circuit").

        Driving direction is counter-clockwise seen from above (left
        turns). In order:
          0-3    start/finish straight (wide, heading +X)
          3-7    the big east sweeper, with the charge detour lane on its
                 outside
          7-10   north straight with the jump
          10-13  the cliff stretch (open edges when cliffs are on), tower
                 landmark beside it
          13-19  west end: a wide arc when tight turns are off; a hairpin
                 followed by a right-left chicane when they are on
          19-0   wide stretch with item caches, leading back to the line
        The numbers were checked offline for length (about 770 m),
        minimum corner radius (about 21 m gentle, 12 m tight) and that the
        loop never comes within 35 m of itself. The tests re-check these.
        """
        self.display_name = "CIRCUIT"
        self.held_out = False
        self.detour_start = 3.6
        self.detour_end = 6.4
        self.detour_side = 1
        self.jump_start = 8.4
        self.points = [
            # Start line
            TrackControlPoint(-10, 0, 8),  # 0
            TrackControlPoint(30, 0, 8),  # 1
            TrackControlPoint(65, 0, 8),  # 2
            # Sweeper entry
            TrackControlPoint(95, 0, 7.5),  # 3
            TrackControlPoint(128, 16, 7),  # 4
            TrackControlPoint(140, 50, 7),  # 5
            TrackControlPoint(128, 84, 7),  # 6
            # Sweeper exit
            TrackControlPoint(95, 100, 7),  # 7
            # The jump is on 8-10
            TrackControlPoint(55, 100, 7),  # 8
            TrackControlPoint(15, 100, 7),  # 9
            # The cliff stretch begins
            TrackControlPoint(-25, 99, 7).cliffs(True, False),  # 10
            TrackControlPoint(-70, 105, 7).cliffs(True, True),  # 11
            TrackControlPoint(-112, 94, 7).cliffs(False, True),  # 12
            # The west end begins
            TrackControlPoint(-150, 80, 7).tight(-148, 89, 6),  # 13
            TrackControlPoint(-178.3, 68.3, 7).tight(-176, 88, 4.5),  # 14
            # Hairpin
            TrackControlPoint(-190, 40, 7).tight(-193, 78, 4.5),  # 15
            TrackControlPoint(-178.3, 11.7, 7).tight(-193, 58, 4.5),  # 16
            TrackControlPoint(-150, 0, 7).tight(-176, 47, 4.5),  # 17
            # Chicane
            TrackControlPoint(-115, 0, 7).tight(-140, 36, 4.5),  # 18
            # Item stretch
            TrackControlPoint(-80, 0, 8).tight(-104, 8, 6).items(),  # 19
            TrackControlPoint(-45, 0, 9).items(),  # 20
        ]

    @staticmethod
    def create_default():
        """
        Makes a layout in memory with the default circuit (used by tests
        and as a fallback).

        Returns: The TrackLayout.
        """
        layout = TrackLayout()
        layout.name = "TrackLayout (default)"
        layout.reset_to_default_circuit()
        return layout
