"""
    File: track_catalog.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program holds the project's circuits, all built from the
    same parts (centerline, charge detour, jump, cliffs, item zone), so
    every curriculum stage works on every circuit. Several circuits stop a
    policy from memorising one layout: 0 CIRCUIT (the original), 1 KIDNEY,
    2 ESSES, 3 DELTA and 4 HOOK are trained on; 5 SKETCH, traced from a
    hand drawing (track.png), is held out. Every layout passes the same
    checks: a 700-920 m lap (SKETCH 1370 m), corners wider than the road,
    the ramp on a long straight and the charge lane outside a bend. In the
    game each layout is written to an editable asset; this is the fallback.
"""
from ..unity import Mathf
from .track_layout import TrackControlPoint, TrackLayout


class TrackCatalog:
    """
    A class holding the circuit definitions.
    """

    # Value of the "track" environment parameter that spreads the training
    # circuits over the areas
    TRAINING_MIX = -1
    CIRCUIT = 0
    KIDNEY = 1
    ESSES = 2
    DELTA = 3
    HOOK = 4
    SKETCH = 5

    # Asset-file ids, in catalog order
    IDS = ["Circuit", "Kidney", "Esses", "Delta", "Hook", "Sketch"]

    @staticmethod
    def count():
        return len(TrackCatalog.IDS)

    @staticmethod
    def create(index):
        """
        Makes an in-memory layout for one catalog entry (tests, and the
        fallback when an asset is missing).

        [index]: The catalog index.

        Returns: The TrackLayout.
        """
        layout = TrackLayout()
        layout.name = ("TrackLayout "
                       + TrackCatalog.IDS[Mathf.clamp(
                           index, 0, TrackCatalog.count() - 1)]
                       + " (built-in)")
        TrackCatalog.fill(layout, index)
        return layout

    @staticmethod
    def fill(layout, index):
        """
        Writes one catalog entry's centerline and feature positions into a
        layout.

        [layout]: The TrackLayout to fill.
        [index]: The catalog index (clamped to the catalog).
        """
        choice = Mathf.clamp(index, 0, TrackCatalog.count() - 1)
        if choice == TrackCatalog.KIDNEY:
            TrackCatalog._fill_kidney(layout)
        elif choice == TrackCatalog.ESSES:
            TrackCatalog._fill_esses(layout)
        elif choice == TrackCatalog.DELTA:
            TrackCatalog._fill_delta(layout)
        elif choice == TrackCatalog.HOOK:
            TrackCatalog._fill_hook(layout)
        elif choice == TrackCatalog.SKETCH:
            TrackCatalog._fill_sketch(layout)
        else:
            layout.reset_to_default_circuit()

    @staticmethod
    def for_area(setting, area_index, held_out):
        """
        Chooses which circuit an area drives for a "track" setting. A
        value from 0 up puts that circuit in every area. TRAINING_MIX (-1)
        gives area i the i-th circuit that is not held out, cycling, so 8
        areas over 4 training circuits drive each circuit twice.

        [setting]: The "track" setting.
        [area_index]: The area's index.
        [held_out]: For each circuit, True if it is held out.

        Returns: The circuit's catalog index.
        """
        count = len(held_out)
        if count == 0:
            return 0
        if setting >= 0:
            return Mathf.min(setting, count - 1)

        training = []
        for i in range(count):
            if not held_out[i]:
                training.append(i)
        if len(training) == 0:
            return 0
        return training[Mathf.abs(area_index) % len(training)]

    # ---- The layouts ----
    # Positions are (x, z) in metres. ".tight(x, z, half_width)" is where
    # a point moves with tight turns on (stage 1+); ".cliffs(left, right)"
    # opens that edge from this point to the next with cliffs on
    # (stage 2+); ".items()" marks the item zone (stage 3+).

    @staticmethod
    def _common(layout, display_name, held_out, detour_start, detour_end,
                detour_side, jump_start):
        """
        Sets the name and the feature positions every layout has.

        [layout]: The TrackLayout to fill.
        [display_name]: The circuit's name.
        [held_out]: True if the circuit is never trained on.
        [detour_start]: Control-point coordinate where the detour starts.
        [detour_end]: Control-point coordinate where the detour ends.
        [detour_side]: +1 for a lane on the right, -1 on the left.
        [jump_start]: Control-point coordinate where the ramp begins.
        """
        layout.display_name = display_name
        layout.held_out = held_out
        layout.detour_start = detour_start
        layout.detour_end = detour_end
        layout.detour_side = detour_side
        layout.jump_start = jump_start

    @staticmethod
    def _fill_kidney(layout):
        """
        Fills KIDNEY. Clockwise. Start straight heading +X, a big
        right-hand east sweeper (charge lane on its outside), an S-bend,
        the jump on the south straight, the west end (a hairpin with tight
        turns on) and the cliffs on the run back to the line.

        [layout]: The TrackLayout to fill.
        """
        TrackCatalog._common(layout, "KIDNEY", False, 3.6, 6.4, -1, 10.3)
        layout.points = [
            # Start line
            TrackControlPoint(0, 0, 8).items(),  # 0
            TrackControlPoint(40, 0, 8).items(),  # 1
            TrackControlPoint(80, 0, 8),  # 2
            # East sweeper
            TrackControlPoint(115, -10, 7.5),  # 3
            TrackControlPoint(135, -40, 7),  # 4
            TrackControlPoint(132, -80, 7),  # 5
            TrackControlPoint(108, -106, 7),  # 6
            # S-bend
            TrackControlPoint(75, -114, 7),  # 7
            TrackControlPoint(40, -104, 7),  # 8
            # South straight
            TrackControlPoint(0, -112, 7),  # 9
            # Jump on 10-11
            TrackControlPoint(-40, -112, 7),  # 10
            TrackControlPoint(-80, -112, 7),  # 11
            TrackControlPoint(-120, -112, 7),  # 12
            # West end
            TrackControlPoint(-152, -98, 7).tight(-150, -105, 6),  # 13
            # Hairpin on 14-15
            TrackControlPoint(-170, -70, 7).tight(-178, -95, 4.5),  # 14
            TrackControlPoint(-165, -35, 7).tight(-180, -60, 4.5),  # 15
            # Cliffs
            TrackControlPoint(-140, -10, 7).tight(-150, -45, 4.5)
                .cliffs(True, False),  # 16
            TrackControlPoint(-100, 0, 7).tight(-110, -10, 6)
                .cliffs(True, True),  # 17
            TrackControlPoint(-50, 0, 8).cliffs(False, True),  # 18
        ]

    @staticmethod
    def _fill_esses(layout):
        """
        Fills ESSES. Counter-clockwise. Start straight heading +X with the
        item zone, a left-hand east bend (charge lane on its outside),
        four left-right esses (sharper with tight turns on), the jump on
        the north straight, cliffs round the west end.

        [layout]: The TrackLayout to fill.
        """
        TrackCatalog._common(layout, "ESSES", False, 3.6, 6.4, 1, 12.65)
        layout.points = [
            # Start line
            TrackControlPoint(0, 0, 8),  # 0
            TrackControlPoint(45, 0, 8),  # 1
            # Item zone
            TrackControlPoint(90, 0, 8).items(),  # 2
            TrackControlPoint(130, 5, 7.5).items(),  # 3
            # East bend
            TrackControlPoint(160, 30, 7),  # 4
            TrackControlPoint(165, 70, 7),  # 5
            TrackControlPoint(145, 100, 7),  # 6
            # Esses
            TrackControlPoint(110, 112, 7).tight(110, 114, 5.5),  # 7
            TrackControlPoint(70, 104, 7).tight(70, 98, 5),  # 8
            TrackControlPoint(30, 112, 7).tight(30, 118, 5),  # 9
            TrackControlPoint(-10, 104, 7).tight(-10, 100, 5),  # 10
            # North straight
            TrackControlPoint(-50, 112, 7),  # 11
            # Jump on 12-13
            TrackControlPoint(-90, 112, 7),  # 12
            TrackControlPoint(-140, 112, 7),  # 13
            TrackControlPoint(-180, 112, 7),  # 14
            # West end, cliffs
            TrackControlPoint(-210, 95, 7).cliffs(True, False),  # 15
            TrackControlPoint(-220, 60, 7).cliffs(True, True),  # 16
            TrackControlPoint(-205, 25, 7).cliffs(False, True),  # 17
            TrackControlPoint(-165, 5, 7.5),  # 18
            TrackControlPoint(-90, 0, 8),  # 19
        ]

    @staticmethod
    def _fill_delta(layout):
        """
        Fills DELTA. Clockwise triangle. The line is on the west side
        heading north (item zone across it), the jump on the north
        straight, a right-hand east corner (charge lane on its outside),
        cliffs along the long diagonal, and the south-west apex (a hairpin
        with tight turns on).

        [layout]: The TrackLayout to fill.
        """
        TrackCatalog._common(layout, "DELTA", False, 6.4, 8.6, -1, 3.6)
        layout.points = [
            # Start line
            TrackControlPoint(-30, -45, 7.5).items(),  # 0
            TrackControlPoint(-25, -15, 8),  # 1
            # North straight
            TrackControlPoint(0, 0, 8),  # 2
            # Jump on 3-4
            TrackControlPoint(50, 0, 8),  # 3
            TrackControlPoint(100, 0, 8),  # 4
            TrackControlPoint(150, 0, 8),  # 5
            # East corner
            TrackControlPoint(185, -20, 7),  # 6
            TrackControlPoint(195, -55, 7),  # 7
            TrackControlPoint(175, -90, 7),  # 8
            # Diagonal, cliffs
            TrackControlPoint(135, -120, 7).cliffs(True, False),  # 9
            TrackControlPoint(95, -150, 7).cliffs(True, True),  # 10
            TrackControlPoint(55, -180, 7).cliffs(False, True),  # 11
            # South-west apex
            TrackControlPoint(15, -200, 7).tight(25, -205, 5),  # 12
            # Hairpin
            TrackControlPoint(-20, -195, 7).tight(-8, -222, 4.5),  # 13
            TrackControlPoint(-35, -165, 7).tight(-30, -205, 4.5),  # 14
            TrackControlPoint(-35, -125, 7).tight(-30, -170, 5),  # 15
            # Item zone
            TrackControlPoint(-30, -85, 7).tight(-40, -125, 6).items(),  # 16
        ]

    @staticmethod
    def _fill_hook(layout):
        """
        Fills HOOK. Clockwise. Start straight heading +X with the item
        zone, the jump on the east straight, a right-hand south-east
        corner (charge lane on its outside), cliffs on an S in the south,
        and a twisty double apex in the west (sharper with tight turns
        on). It was held out at first; it now trains.

        [layout]: The TrackLayout to fill.
        """
        TrackCatalog._common(layout, "HOOK", False, 7.2, 9.6, -1, 5.4)
        layout.points = [
            # Start line
            TrackControlPoint(0, 0, 8).items(),  # 0
            TrackControlPoint(45, 5, 8).items(),  # 1
            TrackControlPoint(90, 0, 8),  # 2
            TrackControlPoint(125, -20, 7.5),  # 3
            # East straight
            TrackControlPoint(140, -55, 7),  # 4
            # Jump on 5-6
            TrackControlPoint(141, -90, 7),  # 5
            TrackControlPoint(141, -125, 7),  # 6
            # South-east corner
            TrackControlPoint(138, -155, 7),  # 7
            TrackControlPoint(122, -182, 7),  # 8
            TrackControlPoint(90, -195, 7),  # 9
            # S with cliffs
            TrackControlPoint(50, -180, 7).cliffs(True, False),  # 10
            TrackControlPoint(10, -195, 7).cliffs(True, True),  # 11
            TrackControlPoint(-30, -180, 7).cliffs(False, True),  # 12
            TrackControlPoint(-70, -190, 7).tight(-70, -195, 6),  # 13
            # West double apex
            TrackControlPoint(-110, -170, 7).tight(-115, -185, 5),  # 14
            TrackControlPoint(-125, -135, 7).tight(-140, -150, 4.5),  # 15
            TrackControlPoint(-115, -100, 7).tight(-125, -115, 4.5),  # 16
            TrackControlPoint(-125, -65, 7).tight(-145, -80, 4.5),  # 17
            TrackControlPoint(-110, -30, 7).tight(-125, -40, 5.5),  # 18
            TrackControlPoint(-70, -5, 7.5),  # 19
            TrackControlPoint(-35, 0, 8),  # 20
        ]

    @staticmethod
    def _fill_sketch(layout):
        """
        Fills SKETCH. Clockwise, HELD OUT (never trained on). Traced from
        a hand drawing (track.png, 0.645 m per pixel, north up): the start
        straight heading north with the charge lane on its right (where
        the drawing's pink strip is), the spire at the top (first item
        zone, the drawing's top blue area), a zigzag, a long diagonal to a
        hairpin, a loop whose east side is the second item zone (the
        drawing's right blue area), the jump on the east straight, cliffs
        round the outside of the arch and into the S, and a hairpin in the
        south. The cliffs and the jump are not in the drawing; they were
        placed here. Points every 15 m so the spline keeps the drawn
        shape; the tight-turn variant is the same as the gentle one.
        Scaled up 1.5x (positions and widths) for a road 1.5x as wide.

        [layout]: The TrackLayout to fill.
        """
        TrackCatalog._common(layout, "SKETCH", True, 0.1, 9.51, 1, 51.03)
        # Three in each item zone
        layout.item_cache_count = 6
        layout.points = [
            # Start line; charge lane (right) on 0-9
            TrackControlPoint(0, 0, 9.75),  # 0
            TrackControlPoint(1, 15, 9.75),  # 1
            TrackControlPoint(2.4, 29.8, 9.75),  # 2
            TrackControlPoint(3.6, 44.8, 9.75),  # 3
            TrackControlPoint(4.7, 59.8, 9.75),  # 4
            TrackControlPoint(5.1, 74.8, 9.75),  # 5
            TrackControlPoint(4.5, 89.8, 9.75),  # 6
            TrackControlPoint(3.3, 104.7, 9.75),  # 7
            TrackControlPoint(1.5, 119.6, 9.75),  # 8
            # Top of the straight
            TrackControlPoint(-0.3, 134.4, 9.75),  # 9
            # Diagonal to the spire
            TrackControlPoint(4.9, 148.2, 7.5),  # 10
            TrackControlPoint(14.2, 160.1, 7.5),  # 11
            TrackControlPoint(24.3, 171.1, 7.5),  # 12
            TrackControlPoint(34.8, 181.8, 7.5),  # 13
            # Spire: item zone 14-19
            TrackControlPoint(46.5, 187.9, 6.75).items(),  # 14
            TrackControlPoint(57.2, 183.8, 6.75).items(),  # 15
            TrackControlPoint(60.8, 171.1, 6.75).items(),  # 16
            TrackControlPoint(59.6, 156.4, 6.75).items(),  # 17
            TrackControlPoint(61.7, 142.1, 6.75).items(),  # 18
            # Zigzag
            TrackControlPoint(65.4, 128.2, 6.75),  # 19
            TrackControlPoint(61.8, 114.4, 6.75),  # 20
            TrackControlPoint(62.6, 100.1, 6.75),  # 21
            TrackControlPoint(66.9, 86.1, 6.75),  # 22
            TrackControlPoint(61.2, 72.3, 6.75),  # 23
            TrackControlPoint(61.2, 59.1, 6.75),  # 24
            # Long diagonal
            TrackControlPoint(69.6, 46.7, 7.5),  # 25
            TrackControlPoint(80.6, 36.6, 7.5),  # 26
            TrackControlPoint(92.2, 27.2, 7.5),  # 27
            TrackControlPoint(104.4, 18.3, 7.5),  # 28
            TrackControlPoint(116.6, 9.6, 7.5),  # 29
            # Hairpin
            TrackControlPoint(127.6, -0.3, 6.75),  # 30
            TrackControlPoint(140.7, -4.3, 6.75),  # 31
            TrackControlPoint(151.5, 2.2, 6.75),  # 32
            TrackControlPoint(152.1, 14.7, 6.75),  # 33
            TrackControlPoint(142.1, 23.5, 6.75),  # 34
            # Loop
            TrackControlPoint(129.8, 31.3, 7.5),  # 35
            TrackControlPoint(124.4, 45.2, 7.5),  # 36
            TrackControlPoint(123.6, 60.2, 7.5),  # 37
            TrackControlPoint(124.2, 75.2, 7.5),  # 38
            TrackControlPoint(129.4, 89.1, 6.75),  # 39
            TrackControlPoint(142.6, 95.1, 6.75),  # 40
            TrackControlPoint(157.6, 95.4, 7.5),  # 41
            TrackControlPoint(172.5, 93, 7.5),  # 42
            TrackControlPoint(185.9, 86.4, 7.5),  # 43
            TrackControlPoint(194.7, 74.6, 7.5),  # 44
            # Item zone 45-50
            TrackControlPoint(195.8, 59.7, 7.5).items(),  # 45
            TrackControlPoint(195.1, 44.7, 7.5).items(),  # 46
            TrackControlPoint(193.8, 29.7, 7.5).items(),  # 47
            TrackControlPoint(193, 14.9, 7.5).items(),  # 48
            TrackControlPoint(192.5, -0.2, 7.5).items(),  # 49
            TrackControlPoint(191.7, -15.1, 7.5),  # 50
            # East straight: jump (ramp, then gap) on 51-53
            TrackControlPoint(190.5, -30.2, 7.5),  # 51
            TrackControlPoint(188.9, -45, 7.5),  # 52
            TrackControlPoint(187.4, -60, 7.5),  # 53
            TrackControlPoint(185.7, -74.8, 7.5),  # 54
            TrackControlPoint(184.1, -89.8, 7.5),  # 55
            # South-east corner
            TrackControlPoint(182.1, -104.6, 6.75),  # 56
            TrackControlPoint(173.6, -116.7, 6.75),  # 57
            TrackControlPoint(159, -117.3, 6.75),  # 58
            TrackControlPoint(147.4, -107.9, 6.75),  # 59
            # Back north-west
            TrackControlPoint(136.2, -97.9, 7.5),  # 60
            TrackControlPoint(124.9, -88.1, 7.5),  # 61
            TrackControlPoint(116.9, -75.8, 7.5),  # 62
            TrackControlPoint(114.9, -60.9, 7.5),  # 63
            TrackControlPoint(111.8, -46.2, 7.5),  # 64
            TrackControlPoint(107.7, -31.8, 6.75),  # 65
            # Arch: cliff outside
            TrackControlPoint(96.3, -23.4, 6.75).cliffs(False, True),  # 66
            TrackControlPoint(81.3, -23.5, 7.5).cliffs(False, True),  # 67
            TrackControlPoint(67.1, -27.9, 7.5).cliffs(False, True),  # 68
            TrackControlPoint(57.3, -39, 7.5).cliffs(False, True),  # 69
            # Cliffs both sides
            TrackControlPoint(54.3, -52.1, 7.5).cliffs(True, True),  # 70
            # S: cliff on the left
            TrackControlPoint(54, -67.1, 7.5).cliffs(True, False),  # 71
            TrackControlPoint(58.5, -81.2, 7.5).cliffs(True, False),  # 72
            TrackControlPoint(69.4, -91.3, 7.5).cliffs(True, False),  # 73
            # S
            TrackControlPoint(78.6, -103.1, 6.75),  # 74
            TrackControlPoint(78.9, -117.3, 6.75),  # 75
            TrackControlPoint(68.2, -127.8, 6.75),  # 76
            TrackControlPoint(63.4, -141.3, 6.75),  # 77
            TrackControlPoint(63.4, -156.3, 6.75),  # 78
            # South hairpin
            TrackControlPoint(59.6, -170.7, 6.75),  # 79
            TrackControlPoint(46.2, -175.8, 6.75),  # 80
            TrackControlPoint(35.2, -166.6, 6.75),  # 81
            TrackControlPoint(33.5, -151.9, 6.75),  # 82
            # Back to the line
            TrackControlPoint(26.7, -139.1, 6.75),  # 83
            TrackControlPoint(15.6, -129, 7.5),  # 84
            TrackControlPoint(4.2, -119.4, 7.5),  # 85
            TrackControlPoint(0.4, -105, 7.5),  # 86
            TrackControlPoint(0.2, -90, 9.75),  # 87
            TrackControlPoint(-0.2, -75, 9.75),  # 88
            TrackControlPoint(-0.2, -60, 9.75),  # 89
            TrackControlPoint(0, -45, 9.75),  # 90
            TrackControlPoint(0, -30, 9.75),  # 91
            TrackControlPoint(-0.2, -15, 9.75),  # 92
        ]
