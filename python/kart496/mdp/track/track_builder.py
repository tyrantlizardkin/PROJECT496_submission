"""
    File: track_builder.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program builds the physical track from a TrackData: the
    road mesh and collider (what the hover rays stand on), the walls, and
    the charge-lane and ramp volumes the forward rays can see, all under
    one root so the track can be rebuilt when a feature switch changes.
    Looks-only parts (materials, light strips, scenery) have no colliders
    and are left out.
"""
from ..config.game_layers import GameLayers
from ..items.charge_zone import ChargeZone
from ..unity import (BoxCollider, Color, GameObject, MeshCollider,
                     MeshFilter, Quaternion, Vector3)
from .mesh_buffer import MeshBuffer


class TrackBuilder:
    """
    A class that turns TrackData into scene objects with colliders.
    """

    # Length of each charge / ramp trigger box, in samples
    SENSOR_VOLUME_SAMPLES = 4

    @staticmethod
    def build(data, parent, art=None, look=None, visuals=False):
        """
        Creates the track under parent.

        [data]: The TrackData to build.
        [parent]: The Transform to build it under (the race area).
        [art]: The ArtLibrary (materials); not used here, see [visuals].
        [look]: The VisualTuning (colours); not used here, see [visuals].
        [visuals]: False in headless training, where only colliders are
                   made. With True the game also adds renderers and
                   decoration, which are left out here because they only
                   change the looks.

        Returns: The root GameObject.
        """
        root = GameObject("Track")
        root.transform.set_parent(parent, False)

        TrackBuilder._build_road(data, root.transform)
        TrackBuilder._build_walls(data, root.transform)
        TrackBuilder._build_sensor_volumes(data, root.transform)
        # The visual overlays (edge lines, cliff stripes, charge surface,
        # start line) are left out: they only change the looks
        return root

    # ---- Road ----

    @staticmethod
    def _build_road(t, parent):
        """
        Builds the road surface mesh, on the Ground layer, with a mesh
        collider.

        [t]: The TrackData.
        [parent]: The Transform to build it under.
        """
        buffer = MeshBuffer()
        for i in range(t.count):
            j = t.wrap(i + 1)
            # The jump gap has no surface
            if not t.has_road[i] or not t.has_road[j]:
                continue

            left_a = TrackBuilder._edge_point(t, i, t.left_bound(i), 0.0)
            right_a = TrackBuilder._edge_point(t, i, t.right_bound(i), 0.0)
            left_b = TrackBuilder._edge_point(t, j, t.left_bound(j), 0.0)
            right_b = TrackBuilder._edge_point(t, j, t.right_bound(j), 0.0)
            # The vertex colours (road tint, from VisualTuning) and the
            # texture coordinates are left out: they only change the looks
            buffer.quad(left_a, left_b, right_b, right_a, Vector3.UP,
                        Color.WHITE)

        mesh = buffer.to_mesh("RoadMesh")
        road = TrackBuilder._create_mesh_object("Road", parent, mesh,
                                                GameLayers.GROUND)
        road.add_component(MeshCollider).shared_mesh = mesh

    # RoadColor and TintAmount (the road's vertex colours from
    # VisualTuning) are left out: they only change the looks

    @staticmethod
    def _edge_point(t, index, lateral, lift):
        # A point beside the centerline at a sample, lifted above it
        return (t.position[index] + t.right[index] * lateral
                + Vector3.UP * lift)

    # ---- Walls ----

    @staticmethod
    def _build_walls(t, parent):
        """
        Builds the side walls and the charge-lane divider as one mesh, on
        the Wall layer, with a mesh collider.

        [t]: The TrackData.
        [parent]: The Transform to build it under.
        """
        walls = MeshBuffer()
        # The wall-top light strips (a second mesh, drawn only with
        # visuals on) are left out: they only change the looks

        for i in range(t.count):
            prev = t.wrap(i - 1)
            following = t.wrap(i + 1)

            # Left wall: inner face at the left bound, body extends
            # outward (further left)
            if t.wall_left[i]:
                TrackBuilder._add_wall_piece(
                    t, walls, i, following, t.wall_left[following],
                    t.wall_left[prev],
                    t.left_bound(i), t.left_bound(i) - t.wall_thickness,
                    t.left_bound(following),
                    t.left_bound(following) - t.wall_thickness)

            # Right wall
            if t.wall_right[i]:
                TrackBuilder._add_wall_piece(
                    t, walls, i, following, t.wall_right[following],
                    t.wall_right[prev],
                    t.right_bound(i), t.right_bound(i) + t.wall_thickness,
                    t.right_bound(following),
                    t.right_bound(following) + t.wall_thickness)

            # Divider between the road and the charge lane
            if t.charge_lane[i]:
                side = float(t.detour_side)
                TrackBuilder._add_wall_piece(
                    t, walls, i, following, t.charge_lane[following],
                    t.charge_lane[prev],
                    side * t.half_width[i],
                    side * (t.half_width[i] + t.detour_divider_width),
                    side * t.half_width[following],
                    side * (t.half_width[following]
                            + t.detour_divider_width))

        wall_mesh = walls.to_mesh("WallMesh")
        wall_object = TrackBuilder._create_mesh_object(
            "Walls", parent, wall_mesh, GameLayers.WALL)
        wall_object.add_component(MeshCollider).shared_mesh = wall_mesh

    @staticmethod
    def _add_wall_piece(t, walls, i, following, continues_ahead,
                        continues_behind, inner_a, outer_a, inner_b,
                        outer_b):
        """
        Adds one metre of wall between sample i and the next sample, as a
        solid box shape: the face toward the road, the top, the outer
        face, and end caps where the wall starts or stops (so cars can
        collide with a wall's end).

        [t]: The TrackData.
        [walls]: The MeshBuffer for the walls.
        [i]: The sample the piece starts at.
        [following]: The next sample.
        [continues_ahead]: True if the wall goes on past the next sample.
        [continues_behind]: True if the wall comes from the sample before.
        [inner_a], [outer_a]: Lateral positions of the inner and outer
                              faces at sample i.
        [inner_b], [outer_b]: The same at the next sample.
        """
        up = Vector3.UP * t.wall_height
        in_a = TrackBuilder._edge_point(t, i, inner_a, 0.0)
        out_a = TrackBuilder._edge_point(t, i, outer_a, 0.0)
        outward = (out_a - in_a).normalized
        white = Color.WHITE

        # Start cap, facing back down the track
        if not continues_behind:
            walls.quad(in_a, in_a + up, out_a + up, out_a, -t.tangent[i],
                       white)

        # End cap, facing forward
        if not continues_ahead:
            walls.quad(in_a, in_a + up, out_a + up, out_a, t.tangent[i],
                       white)
            return

        in_b = TrackBuilder._edge_point(t, following, inner_b, 0.0)
        out_b = TrackBuilder._edge_point(t, following, outer_b, 0.0)
        # Face toward the road
        walls.quad(in_a, in_a + up, in_b + up, in_b, -outward, white)
        # Top
        walls.quad(in_a + up, out_a + up, out_b + up, in_b + up, Vector3.UP,
                   white)
        # Outer face
        walls.quad(out_a, out_a + up, out_b + up, out_b, outward, white)

        # The thin light strip along the top is left out: it only changes
        # the looks

    # ---- Volumes that forward perception rays can hit ----

    @staticmethod
    def _build_sensor_volumes(t, parent):
        """
        Builds the trigger boxes over the charge lane (ChargeZone layer)
        and the ramp (Ramp layer) that the forward rays detect.

        [t]: The TrackData.
        [parent]: The Transform to build them under.
        """
        group = GameObject("SensorVolumes")
        group.transform.set_parent(parent, False)

        for i in range(0, t.count, TrackBuilder.SENSOR_VOLUME_SAMPLES):
            box_length = TrackBuilder.SENSOR_VOLUME_SAMPLES * t.spacing

            if t.charge_lane[i]:
                lane_centre = t.detour_side * (t.half_width[i]
                                               + t.detour_divider_width
                                               + t.detour_lane_width * 0.5)
                zone = TrackBuilder._create_box_trigger(
                    "ChargeZone", group.transform, GameLayers.CHARGE_ZONE,
                    t.position[i] + t.right[i] * lane_centre
                    + t.tangent[i] * (box_length * 0.5)
                    + Vector3.UP * (t.sensor_volume_height * 0.5),
                    t.tangent[i],
                    Vector3(t.detour_lane_width, t.sensor_volume_height,
                            box_length))
                zone.add_component(ChargeZone)

            if t.is_ramp[i]:
                TrackBuilder._create_box_trigger(
                    "Ramp", group.transform, GameLayers.RAMP,
                    t.position[i] + t.tangent[i] * (box_length * 0.5)
                    + Vector3.UP * (t.sensor_volume_height * 0.5),
                    t.tangent[i],
                    Vector3(t.half_width[i] * 2.0, t.sensor_volume_height,
                            box_length))

    @staticmethod
    def _create_box_trigger(name, parent, layer, local_centre, forward,
                            size):
        """
        Makes a trigger box facing along the track.

        [name]: The object's name.
        [parent]: The Transform to put it under.
        [layer]: Its physics layer.
        [local_centre]: Its centre in the parent's space.
        [forward]: The direction its length points.
        [size]: Its size (width, height, length).

        Returns: The new GameObject.
        """
        box = GameObject(name)
        box.layer = layer
        box.transform.set_parent(parent, False)
        box.transform.local_position = local_centre
        box.transform.local_rotation = Quaternion.look_rotation(forward,
                                                                Vector3.UP)
        collider = box.add_component(BoxCollider)
        collider.size = size
        collider.is_trigger = True
        return box

    # BuildOverlays, AddStrip and BuildStartLine (edge lines, cliff
    # stripes, charge surface, checkered start line) are left out: they
    # only change the looks

    # ---- Shared ----

    @staticmethod
    def _create_mesh_object(name, parent, mesh, layer):
        """
        Makes an object that holds a mesh.

        [name]: The object's name.
        [parent]: The Transform to put it under.
        [mesh]: The Mesh.
        [layer]: Its physics layer.

        Returns: The new GameObject.
        """
        go = GameObject(name)
        go.layer = layer
        go.transform.set_parent(parent, False)
        go.add_component(MeshFilter).shared_mesh = mesh
        # The MeshRenderer and its material (added when visible) are left
        # out: they only change the looks
        return go
