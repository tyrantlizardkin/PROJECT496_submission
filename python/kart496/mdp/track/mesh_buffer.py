"""
    File: mesh_buffer.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program is a small helper for building meshes from code:
    collect quads, then make a Mesh. Each quad gets its own four vertices
    (flat shading), and its winding is chosen automatically so the face
    points the way the caller says it should. The track's road and wall
    colliders are built from these meshes.
"""
from ..unity import Mesh, Vector2, Vector3


class MeshBuffer:
    """
    A class that collects quads and turns them into a Mesh.
    """

    def __init__(self):
        self._vertices = []
        self._colors = []
        self._uvs = []
        self._triangles = []

    @property
    def vertex_count(self):
        return len(self._vertices)

    def quad(self, a, b, c, d, facing, color_a, color_b=None, color_c=None,
             color_d=None, uv_a=None, uv_b=None, uv_c=None, uv_d=None):
        """
        Adds the quad a-b-c-d (corners in order around the quad). Given
        only one colour (the short C# overload), every corner gets that
        colour and the texture corners are (0,0), (0,1), (1,1), (1,0).

        [a], [b], [c], [d]: The corners, in order around the quad.
        [facing]: The direction the visible side should face.
        [color_a]: The colour of corner a (or of every corner).
        [color_b], [color_c], [color_d]: The colours of the other corners.
        [uv_a], [uv_b], [uv_c], [uv_d]: The texture coordinates of the
                                       corners.
        """
        if color_b is None:
            # The short form: one colour and the plain texture corners
            color_b = color_a
            color_c = color_a
            color_d = color_a
            uv_a = Vector2(0.0, 0.0)
            uv_b = Vector2(0.0, 1.0)
            uv_c = Vector2(1.0, 1.0)
            uv_d = Vector2(1.0, 0.0)

        start = len(self._vertices)
        self._vertices.extend([a, b, c, d])
        self._colors.extend([color_a, color_b, color_c, color_d])
        self._uvs.extend([uv_a, uv_b, uv_c, uv_d])

        # In Unity the front of a triangle (a, b, c) faces along
        # cross(b - a, c - a). If that is not the wanted direction,
        # reverse the order
        normal = Vector3.cross(b - a, c - a)
        if Vector3.dot(normal, facing) >= 0.0:
            self._triangles.extend([start, start + 1, start + 2])
            self._triangles.extend([start, start + 2, start + 3])
        else:
            self._triangles.extend([start, start + 2, start + 1])
            self._triangles.extend([start, start + 3, start + 2])

    def to_mesh(self, name):
        """
        Makes a Mesh from the quads collected so far.

        [name]: The mesh's name.

        Returns: The Mesh.
        """
        mesh = Mesh()
        mesh.name = name
        # 32-bit vertex indices (IndexFormat.UInt32): walls can pass 65,000
        # vertices on long tracks
        mesh.index_format = "UInt32"
        mesh.vertices = list(self._vertices)
        mesh.colors = list(self._colors)
        mesh.uv = list(self._uvs)
        mesh.triangles = list(self._triangles)
        mesh.recalculate_normals()
        mesh.recalculate_bounds()
        return mesh
