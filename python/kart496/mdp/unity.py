"""
    File: unity.py
    Author: Unity Technologies (the original UnityEngine API, in C#; this
    file re-implements in Python the parts the project uses)
    Course: CSC 496 FA26
    Purpose: This program stands in for the parts of the Unity engine the
    environment code uses, so the translation reads like the C#. The math
    (Mathf, Vector3, Quaternion, Color) works like Unity's; scene objects
    only hold data and nothing simulates physics (Physics.raycast needs a
    test to answer it). Names are in snake_case (Mathf.Clamp ->
    Mathf.clamp), constants in UPPERCASE, and vectors are immutable.
"""
import math
import random
import sys


class Mathf:
    """
    A class holding Unity's float math helpers.
    """

    PI = math.pi
    DEG2RAD = math.pi / 180.0
    RAD2DEG = 180.0 / math.pi
    EPSILON = 1.401298e-45
    INFINITY = float("inf")

    @staticmethod
    def abs(value):
        return abs(value)

    @staticmethod
    def min(*values):
        if len(values) == 1:
            return min(values[0])
        return min(values)

    @staticmethod
    def max(*values):
        if len(values) == 1:
            return max(values[0])
        return max(values)

    @staticmethod
    def clamp(value, low, high):
        """
        Limits a value to a range.

        [value]: The value.
        [low]: The smallest allowed value.
        [high]: The largest allowed value.

        Returns: The limited value.
        """
        if value < low:
            return low
        if value > high:
            return high
        return value

    @staticmethod
    def clamp01(value):
        return Mathf.clamp(value, 0.0, 1.0)

    @staticmethod
    def lerp(a, b, t):
        """
        Moves from a to b by the fraction t, with t limited to 0..1.

        [a]: The start value.
        [b]: The end value.
        [t]: The fraction.

        Returns: The value between a and b.
        """
        return a + (b - a) * Mathf.clamp01(t)

    @staticmethod
    def smooth_step(start, end, t):
        """
        Moves from start to end by t with an S-shaped ease (Unity's
        version: t is limited to 0..1, then t = -2t^3 + 3t^2).

        [start]: The start value.
        [end]: The end value.
        [t]: The fraction.

        Returns: The eased value.
        """
        t = Mathf.clamp01(t)
        t = -2.0 * t * t * t + 3.0 * t * t
        return end * t + start * (1.0 - t)

    @staticmethod
    def move_towards(current, target, max_delta):
        """
        Moves current toward target by at most max_delta.

        [current]: The current value.
        [target]: The value to move toward.
        [max_delta]: The largest step.

        Returns: The new value.
        """
        if abs(target - current) <= max_delta:
            return target
        return current + Mathf.sign(target - current) * max_delta

    @staticmethod
    def sign(value):
        # Unity's Sign gives 1 for zero, unlike math's sign
        return 1.0 if value >= 0.0 else -1.0

    @staticmethod
    def sqrt(value):
        return math.sqrt(value)

    @staticmethod
    def sin(value):
        return math.sin(value)

    @staticmethod
    def cos(value):
        return math.cos(value)

    @staticmethod
    def asin(value):
        return math.asin(value)

    @staticmethod
    def atan2(y, x):
        return math.atan2(y, x)

    @staticmethod
    def repeat(t, length):
        """
        Wraps t into the range 0..length.

        [t]: The value.
        [length]: The size of the range.

        Returns: The wrapped value.
        """
        return Mathf.clamp(t - math.floor(t / length) * length, 0.0, length)

    @staticmethod
    def round_to_int(value):
        # C# rounds halves to the even number, and so does Python's round
        return int(round(value))

    @staticmethod
    def floor_to_int(value):
        return int(math.floor(value))

    @staticmethod
    def ceil_to_int(value):
        return int(math.ceil(value))


class Vector2:
    """
    A class representing an immutable 2D vector (Unity's Vector2).
    """

    __slots__ = ("x", "y")

    def __init__(self, x=0.0, y=0.0):
        object.__setattr__(self, "x", float(x))
        object.__setattr__(self, "y", float(y))

    def __setattr__(self, name, value):
        raise AttributeError("Vector2 is immutable; use with_x / with_y")

    def __add__(self, other):
        return Vector2(self.x + other.x, self.y + other.y)

    def __sub__(self, other):
        return Vector2(self.x - other.x, self.y - other.y)

    def __mul__(self, scale):
        return Vector2(self.x * scale, self.y * scale)

    __rmul__ = __mul__

    def __truediv__(self, scale):
        return Vector2(self.x / scale, self.y / scale)

    def __neg__(self):
        return Vector2(-self.x, -self.y)

    def __eq__(self, other):
        return (isinstance(other, Vector2)
                and (self - other).sqr_magnitude < 1e-10)

    def __hash__(self):
        return hash((self.x, self.y))

    def __repr__(self):
        return "Vector2(%g, %g)" % (self.x, self.y)

    def with_x(self, x):
        return Vector2(x, self.y)

    def with_y(self, y):
        return Vector2(self.x, y)

    @property
    def magnitude(self):
        return math.sqrt(self.x * self.x + self.y * self.y)

    @property
    def sqr_magnitude(self):
        return self.x * self.x + self.y * self.y

    @property
    def normalized(self):
        length = self.magnitude
        if length > 1e-5:
            return self / length
        return Vector2(0.0, 0.0)

    @staticmethod
    def dot(a, b):
        return a.x * b.x + a.y * b.y

    @staticmethod
    def distance(a, b):
        return (a - b).magnitude

    @staticmethod
    def lerp(a, b, t):
        t = Mathf.clamp01(t)
        return Vector2(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)


Vector2.ZERO = Vector2(0, 0)
Vector2.ONE = Vector2(1, 1)


class Vector3:
    """
    A class representing an immutable 3D vector (Unity's Vector3). Unity
    is left-handed with y up: x is right, z is forward.
    """

    __slots__ = ("x", "y", "z")

    def __init__(self, x=0.0, y=0.0, z=0.0):
        object.__setattr__(self, "x", float(x))
        object.__setattr__(self, "y", float(y))
        object.__setattr__(self, "z", float(z))

    def __setattr__(self, name, value):
        raise AttributeError("Vector3 is immutable; use with_x / with_y / "
                             "with_z")

    def __add__(self, other):
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other):
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scale):
        return Vector3(self.x * scale, self.y * scale, self.z * scale)

    __rmul__ = __mul__

    def __truediv__(self, scale):
        return Vector3(self.x / scale, self.y / scale, self.z / scale)

    def __neg__(self):
        return Vector3(-self.x, -self.y, -self.z)

    def __eq__(self, other):
        # Unity compares vectors with a small tolerance
        return (isinstance(other, Vector3)
                and (self - other).sqr_magnitude < 1e-10)

    def __hash__(self):
        return hash((self.x, self.y, self.z))

    def __repr__(self):
        return "Vector3(%g, %g, %g)" % (self.x, self.y, self.z)

    def __iter__(self):
        return iter((self.x, self.y, self.z))

    def with_x(self, x):
        return Vector3(x, self.y, self.z)

    def with_y(self, y):
        return Vector3(self.x, y, self.z)

    def with_z(self, z):
        return Vector3(self.x, self.y, z)

    @property
    def magnitude(self):
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    @property
    def sqr_magnitude(self):
        return self.x * self.x + self.y * self.y + self.z * self.z

    @property
    def normalized(self):
        length = self.magnitude
        if length > 1e-5:
            return self / length
        return Vector3(0.0, 0.0, 0.0)

    @staticmethod
    def dot(a, b):
        return a.x * b.x + a.y * b.y + a.z * b.z

    @staticmethod
    def cross(a, b):
        return Vector3(a.y * b.z - a.z * b.y,
                       a.z * b.x - a.x * b.z,
                       a.x * b.y - a.y * b.x)

    @staticmethod
    def distance(a, b):
        return (a - b).magnitude

    @staticmethod
    def scale(a, b):
        return Vector3(a.x * b.x, a.y * b.y, a.z * b.z)

    @staticmethod
    def lerp(a, b, t):
        """
        Moves from a to b by the fraction t, with t limited to 0..1.

        [a]: The start vector.
        [b]: The end vector.
        [t]: The fraction.

        Returns: The vector between a and b.
        """
        t = Mathf.clamp01(t)
        return Vector3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                       a.z + (b.z - a.z) * t)

    @staticmethod
    def angle(a, b):
        """
        Finds the unsigned angle between two vectors in degrees.

        [a]: The first vector.
        [b]: The second vector.

        Returns: The angle, 0 to 180.
        """
        denominator = math.sqrt(a.sqr_magnitude * b.sqr_magnitude)
        if denominator < 1e-15:
            return 0.0
        cosine = Mathf.clamp(Vector3.dot(a, b) / denominator, -1.0, 1.0)
        return math.degrees(math.acos(cosine))

    @staticmethod
    def signed_angle(a, b, axis):
        """
        Finds the angle from a to b in degrees, signed by which way it
        turns around axis.

        [a]: The first vector.
        [b]: The second vector.
        [axis]: The axis that decides the sign.

        Returns: The angle, -180 to 180.
        """
        unsigned = Vector3.angle(a, b)
        sign = Mathf.sign(Vector3.dot(axis, Vector3.cross(a, b)))
        return unsigned * sign

    @staticmethod
    def rotate_towards(current, target, max_radians_delta,
                       max_magnitude_delta):
        """
        Turns current toward target by at most max_radians_delta, and
        changes its length by at most max_magnitude_delta.

        [current]: The vector to turn.
        [target]: The direction (and length) to turn toward.
        [max_radians_delta]: The largest turn in radians.
        [max_magnitude_delta]: The largest change in length.

        Returns: The turned vector.
        """
        current_length = current.magnitude
        target_length = target.magnitude
        if current_length < 1e-6 or target_length < 1e-6:
            return Vector3.move_towards(current, target,
                                        max_magnitude_delta)
        from_dir = current / current_length
        to_dir = target / target_length
        total = math.radians(Vector3.angle(from_dir, to_dir))
        length = Mathf.move_towards(current_length, target_length,
                                    max_magnitude_delta)
        if total < 1e-9:
            return to_dir * length
        step = min(1.0, max_radians_delta / total)
        # Turn in the plane of the two directions
        axis = Vector3.cross(from_dir, to_dir)
        if axis.sqr_magnitude < 1e-12:
            # Opposite directions: any perpendicular axis will do
            axis = Vector3.cross(from_dir, Vector3.UP)
            if axis.sqr_magnitude < 1e-12:
                axis = Vector3.cross(from_dir, Vector3.RIGHT)
        turned = Quaternion.angle_axis(math.degrees(total * step),
                                       axis.normalized) * from_dir
        return turned.normalized * length

    @staticmethod
    def move_towards(current, target, max_distance_delta):
        offset = target - current
        distance = offset.magnitude
        if distance <= max_distance_delta or distance == 0.0:
            return target
        return current + offset / distance * max_distance_delta


Vector3.ZERO = Vector3(0, 0, 0)
Vector3.ONE = Vector3(1, 1, 1)
Vector3.UP = Vector3(0, 1, 0)
Vector3.DOWN = Vector3(0, -1, 0)
Vector3.FORWARD = Vector3(0, 0, 1)
Vector3.BACK = Vector3(0, 0, -1)
Vector3.RIGHT = Vector3(1, 0, 0)
Vector3.LEFT = Vector3(-1, 0, 0)


class Quaternion:
    """
    A class representing an immutable rotation (Unity's Quaternion).
    """

    __slots__ = ("x", "y", "z", "w")

    def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
        object.__setattr__(self, "x", float(x))
        object.__setattr__(self, "y", float(y))
        object.__setattr__(self, "z", float(z))
        object.__setattr__(self, "w", float(w))

    def __setattr__(self, name, value):
        raise AttributeError("Quaternion is immutable")

    def __repr__(self):
        return "Quaternion(%g, %g, %g, %g)" % (self.x, self.y, self.z,
                                               self.w)

    def __mul__(self, other):
        # Quaternion * Quaternion combines rotations;
        # Quaternion * Vector3 rotates the vector
        if isinstance(other, Quaternion):
            return Quaternion(
                self.w * other.x + self.x * other.w + self.y * other.z
                - self.z * other.y,
                self.w * other.y + self.y * other.w + self.z * other.x
                - self.x * other.z,
                self.w * other.z + self.z * other.w + self.x * other.y
                - self.y * other.x,
                self.w * other.w - self.x * other.x - self.y * other.y
                - self.z * other.z)
        qv = Vector3(self.x, self.y, self.z)
        t = Vector3.cross(qv, other) * 2.0
        return other + t * self.w + Vector3.cross(qv, t)

    @staticmethod
    def inverse(rotation):
        return Quaternion(-rotation.x, -rotation.y, -rotation.z, rotation.w)

    @staticmethod
    def angle_axis(degrees, axis):
        """
        Makes a rotation of some degrees around an axis.

        [degrees]: The angle.
        [axis]: The axis.

        Returns: The rotation.
        """
        axis = axis.normalized
        half = math.radians(degrees) * 0.5
        s = math.sin(half)
        return Quaternion(axis.x * s, axis.y * s, axis.z * s, math.cos(half))

    @staticmethod
    def look_rotation(forward, up=None):
        """
        Makes the rotation that points z along forward with y as close to
        up as possible.

        [forward]: The direction to face.
        [up]: The up direction (default Vector3.UP).

        Returns: The rotation.
        """
        if up is None:
            up = Vector3.UP
        f = forward.normalized
        if f.sqr_magnitude < 1e-12:
            return Quaternion.IDENTITY
        r = Vector3.cross(up, f)
        if r.sqr_magnitude < 1e-12:
            # forward is parallel to up: pick any right vector
            r = Vector3.cross(Vector3.FORWARD if abs(f.y) < 0.999
                              else Vector3.RIGHT, f)
        r = r.normalized
        u = Vector3.cross(f, r)
        # Rotation matrix with columns r, u, f -> quaternion
        m00, m01, m02 = r.x, u.x, f.x
        m10, m11, m12 = r.y, u.y, f.y
        m20, m21, m22 = r.z, u.z, f.z
        trace = m00 + m11 + m22
        if trace > 0.0:
            s = math.sqrt(trace + 1.0) * 2.0
            return Quaternion((m21 - m12) / s, (m02 - m20) / s,
                              (m10 - m01) / s, 0.25 * s)
        if m00 > m11 and m00 > m22:
            s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
            return Quaternion(0.25 * s, (m01 + m10) / s, (m02 + m20) / s,
                              (m21 - m12) / s)
        if m11 > m22:
            s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
            return Quaternion((m01 + m10) / s, 0.25 * s, (m12 + m21) / s,
                              (m02 - m20) / s)
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        return Quaternion((m02 + m20) / s, (m12 + m21) / s, 0.25 * s,
                          (m10 - m01) / s)


Quaternion.IDENTITY = Quaternion(0, 0, 0, 1)


class Color:
    """
    A class representing an immutable RGBA color (Unity's Color).
    """

    __slots__ = ("r", "g", "b", "a")

    def __init__(self, r=0.0, g=0.0, b=0.0, a=1.0):
        object.__setattr__(self, "r", float(r))
        object.__setattr__(self, "g", float(g))
        object.__setattr__(self, "b", float(b))
        object.__setattr__(self, "a", float(a))

    def __setattr__(self, name, value):
        raise AttributeError("Color is immutable")

    def __repr__(self):
        return "Color(%g, %g, %g, %g)" % (self.r, self.g, self.b, self.a)

    def __mul__(self, scale):
        return Color(self.r * scale, self.g * scale, self.b * scale,
                     self.a * scale)

    @staticmethod
    def lerp(a, b, t):
        t = Mathf.clamp01(t)
        return Color(a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t,
                     a.b + (b.b - a.b) * t, a.a + (b.a - a.a) * t)


Color.WHITE = Color(1, 1, 1, 1)
Color.BLACK = Color(0, 0, 0, 1)
Color.CLEAR = Color(0, 0, 0, 0)


class Time:
    """
    A class holding the simulation clock. Training runs physics (and
    decisions) in fixed steps of 0.02 s (the project's Fixed Timestep).
    """

    fixed_delta_time = 0.02
    time = 0.0


class Debug:
    """
    A class standing in for Unity's console.
    """

    @staticmethod
    def log(message):
        print(message, file=sys.stderr)

    @staticmethod
    def log_warning(message):
        print("[warning] %s" % message, file=sys.stderr)


class Random:
    """
    A class standing in for UnityEngine.Random, the engine's shared random
    numbers (seeded by the trainer's --seed). It follows the same rules
    (range of ints excludes the top, range of floats includes it) but uses
    Python's generator, so its numbers are not the same ones Unity draws.
    """

    _generator = random.Random(0)

    @staticmethod
    def init_state(seed):
        Random._generator.seed(seed)

    @staticmethod
    def range(low, high):
        """
        Draws a random number: an int in [low, high) if both are ints,
        otherwise a float in [low, high].

        [low]: The smallest value.
        [high]: The top of the range.

        Returns: The number.
        """
        if isinstance(low, int) and isinstance(high, int):
            if high <= low:
                return low
            return Random._generator.randrange(low, high)
        return Random._generator.uniform(low, high)

    @staticmethod
    def value():
        return Random._generator.random()


class ForceMode:
    """
    A class listing how Rigidbody.add_force applies a force.
    """

    FORCE = "Force"
    ACCELERATION = "Acceleration"
    IMPULSE = "Impulse"
    VELOCITY_CHANGE = "VelocityChange"


class QueryTriggerInteraction:
    """
    A class listing whether raycasts report trigger volumes.
    """

    USE_GLOBAL = "UseGlobal"
    IGNORE = "Ignore"
    COLLIDE = "Collide"


class RigidbodyConstraints:
    """
    A class listing rigidbody axis locks (bit flags, as in Unity).
    """

    NONE = 0
    FREEZE_POSITION_X = 2
    FREEZE_POSITION_Y = 4
    FREEZE_POSITION_Z = 8
    FREEZE_ROTATION_X = 16
    FREEZE_ROTATION_Y = 32
    FREEZE_ROTATION_Z = 64


class RigidbodyInterpolation:
    """
    A class listing rigidbody interpolation modes (visual only).
    """

    NONE = "None"
    INTERPOLATE = "Interpolate"


class CollisionDetectionMode:
    """
    A class listing rigidbody collision detection modes.
    """

    DISCRETE = "Discrete"
    CONTINUOUS = "Continuous"
    CONTINUOUS_DYNAMIC = "ContinuousDynamic"


class PhysicsMaterialCombine:
    """
    A class listing how two touching materials combine their friction or
    bounce.
    """

    AVERAGE = "Average"
    MINIMUM = "Minimum"
    MULTIPLY = "Multiply"
    MAXIMUM = "Maximum"


class PhysicsMaterial:
    """
    A class representing a collider's surface: friction and bounce. Unity's
    physics engine uses it when bodies touch.
    """

    def __init__(self, name=""):
        self.name = name
        self.dynamic_friction = 0.6
        self.static_friction = 0.6
        self.bounciness = 0.0
        self.friction_combine = PhysicsMaterialCombine.AVERAGE
        self.bounce_combine = PhysicsMaterialCombine.AVERAGE


class RaycastHit:
    """
    A class representing what a raycast hit.
    """

    def __init__(self, point, normal, distance, collider):
        self.point = point
        self.normal = normal
        self.distance = distance
        self.collider = collider


class Physics:
    """
    A class standing in for Unity's physics engine. Unity's physics moves
    the rigidbodies, resolves the collisions and answers the raycasts;
    none of that is simulated here. A test can set Physics.raycaster to a
    function (origin, direction, max_distance, layer_mask, query) that
    returns a RaycastHit or None.
    """

    gravity = Vector3(0.0, -9.81, 0.0)
    raycaster = None
    ignored_layer_pairs = set()

    @staticmethod
    def raycast(origin, direction, max_distance, layer_mask=-1,
                query=QueryTriggerInteraction.USE_GLOBAL):
        """
        Casts a ray (Unity's Physics.Raycast, with the hit returned
        instead of passed out).

        [origin]: Where the ray starts.
        [direction]: Which way it goes.
        [max_distance]: How far it reaches.
        [layer_mask]: Which layers it can hit (bit mask).
        [query]: Whether it reports trigger volumes.

        Returns: A RaycastHit, or None if it hit nothing.
        """
        if Physics.raycaster is None:
            raise NotImplementedError(
                "Raycasts are answered by Unity's physics engine")
        return Physics.raycaster(origin, direction, max_distance,
                                 layer_mask, query)

    @staticmethod
    def ignore_layer_collision(layer_a, layer_b, ignore=True):
        """
        Records whether two layers pass through each other.

        [layer_a]: The first layer.
        [layer_b]: The second layer.
        [ignore]: True to make them pass through each other.
        """
        pair = (min(layer_a, layer_b), max(layer_a, layer_b))
        if ignore:
            Physics.ignored_layer_pairs.add(pair)
        else:
            Physics.ignored_layer_pairs.discard(pair)


class GameObject:
    """
    A class representing an object in the scene: a name, a layer, a
    transform and a list of components.
    """

    def __init__(self, name="GameObject"):
        self.name = name
        self.layer = 0
        self.active_self = True
        self.components = []
        self.transform = Transform(self)

    def add_component(self, component_class):
        """
        Adds a component, like Unity's AddComponent<T>(). On an active
        object Unity calls the new component's Awake and OnEnable right
        away; on an inactive one it waits until the object is activated.
        This does the same.

        [component_class]: The component's class.

        Returns: The new component.
        """
        component = component_class()
        component.game_object = self
        self.components.append(component)
        if self.active_self:
            self._wake(component)
        return component

    def _wake(self, component):
        # Awake runs once per component; OnEnable runs on each activation
        if not getattr(component, "_awoken", False):
            component._awoken = True
            awake = getattr(component, "awake", None)
            if callable(awake):
                awake()
        on_enable = getattr(component, "on_enable", None)
        if callable(on_enable):
            on_enable()

    def get_component(self, component_class):
        """
        Finds a component of a class on this object.

        [component_class]: The class to look for.

        Returns: The first match, or None.
        """
        for component in self.components:
            if isinstance(component, component_class):
                return component
        return None

    def get_component_in_parent(self, component_class):
        transform = self.transform
        while transform is not None:
            found = transform.game_object.get_component(component_class)
            if found is not None:
                return found
            transform = transform.parent
        return None

    def set_active(self, active):
        """
        Activates or deactivates the object. Activating it wakes the
        components that were added while it was inactive.

        [active]: True to activate.
        """
        was_active = self.active_self
        self.active_self = bool(active)
        if self.active_self and not was_active:
            for component in list(self.components):
                self._wake(component)


class Transform:
    """
    A class representing an object's position, rotation and scale, and
    its parent. Only the parts the environment code uses are here.
    """

    def __init__(self, game_object):
        self.game_object = game_object
        self.parent = None
        self.children = []
        self.local_position = Vector3.ZERO
        self.local_rotation = Quaternion.IDENTITY
        self.local_scale = Vector3.ONE

    def set_parent(self, parent, world_position_stays=True):
        """
        Moves this transform under a new parent.

        [parent]: The new parent transform (or None).
        [world_position_stays]: True to keep the world position, False to
                                keep the local one.
        """
        position, rotation = self.position, self.rotation
        if self.parent is not None:
            self.parent.children.remove(self)
        self.parent = parent
        if parent is not None:
            parent.children.append(self)
        if world_position_stays:
            self.position = position
            self.rotation = rotation

    def _parent_scale(self):
        if self.parent is None:
            return Vector3.ONE
        return self.parent.lossy_scale

    @property
    def lossy_scale(self):
        return Vector3.scale(self._parent_scale(), self.local_scale)

    @property
    def position(self):
        if self.parent is None:
            return self.local_position
        return self.parent.transform_point(self.local_position)

    @position.setter
    def position(self, value):
        if self.parent is None:
            self.local_position = value
        else:
            self.local_position = self.parent.inverse_transform_point(value)

    @property
    def rotation(self):
        if self.parent is None:
            return self.local_rotation
        return self.parent.rotation * self.local_rotation

    @rotation.setter
    def rotation(self, value):
        if self.parent is None:
            self.local_rotation = value
        else:
            self.local_rotation = (Quaternion.inverse(self.parent.rotation)
                                   * value)

    @property
    def forward(self):
        return self.rotation * Vector3.FORWARD

    @property
    def right(self):
        return self.rotation * Vector3.RIGHT

    @property
    def up(self):
        return self.rotation * Vector3.UP

    def set_position_and_rotation(self, position, rotation):
        self.position = position
        self.rotation = rotation

    def transform_point(self, point):
        return self.position + self.rotation * Vector3.scale(
            self.lossy_scale, point)

    def inverse_transform_point(self, point):
        """
        Turns a world position into this transform's local space.

        [point]: The world position.

        Returns: The local position.
        """
        local = Quaternion.inverse(self.rotation) * (point - self.position)
        scale = self.lossy_scale
        return Vector3(local.x / scale.x, local.y / scale.y,
                       local.z / scale.z)

    def inverse_transform_direction(self, direction):
        return Quaternion.inverse(self.rotation) * direction


class Component:
    """
    A class representing something attached to a GameObject.
    """

    def __init__(self):
        self.game_object = None

    @property
    def transform(self):
        return self.game_object.transform

    def get_component(self, component_class):
        return self.game_object.get_component(component_class)

    def destroy(self, game_object):
        """
        Removes an object from the scene, like Unity's Object.Destroy:
        it leaves its parent, and its scripts' on_destroy methods run.

        [game_object]: The GameObject to remove.
        """
        game_object.transform.set_parent(None)
        game_object.destroyed = True
        for component in game_object.components:
            on_destroy = getattr(component, "on_destroy", None)
            if callable(on_destroy):
                on_destroy()


class MonoBehaviour(Component):
    """
    A class representing a script attached to a GameObject. Unity calls
    its awake / start / fixed_update / on_destroy methods (when a subclass
    defines them); here the caller does.
    """

    def __init__(self):
        super().__init__()
        self.enabled = True


class ScriptableObject:
    """
    A class representing a settings asset (plain data).
    """

    def __init__(self):
        self.name = ""


class Rigidbody(Component):
    """
    A class representing a physics body. It only holds its state: Unity's
    physics engine integrates the forces and moves it.
    """

    def __init__(self):
        super().__init__()
        self.mass = 1.0
        self.linear_velocity = Vector3.ZERO
        self.angular_velocity = Vector3.ZERO
        self.linear_damping = 0.0
        self.angular_damping = 0.05
        self.use_gravity = True
        self.is_kinematic = False
        self.constraints = RigidbodyConstraints.NONE
        self.interpolation = RigidbodyInterpolation.NONE
        self.collision_detection_mode = CollisionDetectionMode.DISCRETE
        self.pending_forces = []

    @property
    def position(self):
        return self.transform.position

    @position.setter
    def position(self, value):
        self.transform.position = value

    @property
    def rotation(self):
        return self.transform.rotation

    @rotation.setter
    def rotation(self, value):
        self.transform.rotation = value

    def add_force(self, force, mode=ForceMode.FORCE):
        """
        Queues a force for the next physics step (the engine applies it).

        [force]: The force vector.
        [mode]: A ForceMode value.
        """
        self.pending_forces.append((force, mode))


class Collider(Component):
    """
    A class representing a collision shape.
    """

    def __init__(self):
        super().__init__()
        self.is_trigger = False
        self.material = None
        self.enabled = True

    @property
    def attached_rigidbody(self):
        return self.game_object.get_component_in_parent(Rigidbody)


class BoxCollider(Collider):
    """
    A class representing a box-shaped collider.
    """

    def __init__(self):
        super().__init__()
        self.center = Vector3.ZERO
        self.size = Vector3.ONE


class SphereCollider(Collider):
    """
    A class representing a sphere-shaped collider.
    """

    def __init__(self):
        super().__init__()
        self.center = Vector3.ZERO
        self.radius = 0.5


class MeshCollider(Collider):
    """
    A class representing a collider shaped like a mesh.
    """

    def __init__(self):
        super().__init__()
        self.shared_mesh = None


class Mesh:
    """
    A class representing triangle mesh data.
    """

    def __init__(self):
        self.name = ""
        self.vertices = []
        self.triangles = []
        self.uv = []
        self.colors = []
        self.normals = []
        self.index_format = None

    def recalculate_normals(self):
        # Done by the engine; only the geometry matters here
        pass

    def recalculate_bounds(self):
        # Done by the engine; only the geometry matters here
        pass


class MeshFilter(Component):
    """
    A class holding the mesh an object draws.
    """

    def __init__(self):
        super().__init__()
        self.shared_mesh = None
