"""
    File: obs_layout.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This module lists where each value sits in the 223-value
    observation and what the five action branches mean, so the code can
    use names instead of indices. It copies ObservationLayout.cs, the real
    definition: if that changes, this must too and every model must be
    retrained. The layout is the same in every stage.
"""

# Section 1: the car's own state
SELF_START = 0
FORWARD_SPEED = 0       # forward speed / top speed
LATERAL_SPEED = 1       # sideways speed / top speed
YAW_RATE = 2            # yaw rate / max yaw rate
SLIDE_ANGLE = 3         # angle between heading and velocity / 90 degrees
AIRBORNE = 4            # 1 when there is no ground under the hover ray
DRIFTING = 5            # 1 while a drift is held
METER = 6               # boost meter 0..1
HELD_ITEM = 7           # 1 when the item slot is full (type: section 6)
IN_CHARGE_ZONE = 8      # 1 while on the charge surface
HEADING_SIN = 9         # heading relative to the track direction
HEADING_COS = 10
LATERAL_OFFSET = 11     # offset from the centerline / local half width
CHECKPOINTS = 12        # next 3 checkpoints, each (x, z) in the car's frame
CHECKPOINT_COUNT = 3
CHECKPOINT_VALUES = 2
LAP_PROGRESS = CHECKPOINTS + CHECKPOINT_COUNT * CHECKPOINT_VALUES   # 18
POSITION_ONE_HOT = LAP_PROGRESS + 1                                 # 19
MAX_CARS = 4
SELF_SIZE = POSITION_ONE_HOT + MAX_CARS                             # 23

# Section 2: the surface directly under the car
UNDER_START = SELF_START + SELF_SIZE                                # 23
SURFACE_TYPES = 4       # one-hot: road, charge zone, ramp, nothing below
PAINT_CHANNELS = 3      # charge, cliff, jump proximity
UNDER_SIZE = SURFACE_TYPES + PAINT_CHANNELS                         # 7

# Section 3: rays fanned out in front of the car
RAYS_START = UNDER_START + UNDER_SIZE                               # 30
RAY_COUNT = 13          # left to right
RAY_TAGS = 5            # one-hot: wall, car, item cache, charge zone, ramp
RAY_VALUES = 2 + RAY_TAGS   # hit flag, distance fraction, tag one-hot
RAYS_SIZE = RAY_COUNT * RAY_VALUES                                  # 91

# Section 4: ground probes ahead of the car
PROBES_START = RAYS_START + RAYS_SIZE                               # 121
PROBE_LANES = 3         # left, centre, right
PROBE_DISTANCES = 4     # near to far
PROBE_COUNT = PROBE_LANES * PROBE_DISTANCES
PROBE_SURFACE_TYPES = 3     # one-hot: road, charge zone, ramp
# Hit flag first; no hit means a drop
PROBE_VALUES = 1 + PROBE_SURFACE_TYPES + PAINT_CHANNELS
PROBES_SIZE = PROBE_COUNT * PROBE_VALUES                            # 84

# Section 5: the nearest opponents
OPPONENTS_START = PROBES_START + PROBES_SIZE                        # 205
OPPONENT_COUNT = 3
OPPONENT_VALUES = 5     # present flag, relative position, relative velocity
OPPONENTS_SIZE = OPPONENT_COUNT * OPPONENT_VALUES                   # 15

# Section 6: which item is held, added at the end so no index above moved
ITEM_START = OPPONENTS_START + OPPONENTS_SIZE                       # 220
ITEM_BOOST = ITEM_START + 0     # one-hot; all 0 when the slot is empty
ITEM_SHOT = ITEM_START + 1
ITEM_PULSE = ITEM_START + 2
ITEM_SIZE = 3

# Total length of the observation vector
TOTAL = ITEM_START + ITEM_SIZE                                      # 223

# Index of each tag inside a ray's one-hot
TAG_WALL = 0
TAG_CAR = 1
TAG_ITEM_CACHE = 2
TAG_CHARGE_ZONE = 3
TAG_RAMP = 4

# (name, start, size) of every section, in order
SECTIONS = [
    ("SELF", SELF_START, SELF_SIZE),
    ("UNDER", UNDER_START, UNDER_SIZE),
    ("RAYS", RAYS_START, RAYS_SIZE),
    ("PROBES", PROBES_START, PROBES_SIZE),
    ("OPPONENTS", OPPONENTS_START, OPPONENTS_SIZE),
    ("ITEM", ITEM_START, ITEM_SIZE),
]

# Actions (ActionLayout in the same C# file)
# 0 hard left, 1 left, 2 straight, 3 right, 4 hard right
BRANCH_STEER = 0
BRANCH_THROTTLE = 1     # 0 brake/reverse, 1 coast, 2 accelerate
BRANCH_DRIFT = 2        # 0 off, 1 held
BRANCH_BOOST = 3        # 0 off, 1 held
BRANCH_USE_ITEM = 4     # 0 off, 1 press
BRANCH_SIZES = (5, 3, 2, 2, 2)

STEER_HARD_LEFT, STEER_LEFT, STEER_STRAIGHT, STEER_RIGHT, STEER_HARD_RIGHT = \
    range(5)
THROTTLE_BRAKE, THROTTLE_COAST, THROTTLE_ACCELERATE = range(3)

# The behavior name every agent registers under (the trainer YAML key)
BEHAVIOR_NAME = "Kart"

# Physics steps per decision and the physics time step: one decision covers
# DECISION_PERIOD * FIXED_DT seconds of simulated time (0.1 s)
DECISION_PERIOD = 5
FIXED_DT = 0.02


def checkpoint_slice(index):
    """
    Finds where one of the next checkpoints sits in the observation.

    [index]: Which checkpoint (0 = the next one).

    Returns: A slice over that checkpoint's (x, z) values.
    """
    if not 0 <= index < CHECKPOINT_COUNT:
        raise IndexError("checkpoint index out of range")
    start = CHECKPOINTS + index * CHECKPOINT_VALUES
    return slice(start, start + CHECKPOINT_VALUES)


def section_slices():
    """
    Builds a lookup of every section of the observation.

    Returns: A dictionary of section name -> slice.
    """
    return {name: slice(start, start + size) for name, start, size in SECTIONS}
