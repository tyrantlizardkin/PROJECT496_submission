"""
    File: observation_layout.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program fixes where every value sits in the agent's
    223-value observation vector, and the five discrete action branches
    every driver uses. The layout never changes between stages: every slot
    exists from stage 0 and is zero when its feature is absent, which is
    what lets one network be trained through the whole curriculum. The
    counts here set the network's input shape; the ranges and angles of the
    sensors are in SensorTuning.
"""
from ..items.held_item import ItemType, ItemTypes


class ObservationLayout:
    """
    A class holding the offsets of the observation vector. The Python
    training side mirrors these in kart496/obs_layout.py; a change here
    must be made there too, and the models retrained from scratch.
    """

    # ---- Section 1: self state ----
    SELF_START = 0
    FORWARD_SPEED = 0      # forward speed / top speed
    LATERAL_SPEED = 1      # sideways speed / top speed
    YAW_RATE = 2           # yaw rate / max yaw rate
    SLIDE_ANGLE = 3        # angle between heading and velocity / 90 degrees
    AIRBORNE = 4           # 1 when there is no ground under the hover ray
    DRIFTING = 5           # 1 while a drift is held
    METER = 6              # boost meter 0..1
    HELD_ITEM = 7          # 1 when the item slot is full (which: section 6)
    IN_CHARGE_ZONE = 8     # 1 while on the charge surface
    HEADING_SIN = 9        # heading relative to the track tangent
    HEADING_COS = 10
    LATERAL_OFFSET = 11    # offset from the centerline / local half width
    CHECKPOINTS = 12       # next 3 checkpoints, (x, z) in the car's frame
    CHECKPOINT_COUNT = 3
    CHECKPOINT_VALUES = 2
    LAP_PROGRESS = CHECKPOINTS + CHECKPOINT_COUNT * CHECKPOINT_VALUES  # 18
    POSITION_ONE_HOT = LAP_PROGRESS + 1                                # 19
    MAX_CARS = 4
    SELF_SIZE = POSITION_ONE_HOT + MAX_CARS                            # 23

    # ---- Section 2: surface directly under the car ----
    UNDER_START = SELF_START + SELF_SIZE                               # 23
    SURFACE_TYPES = 4      # one-hot: road, charge zone, ramp, nothing below
    PAINT_CHANNELS = 3     # charge, cliff, jump proximity
    UNDER_SIZE = SURFACE_TYPES + PAINT_CHANNELS                        # 7

    # ---- Section 3: forward tagged rays ----
    RAYS_START = UNDER_START + UNDER_SIZE                              # 30
    RAY_COUNT = 13         # horizontal fan, left to right
    # One-hot: wall, car, item cache, charge zone, ramp
    RAY_TAGS = 5
    # Hit flag, distance fraction, tag one-hot
    RAY_VALUES = 2 + RAY_TAGS
    RAYS_SIZE = RAY_COUNT * RAY_VALUES                                 # 91

    # ---- Section 4: ground probes ahead ----
    PROBES_START = RAYS_START + RAYS_SIZE                              # 121
    PROBE_LANES = 3        # left, centre, right
    PROBE_DISTANCES = 4    # near to far
    PROBE_COUNT = PROBE_LANES * PROBE_DISTANCES
    PROBE_SURFACE_TYPES = 3    # one-hot: road, charge zone, ramp
    # Hit flag first; no hit = a drop
    PROBE_VALUES = 1 + PROBE_SURFACE_TYPES + PAINT_CHANNELS
    PROBES_SIZE = PROBE_COUNT * PROBE_VALUES                           # 84

    # ---- Section 5: nearest opponents ----
    OPPONENTS_START = PROBES_START + PROBES_SIZE                       # 205
    OPPONENT_COUNT = 3
    # Present flag, relative position (x, z), relative velocity (x, z)
    OPPONENT_VALUES = 5
    OPPONENTS_SIZE = OPPONENT_COUNT * OPPONENT_VALUES                  # 15

    # ---- Section 6: held item type ----
    # Added at the end so every index above stayed where it was
    ITEM_START = OPPONENTS_START + OPPONENTS_SIZE                       # 220
    # One-hot of the held item; all 0 when the slot is empty
    ITEM_BOOST = ITEM_START + 0
    ITEM_SHOT = ITEM_START + 1
    ITEM_PULSE = ITEM_START + 2
    ITEM_SIZE = ItemTypes.COUNT                                        # 3

    # Total length of the observation vector: 223
    TOTAL = ITEM_START + ITEM_SIZE

    # Index of each tag inside a forward ray's one-hot
    TAG_WALL = 0
    TAG_CAR = 1
    TAG_ITEM_CACHE = 2
    TAG_CHARGE_ZONE = 3
    TAG_RAMP = 4

    # Section names, starts and sizes in order (used by the AI vision
    # panel and by tests)
    SECTION_NAMES = ["SELF", "UNDER", "RAYS", "PROBES", "OPPONENTS", "ITEM"]
    SECTION_STARTS = [SELF_START, UNDER_START, RAYS_START, PROBES_START,
                      OPPONENTS_START, ITEM_START]
    SECTION_SIZES = [SELF_SIZE, UNDER_SIZE, RAYS_SIZE, PROBES_SIZE,
                     OPPONENTS_SIZE, ITEM_SIZE]

    @staticmethod
    def item_slot(item_type):
        """
        Finds the observation index of an item's one-hot slot.

        [item_type]: An ItemType value.

        Returns: The index, or -1 for ItemType.NONE.
        """
        if item_type == ItemType.NONE:
            return -1
        return ObservationLayout.ITEM_START + int(item_type) - 1


class ActionLayout:
    """
    A class holding the fixed action layout: five discrete branches, the
    same for the learning agent, the scripted driver and the human.
    """

    # 0 hard left, 1 left, 2 straight, 3 right, 4 hard right
    BRANCH_STEER = 0
    BRANCH_THROTTLE = 1   # 0 brake/reverse, 1 coast, 2 accelerate
    BRANCH_DRIFT = 2       # 0 off, 1 held
    BRANCH_BOOST = 3       # 0 off, 1 held
    BRANCH_USE_ITEM = 4    # 0 off, 1 press
    BRANCH_COUNT = 5

    BRANCH_SIZES = [5, 3, 2, 2, 2]

    STEER_HARD_LEFT = 0
    STEER_LEFT = 1
    STEER_STRAIGHT = 2
    STEER_RIGHT = 3
    STEER_HARD_RIGHT = 4
    THROTTLE_BRAKE = 0
    THROTTLE_COAST = 1
    THROTTLE_ACCELERATE = 2

    # The name every agent registers under; the trainer YAMLs use this key
    BEHAVIOR_NAME = "Kart"
