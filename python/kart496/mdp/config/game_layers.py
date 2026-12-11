"""
    File: game_layers.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program lists the physics layers the game uses, by fixed
    index. What a perception ray hit (a wall, a car, an item cache, the
    charge zone, the ramp) is told apart by layer: one raycast with a layer
    mask then tells the agent what it hit. It also sets which layers
    collide with each other.
"""
from ..unity import Physics


class GameLayers:
    """
    A class holding the physics layer numbers and the rules for which
    layers collide.
    """

    # Road, ramp and charge-lane surface (what hover rays hit)
    GROUND = 8
    # Side walls and the detour divider
    WALL = 9
    # Kart bodies
    CAR = 10
    # Item pickup triggers
    ITEM_CACHE = 11
    # Trigger volume over the charge lane (seen by forward rays)
    CHARGE_ZONE = 12
    # Trigger volume over the jump ramp (seen by forward rays)
    RAMP = 13
    # A car that has finished (or fallen) and is parked. Other cars drive
    # through it and rays do not see it: a finished car stops right on the
    # line, and as a solid obstacle it blocked anyone following in the same
    # lane from finishing
    PARKED_CAR = 14

    # Names written into Unity's Tags and Layers settings by the setup
    # script
    NAMES = ["Ground", "Wall", "Car", "ItemCache", "ChargeZone", "Ramp",
             "ParkedCar"]
    FIRST_INDEX = GROUND

    @staticmethod
    def ground_mask():
        return 1 << GameLayers.GROUND

    @staticmethod
    def forward_ray_mask(see_cars):
        """
        Makes the layer mask of everything a forward perception ray can
        report.

        [see_cars]: True if the ray also sees cars.

        Returns: The bit mask.
        """
        mask = ((1 << GameLayers.WALL) | (1 << GameLayers.ITEM_CACHE)
                | (1 << GameLayers.CHARGE_ZONE) | (1 << GameLayers.RAMP))
        if see_cars:
            mask |= 1 << GameLayers.CAR
        return mask

    @staticmethod
    def apply_collision_rules(ghost_mode):
        """
        Sets which layers collide. Called whenever an area is built. In
        ghost mode cars pass through each other.

        [ghost_mode]: True to let cars pass through each other.
        """
        Physics.ignore_layer_collision(GameLayers.CAR, GameLayers.CAR,
                                       ghost_mode)
        Physics.ignore_layer_collision(GameLayers.CAR, GameLayers.PARKED_CAR,
                                       True)
        Physics.ignore_layer_collision(GameLayers.PARKED_CAR,
                                       GameLayers.PARKED_CAR, True)
        # The charge and ramp volumes exist only so rays can see them; cars
        # never need trigger callbacks from them (the charge zone is
        # detected from the track data)
        Physics.ignore_layer_collision(GameLayers.CAR, GameLayers.CHARGE_ZONE,
                                       True)
        Physics.ignore_layer_collision(GameLayers.CAR, GameLayers.RAMP, True)
