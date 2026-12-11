"""
    File: held_item.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program lists the three items (BOOST, SHOT, PULSE) and
    holds a kart's single item slot. Driving through an ItemCache fills the
    slot with a random item (rolled by the area's ItemArena, weighted by
    the item_weight_* environment parameters); the Use Item action empties
    it and the arena applies the item. What each item does is in
    item_arena.py.
"""
from ..unity import MonoBehaviour


class ItemType:
    """
    A class listing the item types. The number is the item's place in the
    observation's item one-hot (minus one).
    """

    NONE = 0
    # A burst of boost that costs no meter
    BOOST = 1
    # Homing "data packet": spins out the car it hits and knocks it
    # sideways
    SHOT = 2
    # Short-range shockwave: shoves every nearby car sideways
    PULSE = 3


class ItemTypes:
    """
    A class holding helpers for the item types.
    """

    # Real item types (NONE excluded)
    COUNT = 3

    @staticmethod
    def label(item_type):
        """
        Gives the display name of an item type.

        [item_type]: An ItemType value.

        Returns: "BOOST", "SHOT", "PULSE", or "ITEM" for anything else.
        """
        if item_type == ItemType.BOOST:
            return "BOOST"
        if item_type == ItemType.SHOT:
            return "SHOT"
        if item_type == ItemType.PULSE:
            return "PULSE"
        return "ITEM"


class HeldItem(MonoBehaviour):
    """
    A class representing the single held-item slot on a kart.
    """

    def __init__(self):
        super().__init__()
        self.type = ItemType.NONE
        # Total pickups since the last reset (the race manager reads this
        # for stats and reward)
        self.pickup_count = 0
        # Rolls the item a pickup gives (a function returning an ItemType).
        # Set by the race manager; without one a pickup gives a boost
        self.roller = None
        # Events: lists of functions to call. picked_up(), used(item type)
        self.picked_up = []
        self.used = []

    @property
    def has_item(self):
        return self.type != ItemType.NONE

    def reset_state(self):
        self.type = ItemType.NONE
        self.pickup_count = 0

    def give(self):
        """
        Called by an item cache. A pickup always counts, even with the
        slot already full: that keeps "collect the respawning cache again
        and again" farmable under the naive reward, which the headline
        experiment needs. A full slot keeps its item, so circling a cache
        cannot re-roll it.
        """
        if not self.has_item:
            rolled = (self.roller() if self.roller is not None
                      else ItemType.BOOST)
            self.type = ItemType.BOOST if rolled == ItemType.NONE else rolled
        self.pickup_count += 1
        for handler in self.picked_up:
            handler()

    def give_specific(self, item_type):
        """
        Gives a specific item (tests, debugging). Replaces what is held.

        [item_type]: The ItemType to hold.
        """
        self.type = item_type

    def take(self):
        """
        Empties the slot and returns what was in it.

        Returns: The ItemType that was held (NONE if the slot was empty).
        """
        item_type = self.type
        if item_type == ItemType.NONE:
            return ItemType.NONE
        self.type = ItemType.NONE
        for handler in self.used:
            handler(item_type)
        return item_type
