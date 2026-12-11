"""
    File: item_cache.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: ItemCache is a floating item pickup. A kart driving through it
    gets an item in its held slot; the cache then disappears and comes back
    after a delay. The respawn is what makes item farming possible under
    the naive reward. The trigger collider is on the ItemCache layer, so
    the forward perception rays see an available cache and see nothing
    while it is waiting to respawn.
"""
from ..car.kart_controller import KartController
from ..config.game_layers import GameLayers
from ..unity import MonoBehaviour, SphereCollider, Time
from .held_item import HeldItem


class ItemCache(MonoBehaviour):
    """
    A class representing an item pickup. Unity adds a SphereCollider (the
    trigger) to the same object with it (RequireComponent).
    """

    def __init__(self):
        super().__init__()
        # Seconds until the cache comes back. Set from the
        # cache_respawn_delay environment parameter
        self.respawn_delay = 3.0
        self.available = False
        # Events: lists of functions to call.
        # collected(the KartController that collected it): for the pickup
        # effect. came_back(): the cache is available again
        self.collected = []
        self.came_back = []
        self._trigger = None
        self._timer = 0.0

    def awake(self):
        self._trigger = self.get_component(SphereCollider)
        self._trigger.is_trigger = True
        # Replaced by set_radius (TrackLayout.item_cache_radius) right
        # after creation
        self._trigger.radius = 1.0
        self.game_object.layer = GameLayers.ITEM_CACHE
        self.available = True

    def set_radius(self, radius):
        """
        Sets the pickup radius (from TrackLayout.item_cache_radius).

        [radius]: The trigger sphere's radius.
        """
        if self._trigger is None:
            self._trigger = self.get_component(SphereCollider)
        self._trigger.radius = radius

    def reset_cache(self):
        # Make the cache available immediately (race or episode start)
        self._timer = 0.0
        self._set_available(True)

    def fixed_update(self):
        # Count down to the respawn while the cache is gone
        if self.available:
            return
        self._timer -= Time.fixed_delta_time
        if self._timer <= 0.0:
            self._set_available(True)
            for handler in self.came_back:
                handler()

    def on_trigger_enter(self, other):
        """
        Gives an item to a kart that drives through the available cache,
        then hides the cache until it respawns.

        [other]: The collider that entered the trigger.
        """
        if not self.available or other.attached_rigidbody is None:
            return
        slot = other.attached_rigidbody.get_component(HeldItem)
        if slot is None:
            return

        slot.give()
        self._timer = self.respawn_delay
        self._set_available(False)
        if self.collected:
            car = other.attached_rigidbody.get_component(KartController)
            for handler in self.collected:
                handler(car)

    def _set_available(self, available):
        # Show or hide the cache (a hidden cache has its trigger off)
        self.available = available
        if self._trigger is not None:
            self._trigger.enabled = available
