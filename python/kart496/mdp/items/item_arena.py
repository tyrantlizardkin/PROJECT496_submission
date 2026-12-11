"""
    File: item_arena.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: ItemArena handles one area's items: which item a pickup gives
    and what it does. BOOST gives free boost; SHOT homes in on the nearest
    car ahead and spins it out (off the track, near a cliff); PULSE shoves
    every nearby car away. The item roll has its own generator (C#'s
    System.Random, copied exactly by DotNetRandom), seeded each race, so
    other random effects cannot change which items appear. With attacks
    off (ghost mode) every pickup is a BOOST.
"""
from ..dotnet_random import DotNetRandom
from ..unity import Mathf, Vector3
from .held_item import ItemType


class Shot:
    """
    A class representing a homing data packet in flight (the SHOT item).
    The ItemArena moves it; it has no collider.
    """

    def __init__(self):
        self.id = 0
        # The Racer that fired it
        self.owner = None
        # The Racer it homes in on; None once it has none (it then flies
        # straight)
        self.target = None
        self.position = Vector3.ZERO
        self.velocity = Vector3.ZERO
        self.age = 0.0
        self.alive = False
        # The Racer it hit, or None if it expired
        self.hit = None


class ItemArena:
    """
    A class representing the items of one area: the roll, the item
    effects and the shots in flight.
    """

    # Cars further above or below than this (on a jump) are out of a
    # pulse's reach
    PULSE_HEIGHT = 4.0

    def __init__(self):
        self._racers = []
        self._shots = []
        self._kart = None
        self._settings = None
        self._random = DotNetRandom(0)
        self._next_shot_id = 0
        # False in ghost mode: shots and pulses do not touch other cars and
        # pickups only give boosts
        self.attacks_enabled = False
        # Events: lists of functions to call.
        # item_used(racer, item type)
        self.item_used = []
        # shot_fired(shot): a shot was launched (its target may be None)
        self.shot_fired = []
        # shot_ended(shot): a shot hit a car (shot.hit is set) or expired
        # (shot.hit is None)
        self.shot_ended = []
        # pulse_fired(user, radius): a pulse went off
        self.pulse_fired = []

    @property
    def shots(self):
        # Shots in flight. Read by the effects; do not modify
        return self._shots

    def reset(self, racers, kart, settings, seed, attacks_enabled):
        """
        Prepares for a new race: clears the shots and reseeds the item
        roll.

        [racers]: The list of Racers in the area (may be None).
        [kart]: The KartTuning.
        [settings]: The EnvSettings (gives the item weights).
        [seed]: The seed for the item roll.
        [attacks_enabled]: False in ghost mode.
        """
        self._racers.clear()
        if racers is not None:
            self._racers.extend(racers)
        self._kart = kart
        self._settings = settings
        self._random = DotNetRandom(seed)
        self.attacks_enabled = attacks_enabled
        self.clear_shots()

    def clear_shots(self):
        # Remove every shot in flight (end of a race); each counts as
        # expired
        for shot in self._shots:
            self._end_shot(shot, None)
        self._shots.clear()

    # ---- The roll ----

    def roll(self):
        """
        Draws a random item for a pickup, weighted by the item_weight_*
        settings.

        Returns: The ItemType.
        """
        if not self.attacks_enabled or self._settings is None:
            return ItemType.BOOST
        boost = Mathf.max(0.0, self._settings.item_weight_boost)
        shot = Mathf.max(0.0, self._settings.item_weight_shot)
        pulse = Mathf.max(0.0, self._settings.item_weight_pulse)
        total = boost + shot + pulse
        if total <= 0.0:
            return ItemType.BOOST
        pick = self._random.next_double() * total
        if pick < boost:
            return ItemType.BOOST
        if pick < boost + shot:
            return ItemType.SHOT
        return ItemType.PULSE

    # ---- Using an item ----

    def use(self, user):
        """
        Empties the racer's slot and applies the item.

        [user]: The Racer using its item.

        Returns: True if an item was used, False if the slot was empty.
        """
        if (user is None or user.item is None or not user.is_running
                or self._kart is None):
            return False
        item_type = user.item.take()
        if item_type == ItemType.NONE:
            return False
        user.items_used += 1
        if item_type == ItemType.BOOST:
            user.car.give_free_boost(self._kart.item_boost_seconds)
        elif item_type == ItemType.SHOT:
            self._fire_shot(user)
        elif item_type == ItemType.PULSE:
            self._fire_pulse(user)
        for handler in self.item_used:
            handler(user, item_type)
        return True

    def find_lock_target(self, user):
        """
        Finds the car a shot fired now would lock onto: the nearest
        running car ahead within range and cone.

        [user]: The Racer that would fire.

        Returns: The target Racer, or None.
        """
        if user is None or self._kart is None:
            return None
        body = user.car.transform
        forward = self._flat(body.forward).normalized
        cos_limit = Mathf.cos(self._kart.shot_lock_angle * Mathf.DEG2RAD)
        best = None
        best_distance = self._kart.shot_lock_range
        for other in self._racers:
            if other is user or not other.is_running:
                continue
            offset = self._flat(other.car.transform.position - body.position)
            distance = offset.magnitude
            if distance < 0.01 or distance > best_distance:
                continue
            if Vector3.dot(forward, offset / distance) < cos_limit:
                continue
            best = other
            best_distance = distance
        return best

    def count_in_pulse_range(self, user):
        """
        Counts the other running cars a pulse fired now would shove.

        [user]: The Racer that would fire.

        Returns: The number of cars.
        """
        if user is None or self._kart is None:
            return 0
        count = 0
        for other in self._racers:
            if other is user or not other.is_running:
                continue
            if self._in_pulse_range(user.car.transform.position,
                                    other.car.transform.position):
                count += 1
        return count

    def _in_pulse_range(self, from_position, to_position):
        # A car is in reach if it is within the radius on the flat and not
        # too far above or below
        return (self._flat(to_position - from_position).magnitude
                <= self._kart.pulse_radius
                and Mathf.abs(to_position.y - from_position.y)
                <= ItemArena.PULSE_HEIGHT)

    @staticmethod
    def pulse_speed(distance, kart):
        """
        Finds the shove speed of a pulse at a distance: full at point
        blank, pulse_edge_factor of it at the edge.

        [distance]: The distance from the user, metres.
        [kart]: The KartTuning.

        Returns: The shove speed, m/s.
        """
        t = (Mathf.clamp01(distance / kart.pulse_radius)
             if kart.pulse_radius > 0.0 else 1.0)
        return Mathf.lerp(kart.pulse_knock_speed,
                          kart.pulse_knock_speed * kart.pulse_edge_factor, t)

    def _fire_pulse(self, user):
        """
        Shoves every other running car within reach away from the user.

        [user]: The Racer that used the pulse.
        """
        centre = user.car.transform.position
        if self.attacks_enabled:
            for other in self._racers:
                if other is user or not other.is_running:
                    continue
                position = other.car.transform.position
                if not self._in_pulse_range(centre, position):
                    continue
                offset = self._flat(position - centre)
                distance = offset.magnitude
                away = (offset / distance if distance > 0.01
                        else self._flat(user.car.transform.right).normalized)
                other.car.take_hit(away * ItemArena.pulse_speed(distance,
                                                                self._kart),
                                   False, self._kart.pulse_meter_loss,
                                   self._kart.knock_slide_seconds, user.car,
                                   position)
        for handler in self.pulse_fired:
            handler(user, self._kart.pulse_radius)

    def _fire_shot(self, user):
        """
        Launches a shot from the user's nose, locked onto the nearest car
        ahead if there is one.

        [user]: The Racer that used the shot.
        """
        body = user.car.transform
        forward = self._flat(body.forward).normalized
        if forward.sqr_magnitude < 0.5:
            forward = Vector3.FORWARD
        shot = Shot()
        self._next_shot_id += 1
        shot.id = self._next_shot_id
        shot.owner = user
        shot.target = self.find_lock_target(user)
        # From just in front of the nose, never slower than the car that
        # fired it
        shot.position = body.position + forward * (
            self._kart.body_size.z * 0.5 + 0.6)
        speed = Mathf.max(self._kart.shot_speed, user.car.forward_speed + 10.0)
        shot.velocity = forward * speed
        shot.alive = True
        self._shots.append(shot)
        for handler in self.shot_fired:
            handler(shot)

    # ---- The physics step ----

    def step(self, dt):
        """
        Moves every shot one physics step, homing and checking for hits.

        [dt]: The step length, seconds.
        """
        if self._kart is None:
            return
        for shot in self._shots:
            shot.age += dt
            if shot.age > self._kart.shot_lifetime:
                self._end_shot(shot, None)
                continue

            # Turn toward the target (dropped once it stops running)
            if shot.target is not None and not shot.target.is_running:
                shot.target = None
            speed = shot.velocity.magnitude
            if shot.target is not None and speed > 0.0:
                to_target = shot.target.car.transform.position - shot.position
                if to_target.sqr_magnitude > 1e-4:
                    direction = Vector3.rotate_towards(
                        shot.velocity / speed, to_target.normalized,
                        self._kart.shot_turn_rate * Mathf.DEG2RAD * dt, 0.0)
                    shot.velocity = direction * speed

            from_position = shot.position
            shot.position += shot.velocity * dt
            if not self.attacks_enabled:
                continue

            # Swept test: the closest point of this step's path to each car
            hit = None
            hit_distance = self._kart.shot_hit_radius
            for other in self._racers:
                if other is shot.owner or not other.is_running:
                    continue
                distance = self._distance_to_segment(
                    other.car.transform.position, from_position,
                    shot.position)
                if distance < hit_distance:
                    hit = other
                    hit_distance = distance
            if hit is not None:
                self._hit_car(shot, hit)
        # Drop the shots that hit or expired (the list itself is kept)
        self._shots[:] = [shot for shot in self._shots if shot.alive]

    def _hit_car(self, shot, victim):
        """
        Applies a shot's hit: a sideways knock, a spin-out and a meter
        loss for the victim.

        [shot]: The Shot.
        [victim]: The Racer it hit.
        """
        body = victim.car.transform
        right = self._flat(body.right).normalized
        # Knock it sideways, away from the side the shot came from
        side = Vector3.dot(self._flat(shot.velocity), right)
        if Mathf.abs(side) < 0.1 * shot.velocity.magnitude:
            side = -Vector3.dot(self._flat(shot.position - body.position),
                                right)
        if Mathf.abs(side) < 1e-4:
            side = 1.0
        push = right * (Mathf.sign(side) * self._kart.shot_knock_speed)
        shot.owner.shot_hits += 1
        victim.car.take_hit(push, True, self._kart.shot_meter_loss,
                            self._kart.knock_slide_seconds, shot.owner.car,
                            shot.position)
        self._end_shot(shot, victim)

    def _end_shot(self, shot, hit):
        # Mark a shot finished (once) and tell the listeners
        if not shot.alive:
            return
        shot.alive = False
        shot.hit = hit
        for handler in self.shot_ended:
            handler(shot)

    @staticmethod
    def _flat(v):
        # The vector with its height removed
        return v.with_y(0.0)

    @staticmethod
    def _distance_to_segment(point, a, b):
        """
        Finds the distance from a point to the segment from a to b.

        [point]: The point.
        [a]: The segment's start.
        [b]: The segment's end.

        Returns: The distance.
        """
        ab = b - a
        length_squared = ab.sqr_magnitude
        t = (Mathf.clamp01(Vector3.dot(point - a, ab) / length_squared)
             if length_squared > 1e-8 else 0.0)
        return Vector3.distance(point, a + ab * t)
