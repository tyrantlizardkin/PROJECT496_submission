"""
    File: kart_controller.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: KartController is the arcade hover-kart physics; it takes a
    KartInput and knows nothing of learning or race rules. Each physics
    step a spring and damper hold the body above the ground (no ground
    means airborne); throttle, brake and boost change the forward speed
    while grip removes sideways speed (low grip is a drift); steering sets
    the yaw rate directly, so the car only spins out after a hard hit; and
    the boost meter fills from drifting and the charge zone and drains
    from boosting, walls and impacts. In the game Unity's physics applies
    the forces; the stand-ins in unity.py only record them.
"""
from ..config.game_layers import GameLayers
from ..unity import (CollisionDetectionMode, ForceMode, Mathf,
                     MonoBehaviour, Physics, QueryTriggerInteraction,
                     Rigidbody, RigidbodyConstraints, RigidbodyInterpolation,
                     Time, Vector3)
from .kart_input import KartInput


class KartController(MonoBehaviour):
    """
    A class representing a kart's driving physics. Unity adds a Rigidbody
    to the same object with it (RequireComponent).
    """

    def __init__(self):
        super().__init__()
        self.tuning = None
        # Set by the driver (agent) and held until changed
        self.input = KartInput()
        # True during the countdown or after finishing: inputs are ignored
        # and the car brakes
        self.controls_locked = False
        # Set every step by the race manager from track data: is the car
        # on the charge surface?
        self.in_charge_zone = False

        # ---- State other systems read ----
        self.meter = 0.0
        self.is_grounded = False
        self.is_drifting = False
        self.is_boosting = False
        self.is_touching_wall = False
        self.wall_contact_point = Vector3.ZERO
        self.wall_contact_normal = Vector3.ZERO
        self.forward_speed = 0.0
        self.lateral_speed = 0.0
        self.yaw_rate_degrees = 0.0
        # Angle between where the car points and where it is going,
        # degrees (+ = sliding to the right)
        self.slide_angle = 0.0
        # How long the current drift has been held (0 when not drifting)
        self.drift_time = 0.0
        # Seconds since the car last boosted (or since the reset); drives
        # the passive refill
        self.seconds_since_boost = 0.0
        self.ground_distance = 0.0

        # Running totals since the last reset (the agent turns these into
        # per-episode stats)
        self.boost_seconds_total = 0.0
        self.drift_seconds_total = 0.0

        # ---- Events for effects, rumble and stats (lists of functions to
        # call; the listeners are visual only) ----
        # landed(downward speed at touchdown): touched down after a jump
        self.landed = []
        self.boost_started = []
        self.boost_ended = []
        # car_hit(impact speed, contact point, whether this car spun out):
        # a car-to-car impact
        self.car_hit = []
        # respawned(): the car was teleported to a new start position
        self.respawned = []
        # attacked(this car, the attacker, whether this car spun out):
        # another car hit this one with its nose, its shot or its pulse.
        # The race manager uses it to credit knockouts and spin-outs; the
        # car itself ignores it
        self.attacked = []

        self._body = None
        # Degrees per second
        self._yaw_rate = 0.0
        self._spin_out_timer = 0.0
        self._spin_direction = 0.0
        self._free_boost_timer = 0.0
        self._slide_timer = 0.0
        self._air_time = 0.0
        self._drift_direction = 0.0
        self._wall_touched_since_last_step = False
        self._parked = False

    @property
    def is_spun_out(self):
        return self._spin_out_timer > 0.0

    @property
    def has_free_boost(self):
        # True while a boost item is running (boost that costs no meter)
        return self._free_boost_timer > 0.0

    @property
    def is_knocked(self):
        # True for a moment after a shove from an item: the car has drift
        # grip and slides
        return self._slide_timer > 0.0

    @property
    def is_drift_charging(self):
        # True once the current drift has been held long enough to charge
        # the meter
        return (self.is_drifting
                and self.drift_time >= self.tuning.min_drift_duration)

    @property
    def velocity(self):
        return self._body.linear_velocity

    @property
    def body(self):
        return self._body

    @property
    def is_parked(self):
        return self._parked

    def awake(self):
        self._body = self.get_component(Rigidbody)

    def configure_body(self):
        """
        Applies the tuning's physical properties to the Rigidbody. Called
        by the kart factory.
        """
        if self._body is None:
            self._body = self.get_component(Rigidbody)
        self._body.mass = self.tuning.mass
        self._body.use_gravity = True
        self._body.linear_damping = 0.0
        self._body.angular_damping = 0.0
        self._body.interpolation = RigidbodyInterpolation.INTERPOLATE
        self._body.collision_detection_mode = (
            CollisionDetectionMode.CONTINUOUS_DYNAMIC)
        # Roll and pitch are locked: the body stays upright and only yaws
        self._body.constraints = (RigidbodyConstraints.FREEZE_ROTATION_X
                                  | RigidbodyConstraints.FREEZE_ROTATION_Z)

    def reset_state(self, position, rotation):
        """
        Teleports the car and clears all motion and state. Used at every
        race or episode start.

        [position]: The start position.
        [rotation]: The start rotation.
        """
        self._parked = False
        self.game_object.layer = GameLayers.CAR
        self._body.is_kinematic = False
        self._body.position = position
        self._body.rotation = rotation
        self.transform.set_position_and_rotation(position, rotation)
        self._body.linear_velocity = Vector3.ZERO
        self._body.angular_velocity = Vector3.ZERO

        self.input = KartInput()
        self.meter = Mathf.clamp01(self.tuning.start_meter)
        self.seconds_since_boost = 0.0
        self._yaw_rate = 0.0
        self._spin_out_timer = 0.0
        self._free_boost_timer = 0.0
        self._slide_timer = 0.0
        self._air_time = 0.0
        self.drift_time = 0.0
        self.is_drifting = False
        self.is_boosting = False
        self.is_grounded = True
        self.is_touching_wall = False
        self.in_charge_zone = False
        self._wall_touched_since_last_step = False
        self.forward_speed = 0.0
        self.lateral_speed = 0.0
        self.yaw_rate_degrees = 0.0
        self.slide_angle = 0.0
        self.boost_seconds_total = 0.0
        self.drift_seconds_total = 0.0
        for handler in self.respawned:
            handler()

    def park(self):
        """
        Freezes the car in place (an eliminated or finished car waiting for
        the race to end).
        """
        self._parked = True
        self.input = KartInput()
        self.is_drifting = False
        self.is_boosting = False
        self._free_boost_timer = 0.0
        self._slide_timer = 0.0
        if not self._body.is_kinematic:
            self._body.linear_velocity = Vector3.ZERO
            self._body.angular_velocity = Vector3.ZERO
        self._body.is_kinematic = True
        # Others drive through a parked car (it stops on the line)
        self.game_object.layer = GameLayers.PARKED_CAR

    def add_meter(self, amount):
        """
        Adds to (or removes from) the boost meter, kept within 0..1.

        [amount]: The amount to add (negative to remove).
        """
        self.meter = Mathf.clamp01(self.meter + amount)

    def give_free_boost(self, seconds):
        """
        The BOOST item: boosts for the given time without using the meter.

        [seconds]: How long the free boost lasts.
        """
        if self._parked:
            return
        self._free_boost_timer = Mathf.max(self._free_boost_timer, seconds)

    def take_hit(self, velocity_change, spin_out, meter_loss, slide_seconds,
                 attacker, point):
        """
        A hit from an item (SHOT, PULSE): a horizontal change of velocity,
        a meter loss, a short slide with drift grip so the shove carries
        the car sideways, and optionally a spin-out. The attacker is
        credited through the attacked event; the hit effects hear about it
        through car_hit.

        [velocity_change]: The change of velocity (its height is ignored).
        [spin_out]: True to spin the car out.
        [meter_loss]: How much meter the car loses.
        [slide_seconds]: How long the car has drift grip (0 = no slide).
        [attacker]: The KartController that caused the hit, or None.
        [point]: Where the hit landed.
        """
        if self._parked:
            return
        velocity_change = velocity_change.with_y(0.0)
        self._body.linear_velocity += velocity_change
        self.add_meter(-meter_loss)
        if slide_seconds > 0.0:
            self._slide_timer = Mathf.max(self._slide_timer, slide_seconds)
        # Spin away from the side the hit came from, as for a car impact
        if spin_out:
            self._start_spin_out(
                1.0 if Vector3.dot(velocity_change, self.transform.right)
                >= 0.0 else -1.0)
        if attacker is not None and attacker is not self:
            for handler in self.attacked:
                handler(self, attacker, spin_out)
        for handler in self.car_hit:
            handler(velocity_change.magnitude, point, spin_out)

    @staticmethod
    def steer_scale(forward_speed, throttle, tuning):
        """
        Finds how much of the full steering rate the car has at this
        forward speed. Steering fades in from a standstill (full at
        tuning.steer_full_speed) and is reduced a little at top speed.
        While a pedal is held the fade never drops below
        tuning.idle_steer, so a stopped car can still turn on the spot.

        [forward_speed]: The car's forward speed, m/s.
        [throttle]: The throttle input (-1, 0 or 1).
        [tuning]: The KartTuning.

        Returns: The share of the full steering rate.
        """
        speed = Mathf.abs(forward_speed)
        low_speed_fade = Mathf.clamp01(
            speed / Mathf.max(0.01, tuning.steer_full_speed))
        if throttle != 0.0:
            low_speed_fade = Mathf.max(low_speed_fade, tuning.idle_steer)
        high_speed_fade = Mathf.lerp(
            1.0, tuning.high_speed_steer_factor,
            Mathf.clamp01(speed / Mathf.max(0.01, tuning.top_speed)))
        return low_speed_fade * high_speed_fade

    @staticmethod
    def can_start_drift(drift_held, grounded, speed, steer, tuning):
        """
        Decides whether a drift starts now: the button held, on the
        ground, at least tuning.min_drift_speed, and steering at least
        tuning.drift_entry_steer (a committed turn-in).

        [drift_held]: True if the drift button is held.
        [grounded]: True if the car is on the ground.
        [speed]: The car's forward speed, m/s.
        [steer]: The steering input (-1..1).
        [tuning]: The KartTuning.

        Returns: True if a drift starts.
        """
        needed = Mathf.max(0.01, tuning.drift_entry_steer)
        return (drift_held and grounded
                and Mathf.abs(speed) >= tuning.min_drift_speed
                and Mathf.abs(steer) >= needed)

    @staticmethod
    def drift_continues(drift_held, drift_time, speed, tuning):
        """
        Decides whether a drift that has lasted drift_time seconds goes
        on: while the button is held, or for at least
        tuning.drift_commit_seconds after it started; never below half of
        tuning.min_drift_speed.

        [drift_held]: True if the drift button is held.
        [drift_time]: How long the drift has lasted, seconds.
        [speed]: The car's forward speed, m/s.
        [tuning]: The KartTuning.

        Returns: True if the drift goes on.
        """
        if Mathf.abs(speed) < tuning.min_drift_speed * 0.5:
            return False
        return drift_held or drift_time < tuning.drift_commit_seconds

    @staticmethod
    def drift_speed_retention(slide_angle_degrees, tuning):
        """
        Finds the share of the speed limit a drifting car keeps at this
        slide angle: 1 - drift_slide_speed_cost * sin(angle). The further
        it slides sideways, the lower the speed it can hold; above the
        limit, speed bleeds off at overspeed_decay.

        [slide_angle_degrees]: The slide angle in degrees (either sign).
        [tuning]: The KartTuning.

        Returns: The share of the speed limit, 0..1.
        """
        angle = Mathf.min(90.0, Mathf.abs(slide_angle_degrees))
        return Mathf.clamp01(1.0 - tuning.drift_slide_speed_cost
                             * Mathf.sin(angle * Mathf.DEG2RAD))

    @staticmethod
    def bump_knock(self_position, other_position, impact_speed, was_struck,
                   tuning):
        """
        Finds the extra push a car gets from a car-to-car impact:
        horizontal, straight away from the other car,
        tuning.bump_knock_per_speed per m/s of impact speed up to
        tuning.bump_knock_max; the car that hit with its nose gets
        tuning.bump_hitter_fraction of it.

        [self_position]: This car's position.
        [other_position]: The other car's position.
        [impact_speed]: The impact speed, m/s.
        [was_struck]: True if this car was struck (not the one that hit
                      with its nose).
        [tuning]: The KartTuning.

        Returns: The change of velocity (zero if the centres coincide).
        """
        away = self_position - other_position
        away = away.with_y(0.0)
        if away.sqr_magnitude < 1e-6:
            return Vector3.ZERO
        knock = Mathf.min(tuning.bump_knock_max,
                          Mathf.max(0.0, impact_speed)
                          * tuning.bump_knock_per_speed)
        if not was_struck:
            knock *= tuning.bump_hitter_fraction
        return away.normalized * knock

    def is_nose_contact(self, world_point):
        """
        Checks whether a world point is on this car's nose (the front of
        the body).

        [world_point]: The point.

        Returns: True if it is on the nose.
        """
        return (self.transform.inverse_transform_point(world_point).z
                > self.tuning.body_size.z * 0.5 * self.tuning.nose_fraction)

    def _start_spin_out(self, direction):
        # Start a forced spin in the given direction (+1 or -1)
        self._spin_out_timer = self.tuning.spin_out_duration
        self._spin_direction = direction
        self.is_drifting = False
        self.drift_time = 0.0

    def fixed_update(self):
        """
        Runs one physics step: hover, drift state, drive, yaw and meter,
        then counts down the timers.
        """
        if self._parked or self.tuning is None:
            return
        dt = Time.fixed_delta_time

        # Wall contact reported by the collision callbacks since the
        # previous step
        self.is_touching_wall = self._wall_touched_since_last_step
        self._wall_touched_since_last_step = False

        input = self.input
        if self.controls_locked or self.is_spun_out:
            input = KartInput()
            if self.controls_locked:
                # Hold the car still on the grid
                input.throttle = -1.0

        self._update_hover(dt)
        self._update_drift_state(input, dt)
        self._update_drive(input, dt)
        self._update_yaw(input, dt)
        self._update_meter(input, dt)

        if self._spin_out_timer > 0.0:
            self._spin_out_timer -= dt
        if self._free_boost_timer > 0.0:
            self._free_boost_timer -= dt
        if self._slide_timer > 0.0:
            self._slide_timer -= dt

    # ---- 1. Hover ----

    def _update_hover(self, dt):
        """
        Holds the car at the hover height over the ground, or pulls it
        down harder while it is in the air.

        [dt]: The step length, seconds.
        """
        was_grounded = self.is_grounded
        hit = Physics.raycast(self._body.position, Vector3.DOWN,
                              self.tuning.hover_ray_length,
                              GameLayers.ground_mask(),
                              QueryTriggerInteraction.IGNORE)
        self.is_grounded = hit is not None
        if self.is_grounded:
            self.ground_distance = hit.distance
            # The spring pushes toward the hover height, the damper resists
            # vertical motion, and gravity is cancelled so the car rests
            # exactly at the hover height
            compression = self.tuning.hover_height - hit.distance
            lift = (self.tuning.hover_spring * compression
                    - self.tuning.hover_damping
                    * self._body.linear_velocity.y
                    - Physics.gravity.y)
            self._body.add_force(Vector3.UP * lift, ForceMode.ACCELERATION)

            # Report a landing after a real jump
            if (not was_grounded and self._air_time
                    >= self.tuning.min_air_time_for_landing):
                for handler in self.landed:
                    handler(Mathf.max(0.0, -self._body.linear_velocity.y))
            self._air_time = 0.0
        else:
            self.ground_distance = self.tuning.hover_ray_length
            self._air_time += dt
            self._body.add_force(Vector3.DOWN * self.tuning.extra_air_gravity,
                                 ForceMode.ACCELERATION)

    # ---- 2. Drift state ----

    def _update_drift_state(self, input, dt):
        """
        Starts, continues or ends a drift.

        [input]: The KartInput for this step.
        [dt]: The step length, seconds.
        """
        speed = Mathf.abs(self.forward_speed)
        if not self.is_drifting:
            # A drift starts by pressing the button while turning hard at
            # speed
            if KartController.can_start_drift(input.drift, self.is_grounded,
                                              speed, input.steer,
                                              self.tuning):
                self.is_drifting = True
                self.drift_time = 0.0
                self._drift_direction = Mathf.sign(input.steer)
        else:
            # It ends when the button is released (after the commitment
            # time) or the car has slowed right down
            if not KartController.drift_continues(input.drift,
                                                  self.drift_time, speed,
                                                  self.tuning):
                self.is_drifting = False
                self.drift_time = 0.0
            else:
                self.drift_time += dt
                self.drift_seconds_total += dt

    # ---- 3. Drive: forward speed and sideways grip ----

    def _update_drive(self, input, dt):
        """
        Changes the forward speed (throttle, brake, boost, coasting) and
        removes sideways speed (grip), then sets the body's velocity.

        [input]: The KartInput for this step.
        [dt]: The step length, seconds.
        """
        forward = self.transform.forward
        right = self.transform.right
        velocity = self._body.linear_velocity
        forward_speed = Vector3.dot(velocity, forward)
        lateral_speed = Vector3.dot(velocity, right)
        vertical_speed = velocity.y

        control = 1.0 if self.is_grounded else self.tuning.air_control

        # Boost: extra push and a higher speed limit while held and the
        # meter is not empty, or while a boost item runs (not during the
        # countdown or a spin-out)
        wants_boost = ((input.boost and self.meter > 0.0)
                       or (self._free_boost_timer > 0.0
                           and not self.controls_locked
                           and not self.is_spun_out))
        if wants_boost != self.is_boosting:
            self.is_boosting = wants_boost
            if self.is_boosting:
                for handler in self.boost_started:
                    handler()
            else:
                for handler in self.boost_ended:
                    handler()

        speed_limit = self.tuning.top_speed
        if self.is_boosting:
            speed_limit *= self.tuning.boost_top_speed_multiplier
        if self.is_drifting:
            speed_limit *= KartController.drift_speed_retention(
                Mathf.atan2(lateral_speed,
                            Mathf.max(0.5, Mathf.abs(forward_speed)))
                * Mathf.RAD2DEG, self.tuning)

        push = 0.0
        if input.throttle > 0.0:
            push += self.tuning.acceleration
        if self.is_boosting:
            push += self.tuning.boost_acceleration

        if push > 0.0:
            if forward_speed < speed_limit:
                forward_speed = Mathf.min(
                    speed_limit, forward_speed + push * control * dt)
        elif input.throttle < 0.0:
            # Brake to a stop, then reverse slowly
            if forward_speed > 0.0:
                forward_speed = Mathf.max(
                    0.0, forward_speed
                    - self.tuning.brake_deceleration * control * dt)
            elif not self.controls_locked:
                forward_speed = Mathf.max(
                    -self.tuning.reverse_speed, forward_speed
                    - self.tuning.acceleration * 0.5 * control * dt)
        else:
            forward_speed -= forward_speed * Mathf.min(
                1.0, self.tuning.coast_drag * dt)

        # Above the limit (boost just ended, or a drift began): bleed speed
        # off smoothly
        if forward_speed > speed_limit:
            forward_speed = Mathf.max(
                speed_limit, forward_speed - (forward_speed - speed_limit)
                * Mathf.min(1.0, self.tuning.overspeed_decay * dt))

        # Grip removes sideways velocity. Low grip while drifting, spun out
        # or knocked by an item gives the slide
        knocked = self._slide_timer > 0.0
        grip = (self.tuning.drift_grip
                if (self.is_drifting or self.is_spun_out or knocked)
                else self.tuning.grip)

        # Slide stability: past the maximum slide angle, extra grip pulls
        # the car back in line. Not while knocked: the shove is meant to
        # carry
        slide = (Mathf.atan2(lateral_speed,
                             Mathf.max(0.5, Mathf.abs(forward_speed)))
                 * Mathf.RAD2DEG)
        if Mathf.abs(slide) > self.tuning.max_slide_angle and not knocked:
            grip += self.tuning.slide_recovery_grip
        lateral_speed -= lateral_speed * Mathf.min(1.0, grip * control * dt)

        # Grinding along a wall scrubs speed
        if self.is_touching_wall:
            forward_speed -= forward_speed * Mathf.min(
                1.0, self.tuning.wall_speed_scrub * dt)

        self._body.linear_velocity = (forward * forward_speed
                                      + right * lateral_speed
                                      + Vector3.UP * vertical_speed)

        self.forward_speed = forward_speed
        self.lateral_speed = lateral_speed
        self.slide_angle = (Mathf.atan2(lateral_speed,
                                        Mathf.max(0.5,
                                                  Mathf.abs(forward_speed)))
                            * Mathf.RAD2DEG)

    # ---- 4. Yaw: steering sets a target turn rate ----

    def _update_yaw(self, input, dt):
        """
        Turns the car: the yaw rate follows the steering (or the forced
        spin of a spin-out).

        [input]: The KartInput for this step.
        [dt]: The step length, seconds.
        """
        if self.is_spun_out:
            # Spin-out: a forced spin that fades over its duration
            target_yaw_rate = (self._spin_direction
                               * self.tuning.spin_out_yaw_rate
                               * (self._spin_out_timer
                                  / Mathf.max(0.01,
                                              self.tuning.spin_out_duration)))
            self._yaw_rate = target_yaw_rate
        else:
            # Steer like a car when reversing
            reverse = -1.0 if self.forward_speed < -0.1 else 1.0

            target_yaw_rate = (input.steer * self.tuning.steer_rate
                               * KartController.steer_scale(
                                   self.forward_speed, input.throttle,
                                   self.tuning)
                               * reverse)
            if self.is_drifting:
                target_yaw_rate *= self.tuning.drift_steer_multiplier
                target_yaw_rate += (self._drift_direction
                                    * self.tuning.drift_yaw_bias)
            if not self.is_grounded:
                target_yaw_rate *= self.tuning.air_control
            self._yaw_rate = Mathf.lerp(
                self._yaw_rate, target_yaw_rate,
                Mathf.min(1.0, self.tuning.yaw_response * dt))

        self._body.angular_velocity = Vector3(
            0.0, self._yaw_rate * Mathf.DEG2RAD, 0.0)
        self.yaw_rate_degrees = self._yaw_rate

    # ---- 5. Boost meter ----

    def _update_meter(self, input, dt):
        """
        Drains and fills the boost meter for one step.

        [input]: The KartInput for this step.
        [dt]: The step length, seconds.
        """
        if self.is_boosting:
            # A boost item is free
            if self._free_boost_timer <= 0.0:
                self.add_meter(-self.tuning.boost_drain_per_second * dt)
            self.boost_seconds_total += dt
            self.seconds_since_boost = 0.0
        else:
            self.seconds_since_boost += dt
        if self.is_drift_charging:
            self.add_meter(self.tuning.drift_charge_per_second * dt)
        if self.in_charge_zone:
            self.add_meter(self.tuning.charge_zone_fill_per_second * dt)
        if self.is_touching_wall:
            self.add_meter(-self.tuning.wall_drain_per_second * dt)
        if not self.controls_locked:
            self.meter = KartController.passive_regen(
                self.meter, self.seconds_since_boost, self.tuning, dt)

    @staticmethod
    def passive_regen(meter, seconds_since_boost, tuning, dt):
        """
        The passive refill: once the car has gone tuning.regen_delay
        seconds without boosting, the meter rises by
        tuning.regen_per_second up to tuning.regen_cap. It never lowers a
        meter that is already above the cap.

        [meter]: The meter now.
        [seconds_since_boost]: Seconds since the car last boosted.
        [tuning]: The KartTuning.
        [dt]: The step length, seconds.

        Returns: The new meter.
        """
        if (seconds_since_boost < tuning.regen_delay
                or tuning.regen_per_second <= 0.0
                or meter >= tuning.regen_cap):
            return meter
        return Mathf.min(tuning.regen_cap,
                         meter + tuning.regen_per_second * dt)

    # ---- Contact ----

    def on_collision_enter(self, collision):
        self._note_wall_contact(collision)
        if collision.game_object.layer == GameLayers.CAR:
            self._handle_car_impact(collision)

    def on_collision_stay(self, collision):
        self._note_wall_contact(collision)

    def _note_wall_contact(self, collision):
        # Remember a wall touch (and where) for the next physics step
        if (collision.game_object.layer != GameLayers.WALL
                or collision.contact_count == 0):
            return
        self._wall_touched_since_last_step = True
        contact = collision.get_contact(0)
        self.wall_contact_point = contact.point
        self.wall_contact_normal = contact.normal

    def _handle_car_impact(self, collision):
        """
        The car-to-car contact rules. The physics engine does the first
        shove; here both cars lose meter in proportion to the impact, the
        car struck in the side or rear loses more, both are knocked apart
        (bump_knock, the struck car harder and with a short slide), and a
        very hard hit spins the struck car out. Each car runs this for
        itself, so the rule is applied once per car.

        [collision]: The collision Unity reported.
        """
        impact_speed = collision.relative_velocity.magnitude
        if (impact_speed < self.tuning.min_impact_speed
                or collision.contact_count == 0):
            return

        # Where on this car was the contact? Near the nose means this car
        # did the hitting
        contact_point = collision.get_contact(0).point
        local = self.transform.inverse_transform_point(contact_point)
        hit_with_nose = self.is_nose_contact(contact_point)
        was_struck = not hit_with_nose

        loss = impact_speed * self.tuning.impact_meter_loss_per_speed
        if was_struck:
            loss *= self.tuning.struck_multiplier
        self.add_meter(-loss)

        # Bump knock: the physics shove alone was cancelled by grip within
        # a moment, so, like an item hit, push the car away from the other
        # one and give the struck car a short slide with drift grip so it
        # carries
        if collision.rigidbody is not None:
            self._body.linear_velocity += KartController.bump_knock(
                self._body.position, collision.rigidbody.position,
                impact_speed, was_struck, self.tuning)
            if was_struck and self.tuning.bump_slide_seconds > 0.0:
                self._slide_timer = Mathf.max(self._slide_timer,
                                              self.tuning.bump_slide_seconds)

        spin_out = (was_struck
                    and impact_speed >= self.tuning.spin_out_impact_speed)
        if spin_out:
            # Spin away from the side that was hit
            self._start_spin_out(-1.0 if local.x >= 0.0 else 1.0)
        # Credit the other car only if it hit this one with its nose (not
        # side-by-side rubbing)
        if was_struck and self.attacked:
            other = (collision.rigidbody.get_component(KartController)
                     if collision.rigidbody is not None else None)
            if (other is not None and other is not self
                    and other.is_nose_contact(contact_point)):
                for handler in self.attacked:
                    handler(self, other, spin_out)
        for handler in self.car_hit:
            handler(impact_speed, contact_point, spin_out)
