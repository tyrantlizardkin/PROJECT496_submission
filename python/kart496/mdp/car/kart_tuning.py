"""
    File: kart_tuning.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program holds every number that shapes how the kart
    drives: speed, steering, grip and drift, the boost meter, the hover
    spring, car contact and the items. In the game they come from the
    shared asset KartTuning.asset (every car has the same physics); the
    defaults here are the C# field initializers.
"""
from ..agent.scripted_driver import ScriptedDriverSettings
from ..unity import ScriptableObject, Vector3


class KartTuning(ScriptableObject):
    """
    A class representing the kart's tuning numbers.
    """

    def __init__(self):
        super().__init__()

        # ---- Body (physics shape; the visible model is separate) ----
        self.mass = 100.0
        self.body_size = Vector3(1.5, 0.5, 2.3)

        # ---- Speed ----
        # m/s
        self.top_speed = 28.0
        self.reverse_speed = 8.0
        # m/s^2
        self.acceleration = 16.0
        self.brake_deceleration = 30.0
        # Fraction of forward speed lost per second when coasting
        self.coast_drag = 0.5
        # How fast speed above the current limit bleeds off, per second
        self.overspeed_decay = 1.5

        # ---- Steering ----
        # Yaw rate at full steering, degrees per second
        self.steer_rate = 105.0
        # Steering amount of the "left"/"right" action level; "hard" is 1
        self.partial_steer = 0.5
        # Below this speed steering fades out, so the car cannot spin on
        # the spot while coasting
        self.steer_full_speed = 6.0
        # Share of full steering kept at a standstill while the throttle or
        # reverse is held, so a stopped car (spun round, or nose-in to a
        # wall) can turn on the spot. 0..1; 0 = none (the earlier
        # behaviour)
        self.idle_steer = 0.5
        # Steering is multiplied by this at top speed (1 = no reduction)
        self.high_speed_steer_factor = 0.7
        # How quickly the yaw rate follows the steering input, per second
        self.yaw_response = 9.0

        # ---- Grip and drift (NFS Underground style: big, stable,
        # forgiving slides) ----
        # Sideways velocity removed per second with normal grip. High =
        # responsive
        self.grip = 9.0
        # Sideways velocity removed per second while drifting. Low = long
        # slides
        self.drift_grip = 1.4
        self.drift_steer_multiplier = 1.35
        # While drifting the car keeps rotating into the turn at this rate
        # even with neutral steering, degrees per second
        self.drift_yaw_bias = 22.0
        # Slide stability: beyond this slide angle extra grip pulls the car
        # back, so it rarely spins out
        self.max_slide_angle = 48.0
        self.slide_recovery_grip = 7.0
        # Top speed lost while drifting, per unit of sin(slide angle):
        # sliding sideways scrubs speed. 0.175 costs ~3% at 10 deg, ~6% at
        # 20 deg (the old flat cost), ~12% at 45 deg. 0 = no cost. It
        # replaced a flat 94% cap
        self.drift_slide_speed_cost = 0.175
        self.min_drift_speed = 8.0
        # Steering needed to start a drift (0..1). The "left/right" action
        # is 0.5 and "hard" is 1, so 0.75 means a committed (hard)
        # turn-in; on the keyboard, hold the turn key 0.25 s. 0 = any
        # steering (the earlier rule)
        self.drift_entry_steer = 0.75
        # Once a drift starts it lasts at least this long, even if the
        # button is let go (it still ends below half of min_drift_speed).
        # Seconds; 0 = let go any time (the earlier rule)
        self.drift_commit_seconds = 0.4

        # ---- Boost meter: the only resource (0..1) ----
        self.start_meter = 0.25
        # A drift must be held this long before it starts charging the
        # meter
        self.min_drift_duration = 0.5
        # Was 0.12 before the charging was made faster
        self.drift_charge_per_second = 0.18
        # Was 0.30 before the charging was made faster
        self.charge_zone_fill_per_second = 0.45
        # Passive refill: seconds without boosting before the meter starts
        # refilling on its own
        self.regen_delay = 3.0
        # Passive refill per second once the delay has passed. No charge
        # zone or drift needed
        self.regen_per_second = 0.04
        # Passive refill stops at this level (0..1). Only the charge zone
        # and drifting fill the meter above it
        self.regen_cap = 0.5
        self.boost_drain_per_second = 0.35
        self.boost_acceleration = 14.0
        self.boost_top_speed_multiplier = 1.3
        self.wall_drain_per_second = 0.15
        # Fraction of speed lost per second while grinding a wall
        self.wall_speed_scrub = 0.6

        # ---- Hover (a spring and damper under the body; no wheels) ----
        self.hover_height = 0.6
        self.hover_ray_length = 1.6
        # Upward acceleration per metre of compression
        self.hover_spring = 90.0
        self.hover_damping = 14.0
        # Extra downward acceleration while airborne, on top of gravity
        # (snappier jumps)
        self.extra_air_gravity = 6.0
        # Fraction of drive and grip that still works in the air
        self.air_control = 0.25
        # Shortest time in the air that counts as a jump for the landing
        # effect
        self.min_air_time_for_landing = 0.25

        # ---- Car-to-car contact ----
        # Meter lost per m/s of impact speed
        self.impact_meter_loss_per_speed = 0.012
        # The car struck in the side or rear loses this many times more
        self.struck_multiplier = 2.0
        # Impacts below this speed are ignored (rubbing)
        self.min_impact_speed = 3.0
        # Impacts above this speed spin the struck car out
        self.spin_out_impact_speed = 14.0
        self.spin_out_duration = 0.6
        # Degrees per second at the start of the spin
        self.spin_out_yaw_rate = 540.0
        # A contact further forward than this fraction of the half length
        # counts as "hit with the nose"
        self.nose_fraction = 0.6
        # Bump knock: push straight away from the other car, m/s per m/s of
        # impact speed, for the car struck in the side or rear
        self.bump_knock_per_speed = 0.6
        # Largest bump knock, m/s
        self.bump_knock_max = 9.0
        # The car that hit with its nose gets this fraction of the knock
        # (0..1)
        self.bump_hitter_fraction = 0.5
        # Seconds the struck car has drift grip after a bump, so the push
        # carries it instead of being cancelled by grip (0 = none)
        self.bump_slide_seconds = 0.5

        # ---- Items: what each does when used (ItemArena) ----
        # BOOST: seconds of boost that cost no meter
        self.item_boost_seconds = 1.5
        # SHOT: speed of the homing data packet, m/s (boosted top speed is
        # about 36)
        self.shot_speed = 60.0
        # SHOT: how fast it can turn toward its target, degrees per second
        self.shot_turn_rate = 220.0
        self.shot_lifetime = 2.5
        # SHOT: it locks onto the nearest car ahead within this range and
        # half-angle; with none it flies straight
        self.shot_lock_range = 60.0
        self.shot_lock_angle = 35.0
        # SHOT: a car whose centre comes this close is hit
        self.shot_hit_radius = 1.6
        # SHOT: sideways speed given to the car it hits, m/s. The hit also
        # spins it out
        self.shot_knock_speed = 5.0
        self.shot_meter_loss = 0.15
        # PULSE: cars within this radius are shoved away from the user
        self.pulse_radius = 7.0
        # PULSE: shove speed at point blank, m/s; it falls off to
        # pulse_edge_factor times that at the edge
        self.pulse_knock_speed = 11.0
        # 0..1
        self.pulse_edge_factor = 0.45
        self.pulse_meter_loss = 0.05
        # SHOT and PULSE: seconds the car that was hit has drift grip, so
        # the shove carries it sideways
        self.knock_slide_seconds = 0.5

        # ---- Scripted waypoint driver (baseline and stage 4a
        # opponents) ----
        self.scripted = ScriptedDriverSettings()
