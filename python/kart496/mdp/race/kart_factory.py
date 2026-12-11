"""
    File: kart_factory.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program builds a complete kart from code: the rigidbody,
    the collider, the controller, the item slot and the ML-Agents
    components, so no prefab is needed. The object is put together while
    inactive and only then switched on. That matters: an ML-Agents Agent
    reads its Behavior Parameters (observation size, action branches,
    model) the moment it is enabled, so they must be set first.
"""
from .. import unity
from ..mlagents import ActionSpec, BehaviorParameters, BehaviorType
from ..unity import BoxCollider, GameObject, Rigidbody
from ..agent import kart_agent
from ..agent.observation_layout import ActionLayout, ObservationLayout
from ..car.kart_controller import KartController
from ..config.game_layers import GameLayers
from ..items.held_item import HeldItem
from .race_setup import ControllerKind
from .racer import Racer


class KartFactory:
    """
    A class that builds karts, each with its race state and its agent.
    """

    # The no-friction physics material every kart shares (made on first
    # use)
    _shared_frictionless = None

    @staticmethod
    def create(area, spec):
        """
        Builds the kart for one car slot.

        [area]: The RaceArea the kart belongs to.
        [spec]: The SlotSpec saying who drives it.

        Returns: The new Racer.
        """
        assets = area.assets
        tuning = assets.kart

        # The C# name holds the kind's name (e.g. Kart_1_Learning); here it
        # holds its number
        go = GameObject("Kart_" + str(spec.slot + 1) + "_" + str(spec.kind))
        go.set_active(False)
        go.layer = GameLayers.CAR
        go.transform.set_parent(area.transform, False)

        # Physics body: one box with no friction (the controller handles
        # the grip itself)
        go.add_component(Rigidbody)
        box = go.add_component(BoxCollider)
        box.size = tuning.body_size
        box.material = KartFactory._frictionless()
        car = go.add_component(KartController)
        car.tuning = tuning
        car.configure_body()
        item = go.add_component(HeldItem)

        # The empty "Visual" child, where everything cosmetic hangs, is
        # left out: it never affects physics

        # Race state
        racer = Racer()
        racer.slot = spec.slot
        racer.kind = spec.kind
        racer.label = spec.label if spec.label is not None else ""
        racer.description = (spec.description
                             if spec.description is not None else "")
        racer.body_index = spec.body
        # The accent colour is left out: it only changes the looks
        racer.is_player_body = spec.is_player_body
        racer.car = car
        racer.item = item
        # The visual root is left out with the "Visual" child

        # ML-Agents: the same observation size and action branches for
        # every car
        behavior = go.add_component(BehaviorParameters)
        behavior.behavior_name = ActionLayout.BEHAVIOR_NAME
        behavior.brain_parameters.vector_observation_size = (
            ObservationLayout.TOTAL)
        behavior.brain_parameters.num_stacked_vector_observations = 1
        behavior.brain_parameters.action_spec = ActionSpec.make_discrete(
            ActionLayout.BRANCH_SIZES)
        behavior.use_child_sensors = False
        behavior.use_child_actuators = False
        behavior.team_id = spec.team_id
        if spec.kind == ControllerKind.LEARNING:
            # The trainer if one is connected, otherwise the heuristic
            behavior.behavior_type = BehaviorType.DEFAULT
        elif spec.kind == ControllerKind.MODEL:
            # The model asset check is left out (ModelLibrary): the game
            # refuses a model whose observation size differs from
            # ObservationLayout.TOTAL, logs an error and sets the behavior
            # type to HEURISTIC_ONLY, so the car drives as scripted
            behavior.model = spec.model
            # Run the ONNX model
            behavior.behavior_type = BehaviorType.INFERENCE_ONLY
            # The most likely action instead of a sample (setup screen).
            # Set before the agent is enabled, because that is when
            # ML-Agents builds the policy
            behavior.deterministic_inference = spec.deterministic
        else:
            # Human, scripted or random: the agent's heuristic drives
            behavior.behavior_type = BehaviorType.HEURISTIC_ONLY

        agent = go.add_component(kart_agent.KartAgent)
        # The episode length is handled by the race manager's time limit
        agent.max_step = 0
        # The ControlTuning (human controls only) is left out: None
        agent.setup(racer, area.race, tuning, assets.sensors, None,
                    area.area_index)
        racer.agent = agent

        go.set_active(True)

        # Visual set-up left out (VisualsInstaller): it only changes the
        # looks
        return racer

    @staticmethod
    def _frictionless():
        """
        Gives the shared no-friction physics material, making it on first
        use.

        Returns: The PhysicsMaterial.
        """
        if KartFactory._shared_frictionless is None:
            KartFactory._shared_frictionless = unity.PhysicsMaterial(
                "KartFrictionless")
            KartFactory._shared_frictionless.dynamic_friction = 0.0
            KartFactory._shared_frictionless.static_friction = 0.0
            KartFactory._shared_frictionless.bounciness = 0.0
            KartFactory._shared_frictionless.friction_combine = (
                unity.PhysicsMaterialCombine.MINIMUM)
            KartFactory._shared_frictionless.bounce_combine = (
                unity.PhysicsMaterialCombine.MINIMUM)
        return KartFactory._shared_frictionless
