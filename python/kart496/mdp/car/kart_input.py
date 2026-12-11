"""
    File: kart_input.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: KartInput is what a driver asks the kart to do in one step.
    The kart controller knows nothing about who the driver is: the learning
    agent, the scripted driver and the human all produce this same input
    (through ActionMapping). ActionMapping is the single place where the
    discrete action branches become a KartInput; if the project ever moves
    to continuous actions, only it changes.
"""
from ..agent.observation_layout import ActionLayout


class KartInput:
    """
    A class representing a driver's controls for one step (a struct in
    the C#: a new KartInput has everything at zero / off).
    """

    def __init__(self):
        # -1 (hard left) .. +1 (hard right)
        self.steer = 0.0
        # -1 brake/reverse, 0 coast, +1 accelerate
        self.throttle = 0.0
        # Drift button held
        self.drift = False
        # Boost button held
        self.boost = False


class ActionMapping:
    """
    A class that turns the discrete action branches into a KartInput.
    """

    @staticmethod
    def to_input(steer, throttle, drift, boost, tuning):
        """
        Converts the first four action branches. The fifth (use item) is
        handled by the agent.

        [steer]: The steer branch (ActionLayout.STEER_*).
        [throttle]: The throttle branch (ActionLayout.THROTTLE_*).
        [drift]: The drift branch (1 = held).
        [boost]: The boost branch (1 = held).
        [tuning]: The KartTuning (gives the partial steering amount).

        Returns: The KartInput.
        """
        input = KartInput()
        # Hard left / left / right / hard right; anything else is straight
        if steer == ActionLayout.STEER_HARD_LEFT:
            input.steer = -1.0
        elif steer == ActionLayout.STEER_LEFT:
            input.steer = -tuning.partial_steer
        elif steer == ActionLayout.STEER_RIGHT:
            input.steer = tuning.partial_steer
        elif steer == ActionLayout.STEER_HARD_RIGHT:
            input.steer = 1.0
        else:
            input.steer = 0.0
        input.throttle = (1.0 if throttle == ActionLayout.THROTTLE_ACCELERATE
                          else -1.0 if throttle == ActionLayout.THROTTLE_BRAKE
                          else 0.0)
        input.drift = drift == 1
        input.boost = boost == 1
        return input
