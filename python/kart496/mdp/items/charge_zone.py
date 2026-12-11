"""
    File: charge_zone.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: ChargeZone marks a trigger volume over the charge lane. The
    volume exists so the forward perception rays can see the charge zone
    (it is on the ChargeZone layer). Whether a car is actually on the
    charge surface is decided from track data in RaceManager
    (TrackData.surface_at), which is exact and the same for the agent's
    observation, the reward and the meter fill. The fill rate itself is
    KartTuning.charge_zone_fill_per_second.
"""
from ..unity import MonoBehaviour


class ChargeZone(MonoBehaviour):
    """
    A class representing the marker on the charge lane's trigger volume.
    It has no behaviour of its own.
    """
