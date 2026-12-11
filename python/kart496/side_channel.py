"""
    File: side_channel.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This module receives the statistics Unity sends at the end of
    every episode. EpisodeStatsChannel.cs in the Unity project sends one
    JSON line per finished episode, with keys such as laps, lap_time, fell,
    zone_steps, pickups, overtakes and one r_<Term> per reward term.
    derived_metrics adds the per-lap farming indicators. An ML-Agents side
    channel is identified by a UUID, and both sides must use the same one.
"""
import json
import uuid

from mlagents_envs.side_channel.side_channel import (IncomingMessage,
                                                     SideChannel)

# Must match EpisodeStatsChannel.ChannelGuid in the Unity project
EPISODE_STATS_CHANNEL_ID = uuid.UUID("4f6b6172-7434-3936-8000-70726f6a3439")


class EpisodeStatsChannel(SideChannel):
    """
    A class representing the episode statistics channel. It collects the
    JSON lines Unity sends, one dictionary per finished episode.
    """

    def __init__(self):
        super().__init__(EPISODE_STATS_CHANNEL_ID)
        self._rows = []

    def on_message_received(self, msg):
        """
        Called by ML-Agents for every message on this channel. Parses the
        message as JSON and stores it.

        [msg]: The incoming message from Unity.
        """
        text = msg.read_string()
        try:
            row = json.loads(text)
        except json.JSONDecodeError:
            # A bad line should not end a long run, so keep it visible instead
            row = {"parse_error": text}
        self._rows.append(row)

    def pop_rows(self):
        """
        Hands back the rows received since the last call and clears them.

        Returns: A list of episode dictionaries.
        """
        rows, self._rows = self._rows, []
        return rows


def derived_metrics(row):
    """
    Computes the farming indicators the same way EpisodeStats.Record does
    in Unity. Per-lap values divide by at least one lap, so a car that parks
    in the charge zone and never finishes a lap shows a large number instead
    of a division by zero.

    [row]: One episode dictionary from Unity.

    Returns: A dictionary of TensorBoard tag -> value.
    """
    laps = float(row.get("laps", 0))
    laps_or_one = laps if laps > 0 else 1.0
    target = float(row.get("laps_target", 0))
    return {
        "Kart/LapCompletion": laps / target if target > 0 else 0.0,
        "Kart/ZoneStepsPerLap": float(row.get("zone_steps", 0)) / laps_or_one,
        "Kart/PickupsPerLap": float(row.get("pickups", 0)) / laps_or_one,
    }
