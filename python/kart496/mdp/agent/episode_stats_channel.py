"""
    File: episode_stats_channel.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program is a custom ML-Agents side channel that sends one
    JSON line per finished episode to Python. kart496/side_channel.py
    registers a channel with the same id and collects the lines into rows
    for the evaluation CSVs. Side channels only carry data when a Python
    process is connected, so this costs nothing in normal play.
"""
import uuid

from ..mlagents import (Academy, OutgoingMessage, SideChannel,
                        SideChannelManager)


class EpisodeStatsChannel(SideChannel):
    """
    A class representing the episode statistics side channel. There is
    one shared copy, kept in _instance.
    """

    # Must match EPISODE_STATS_CHANNEL_ID in kart496/side_channel.py
    CHANNEL_GUID = "4f6b6172-7434-3936-8000-70726f6a3439"

    _instance = None

    @staticmethod
    def _reset_on_play():
        # Unity calls this when Play starts: forget a channel left over
        # from a previous Play session (statics survive without a script
        # reload)
        EpisodeStatsChannel._instance = None

    def __init__(self):
        super().__init__()
        self.channel_id = uuid.UUID(EpisodeStatsChannel.CHANNEL_GUID)

    @staticmethod
    def ensure_registered():
        # Register the channel once; safe to call repeatedly
        if EpisodeStatsChannel._instance is not None:
            return
        EpisodeStatsChannel._instance = EpisodeStatsChannel()
        SideChannelManager.register_side_channel(
            EpisodeStatsChannel._instance)

    @staticmethod
    def unregister():
        # Unregister the channel (called when the last area is destroyed)
        if EpisodeStatsChannel._instance is None:
            return
        if Academy.is_initialized:
            SideChannelManager.unregister_side_channel(
                EpisodeStatsChannel._instance)
        EpisodeStatsChannel._instance = None

    @staticmethod
    def send(stats):
        """
        Queues one episode's stats; they travel to Python with the next
        step.

        [stats]: The EpisodeStats to send.
        """
        if (EpisodeStatsChannel._instance is None
                or not Academy.is_initialized
                or not Academy.instance.is_communicator_on):
            return
        message = OutgoingMessage()
        message.write_string(stats.to_json())
        EpisodeStatsChannel._instance.queue_message_to_send(message)

    def on_message_received(self, msg):
        # Python never sends anything on this channel; ignore whatever
        # arrives
        pass
