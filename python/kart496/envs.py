"""
    File: envs.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This module starts the Unity environment for evaluate.py.
    launch_unity starts (or connects to) Unity through the low-level
    mlagents_envs API and attaches three side channels: environment
    parameters (stage, reward mode, weights), engine settings (time scale)
    and the per-episode statistics channel. To connect to the Unity Editor
    instead of a build, pass an empty env_path and press Play in the
    Training scene when asked.
"""
from dataclasses import dataclass

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import \
    EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import \
    EnvironmentParametersChannel

from . import env_params, obs_layout
from .side_channel import EpisodeStatsChannel


@dataclass
class UnityHandle:
    """
    A class representing a running Unity environment together with its
    side channels.
    """

    env: UnityEnvironment
    params_channel: EnvironmentParametersChannel
    engine_channel: EngineConfigurationChannel
    stats_channel: EpisodeStatsChannel

    def set_params(self, params):
        """
        Sends environment parameters to Unity, which applies them when the
        next episode starts.

        [params]: A dictionary of readable parameters.
        """
        for key, value in env_params.resolve(params).items():
            self.params_channel.set_float_parameter(key, value)

    def close(self):
        self.env.close()


def launch_unity(
    env_path="",
    params=None,
    worker_id=0,
    base_port=None,
    seed=0,
    no_graphics=True,
    time_scale=20.0,
    timeout_wait=120,
):
    """
    Starts a Unity build, or waits for the Editor when env_path is empty.
    The environment parameters are queued before the first reset, so Unity
    builds its track and areas with the requested settings from the very
    first episode.

    [env_path]: The path of the training build (.exe); empty means the
                Editor.
    [params]: Readable environment parameters, e.g. {"stage": 0}.
    [worker_id]: Added to the port; one per Unity running at the same time.
    [base_port]: The first port (None: 5005 for builds, 5004 for the
                 Editor).
    [seed]: The seed for Unity's random number generators.
    [no_graphics]: Run the build without drawing anything (builds only).
    [time_scale]: Simulation speed-up; 20 for training, 1 to watch.
    [timeout_wait]: Seconds to wait for Unity to connect.

    Returns: A UnityHandle.
    """
    params_channel = EnvironmentParametersChannel()
    engine_channel = EngineConfigurationChannel()
    stats_channel = EpisodeStatsChannel()

    in_editor = not env_path
    if in_editor:
        print("[kart496] Waiting for the Unity Editor: open the Training "
              "scene and press Play.")

    kwargs = dict(
        file_name=None if in_editor else env_path,
        worker_id=worker_id,
        seed=seed,
        no_graphics=no_graphics and not in_editor,
        timeout_wait=timeout_wait,
        side_channels=[params_channel, engine_channel, stats_channel],
    )
    if base_port is not None:
        kwargs["base_port"] = base_port
    env = UnityEnvironment(**kwargs)

    handle = UnityHandle(env, params_channel, engine_channel, stats_channel)
    engine_channel.set_configuration_parameters(time_scale=time_scale)
    if params:
        handle.set_params(params)
    return handle


def find_behaviors(env):
    """
    Lists the "Kart" behaviors Unity has registered (e.g. Kart?team=0).

    [env]: The UnityEnvironment.

    Returns: A list of behavior names.
    """
    return [name for name in env.behavior_specs.keys()
            if name.split("?")[0] == obs_layout.BEHAVIOR_NAME]
