"""
    File: mlagents.py
    Author: Unity Technologies (the original ML-Agents package,
    com.unity.ml-agents, in C#; this file re-implements in Python the
    parts the project uses)
    Course: CSC 496 FA26
    Purpose: This program stands in for the C# side of Unity ML-Agents,
    which in the game sends observations and rewards to the trainer,
    receives actions and ends episodes. Here the classes only keep the
    same state, so the translated code reads like the C#. Naming follows
    unity.py; C# events (AgentPreStep += h) are lists (append(h)).
"""
from .unity import MonoBehaviour


class StatAggregationMethod:
    """
    A class listing how a statistic is combined over a summary period.
    """

    AVERAGE = "Average"
    MOST_RECENT = "MostRecent"
    SUM = "Sum"
    HISTOGRAM = "Histogram"


class StatsRecorder:
    """
    A class that collects statistics for TensorBoard. ML-Agents sends
    them to the trainer, which averages them over each summary period.
    """

    def __init__(self):
        self.values = {}

    def add(self, key, value, aggregation=StatAggregationMethod.AVERAGE):
        """
        Records one value of a statistic.

        [key]: The TensorBoard tag, e.g. "Kart/LapTime".
        [value]: The value.
        [aggregation]: A StatAggregationMethod value.
        """
        self.values.setdefault(key, []).append(float(value))


class EnvironmentParameters:
    """
    A class holding the environment parameters the trainer sends (from the
    trainer YAML, a curriculum lesson, or Python's
    EnvironmentParametersChannel).
    """

    def __init__(self):
        self.values = {}

    def get_with_default(self, key, default):
        """
        Looks up a parameter.

        [key]: The parameter's name.
        [default]: The value to use if the trainer did not send one.

        Returns: The parameter's value (a float), or default.
        """
        return float(self.values[key]) if key in self.values else default


class Academy:
    """
    A class representing ML-Agents' Academy: the one object that talks to
    the trainer. Academy.instance is the shared copy.
    """

    instance = None
    is_initialized = False

    def __init__(self):
        # True only when a Python trainer is connected
        self.is_communicator_on = False
        self.environment_parameters = EnvironmentParameters()
        self.stats_recorder = StatsRecorder()
        # Events: lists of functions to call
        self.agent_pre_step = []
        self.on_environment_reset = []
        self.step_count = 0


Academy.instance = Academy()
Academy.is_initialized = True


class ActionSpec:
    """
    A class describing an agent's actions: here only discrete branches.
    """

    def __init__(self, branch_sizes):
        self.branch_sizes = list(branch_sizes)

    @staticmethod
    def make_discrete(branch_sizes):
        return ActionSpec(branch_sizes)


class ActionBuffers:
    """
    A class holding one decision's actions: one int per discrete branch.
    """

    def __init__(self, discrete_actions):
        self.discrete_actions = list(discrete_actions)


class VectorSensor:
    """
    A class that collects an agent's observation vector.
    """

    def __init__(self):
        self.observations = []

    def add_observation(self, value):
        """
        Appends to the observation: a number, a bool (as 0 or 1), a vector
        (its components) or a list of numbers.

        [value]: The value to add.
        """
        if isinstance(value, bool):
            self.observations.append(1.0 if value else 0.0)
        elif isinstance(value, (int, float)):
            self.observations.append(float(value))
        elif hasattr(value, "z"):
            self.observations.extend([value.x, value.y, value.z])
        elif hasattr(value, "y"):
            self.observations.extend([value.x, value.y])
        else:
            self.observations.extend(float(v) for v in value)


class BehaviorType:
    """
    A class listing who chooses a behavior's actions.
    """

    # The trainer if one is connected, otherwise the model or heuristic
    DEFAULT = "Default"
    HEURISTIC_ONLY = "HeuristicOnly"
    INFERENCE_ONLY = "InferenceOnly"


class BrainParameters:
    """
    A class describing a behavior's observation and action sizes.
    """

    def __init__(self):
        self.vector_observation_size = 0
        self.num_stacked_vector_observations = 1
        self.action_spec = ActionSpec([])


class BehaviorParameters(MonoBehaviour):
    """
    A class holding an agent's behavior settings: its name (which the
    trainer groups agents by), sizes, team and who chooses its actions.
    """

    def __init__(self):
        super().__init__()
        self.behavior_name = ""
        self.brain_parameters = BrainParameters()
        self.use_child_sensors = True
        self.use_child_actuators = True
        self.team_id = 0
        self.behavior_type = BehaviorType.DEFAULT
        self.model = None
        self.deterministic_inference = False


class Agent(MonoBehaviour):
    """
    A class representing an ML-Agents agent. A subclass overrides
    initialize, on_episode_begin, collect_observations,
    on_action_received and heuristic, and calls add_reward and
    end_episode.
    """

    def __init__(self):
        super().__init__()
        # 0 = no step limit
        self.max_step = 0
        self.step_count = 0
        self.completed_episodes = 0
        self._cumulative_reward = 0.0
        self._reward = 0.0
        self.decision_requested = False
        self._initialized = False

    def on_enable(self):
        # ML-Agents initializes an agent the first time it is enabled
        if not self._initialized:
            self._initialized = True
            self.initialize()

    def initialize(self):
        pass

    def on_episode_begin(self):
        pass

    def collect_observations(self, sensor):
        pass

    def on_action_received(self, actions):
        pass

    def heuristic(self, actions_out):
        pass

    def add_reward(self, increment):
        """
        Adds to the reward for the current step (and the episode total).

        [increment]: The amount to add.
        """
        self._reward += increment
        self._cumulative_reward += increment

    def request_decision(self):
        self.decision_requested = True

    def end_episode(self):
        # The episode ended for a reason the agent can see (a terminal
        # state): the trainer does not bootstrap past it. ML-Agents resets
        # the agent and starts the next episode right away
        self._end(interrupted=False)

    def episode_interrupted(self):
        # The episode was cut short (time limit): the trainer bootstraps
        # from the value of the last state
        self._end(interrupted=True)

    def _end(self, interrupted):
        self.last_episode_interrupted = interrupted
        self.completed_episodes += 1
        self._cumulative_reward = 0.0
        self._reward = 0.0
        self.step_count = 0
        self.on_episode_begin()


class SideChannel:
    """
    A class representing an extra message channel between Unity and
    Python, identified by a GUID.
    """

    def __init__(self):
        self.channel_id = None
        self.sent = []

    def queue_message_to_send(self, message):
        self.sent.append(message)

    def on_message_received(self, message):
        pass


class OutgoingMessage:
    """
    A class representing a message to send on a side channel.
    """

    def __init__(self):
        self.parts = []

    def write_string(self, text):
        self.parts.append(text)


class SideChannelManager:
    """
    A class keeping the registered side channels.
    """

    channels = []

    @staticmethod
    def register_side_channel(channel):
        SideChannelManager.channels.append(channel)

    @staticmethod
    def unregister_side_channel(channel):
        if channel in SideChannelManager.channels:
            SideChannelManager.channels.remove(channel)
