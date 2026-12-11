"""
    File: policies.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This module gives every policy the same interface:
    act(obs_batch) takes a float32 array (n_agents, 223) and returns an
    int32 array (n_agents, 5), one column per action branch. RandomPolicy
    and ScriptedPolicy are baselines; OnnxPolicy runs a trained model with
    onnxruntime. make_policy("onnx:path/to/Kart.onnx") builds one from the
    text spec the command-line tools accept.
"""
from pathlib import Path

import numpy as np

from . import obs_layout as L
from .scripted_driver import ScriptedDriver, ScriptedDriverConfig


class Policy:
    """
    A class representing a policy: it maps a batch of observations to a
    batch of actions. The other policies build on this one.
    """

    # Short name used in CSV files and plots
    name = "policy"

    def act(self, obs_batch):
        raise NotImplementedError

    def reset(self):
        """
        Called at the start of an evaluation. Policies without memory do
        nothing here.
        """


class RandomPolicy(Policy):
    """
    A class representing the random baseline: a uniformly random action in
    every branch.
    """

    name = "random"

    def __init__(self, seed=0):
        """
        Initializes the random number generator.

        [seed]: The random seed.
        """
        self._rng = np.random.default_rng(seed)

    def act(self, obs_batch):
        n = len(obs_batch)
        columns = [self._rng.integers(0, size, size=n)
                   for size in L.BRANCH_SIZES]
        return np.stack(columns, axis=1).astype(np.int32)


class ScriptedPolicy(Policy):
    """
    A class representing the scripted baseline, the hand-written waypoint
    follower.
    """

    name = "scripted"

    def __init__(self, config=None):
        """
        Initializes the scripted driver.

        [config]: A ScriptedDriverConfig, or None for the default numbers.
        """
        self._driver = ScriptedDriver(config or ScriptedDriverConfig())

    def act(self, obs_batch):
        return self._driver.act_batch(obs_batch)


class OnnxPolicy(Policy):
    """
    A class representing a trained policy network stored as ONNX in the
    ML-Agents format. ML-Agents exports an input obs_0 (the observation
    vector), an input action_masks (1 = action allowed) and the outputs
    discrete_actions (sampled) and deterministic_discrete_actions (the
    most likely action). This environment never masks actions, so the masks
    are all ones.
    """

    def __init__(self, path, deterministic=True, name=None):
        """
        Loads the model and picks which output to read.

        [path]: The path of the .onnx file.
        [deterministic]: True to take the most likely action, False to
                         sample one.
        [name]: The name used in CSV files (default: the file name).
        """
        # Imported here so the other policies work without onnxruntime
        import onnxruntime as ort

        self.path = str(path)
        self.name = name or Path(path).stem
        self._session = ort.InferenceSession(
            self.path, providers=["CPUExecutionProvider"])
        self._input_names = [i.name for i in self._session.get_inputs()]
        output_names = [o.name for o in self._session.get_outputs()]

        wanted = ("deterministic_discrete_actions" if deterministic
                  else "discrete_actions")
        if wanted not in output_names:
            # Older exports only have the sampled output (or "action")
            for fallback in ("discrete_actions", "action"):
                if fallback in output_names:
                    wanted = fallback
                    break
            else:
                raise ValueError(
                    "%s has no discrete action output (outputs: %s)"
                    % (path, output_names))
        self._output_name = wanted

    def act(self, obs_batch):
        """
        Runs the network on a batch of observations.

        [obs_batch]: An array with one observation per row.

        Returns: An int32 array with one action per row.
        """
        obs = np.asarray(obs_batch, dtype=np.float32).reshape(-1, L.TOTAL)
        feed = {}
        for input_name in self._input_names:
            if (input_name.startswith("obs_")
                    or input_name == "vector_observation"):
                feed[input_name] = obs
            elif input_name == "action_masks":
                feed[input_name] = np.ones(
                    (len(obs), sum(L.BRANCH_SIZES)), dtype=np.float32)
            else:
                raise ValueError("Unexpected ONNX input %r in %s"
                                 % (input_name, self.path))
        (actions,) = self._session.run([self._output_name], feed)
        return np.asarray(actions).reshape(
            len(obs), len(L.BRANCH_SIZES)).astype(np.int32)


def make_policy(spec, deterministic=True, seed=0):
    """
    Builds a policy from a text spec: random, scripted or onnx:<path>. A
    bare path ending in .onnx works too.

    [spec]: The text spec.
    [deterministic]: True to take the most likely action.
    [seed]: The seed for the random policy.

    Returns: A Policy.
    """
    text = spec.strip()
    lowered = text.lower()
    if lowered == "random":
        return RandomPolicy(seed=seed)
    if lowered == "scripted":
        return ScriptedPolicy()
    if lowered.startswith("onnx:"):
        return OnnxPolicy(text[5:], deterministic=deterministic)
    if lowered.endswith(".onnx"):
        return OnnxPolicy(text, deterministic=deterministic)
    raise ValueError("Unknown policy spec %r (use random, scripted or "
                     "onnx:<path>)" % spec)
