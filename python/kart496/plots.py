"""
    File: plots.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This module reads the TensorBoard logs that ML-Agents writes
    under results/<run_id>/ while training. The figure scripts in
    docs/presentation/figures and docs/report use load_scalar to read a
    logged value (lap completion, fall rate, entropy, ...) over training.
"""
from pathlib import Path

import numpy as np


def event_files(run_dir):
    """
    Finds every TensorBoard event file of a run (ML-Agents keeps them in
    Kart/).

    [run_dir]: The run's folder.

    Returns: A sorted list of paths.
    """
    return sorted(Path(run_dir).rglob("events.out.tfevents.*"))


def load_scalar(run_dir, tag):
    """
    Reads one logged value of a run over training, sorted by step. A
    resumed run has several event files, and they are merged.

    [run_dir]: The run's folder.
    [tag]: The TensorBoard tag, e.g. "Kart/LapCompletion".

    Returns: (steps, values) as two arrays (both empty if the run does not
             have the tag).
    """
    from tensorboard.backend.event_processing.event_accumulator import \
        EventAccumulator

    points = {}
    for path in event_files(run_dir):
        accumulator = EventAccumulator(str(path),
                                       size_guidance={"scalars": 0})
        accumulator.Reload()
        if tag not in accumulator.Tags().get("scalars", []):
            continue
        for event in accumulator.Scalars(tag):
            points[int(event.step)] = float(event.value)
    steps = np.array(sorted(points), dtype=np.float64)
    values = np.array([points[int(step)] for step in steps],
                      dtype=np.float64)
    return steps, values
