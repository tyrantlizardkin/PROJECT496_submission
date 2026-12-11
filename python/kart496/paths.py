"""
    File: paths.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This module says where things live on disk: the training
    build (Builds/Training/ in the project folder), and in python/ the
    configs/ (trainer and experiment files), results/ (training runs, with
    our own run records in results/_kart496/), eval/ (evaluation CSVs)
    and figures/.
"""
from pathlib import Path

# The python/ folder (one level above this package)
PYTHON_ROOT = Path(__file__).resolve().parent.parent

# The Unity project folder
PROJECT_ROOT = PYTHON_ROOT.parent

CONFIG_DIR = PYTHON_ROOT / "configs"
DEFAULT_RESULTS_DIR = PYTHON_ROOT / "results"
DEFAULT_EVAL_DIR = PYTHON_ROOT / "eval"
DEFAULT_FIGURES_DIR = PYTHON_ROOT / "figures"

# The Windows training build made from the PROJECT496 menu in Unity
DEFAULT_BUILD = PROJECT_ROOT / "Builds" / "Training" / "PROJECT496.exe"

# Our own records inside a results folder (ML-Agents does not use it)
SNAPSHOT_FOLDER = "_kart496"


def snapshot_dir(results_dir, run_id):
    """
    Finds the folder holding one run's saved config and console log.

    [results_dir]: The results folder.
    [run_id]: The run's name.

    Returns: The folder's path.
    """
    return Path(results_dir) / SNAPSHOT_FOLDER / run_id


def resolve_env_path(env):
    """
    Turns the --env argument into what ML-Agents expects. "editor" (or an
    empty string) means connect to the Unity Editor, where the caller
    passes None to ML-Agents and presses Play. "build" means the default
    training build. Anything else is used as a path.

    [env]: The --env argument.

    Returns: "" for the Editor, otherwise the path of the build.
    """
    if env is None or env.strip().lower() in ("", "editor", "none"):
        return ""
    if env.strip().lower() == "build":
        return str(DEFAULT_BUILD)
    return str(Path(env).expanduser())
