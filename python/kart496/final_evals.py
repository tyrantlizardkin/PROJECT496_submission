"""
    File: final_evals.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program reruns the final evaluation behind the report:
    every bot on the five training circuits, alone (solo), against three
    scripted rivals (rivals) and in four-lap races with weapons (fights),
    each one evaluate.py run with seed 100. Runs go N at a time; a failed
    run is retried once and finished CSVs are skipped. Results go to
    eval/rerun/, never over the shipped CSVs, and are printed next to the
    shipped numbers. Example: python -m kart496.final_evals --quick
"""
import argparse
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from . import paths

TRACKS = ["circuit", "kidney", "esses", "delta", "hook"]

# The protocol of each suite: stage, races per circuit, laps, and the
# environment parameters added to the defaults
SUITES = {
    "solo": {"stage": "3", "episodes": 10, "laps": 2, "params": []},
    "rivals": {"stage": "4a", "episodes": 6, "laps": 2,
               "params": ["random_grid_slot=1"]},
    "fights": {"stage": "4a", "episodes": 6, "laps": 4,
               "params": ["random_grid_slot=1", "episode_time_limit=150",
                          "item_weight_boost=0.5", "item_weight_shot=1",
                          "item_weight_pulse=1", "knockout_window=5"]},
}

# Where the shipped CSVs of each suite are
SHIPPED = {
    "solo": paths.DEFAULT_EVAL_DIR / "night_1208" / "solo",
    "rivals": paths.DEFAULT_EVAL_DIR / "night_1208" / "rivals",
    "fights": paths.DEFAULT_EVAL_DIR / "fights_1208",
}

# Every bot of the final set: three phases, two reward modes, three seeds,
# then self-play (seed 1 only)
FINAL_BOTS = (["%s_%s_s%d" % (phase, mode, seed)
               for phase in ("final", "rivals", "fights")
               for mode in ("naive", "pbrs") for seed in (1, 2, 3)]
              + ["selfplay_naive_s1", "selfplay_pbrs_s1"])

# The two gamma = 0.998 runs, which the report only races alone
GAMMA_BOTS = ["gamma_pbrs_g998_s1", "gamma_pbrs_g998_s2"]

# The four bots the game ships (the plates NAIVE, CHEAT, PBRS1 and SELF)
QUICK_BOTS = ["final_naive_s1", "rivals_naive_s3", "rivals_pbrs_s1",
              "selfplay_pbrs_s1"]

DEFAULT_OUT = paths.DEFAULT_EVAL_DIR / "rerun"

# Worker ids start here, so they stay clear of a training run on worker 0;
# a retry adds RETRY_OFFSET
FIRST_WORKER = 1
RETRY_OFFSET = 100

# A run still going after this many seconds is stopped and counts as failed
RUN_TIMEOUT = 1800


def reward_mode(bot):
    """
    Finds the reward mode a bot trained with, from its name.

    [bot]: The run name, e.g. "rivals_pbrs_s1".

    Returns: "naive_dense" or "pbrs_dense".
    """
    return "pbrs_dense" if "_pbrs_" in bot else "naive_dense"


def csv_name(bot, suite, track):
    """
    Names the CSV evaluate.py writes for one run.

    [bot]: The run name.
    [suite]: "solo", "rivals" or "fights".
    [track]: The circuit.

    Returns: The file name.
    """
    return "%s_stage%s_%s_%s.csv" % (bot, SUITES[suite]["stage"], track,
                                     reward_mode(bot))


def make_jobs(options):
    """
    Lists the runs to do: every chosen suite, bot and circuit.

    [options]: The parsed command-line options.

    Returns: A list of (suite, bot, track) tuples.
    """
    jobs = []
    for suite in options.suites:
        if options.bots:
            bots = options.bots
        elif options.quick:
            bots = QUICK_BOTS
        else:
            bots = FINAL_BOTS + (GAMMA_BOTS if suite == "solo" else [])
        for bot in bots:
            for track in options.tracks:
                jobs.append((suite, bot, track))
    return jobs


def episodes_for(options, suite):
    # The races per circuit: the suite's own number unless --episodes
    return options.episodes or SUITES[suite]["episodes"]


def is_done(path, episodes):
    """
    Checks whether a run has already been done, so it can be skipped.
    evaluate.py writes the CSV only when every race is over.

    [path]: The CSV's path.
    [episodes]: The number of races it should hold.

    Returns: True if the CSV is there with that many races.
    """
    if not path.exists():
        return False
    try:
        return len(pd.read_csv(path)) == episodes
    except (OSError, ValueError):
        return False


def command(options, suite, bot, track, worker_id):
    """
    Builds the evaluate.py command for one run.

    [options]: The parsed command-line options.
    [suite], [bot], [track]: Which run.
    [worker_id]: The worker id (Unity listens on port 5005 + worker_id).

    Returns: The command as a list of arguments.
    """
    protocol = SUITES[suite]
    args = [sys.executable, "-m", "kart496.evaluate",
            "--policy", "onnx:results/%s/Kart.onnx" % bot,
            "--label", bot, "--track", track,
            "--reward-mode", reward_mode(bot),
            "--stage", protocol["stage"],
            "--episodes", str(episodes_for(options, suite)),
            "--laps", str(protocol["laps"]),
            "--seed", str(options.seed),
            "--worker-id", str(worker_id),
            "--out-dir", str(options.out_dir / suite)]
    for pair in protocol["params"]:
        args += ["--param", pair]
    return args


def run_one(options, job, workers):
    """
    Does one run, trying a second worker id if the first attempt fails.

    [options]: The parsed command-line options.
    [job]: (suite, bot, track).
    [workers]: The queue of free worker ids.

    Returns: (job, True if the CSV was written, seconds taken).
    """
    suite, bot, track = job
    log_path = options.out_dir / "logs" / ("%s_%s_%s.log" % job)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    worker = workers.get()
    started = time.time()
    ok = False
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            for worker_id in (worker, worker + RETRY_OFFSET):
                try:
                    result = subprocess.run(
                        command(options, suite, bot, track, worker_id),
                        cwd=paths.PYTHON_ROOT, stdout=log,
                        stderr=subprocess.STDOUT, timeout=RUN_TIMEOUT)
                    ok = result.returncode == 0
                except subprocess.TimeoutExpired:
                    log.write("\n[final_evals] timed out\n")
                if ok:
                    break
                log.write("\n[final_evals] failed on worker %d\n"
                          % worker_id)
                log.flush()
    finally:
        workers.put(worker)
    return job, ok, time.time() - started


def describe(frame):
    """
    Sums up a set of races for the comparison table.

    [frame]: The CSV rows (one per race).

    Returns: A dictionary of races, finished %, fell %, won % and passes
             per race.
    """
    races = len(frame)
    if races == 0:
        return {"races": 0}
    return {
        "races": races,
        "finished %": round(100.0 * (frame.end == "finished").mean(), 1),
        "fell %": round(100.0 * (frame.fell > 0).mean(), 1),
        "won %": round(100.0 * (frame.place == 1).mean(), 1),
        "passes": round(frame.overtakes.mean(), 2),
    }


def compare(options, jobs):
    """
    Prints each rerun bot next to the shipped numbers for the same suite
    and circuits, and saves the table as compare.csv.

    [options]: The parsed command-line options.
    [jobs]: The (suite, bot, track) runs that were asked for.

    Returns: The table as a DataFrame.
    """
    rows = []
    pairs = sorted({(suite, bot) for suite, bot, _ in jobs},
                   key=lambda pair: (list(SUITES).index(pair[0]), pair[1]))
    for suite, bot in pairs:
        names = [csv_name(bot, suite, track) for track in options.tracks]
        for source, folder in (("rerun", options.out_dir / suite),
                               ("shipped", SHIPPED[suite])):
            found = [pd.read_csv(folder / name) for name in names
                     if (folder / name).exists()]
            frame = pd.concat(found) if found else pd.DataFrame()
            rows.append(dict({"suite": suite, "bot": bot,
                              "data": source}, **describe(frame)))
    table = pd.DataFrame(rows)
    table.to_csv(options.out_dir / "compare.csv", index=False)
    with pd.option_context("display.width", 120,
                           "display.max_rows", None):
        print(table.to_string(index=False))
    print("\nOn the PC that made them, a rerun matches the shipped races "
          "exactly; the physics\nis not guaranteed to be bit-exact on "
          "other PCs, so small differences can occur.")
    print("Saved %s" % (options.out_dir / "compare.csv"))
    return table


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m kart496.final_evals",
        description="Reruns the final evaluation (solo, rivals, fights) "
                    "on the training build.")
    parser.add_argument("--quick", action="store_true",
                        help="only the four game bots: "
                             + ", ".join(QUICK_BOTS))
    parser.add_argument("--bots", nargs="+", metavar="RUN",
                        help="run names, e.g. rivals_pbrs_s1 "
                             "(default: every final bot)")
    parser.add_argument("--tracks", nargs="+", default=TRACKS,
                        choices=TRACKS, metavar="TRACK",
                        help="circuits: %s (default: all)"
                             % " ".join(TRACKS))
    parser.add_argument("--suites", nargs="+", default=list(SUITES),
                        choices=list(SUITES), metavar="SUITE",
                        help="suites: solo rivals fights (default: all)")
    parser.add_argument("--episodes", type=int, default=None,
                        help="races per circuit (default: 10 solo, "
                             "6 rivals, 6 fights)")
    parser.add_argument("--seed", type=int, default=100,
                        help="evaluation seed (default 100, as shipped)")
    parser.add_argument("--parallel", type=int, default=2, metavar="N",
                        help="games running at once (default 2)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT,
                        help="where the CSVs go (default eval/rerun)")
    return parser


def main(argv=None):
    """
    The main entry point: runs every chosen suite, bot and circuit, then
    prints the comparison with the shipped CSVs.

    [argv]: The command-line arguments (None = sys.argv).

    Returns: 0 if every run worked, 1 otherwise.
    """
    options = build_parser().parse_args(argv)
    options.out_dir = options.out_dir.resolve()
    if options.out_dir in [folder.resolve() for folder in SHIPPED.values()]:
        sys.exit("--out-dir must not be a folder of shipped CSVs.")
    for bot in options.bots or []:
        if not (paths.DEFAULT_RESULTS_DIR / bot / "Kart.onnx").exists():
            sys.exit("No model for %s in results/." % bot)
    if not paths.DEFAULT_BUILD.exists():
        sys.exit("The training build is missing: %s" % paths.DEFAULT_BUILD)

    jobs = make_jobs(options)
    todo = [job for job in jobs if not is_done(
        options.out_dir / job[0] / csv_name(job[1], job[0], job[2]),
        episodes_for(options, job[0]))]
    print("%d runs, %d already done; %d games at a time. CSVs go to %s"
          % (len(jobs), len(jobs) - len(todo), options.parallel,
             options.out_dir))

    workers = queue.Queue()
    for slot in range(options.parallel):
        workers.put(FIRST_WORKER + slot)
    failed = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=options.parallel) as pool:
        futures = [pool.submit(run_one, options, job, workers)
                   for job in todo]
        for count, future in enumerate(as_completed(futures), 1):
            job, ok, seconds = future.result()
            if not ok:
                failed.append(job)
            print("[%d/%d] %-6s %-20s %-7s %s (%.0f s, %.0f min so far)"
                  % (count, len(todo), job[0], job[1], job[2],
                     "done" if ok else "FAILED, see logs", seconds,
                     (time.time() - started) / 60.0), flush=True)

    print()
    compare(options, jobs)
    if failed:
        print("\n%d runs failed; their logs are in %s. Run the same "
              "command again to retry only those."
              % (len(failed), options.out_dir / "logs"))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
