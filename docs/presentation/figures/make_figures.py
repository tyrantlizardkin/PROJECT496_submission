"""Matplotlib figures for the CSC 496 talk (docs/presentation/PROJECT496_talk.pptx).

Run from PROJECT496/python: .venv\\Scripts\\python ..\\docs\\presentation\\figures\\make_figures.py
Reads python/results and the evaluation CSVs, writes one PNG per figure at the size it has on
the slide, and saves the numbers the slides quote to stats.json. With KART496_EVAL and
KART496_FIGURES set (reproduce.bat evals full), only the figures drawn from evaluation CSVs
are redrawn, from the rerun, into that folder.
"""
import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

HERE = Path(__file__).resolve().parent
PY = HERE.parents[2] / "python"
sys.path.insert(0, str(PY))
from kart496.plots import load_scalar  # noqa: E402

RESULTS = PY / "results"
EVAL = PY / "eval" / "night_1208"
STATS = {}

# A rerun of the evaluation (see the note at the top) replaces the shipped CSVs
RERUN = os.environ.get("KART496_EVAL")
OUT_DIR = Path(os.environ.get("KART496_FIGURES") or HERE)
if RERUN:
    EVAL = Path(RERUN)

# Palette: the deck's theme. Naive teal is a slightly more saturated step of the deck's
# accent1 so it passes the colorblind and chroma checks next to the PBRS orange.
NAIVE, PBRS, RED = "#00917F", "#E2582B", "#C8102E"
INK, INK2, GRAY, GRID, LIGHT = "#141518", "#2B2E35", "#8A8F98", "#E3E4E0", "#F1F2EF"

plt.rcParams.update({
    "font.family": "Calibri", "font.size": 13,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "axes.labelsize": 13, "axes.labelcolor": INK2, "axes.edgecolor": GRAY, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.75,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "xtick.color": INK2, "ytick.color": INK2,
    "legend.fontsize": 12, "legend.frameon": False,
    "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "mathtext.fontset": "dejavusans",
    "savefig.dpi": 250, "savefig.facecolor": "white",
})


def tint(color, amount):
    """Blends a hex color toward white by amount (0 = unchanged, 1 = white)."""
    h = color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return "#%02X%02X%02X" % tuple(round(c + (255 - c) * amount) for c in rgb)


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / name)
    plt.close(fig)
    print("wrote", name)


# ---- Data ----------------------------------------------------------------------------------
def on_grid(steps, values, grid, smooth):
    y = np.interp(grid, steps, values, left=np.nan, right=np.nan)
    if smooth > 1:
        y = pd.Series(y).rolling(smooth, center=True, min_periods=1).mean().to_numpy()
    return y


def run_series(run, tag, grid, smooth=5):
    steps, values = load_scalar(RESULTS / run, tag)
    if len(steps) == 0:
        raise SystemExit("missing %s in %s" % (tag, run))
    return on_grid(steps, values, grid, smooth)


def run_speed(run, grid, smooth=5):
    """Mean speed per summary window: distance driven / episode seconds."""
    s1, dist = load_scalar(RESULTS / run, "Kart/Distance")
    s2, secs = load_scalar(RESULTS / run, "Kart/EpisodeSeconds")
    common = np.intersect1d(s1, s2)
    d = dict(zip(s1, dist))
    t = dict(zip(s2, secs))
    return on_grid(common, np.array([d[s] / max(t[s], 1e-6) for s in common]), grid, smooth)


def seed_stack(prefix, fn, seeds=(1, 2, 3)):
    return np.vstack([fn("%s_s%d" % (prefix, s)) for s in seeds])


def load_eval():
    frames = []
    for path in sorted([*EVAL.glob("solo/*.csv"), *EVAL.glob("rivals/*.csv")]):
        d = pd.read_csv(path)
        d["set"] = "rivals" if "stage4a" in path.name else "solo"
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    return d[d.controller == "Learning"].copy()


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def fisher_two_sided(a, b, c, d):
    """Fisher's exact test on [[a, b], [c, d]], two-sided."""
    n1, n2, m1, n = a + b, c + d, a + c, a + b + c + d

    def p(x):
        return math.comb(n1, x) * math.comb(n2, m1 - x) / math.comb(n, m1)

    p0 = p(a)
    lo, hi = max(0, m1 - n2), min(n1, m1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= p0 * (1 + 1e-7)))


# ---- Shared pieces ---------------------------------------------------------------------------
STAGES = [(0.0, 0.4, "Stage 0"), (0.4, 1.0, "Stage 1"), (1.0, 2.0, "Stage 2: cliffs, jump"), (2.0, 4.0, "Stage 3: items")]


def shade_stages(ax, labels=True):
    for i, (a, b, name) in enumerate(STAGES):
        if i % 2 == 1:
            ax.axvspan(a, b, color=LIGHT, lw=0, zorder=0)
        if labels:
            ax.text((a + b) / 2, 1.01, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=11, color=GRAY)
    ax.axvline(1.0, color=RED, lw=1.1, ls=(0, (4, 3)), zorder=1)


def end_label(ax, x, y, text, color):
    """Names a line at its right end: a short key line in the series color, text in ink."""
    ax.plot([x + 0.04, x + 0.16], [y, y], color=color, lw=2.6, clip_on=False, solid_capstyle="butt")
    ax.text(x + 0.21, y, text, color=INK2, va="center", ha="left", fontsize=12, fontweight="bold", clip_on=False)


# ---- Slide 6: lap completion during training (replaces the native chart) --------------------------
def fig_collapse():
    grid = np.arange(10_000, 4_000_001, 10_000)
    x = grid / 1e6
    fig, ax = plt.subplots(figsize=(7.1, 4.4), layout="constrained")
    shade_stages(ax)
    finals = {}
    for mode, color, name in (("naive", NAIVE, "Naive"), ("pbrs", PBRS, "PBRS")):
        ys = seed_stack("tracks_" + mode, lambda r: run_series(r, "Kart/LapCompletion", grid) * 100)
        for y in ys:
            ax.plot(x, y, color=color, lw=0.9, alpha=0.35)
        mean = np.nanmean(ys, axis=0)
        ax.plot(x, mean, color=color, lw=2.4)
        end_label(ax, 4.0, mean[-1] if mean[-1] > 5 else 4, name, color)
        finals[mode] = mean
    ax.set_xlim(0, 4)
    ax.set_ylim(-2, 103)
    ax.set_xlabel("Training steps (millions of decisions)")
    ax.set_ylabel("Laps completed (%)")
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.text(0.97, 0.45, "Bold: mean of 3 seeds\nThin: each seed", transform=ax.transAxes, fontsize=11, color=GRAY, ha="right")
    k = np.searchsorted(grid, 1_000_000)
    STATS["collapse"] = {"pbrs_at_1M": round(float(np.nanmax(finals["pbrs"][k - 10:k + 1])), 1),
                         "pbrs_after_2M": round(float(np.nanmean(finals["pbrs"][grid > 2e6])), 2),
                         "naive_after_2M": round(float(np.nanmean(finals["naive"][grid > 2e6])), 1)}
    save(fig, "fig_collapse.png")


# ---- New slide: anatomy of the collapse (2 x 2 training diagnostics) --------------------------------
def fig_diagnostics():
    grid = np.arange(10_000, 4_000_001, 10_000)
    x = grid / 1e6
    panels = [
        ("(a) Mean speed (m/s)", lambda r: run_speed(r, grid), None),
        ("(b) Episodes ending in a fall (%)", lambda r: run_series(r, "Kart/Fell", grid) * 100, None),
        ("(c) Episode length (s)", lambda r: run_series(r, "Kart/EpisodeSeconds", grid), (120, "120 s time limit")),
        ("(d) Policy entropy (nats)", lambda r: run_series(r, "Policy/Entropy", grid),
         (math.log(5) + math.log(3) + 3 * math.log(2), "uniformly random policy")),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.1, 4.75), sharex=True, layout="constrained")
    late = {}
    for ax, (title, fn, ref) in zip(axes.flat, panels):
        shade_stages(ax, labels=False)
        for mode, color in (("naive", NAIVE), ("pbrs", PBRS)):
            ys = seed_stack("tracks_" + mode, fn)
            mean = np.nanmean(ys, axis=0)
            ax.fill_between(x, np.nanmin(ys, axis=0), np.nanmax(ys, axis=0), color=color, alpha=0.18, lw=0)
            ax.plot(x, mean, color=color, lw=2)
            late[(title[:3], mode)] = float(np.nanmean(mean[grid > 2e6]))
        if ref:
            ax.axhline(ref[0], color=INK2, lw=1, ls=(0, (2, 2)))
            ax.text(3.97, ref[0], ref[1], ha="right", va="bottom", fontsize=11, color=INK2)
        ax.set_title(title, fontsize=13)
        ax.set_xlim(0, 4)
    axes[1, 0].set_xlabel("Training steps (millions of decisions)")
    axes[1, 1].set_xlabel("Training steps (millions of decisions)")
    axes[0, 1].set_ylim(top=max(5.0, axes[0, 1].get_ylim()[1]) * 1.02)
    handles = [Line2D([], [], color=NAIVE, lw=2.4, label="Naive"), Line2D([], [], color=PBRS, lw=2.4, label="PBRS"),
               Patch(color=tint(GRAY, 0.6), label="range over 3 seeds"),
               Line2D([], [], color=RED, lw=1.1, ls=(0, (4, 3)), label="cliffs and jump switch on (1M)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=4)
    STATS["diagnostics_after_2M"] = {"%s %s" % k: round(v, 2) for k, v in late.items()}
    save(fig, "fig_diagnostics.png")


# ---- New slide: the discount horizon ------------------------------------------------------------------
def fig_horizon():
    secs = np.linspace(0, 60, 601)
    fig, ax = plt.subplots(figsize=(7.3, 4.7), layout="constrained")
    shades = {0.99: INK, 0.995: "#6B707A", 0.998: "#AEB2B9"}
    lap = 32.0
    ax.axvline(lap, color=PBRS, lw=1.2, ls=(0, (4, 3)))
    ax.text(lap + 0.6, 0.98, "next lap bonus\n(one lap ≈ 32 s)", color=INK2, fontsize=11, va="top")
    ax.axvline(2.0, color=RED, lw=1.2, ls=(0, (4, 3)))
    ax.text(3.0, 0.13, "a fall 2 s ahead\nweighs %.2f (dot)" % 0.99 ** 20, color=INK2, fontsize=11, va="top")
    for g, color in shades.items():
        w = g ** (secs * 10)
        ax.plot(secs, w, color=color, lw=2.2)
        at_lap = g ** (lap * 10)
        ax.plot([lap], [at_lap], "o", ms=7, color=color, mec="white", mew=1.2, zorder=4)
        ax.text(lap + 0.8, at_lap + 0.035, "%.2f" % at_lap, fontsize=12, va="bottom", color=INK2, fontweight="bold")
        horizon = 1 / (1 - g) / 10
        ax.text(60.5, {0.99: 0.0, 0.995: 0.075, 0.998: g ** 600}[g], "γ = %s  (horizon %d s)" % (g, round(horizon)), fontsize=12, va="center",
                color=INK2, clip_on=False)
    near = 0.99 ** 20
    ax.plot([2.0], [near], "o", ms=7, color=INK, mec="white", mew=1.2, zorder=4)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Seconds ahead of the decision (10 decisions per second)")
    ax.set_ylabel("Weight of a reward, γᵏ")
    STATS["horizon"] = {str(g): {"horizon_s": round(1 / (1 - g) / 10), "weight_lap": round(g ** 320, 3),
                                 "weight_fall_2s": round(g ** 20, 3)} for g in shades}
    save(fig, "fig_horizon.png")


# ---- Slide 9: races finished alone per seed, with 95% CIs (replaces the native chart) ----------------
def fig_solo_final(ev):
    solo = ev[ev.set == "solo"]
    fig, ax = plt.subplots(figsize=(7.3, 4.45), layout="constrained")
    width = 0.36
    for j, (mode, color, name) in enumerate((("naive", NAIVE, "Naive"), ("pbrs", PBRS, "PBRS"))):
        for i, seed in enumerate((1, 2, 3)):
            sub = solo[solo.policy == "final_%s_s%d" % (mode, seed)]
            k, n = int((sub.end == "finished").sum()), len(sub)
            lo, hi = wilson(k, n)
            xpos = i + (j - 0.5) * width
            ax.bar(xpos, 100 * k / n, width * 0.92, color=color, label=name if i == 0 else None, zorder=2)
            ax.errorbar(xpos, 100 * k / n, yerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]], fmt="none",
                        ecolor=INK2, elinewidth=1.2, capsize=4, zorder=3)
            ax.text(xpos, 100 * hi + 1.5, "%d%%" % round(100 * k / n), ha="center", va="bottom", fontsize=12, color=INK2)
    ax.set_xticks(range(3), ["Seed 1", "Seed 2", "Seed 3"])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Races finished (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Races finished alone, 50 per bot (whiskers: 95% Wilson interval)", fontsize=13)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    save(fig, "fig_solo_final.png")


# ---- New slide: per-circuit evaluation ------------------------------------------------------------------
TRACKS = ["circuit", "delta", "esses", "hook", "kidney"]


def fig_per_circuit(ev):
    solo = ev[ev.set == "solo"]
    rows = [("final_naive_s%d" % s, "Naive, seed %d" % s) for s in (1, 2, 3)] \
        + [("final_pbrs_s%d" % s, "PBRS, seed %d" % s) for s in (1, 2, 3)] \
        + [("gamma_pbrs_g998_s%d" % s, "PBRS γ 0.998, seed %d" % s) for s in (1, 2)] \
        + [("rivals_naive_s1", "Naive, rival-trained"), ("rivals_pbrs_s1", "PBRS, rival-trained")]
    mat = np.zeros((len(rows), len(TRACKS) + 1))
    counts = {}
    for i, (pol, _) in enumerate(rows):
        sub = solo[solo.policy == pol]
        for j, t in enumerate(TRACKS):
            st = sub[sub.eval_track == t]
            mat[i, j] = (st.end == "finished").mean()
            counts[(i, j)] = (int((st.end == "finished").sum()), len(st))
        mat[i, -1] = (sub.end == "finished").mean()
        counts[(i, len(TRACKS))] = (int((sub.end == "finished").sum()), len(sub))

    fig = plt.figure(figsize=(12.1, 4.7), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.12, 1])
    ax = left.subplots()
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("slate", [LIGHT, "#34495E"])
    shown = mat.copy()
    ax.imshow(shown, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (i, j), (k, n) in counts.items():
        v = k / n
        ax.text(j, i, "%d%%" % round(100 * v), ha="center", va="center", fontsize=11,
                color="white" if v > 0.55 else INK2, fontweight="bold" if j == len(TRACKS) else "normal")
    ax.set_xticks(range(len(TRACKS) + 1), [t.upper() if t == "hook" else t.capitalize() for t in TRACKS] + ["All"])
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for y in (2.5, 5.5, 7.5):
        ax.axhline(y, color="white", lw=4)
    ax.axvline(len(TRACKS) - 0.5, color="white", lw=4)
    ax.set_title("Races finished alone, by circuit (10 races per cell)", fontsize=13, pad=26)

    bx = right.subplots()
    finals = solo[solo.policy.str.startswith("final_") & (solo.end == "finished")]
    med = {}
    for j, (mode, color) in enumerate((("naive", NAIVE), ("pbrs", PBRS))):
        data = finals[finals.policy.str.contains("_%s_" % mode)]
        vals = [data[data.eval_track == t].best_lap.to_numpy() for t in TRACKS]
        pos = np.arange(len(TRACKS)) + (j - 0.5) * 0.36
        bp = bx.boxplot(vals, positions=pos, widths=0.3, patch_artist=True, showfliers=True,
                        medianprops=dict(color=INK, lw=1.8), whiskerprops=dict(color=color, lw=1.2),
                        capprops=dict(color=color, lw=1.2), flierprops=dict(marker="o", ms=3, mfc=color, mec=color),
                        boxprops=dict(facecolor=tint(color, 0.7), edgecolor=color, lw=1.2))
        med[mode] = [float(np.median(v)) for v in vals]
    bx.set_xticks(range(len(TRACKS)), [t.upper() if t == "hook" else t.capitalize() for t in TRACKS])
    bx.set_ylabel("Best lap (s)")
    bx.grid(axis="x", visible=False)
    bx.set_title("Best lap of each finished race, 3 seeds pooled", fontsize=13)
    bx.legend(handles=[Patch(facecolor=tint(NAIVE, 0.7), edgecolor=NAIVE, label="Naive"),
                       Patch(facecolor=tint(PBRS, 0.7), edgecolor=PBRS, label="PBRS")],
              loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    save(fig, "fig_per_circuit.png")

    fin = {m: int(((solo.policy.str.startswith("final_%s" % m)) & (solo.end == "finished")).sum()) for m in ("naive", "pbrs")}
    tot = {m: int(solo.policy.str.startswith("final_%s" % m).sum()) for m in ("naive", "pbrs")}
    p = fisher_two_sided(fin["naive"], tot["naive"] - fin["naive"], fin["pbrs"], tot["pbrs"] - fin["pbrs"])
    STATS["solo_pooled"] = {m: {"finished": fin[m], "n": tot[m], "wilson95": [round(100 * v, 1) for v in wilson(fin[m], tot[m])]}
                            for m in fin}
    STATS["solo_pooled"]["fisher_p"] = p
    STATS["median_best_lap"] = {m: dict(zip(TRACKS, [round(v, 1) for v in med[m]])) for m in med}


# ---- Slide 10: passes per race, every race shown (replaces the native chart) ---------------------------
RIVAL_ROWS = [("final_naive_s1", "Naive, solo-trained", NAIVE, 0.5), ("rivals_naive_s1", "Naive, rival-trained", NAIVE, 0.0),
              ("final_pbrs_s1", "PBRS, solo-trained", PBRS, 0.5), ("rivals_pbrs_s1", "PBRS, rival-trained", PBRS, 0.0)]


def fig_passes(ev):
    riv = ev[ev.set == "rivals"]
    rng = np.random.default_rng(496)
    fig, ax = plt.subplots(figsize=(5.4, 4.1), layout="constrained")
    for i, (pol, label, color, t) in enumerate(RIVAL_ROWS):
        v = riv[riv.policy == pol].overtakes.to_numpy()
        ax.scatter(v, i + rng.uniform(-0.2, 0.2, len(v)), s=26, color=tint(color, t), edgecolor="white", linewidth=0.6, zorder=3)
        m = v.mean()
        ax.plot([m, m], [i - 0.32, i + 0.32], color=INK, lw=2.4, zorder=4, solid_capstyle="butt")
        ax.text(m + 1.2, i - 0.3, "mean %.1f" % m, fontsize=11, color=INK2, va="center", fontweight="bold")
    ax.set_yticks(range(len(RIVAL_ROWS)), [r[1] for r in RIVAL_ROWS])
    ax.set_ylim(len(RIVAL_ROWS) - 0.5, -0.6)
    ax.set_xlim(left=-1)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Passes per race (30 races each; dots = races)")
    save(fig, "fig_passes.png")


# ---- Slide 11: wins with 95% CIs (replaces the native chart) ------------------------------------------
def fig_wins(ev):
    riv = ev[ev.set == "rivals"]
    fig, ax = plt.subplots(figsize=(6.6, 4.6), layout="constrained")
    pos = [0, 1, 2.5, 3.5]
    for p, (pol, label, color, t) in zip(pos, RIVAL_ROWS):
        sub = riv[riv.policy == pol]
        k, n = int((sub.place == 1).sum()), len(sub)
        lo, hi = wilson(k, n)
        ax.bar(p, k, 0.8, color=tint(color, t), edgecolor=color, lw=1.2, zorder=2)
        ax.errorbar(p, k, yerr=[[k - n * lo], [n * hi - k]], fmt="none", ecolor=INK2, elinewidth=1.2, capsize=4, zorder=3)
        ax.text(p, n * hi + 0.6, str(k), ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK2)
    ax.set_xticks(pos, ["solo-\ntrained", "rival-\ntrained"] * 2)
    for xc, name in ((0.5, "Naive"), (3.0, "PBRS")):
        ax.text(xc, -0.16, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=13, fontweight="bold", color=INK)
    ax.set_ylim(0, 33)
    ax.set_ylabel("Wins out of 30")
    ax.grid(axis="x", visible=False)
    ax.set_title("Wins against three scripted rivals (whiskers: 95% Wilson interval)", fontsize=13)
    save(fig, "fig_wins.png")


# ---- New slide: the exploit appears during rival training --------------------------------------------------
TERMS_POS = [("Lap", "Lap bonus", "#2B2E35"), ("Progress", "Progress per metre", "#6B707A"),
             ("Item", "Item pickups", "#AEB2B9"), ("Place", "Finishing place", "#D5D8DC"), ("Overtake", "Overtake bonus", RED)]
TERMS_NEG = [("Time", "Time", "#AEB2B9"), ("Wall", "Wall contact", "#6B707A"), ("Elimination", "Falls", "#2B2E35")]


def fig_exploit(seeds=(1,), out="fig_exploit.png", term_key="exploit"):
    grid = np.arange(20_000, 2_500_001, 10_000)
    fig = plt.figure(figsize=(12.1, 4.55), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.25, 1])
    ax = left.subplots()
    for mode, color, name in (("naive", NAIVE, "Naive"), ("pbrs", PBRS, "PBRS")):
        ys = seed_stack("rivals_" + mode, lambda r: run_series(r, "Kart/Overtakes", grid, smooth=9), seeds)
        y = np.nanmean(ys, axis=0)
        if len(seeds) > 1:
            ax.fill_between(grid / 1e6, np.nanmin(ys, axis=0), np.nanmax(ys, axis=0), color=color, alpha=0.18, lw=0)
        ax.plot(grid / 1e6, y, color=color, lw=2.2)
        ax.text(2.52, y[-1], name, color=INK2, fontsize=12, fontweight="bold", va="center")
        ax.plot([2.47, 2.505], [y[-1], y[-1]], color=color, lw=2.6, clip_on=False)
    ax.set_xlim(0, 2.5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Rival-training steps (millions of decisions)")
    ax.set_ylabel("Passes per race")
    ax.set_title("(a) Passes per race while training against rivals (%s)" % (
        "seed 1" if len(seeds) == 1 else "mean and range of %d seeds" % len(seeds)), fontsize=13)

    bx = right.subplots()
    early, late = {}, {}
    for key, *_ in TERMS_POS + TERMS_NEG:
        e_l, l_l = [], []
        for seed in seeds:
            steps, vals = load_scalar(RESULTS / ("rivals_naive_s%d" % seed), "Reward/" + key)
            e_l.append(float(np.mean(vals[steps <= 250_000])))
            l_l.append(float(np.mean(vals[steps > 2_000_000])))
        early[key], late[key] = float(np.mean(e_l)), float(np.mean(l_l))
    for xpos, comp in ((0, early), (1, late)):
        bottom = 0.0
        for key, label, color in TERMS_POS:
            v = comp[key]
            bx.bar(xpos, v, 0.55, bottom=bottom, color=color, edgecolor="white", lw=1.5,
                   label=label if xpos == 0 else None, zorder=2)
            if v > 1.2:
                bx.text(xpos, bottom + v / 2, "%.1f" % v, ha="center", va="center", fontsize=11,
                        color="white" if color in ("#2B2E35", "#6B707A", RED) else INK2)
            bottom += v
        cost = sum(comp[key] for key, *_ in TERMS_NEG)
        bx.bar(xpos, cost, 0.55, bottom=0, color="white", edgecolor=GRAY, hatch="////", lw=1.0,
               label="Time, walls, falls" if xpos == 0 else None, zorder=2)
        total = sum(comp.values())
        bx.text(xpos, bottom + 0.5, "net %.1f" % total, ha="center", va="bottom", fontsize=12, fontweight="bold", color=INK2)
    bx.axhline(0, color=INK2, lw=0.8)
    bx.set_xticks([0, 1], ["first 0.25M steps", "last 0.5M steps"])
    bx.set_ylabel("Reward per race")
    bx.set_ylim(top=max(sum(v for k, v in late.items() if v > 0) + 3, 10))
    bx.grid(axis="x", visible=False)
    bx.set_title("(b) Naive's reward per race, by term" + ("" if len(seeds) == 1 else " (%d-seed mean)" % len(seeds)), fontsize=13)
    bx.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=11)
    gain = sum(late.values()) - sum(early.values())
    STATS[term_key] = {"early": {k: round(v, 2) for k, v in early.items()}, "late": {k: round(v, 2) for k, v in late.items()},
                        "net_early": round(sum(early.values()), 2), "net_late": round(sum(late.values()), 2),
                        "gain": round(gain, 2), "overtake_gain": round(late["Overtake"] - early["Overtake"], 2),
                        "overtake_share": round((late["Overtake"] - early["Overtake"]) / gain, 3)}
    save(fig, out)


# ---- New slide: observation and action spaces --------------------------------------------------------------
def fig_spaces():
    fig = plt.figure(figsize=(12.1, 2.95))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12.1)
    ax.set_ylim(0, 2.95)
    ax.axis("off")
    segs = [("Self state", 23, "speed, slip, yaw, boost, item,\nheading, 3 checkpoints, place", 1),
            ("Under car", 7, None, 2), ("Forward rays", 91, "13 rays × (hit, distance, 5 tags:\nwall, car, item, charge pad, ramp)", 1),
            ("Ground probes", 84, "3 lanes × 4 distances × 7 values;\nno ground ahead = a drop", 1),
            ("Rivals", 15, "3 nearest: relative\nposition and velocity", 2), ("Item", 3, None, 3)]
    x0, x1, y0, h = 0.05, 10.9, 1.55, 0.42
    scale = (x1 - x0) / 223
    ax.text(x0, 2.82, "Observation: 223 numbers, fixed for every stage (absent features are 0)", fontsize=14,
            fontweight="bold", color=INK, va="top")
    x = x0
    for i, (name, size, desc, row) in enumerate(segs):
        w = size * scale
        ax.add_patch(Rectangle((x, y0), w - 0.02, h, color=INK2 if i % 2 == 0 else GRAY, lw=0))
        cx = x + w / 2
        label = "%s · %d" % (name, size)
        if row == 1:
            ax.text(cx, y0 + h / 2, label, ha="center", va="center", fontsize=12, color="white", fontweight="bold")
        elif row == 2:
            ax.plot([cx, cx], [y0 + h, y0 + h + 0.16], color=GRAY, lw=1)
            ax.text(cx, y0 + h + 0.18, label, ha="center", va="bottom", fontsize=12, color=INK2, fontweight="bold")
        else:
            ax.text(x + w + 0.08, y0 + h / 2, label, ha="left", va="center", fontsize=12, color=INK2, fontweight="bold")
        if desc:
            ha = "left" if i == 0 else "center"
            ax.text(x if i == 0 else cx, y0 - 0.08, desc, ha=ha, va="top", fontsize=11, color=INK2, linespacing=1.15)
        x += w
    ax.text(x0, 1.02, "Actions: 5 discrete branches, 5 × 3 × 2 × 2 × 2 = 120 joint actions, one decision every 0.1 s",
            fontsize=14, fontweight="bold", color=INK, va="top")
    branches = [("Steer", 5, "hard left … hard right"), ("Throttle", 3, "brake, coast, accelerate"),
                ("Drift", 2, "off, hold"), ("Boost", 2, "off, hold"), ("Use item", 2, "off, press")]
    bw, gap = 2.1, 0.06
    for i, (name, n, opts) in enumerate(branches):
        bx = x0 + i * (bw + gap)
        ax.add_patch(FancyBboxPatch((bx, 0.02), bw, 0.62, boxstyle="round,pad=0,rounding_size=0.06", fc=LIGHT, ec="none"))
        ax.text(bx + 0.12, 0.46, "%s · %d" % (name, n), fontsize=12, fontweight="bold", color=INK, va="center")
        ax.text(bx + 0.12, 0.2, opts, fontsize=11, color=INK2, va="center", ha="left")
    save(fig, "fig_spaces.png")


# ---- New slide: the reward functions ----------------------------------------------------------------------------
def fig_rewards():
    with plt.rc_context({"mathtext.fontset": "cm"}):
        fig = plt.figure(figsize=(12.1, 4.3))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 12.1)
        ax.set_ylim(0, 4.3)
        ax.axis("off")
        rows = [
            (4.0, "Base (every mode)", INK2,
             r"$r_t^{\mathrm{base}} = 5\,n_t^{\mathrm{lap}} + b_t^{\mathrm{place}} - 2\,\mathbf{1}[\mathrm{fell}]_t - 0.01\,\Delta t - 0.05\,\tau_t^{\mathrm{wall}}$"),
            (3.15, "Naive dense", NAIVE,
             r"$r_t = r_t^{\mathrm{base}} + 0.002\,\Delta d_t + 0.1\,\tau_t^{\mathrm{charge}} + 0.5\,n_t^{\mathrm{item}} + 0.5\,n_t^{\mathrm{pass}}$"),
            (2.3, "PBRS", PBRS,
             r"$r_t = r_t^{\mathrm{base}} + \gamma\,\Phi(s_{t+1}) - \Phi(s_t),\qquad \Phi(s) = 0.002\,d + 0.2\,m + 0.2\,\mathbf{1}[\mathrm{item}] - 0.2\,\mathrm{rank}$"),
            (1.45, "Why PBRS can't be farmed", INK2,
             r"$\sum_{t=0}^{T-1}\gamma^{t}\,\left[\gamma\,\Phi(s_{t+1}) - \Phi(s_t)\right] = \gamma^{T}\,\Phi(s_T) - \Phi(s_0) = -\Phi(s_0)$"),
        ]
        for y, label, color, eq in rows:
            ax.add_patch(Rectangle((0.05, y - 0.27), 0.07, 0.54, color=color, lw=0))
            ax.text(0.25, y, label, fontsize=15, fontweight="bold", color=INK, va="center", family="Calibri")
            ax.text(2.75, y, eq, fontsize=18, color=INK, va="center")
        ax.text(2.75, 1.0, "Φ(terminal) = 0, so over a whole race the shaping only adds a constant that depends on the start:\n"
                "the optimal policy is unchanged (Ng, Harada & Russell, 1999). Looping to re-collect a bonus earns nothing.",
                fontsize=12.5, color=INK2, va="top", family="Calibri", linespacing=1.3)
        ax.text(0.25, 0.28,
                "nˡᵃᵖ laps completed · bᵖˡᵃᶜᵉ = (N − place)/(N − 1) at the finish, rivals only · "
                "Δt = 0.1 s per decision · τ seconds on a wall or the charge pad · Δd metres along the centreline\n"
                "nᵖᵃˢˢ places gained (places lost are never subtracted) · d metres travelled this race · "
                "m boost meter (0–1) · rank 1–4 (rivals only)",
                fontsize=11.5, color=GRAY, va="center", family="Calibri", linespacing=1.35)
        save(fig, "fig_rewards.png")


# ==== Three seeds against rivals, fights and self-play ========================================================
EVAL_F = Path(RERUN) / "fights" if RERUN else PY / "eval" / "fights_1208"


def load_fights():
    frames = [pd.read_csv(path) for path in sorted(EVAL_F.glob("*.csv"))]
    d = pd.concat(frames, ignore_index=True)
    return d[d.controller == "Learning"].copy()


def pooled(df, prefix, seeds=(1, 2, 3)):
    return df[df.policy.isin(["%s_s%d" % (prefix, s) for s in seeds])]


ROWS3 = [("final_naive", "Naive, solo-trained", NAIVE, 0.5), ("rivals_naive", "Naive, rival-trained", NAIVE, 0.0),
         ("final_pbrs", "PBRS, solo-trained", PBRS, 0.5), ("rivals_pbrs", "PBRS, rival-trained", PBRS, 0.0)]


def fig_passes3(ev):
    riv = ev[ev.set == "rivals"]
    rng = np.random.default_rng(496)
    fig, ax = plt.subplots(figsize=(5.4, 4.1), layout="constrained")
    for i, (prefix, label, color, t) in enumerate(ROWS3):
        v = pooled(riv, prefix).overtakes.to_numpy()
        ax.scatter(v, i + rng.uniform(-0.22, 0.22, len(v)), s=16, color=tint(color, t), edgecolor="white", linewidth=0.5, zorder=3)
        m = v.mean()
        ax.plot([m, m], [i - 0.32, i + 0.32], color=INK, lw=2.4, zorder=4, solid_capstyle="butt")
        ax.text(m + 1.2, i - 0.3, "mean %.1f" % m, fontsize=11, color=INK2, va="center", fontweight="bold")
        STATS.setdefault("passes3", {})[prefix] = {"mean": round(float(m), 2), "n": int(len(v))}
    ax.set_yticks(range(len(ROWS3)), [r[1] for r in ROWS3])
    ax.set_ylim(len(ROWS3) - 0.5, -0.6)
    ax.set_xlim(left=-1)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Passes per race (3 seeds \u00d7 30 races; dots = races)")
    save(fig, "fig_passes3.png")


def win_bars(ax, df, groups, title, ylabel="Races won (%)"):
    """Grouped bars of pooled win rate (Wilson 95% whiskers) with each seed as a dot."""
    width = 0.36
    out = {}
    for gi, (prefix_tmpl, glabel) in enumerate(groups):
        for j, (mode, color) in enumerate((("naive", NAIVE), ("pbrs", PBRS))):
            prefix = prefix_tmpl % mode
            sub = pooled(df, prefix)
            k, n = int((sub.place == 1).sum()), len(sub)
            if n == 0:
                continue
            lo, hi = wilson(k, n)
            x = gi + (j - 0.5) * width
            ax.bar(x, 100 * k / n, width * 0.9, color=color, zorder=2, label=("Naive", "PBRS")[j] if gi == 0 else None)
            ax.errorbar(x, 100 * k / n, yerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]], fmt="none", ecolor=INK2,
                        elinewidth=1.2, capsize=4, zorder=3)
            seeds = [100 * (g.place == 1).mean() for _, g in sub.groupby("policy")]
            ax.scatter([x] * len(seeds), seeds, s=22, color="white", edgecolor=INK2, linewidth=1.1, zorder=4)
            ax.text(x, max(100 * hi, max(seeds)) + 2.5, "%d%%" % round(100 * k / n), ha="center", va="bottom", fontsize=12,
                    color=INK2, fontweight="bold")
            out[prefix] = {"wins": k, "n": n, "rate": round(100 * k / n, 1), "seeds": [round(v, 1) for v in seeds]}
    ax.set_xticks(range(len(groups)), [g[1] for g in groups])
    ax.set_ylim(0, 116)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.set_title(title, fontsize=13)
    return out


def fig_wins3(ev):
    riv = ev[ev.set == "rivals"]
    fig, ax = plt.subplots(figsize=(6.6, 4.6), layout="constrained")
    STATS["wins3"] = win_bars(ax, riv, [("final_%s", "solo-trained"), ("rivals_%s", "after rival training")],
                              "Win rate vs three scripted rivals, 3 seeds \u00d7 30 races")
    handles = [Patch(color=NAIVE, label="Naive"), Patch(color=PBRS, label="PBRS"),
               Line2D([], [], marker="o", ls="none", mfc="white", mec=INK2, label="each seed")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    save(fig, "fig_wins3.png")


def timeline(mode, seed, tag_num, tag_den=None, smooth=9):
    """Rival training (0-2.5M) followed by the fights fine-tune (2.5-5.5M) as one series."""
    xs, ys = [], []
    for run, offset, end in (("rivals_%s_s%d" % (mode, seed), 0.0, 2.5e6), ("fights_%s_s%d" % (mode, seed), 2.5e6, 3.0e6)):
        st, v = load_scalar(RESULTS / run, tag_num)
        if tag_den:
            st2, v2 = load_scalar(RESULTS / run, tag_den)
            d = dict(zip(st2, v2))
            keep = [i for i, x in enumerate(st) if x in d]
            st, v = st[keep], np.array([v[i] / max(d[st[i]], 0.25) for i in keep])
        grid = np.arange(20_000, end + 1, 10_000)
        xs.append((grid + offset) / 1e6)
        ys.append(on_grid(st, v, grid, smooth))
    return np.concatenate(xs), np.concatenate(ys)


def fig_unlearn(fights):
    fig = plt.figure(figsize=(12.1, 4.6), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.2, 1])
    ax = left.subplots()
    ax.axvspan(2.5, 5.5, color=LIGHT, lw=0, zorder=0)
    ax.axvline(2.5, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(1.25, 1.01, "Rivals: +0.5 per place gained", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=11, color=INK2)
    ax.text(4.0, 1.01, "Fights: no pass bonus, +5 per knockout", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=11, color=INK2)
    stats = {}
    for mode, color, name in (("naive", NAIVE, "Naive"), ("pbrs", PBRS, "PBRS")):
        series = [timeline(mode, s, "Kart/Overtakes", "Kart/LapsCompleted") for s in (1, 2, 3)]
        x = series[0][0]
        ys = np.vstack([y for _, y in series])
        ax.fill_between(x, np.nanmin(ys, axis=0), np.nanmax(ys, axis=0), color=color, alpha=0.18, lw=0)
        mean = np.nanmean(ys, axis=0)
        ax.plot(x, mean, color=color, lw=2.2)
        ax.plot([5.6, 5.68], [mean[-1] + (0.45 if mode == "pbrs" else -0.45)] * 2, color=color, lw=3, clip_on=False,
                solid_capstyle="butt")
        ax.text(5.72, mean[-1] + (0.45 if mode == "pbrs" else -0.45), name, color=INK2, fontsize=12, fontweight="bold",
                va="center", clip_on=False)
        stats[mode] = {"end_of_rivals": round(float(np.nanmean(mean[(x > 2.25) & (x <= 2.5)])), 2),
                       "end_of_fights": round(float(np.nanmean(mean[x > 5.25])), 2)}
    ax.set_xlim(0, 5.5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Training steps against rivals (millions of decisions)")
    ax.set_ylabel("Passes per lap")
    ax.set_title("(a) Passes per lap, 3 seeds (mean and range)", fontsize=13, pad=22)
    STATS["unlearn_timeline"] = stats

    bx = right.subplots()
    STATS["fight_wins"] = win_bars(bx, fights, [("final_%s", "solo-\ntrained"), ("rivals_%s", "rival-\ntrained"), ("fights_%s", "fight-\ntrained")],
                                   "(b) Win rate in 4-lap fights, 3 seeds \u00d7 30 races")
    bx.legend(handles=[Patch(color=NAIVE, label="Naive"), Patch(color=PBRS, label="PBRS"),
                       Line2D([], [], marker="o", ls="none", mfc="white", mec=INK2, label="each seed")],
              loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    save(fig, "fig_unlearn.png")


def fig_selfplay():
    grid = np.arange(20_000, 2_000_001, 10_000)
    x = grid / 1e6
    panels = [("(a) Laps completed in training (%)", lambda r: run_series(r, "Kart/LapCompletion", grid, smooth=9) * 100),
              ("(b) Mean speed in training (m/s)", lambda r: run_speed(r, grid, smooth=9)),
              ("(c) Policy entropy (nats)", lambda r: run_series(r, "Policy/Entropy", grid, smooth=9))]
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 3.7), layout="constrained")
    out = {}
    for ax, (title, fn) in zip(axes, panels):
        for mode, color, name in (("naive", NAIVE, "Naive"), ("pbrs", PBRS, "PBRS")):
            y = fn("selfplay_%s_s1" % mode)
            ax.plot(x, y, color=color, lw=2.2, label=name)
            out["%s %s" % (title[:3], mode)] = [round(float(np.nanmean(y[:20])), 2), round(float(np.nanmean(y[-20:])), 2)]
        ax.set_title(title, fontsize=13)
        ax.set_xlim(0, 2)
        ax.set_xlabel("Self-play steps (millions)")
    axes[2].axhline(math.log(5) + math.log(3) + 3 * math.log(2), color=INK2, lw=1, ls=(0, (2, 2)))
    axes[2].text(1.98, math.log(5) + math.log(3) + 3 * math.log(2), "uniformly random", ha="right", va="bottom", fontsize=11, color=INK2)
    fig.legend(handles=[Line2D([], [], color=NAIVE, lw=2.4, label="Naive"), Line2D([], [], color=PBRS, lw=2.4, label="PBRS")],
               loc="outside upper center", ncol=2)
    STATS["selfplay_train"] = out
    save(fig, "fig_selfplay.png")


# ==== Compact versions of the reward and horizon figures, for the final slides ================================
def fig_rewards_merged():
    """Merged 'Three ways to pay a racer' slide: each mode's textbook form, then our game's version."""
    W, H = 12.1, 4.5
    label_x, gen_x, game_x = 0.25, 2.65, 6.45
    rows = [
        (3.62, 0.40, "Sparse (the base)", GRAY, "Honest, but rarely paid.",
         [r"$r_t = R_{\mathrm{goal}}\;\mathbf{1}[\,s_{t+1} = \mathrm{goal}\,]$"], "pay only for reaching the goal",
         [r"$r_t^{\mathrm{base}} = 5\,n_t^{\mathrm{lap}} + b_t^{\mathrm{place}} - 2\,\mathbf{1}[\mathrm{fell}]_t - 0.01\,\Delta t - 0.05\,\tau_t^{\mathrm{wall}}$"],
         "every mode gets this; on its own it never finished a lap in 4M steps"),
        (2.50, 0.40, "Naive bonuses", NAIVE, "Natural, but every bonus\ncan be farmed.",
         [r"$r_t = r_t^{\mathrm{sparse}} + \Sigma_i\, w_i\, b_i(s_t, a_t, s_{t+1})$"], "plus a hand-picked bonus for each useful event",
         [r"$r_t = r_t^{\mathrm{base}} + 0.002\,\Delta d_t + 0.1\,\tau_t^{\mathrm{charge}} + 0.5\,n_t^{\mathrm{item}} + 0.5\,n_t^{\mathrm{pass}}$"], None),
        (1.22, 0.55, "Potential-based (PBRS)", PBRS, "Proven not to change the best\npolicy, so it can't be farmed.",
         [r"$r_t = r_t^{\mathrm{sparse}} + \gamma\,\Phi(s_{t+1}) - \Phi(s_t)$",
          r"$\Sigma_t\, \gamma^t\,[\gamma\,\Phi(s_{t+1}) - \Phi(s_t)] = -\Phi(s_0)$"], "Ng, Harada & Russell (1999): sums to a constant",
         [r"$r_t = r_t^{\mathrm{base}} + \gamma\,\Phi(s_{t+1}) - \Phi(s_t)$",
          r"$\Phi(s) = 0.002\,d + 0.2\,m + 0.2\,\mathbf{1}[\mathrm{item}] - 0.2\,\mathrm{rank}$"], None),
    ]
    with plt.rc_context({"mathtext.fontset": "cm", "axes.grid": False}):
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.axis("off")
        ax.text(gen_x, 4.36, "The textbook form", fontsize=13, fontweight="bold", color=GRAY, va="center")
        ax.text(game_x, 4.36, "Tuned to our game's rewards", fontsize=13, fontweight="bold", color=GRAY, va="center")
        for y in (4.15, 3.06, 1.94, 0.50):
            ax.plot([label_x - 0.2, W - 0.1], [y, y], color=GRID, lw=1)
        for y, half, name, color, note, general, gen_note, game, game_note in rows:
            ax.add_patch(Rectangle((0.05, y - half), 0.07, 2 * half, color=color, lw=0))
            ax.text(label_x, y + 0.14, name, fontsize=15, fontweight="bold", color=INK, va="bottom")
            ax.text(label_x, y + 0.08, note, fontsize=11.5, style="italic", color=INK2, va="top", linespacing=1.2)
            gy = [y + 0.24, y - 0.16] if len(general) == 2 else [y + 0.14]
            for text, ty in zip(general, gy):
                ax.text(gen_x, ty, text, fontsize=15, color=INK, va="center")
            ax.text(gen_x, gy[-1] - 0.32, gen_note, fontsize=11.5, color=GRAY, va="center")
            ax.annotate("", xy=(game_x - 0.12, y), xytext=(game_x - 0.5, y),
                        arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.4, mutation_scale=14))
            my = [y + 0.24, y - 0.16] if len(game) == 2 else [y + (0.14 if game_note else 0)]
            for text, ty in zip(game, my):
                ax.text(game_x, ty, text, fontsize=16, color=INK, va="center")
            if game_note:
                ax.text(game_x, my[-1] - 0.32, game_note, fontsize=11.5, color=GRAY, va="center")
        ax.text(label_x, 0.27,
                "nˡᵃᵖ laps completed · bᵖˡᵃᶜᵉ = (N − place)/(N − 1) at the finish, rivals only · "
                "Δt = 0.1 s per decision · τ seconds on a wall or the charge pad · Δd metres along the centreline\n"
                "nᵖᵃˢˢ places gained (places lost are never subtracted) · d metres travelled this race · "
                "m boost meter (0–1) · rank 1–4 (rivals only)",
                fontsize=11, color=GRAY, va="center", linespacing=1.35)
        save(fig, "fig_rewards2.png")


def fig_horizon_compact():
    """The discount-horizon chart at half-slide size, curve names inside the plot."""
    secs = np.linspace(0, 60, 601)
    with plt.rc_context({"font.size": 11, "axes.labelsize": 11.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5}):
        fig, ax = plt.subplots(figsize=(5.0, 3.2), layout="constrained")
        shades = {0.99: INK, 0.995: "#6B707A", 0.998: "#AEB2B9"}
        lap = 32.0
        ax.axvline(lap, color=PBRS, lw=1.2, ls=(0, (4, 3)))
        ax.text(lap - 0.8, 0.99, "next lap bonus\n(one lap ≈ 32 s)", color=INK2, fontsize=10, va="top", ha="right")
        ax.axvline(2.0, color=RED, lw=1.2, ls=(0, (4, 3)))
        ax.text(3.2, 0.14, "a fall 2 s ahead\nweighs %.2f (dot)" % 0.99 ** 20, color=INK2, fontsize=10, va="top")
        names = {0.99: "γ 0.99: looks ~10 s ahead", 0.995: "γ 0.995: ~20 s", 0.998: "γ 0.998: ~50 s"}
        for g, color in shades.items():
            ax.plot(secs, g ** (secs * 10), color=color, lw=2.0, label=names[g])
            at_lap = g ** (lap * 10)
            ax.plot([lap], [at_lap], "o", ms=6, color=color, mec="white", mew=1.1, zorder=4)
            ax.text(lap + 0.8, at_lap + 0.03, "%.2f" % at_lap, fontsize=10.5, va="bottom", color=INK2, fontweight="bold")
        ax.plot([2.0], [0.99 ** 20], "o", ms=6, color=INK, mec="white", mew=1.1, zorder=4)
        ax.set_xlim(0, 60)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="upper right", fontsize=10, handlelength=1.6, borderaxespad=0.2, labelcolor=INK2)
        ax.set_xlabel("Seconds ahead (10 decisions per second)")
        ax.set_ylabel("Weight of a reward, γᵏ")
        save(fig, "fig_horizon_small.png")


def main():
    ev = load_eval()
    fig_spaces()
    fig_rewards()
    fig_collapse()
    fig_diagnostics()
    fig_horizon()
    fig_solo_final(ev)
    fig_per_circuit(ev)
    fig_passes(ev)
    fig_exploit()
    fig_wins(ev)
    # Three seeds against rivals, fights and self-play
    fig_exploit(seeds=(1, 2, 3), out="fig_exploit3.png", term_key="exploit3")
    fig_selfplay()
    if EVAL_F.exists() and any(EVAL_F.glob("*.csv")):
        fights = load_fights()
        fig_passes3(ev)
        fig_wins3(ev)
        fig_unlearn(fights)
    # Compact versions for the final slides
    fig_rewards_merged()
    fig_horizon_compact()
    (HERE / "stats.json").write_text(json.dumps(STATS, indent=2), encoding="utf-8")
    print(json.dumps(STATS, indent=2))


def rerun():
    """Only the figures drawn from evaluation CSVs, from a rerun, into OUT_DIR."""
    ev = load_eval()
    fig_solo_final(ev)
    fig_per_circuit(ev)
    fig_passes(ev)
    fig_wins(ev)
    fig_passes3(ev)
    fig_wins3(ev)
    fig_unlearn(load_fights())
    (OUT_DIR / "stats_rerun.json").write_text(json.dumps(STATS, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if RERUN:
        rerun()
    else:
        main()
