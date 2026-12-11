"""Figures for the final report (docs/report/report.tex), drawn at NeurIPS text width (5.5 in).

Run from PROJECT496/python with the project venv:
    .venv\\Scripts\\python ..\\docs\\report\\make_report_figures.py

Reuses the data loaders of the talk's figure script (docs/presentation/figures/make_figures.py),
so every number matches the slides, but draws compact panels with 7-8.5 pt text that stays
readable at the size the report prints them. Writes PNGs to docs/report/figures/.

With KART496_EVAL set (reproduce.bat evals full), only the figures drawn from evaluation CSVs
are redrawn, from the rerun, into KART496_FIGURES.
"""
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "presentation" / "figures"))
import make_figures as M  # noqa: E402  (also sets the shared palette and Calibri)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT = Path(os.environ.get("KART496_FIGURES") or HERE / "figures")
OUT.mkdir(parents=True, exist_ok=True)
# The game screenshots: captures\ next to this file in the submission, Captures\ in the project
CAPTURES = HERE / "captures" if (HERE / "captures").exists() else HERE.parents[1] / "Captures"
NAIVE, PBRS, RED, INK, INK2, GRAY, LIGHT = M.NAIVE, M.PBRS, M.RED, M.INK, M.INK2, M.GRAY, M.LIGHT
W = 5.5                                     # NeurIPS text width, inches
UNIFORM = math.log(5 * 3 * 2 * 2 * 2)      # entropy of a uniformly random policy over the 120 joint actions

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "lines.linewidth": 1.5, "axes.titlepad": 4, "savefig.dpi": 300,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})


def save(fig, name, **kwargs):
    fig.savefig(OUT / name, **kwargs)
    plt.close(fig)
    print("wrote", name)


def band(ax, x, ys, color, label=None):
    """Mean of the seeds as a line, their range as a light band."""
    ax.fill_between(x, np.nanmin(ys, axis=0), np.nanmax(ys, axis=0), color=color, alpha=0.18, lw=0)
    ax.plot(x, np.nanmean(ys, axis=0), color=color, lw=1.5, label=label)


# ---- Figure 1: the environment ----------------------------------------------------------------------
def fig_env():
    def overhead(track):
        hits = sorted(p for p in CAPTURES.glob("track_overhead_%s_stage3_*.png" % track) if "paint" not in p.name)
        return plt.imread(hits[-1])

    fig = plt.figure(figsize=(W, 2.75), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.55, 1])
    a, b = top.subplots(1, 2, width_ratios=[1.8, 1.34])
    a.imshow(plt.imread(CAPTURES / "clip_cheat_rivals_naive_s1_f1.png"))
    a.set_title("(a) A learning kart (red) beside a scripted rival (magenta)", loc="left")
    b.imshow(overhead("hook"))
    b.set_title("(b) HOOK at stage 3", loc="left")
    for text, xy, xytext in (("jump gap", (3540, 1690), (2650, 1700)), ("cliff edges", (1560, 2300), (1350, 1850)),
                             ("charge lane", (3150, 2560), (2350, 2250)), ("start line", (1938, 330), (1700, 800))):
        b.annotate(text, xy=xy, xytext=xytext, color="white", fontsize=6.5, ha="center", va="center",
                   arrowprops=dict(arrowstyle="-|>", color="white", lw=0.7, mutation_scale=6))
    axes = bottom.subplots(1, 4)
    for ax, (track, name) in zip(axes, (("circuit", "CIRCUIT"), ("kidney", "KIDNEY"), ("esses", "ESSES"), ("delta", "DELTA"))):
        ax.imshow(overhead(track))
        ax.set_title(name, fontsize=7.5)
    for ax in [a, b, *axes]:
        ax.set_axis_off()
    save(fig, "env.png")


# ---- Figure: the observation and action spaces --------------------------------------------------------
def fig_spaces(out="spaces.png"):
    """What one kart observes (223 values in six sections) and controls (5 branches, 120 joint actions).
    Laid out on a 3840 x 2160 grid (16:9) and saved at that size. Counts follow ObservationLayout and
    ActionLayout (Assets/Scripts/Agent/ObservationLayout.cs)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    BG, TEXT, BODY, MUTED = "#F7F9FC", "#142438", "#34465B", "#56677B"
    BLUE, BLUE_SOFT, LINE, BAND, BAND_ARROW = "#245AC2", "#EAF1FF", "#D9E2ED", "#172E48", "#9CB7DB"
    TEAL, TEAL_SOFT, PILL = "#087F75", "#E5F4F1", "#EEF3F7"
    PX_W, PX_H = 3840, 2160
    fig = plt.figure(figsize=(W, W * PX_H / PX_W), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PX_W)
    ax.set_ylim(PX_H, 0)                       # pixels, measured down from the top
    ax.axis("off")
    px = 72 * W / PX_W                         # one pixel in points (for line widths)

    def text(x, y, s, size, weight="normal", color=BODY, **kw):
        ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, fontfamily="Segoe UI",
                va=kw.pop("va", "baseline"), **kw)

    def box(x, y, w, h, fill, r, edge=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=%g" % r, fc=fill,
                                    ec=edge or "none", lw=2 * px if edge else 0))

    def badge(x, y, w, h, number, fill, color, size):
        box(x, y, w, h, fill, 14)
        text(x + w / 2, y + h / 2, str(number), size, "bold", color, ha="center", va="center_baseline")

    # Heading
    text(130, 109, "REINFORCEMENT LEARNING / INDIVIDUAL KART AGENT", 4.1, "bold", BLUE)
    text(130, 234, "What one kart observes and controls", 10.3, "bold", TEXT)
    ax.plot([128, 3711], [309.5, 309.5], color=LINE, lw=2 * px, solid_capstyle="butt")

    # Observation space: six cards, three to a row
    text(130, 413, "Observation space", 6.6, "bold", TEXT)
    text(3709, 413, "223 input values", 6.5, "bold", BLUE, ha="right")
    text(130, 486, "Same input layout in every stage. Unavailable features are set to 0.", 4.7, color=MUTED)
    sections = [
        ("Kart & race status", 23, ["Motion, drift/boost and track alignment", "Three checkpoint positions (x, z)",
                                    "Race progress and position"]),
        ("Track beneath kart", 7, ["Surface type (4 indicators)", "Proximity to charge lanes, cliffs",
                                   "and jumps (3 values)"]),
        ("Forward sensors", 91, ["13 rays \u00d7 7 values", "Hit, distance, and type: wall, kart, item,",
                                 "charge lane or ramp"]),
        ("Ground ahead", 84, ["3 \u00d7 4 probe grid \u00d7 7 values", "Ground detected, surface and proximity",
                              "No ground detected can warn of a drop"]),
        ("Nearby rivals", 15, ["3 nearest rivals \u00d7 5 values", "Presence, relative position (x, z)",
                               "and velocity (x, z)"]),
        ("Held item", 3, ["Boost, shot or pulse (3 indicators)", "Only the held item\u2019s indicator is 1",
                          "All 0 when empty"]),
    ]
    card_w, card_h = 1154, 346
    for i, (name, size, lines) in enumerate(sections):
        x, y = 127 + (i % 3) * (card_w + 62), 535 + (i // 3) * 380
        box(x, y, card_w, card_h, "white", 24, LINE)
        ax.add_patch(Rectangle((x + 3, y + 35), 8, card_h - 70, fc=BLUE, ec="none"))
        text(x + 52, y + 87, name, 5.9, "bold", TEXT)
        badge(x + card_w - 170, y + 39, 122, 74, size, BLUE_SOFT, BLUE, 5.8)
        for j, line in enumerate(lines):
            text(x + 52, y + 173 + 58.5 * j, line, 4.5)

    # The policy between them
    box(128, 1308, 3583, 127, BAND, 20)
    text(843, 1390, "223-value observation", 5.8, color="white", ha="center")
    text(1920, 1390, "Learned policy", 6.0, "bold", "white", ha="center")
    text(2995, 1390, "5-part action", 5.8, color="white", ha="center")
    for x0, x1 in ((1392, 1602), (2240, 2450)):
        ax.add_patch(FancyArrowPatch((x0, 1371.5), (x1, 1371.5), arrowstyle="->,head_length=0.2,head_width=0.18",
                                     mutation_scale=10, color=BAND_ARROW, lw=4 * px, shrinkA=0, shrinkB=0))

    # Action space: one card per branch, its options as pills; the highlighted ones are one example action
    text(130, 1545, "Actions: choose one option from each control", 6.5, "bold", TEXT)
    text(3706, 1545, "Every 0.1 s (5 physics steps)", 5.1, color=MUTED, ha="right")
    branches = [
        ("Steering", ["Hard\nleft", "Left", "No\nsteering", "Right", "Hard\nright"], [1] * 5, 1),
        ("Throttle", ["Brake", "Coast", "Accelerate"], [1, 1, 1.72], 2),
        ("Drift", ["Off", "Hold"], [1, 1], 1),
        ("Boost", ["Off", "Hold"], [1, 1], 0),
        ("Use item", ["Off", "Press"], [1, 1], 0),
    ]
    gap, base = 47, 122
    per_option = (3584 - gap * 4 - base * 5) / 14
    x = 127
    for name, options, weights, chosen in branches:
        w = base + per_option * len(options)
        box(x, 1591, w, 321, "white", 24, LINE)
        text(x + 39, 1670, name, 5.9, "bold", TEXT)
        badge(x + w - 113, 1622, 76, 64, len(options), TEAL_SOFT, TEAL, 5.2)
        inner = w - 75 - 16 * (len(options) - 1)
        px0 = x + 37
        for j, (option, weight) in enumerate(zip(options, weights)):
            pw = inner * weight / sum(weights)
            on = j == chosen
            box(px0, 1730, pw, 120, TEAL if on else PILL, 14)
            text(px0 + pw / 2, 1790, option, 4.4, "bold" if on else "normal", "white" if on else BODY,
                 ha="center", va="center", linespacing=1.05)
            px0 += pw + 16
        x += w + gap

    text(1920, 2010, "5 \u00d7 3 \u00d7 2 \u00d7 2 \u00d7 2 = 120 possible control combinations", 5.8, "bold", TEXT,
         ha="center")
    box(746, 2058, 26, 26, TEAL, 4)
    text(807, 2083, "Highlighted example: left + accelerate + hold drift + boost off + no item use", 4.4,
         color=MUTED)
    save(fig, out, dpi=PX_W / W * 1.00001, facecolor=BG)   # a hair over, so it rounds to 3840 x 2160


# ---- Figure 2: the development runs, where PBRS quit at the cliffs ----------------------------------
def fig_collapse():
    grid = np.arange(10_000, 4_000_001, 10_000)
    x = grid / 1e6
    panels = [("(a) Laps completed (%)", lambda r: M.run_series(r, "Kart/LapCompletion", grid) * 100),
              ("(b) Episodes ending in a fall (%)", lambda r: M.run_series(r, "Kart/Fell", grid) * 100),
              ("(c) Mean speed (m/s)", lambda r: M.run_speed(r, grid)),
              ("(d) Policy entropy (nats)", lambda r: M.run_series(r, "Policy/Entropy", grid))]
    fig, axes = plt.subplots(2, 2, figsize=(W, 3.3), sharex=True, layout="constrained")
    for ax, (title, fn) in zip(axes.flat, panels):
        M.shade_stages(ax, labels=False)
        for mode, color in (("naive", NAIVE), ("pbrs", PBRS)):
            band(ax, x, M.seed_stack("tracks_" + mode, fn), color)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, 4)
    for a_, b_, name in M.STAGES:   # stage names where panel (b) is empty: along its top edge
        axes[0, 1].text((a_ + b_) / 2, 0.96, name.replace("Stage ", "S"), transform=axes[0, 1].get_xaxis_transform(),
                        ha="center", va="top", fontsize=6.5, color=GRAY)
    axes[0, 1].set_ylim(-3, 110)   # headroom so the stage names clear the fall spike
    axes[1, 1].axhline(UNIFORM, color=INK2, lw=0.8, ls=(0, (2, 2)))
    axes[1, 1].text(3.95, UNIFORM - 0.04, "uniformly random", ha="right", va="top", fontsize=6.5, color=INK2)
    for ax in axes[1]:
        ax.set_xlabel("Training steps (millions of decisions)")
    fig.legend(handles=[Line2D([], [], color=NAIVE, lw=1.8, label="Naive"), Line2D([], [], color=PBRS, lw=1.8, label="PBRS"),
                        Patch(color=M.tint(GRAY, 0.6), label="range of 3 seeds"),
                        Line2D([], [], color=RED, lw=1, ls=(0, (4, 3)), label="cliffs and jump appear (1M)")],
               loc="outside upper center", ncol=4, handlelength=1.6, columnspacing=1.2)
    save(fig, "collapse.png")


# ---- Figure 3: the discount horizon -------------------------------------------------------------------
def fig_horizon():
    secs = np.linspace(0, 60, 601)
    fig, ax = plt.subplots(figsize=(3.4, 2.2), layout="constrained")
    lap = 32.0
    ax.axvline(lap, color=PBRS, lw=1, ls=(0, (4, 3)))
    ax.text(lap - 0.8, 0.99, "next lap bonus\n(one lap ≈ 32 s)", color=INK2, fontsize=6.5, va="top", ha="right")
    ax.axvline(2.0, color=RED, lw=1, ls=(0, (4, 3)))
    ax.text(3.2, 0.15, "a fall 2 s ahead\nweighs %.2f" % 0.99 ** 20, color=INK2, fontsize=6.5, va="top")
    names = {0.99: "γ = 0.99 (~10 s)", 0.995: "γ = 0.995 (~20 s)", 0.998: "γ = 0.998 (~50 s)"}
    for g, color in {0.99: INK, 0.995: "#6B707A", 0.998: "#AEB2B9"}.items():
        ax.plot(secs, g ** (secs * 10), color=color, lw=1.5, label=names[g])
        at_lap = g ** (lap * 10)
        ax.plot([lap], [at_lap], "o", ms=4, color=color, mec="white", mew=0.8, zorder=4)
        ax.text(lap + 0.8, at_lap + 0.03, "%.2f" % at_lap, fontsize=6.5, va="bottom", color=INK2, fontweight="bold")
    ax.plot([2.0], [0.99 ** 20], "o", ms=4, color=INK, mec="white", mew=0.8, zorder=4)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.4, borderaxespad=0.2)
    ax.set_xlabel("Seconds ahead (10 decisions per second)")
    ax.set_ylabel("Discount weight γᵏ")
    save(fig, "horizon.png")


def win_bars(ax, df, groups, seeds=(1, 2, 3)):
    """Pooled win rate per group and mode (Wilson 95% whiskers), each seed as a dot."""
    width = 0.36
    for gi, (prefix_tmpl, _) in enumerate(groups):
        for j, (mode, color) in enumerate((("naive", NAIVE), ("pbrs", PBRS))):
            sub = M.pooled(df, prefix_tmpl % mode, seeds)
            k, n = int((sub.place == 1).sum()), len(sub)
            lo, hi = M.wilson(k, n)
            xpos = gi + (j - 0.5) * width
            ax.bar(xpos, 100 * k / n, width * 0.9, color=color, zorder=2)
            ax.errorbar(xpos, 100 * k / n, yerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]], fmt="none", ecolor=INK2,
                        elinewidth=0.9, capsize=2.5, zorder=3)
            dots = [100 * (g.place == 1).mean() for _, g in sub.groupby("policy")]
            ax.scatter([xpos] * len(dots), dots, s=9, color="white", edgecolor=INK2, linewidth=0.8, zorder=4)
            ax.text(xpos, max(100 * hi, max(dots)) + 2, "%d" % k, ha="center", va="bottom", fontsize=6.5, color=INK2,
                    fontweight="bold")
    ax.set_xticks(range(len(groups)), [g[1] for g in groups])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="x", visible=False)


# ---- Figure 4: against scripted rivals, naive farms the pass bonus --------------------------------
def fig_rivals(ev):
    grid = np.arange(20_000, 2_500_001, 10_000)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.25), width_ratios=[1.25, 1], layout="constrained")
    for mode, color, name in (("naive", NAIVE, "Naive"), ("pbrs", PBRS, "PBRS")):
        band(a, grid / 1e6, M.seed_stack("rivals_" + mode, lambda r: M.run_series(r, "Kart/Overtakes", grid, smooth=9)), color, name)
    a.set_xlim(0, 2.5)
    a.set_ylim(bottom=0)
    a.set_xlabel("Rival-training steps (millions)")
    a.set_ylabel("Passes per race")
    a.set_title("(a) Passes per race in training (3 seeds)", loc="left")
    a.legend(loc="upper left")
    win_bars(b, ev[ev.set == "rivals"], [("final_%s", "solo-trained"), ("rivals_%s", "rival-trained")])
    b.set_ylabel("Races won (%)")
    b.set_title("(b) Wins vs 3 scripted rivals (of 90)", loc="left")
    save(fig, "rivals.png")


# ---- Figure 5: fights remove the farming; PBRS gets worse ---------------------------------------
def fig_fights(fights):
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.25), width_ratios=[1.25, 1], layout="constrained")
    a.axvspan(2.5, 5.5, color=LIGHT, lw=0, zorder=0)
    a.axvline(2.5, color=INK2, lw=0.8, ls=(0, (4, 3)))
    a.text(1.25, 0.97, "rivals: +0.5\nper pass", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=6.5, color=INK2)
    a.text(4.0, 0.97, "fights: no pass bonus,\n+5 per knockout", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=6.5, color=INK2)
    for mode, color, name in (("naive", NAIVE, "Naive"), ("pbrs", PBRS, "PBRS")):
        series = [M.timeline(mode, s, "Kart/Overtakes", "Kart/LapsCompleted") for s in (1, 2, 3)]
        band(a, series[0][0], np.vstack([y for _, y in series]), color, name)
    a.set_xlim(0, 5.5)
    a.set_ylim(bottom=0)
    a.set_xlabel("Steps against rivals (millions)")
    a.set_ylabel("Passes per lap")
    a.set_title("(a) Passes per lap in training (3 seeds)", loc="left")
    a.legend(loc="center right")
    win_bars(b, fights, [("final_%s", "solo-\ntrained"), ("rivals_%s", "rival-\ntrained"), ("fights_%s", "fight-\ntrained")])
    b.set_ylabel("Races won (%)")
    b.set_title("(b) Wins in 4-lap fights (of 90)", loc="left")
    save(fig, "fights.png")


# ---- Figure 6: self-play ------------------------------------------------------------------------------
def fig_selfplay():
    grid = np.arange(20_000, 2_000_001, 10_000)
    x = grid / 1e6
    panels = [("(a) Laps completed (%)", lambda r: M.run_series(r, "Kart/LapCompletion", grid, smooth=9) * 100),
              ("(b) Mean speed (m/s)", lambda r: M.run_speed(r, grid, smooth=9)),
              ("(c) Policy entropy (nats)", lambda r: M.run_series(r, "Policy/Entropy", grid, smooth=9))]
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.95), layout="constrained")
    for ax, (title, fn) in zip(axes, panels):
        for mode, color, name in (("naive", NAIVE, "Naive"), ("pbrs", PBRS, "PBRS")):
            ax.plot(x, fn("selfplay_%s_s1" % mode), color=color, lw=1.5, label=name)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, 2)
        ax.set_xlabel("Self-play steps (millions)")
    axes[2].axhline(UNIFORM, color=INK2, lw=0.8, ls=(0, (2, 2)))
    axes[2].text(1.97, UNIFORM - 0.02, "uniformly random", ha="right", va="top", fontsize=6.5, color=INK2)
    axes[1].legend(loc="center right")   # panel (b) is empty there; in (a) the legend sat on the PBRS line
    save(fig, "selfplay.png")


if __name__ == "__main__" and M.RERUN:
    ev = M.load_eval()
    fig_rivals(ev)
    fig_fights(M.load_fights())
elif __name__ == "__main__":
    fig_env()
    fig_spaces()
    fig_collapse()
    fig_horizon()
    ev = M.load_eval()
    fig_rivals(ev)
    fig_fights(M.load_fights())
    fig_selfplay()
