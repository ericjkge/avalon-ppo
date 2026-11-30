"""Figures for the method comparison, drawn from whatever results exist so far.

Usage: python -m scripts.figures [--runs results/runs] [--csv results/csv] [--out results/figures]
Writes curves.png, behavior.png, talk.png, crossplay.png and exploit.png (each only if its data exists).
"""

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Fixed order and colour per method, so a method looks the same in every figure.
METHODS = {"ppo": ("PPO", "#257de0"), "reinforce": ("REINFORCE", "#f47230"), "dqn": ("DQN", "#00b894"),
           "sparse": ("PPO, no bonus", "#f2a600"), "notalk": ("PPO, no talk", "#ee7fac")}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def split(label):
    """'s0_ppo' -> ('ppo', 0)"""
    seed, method = label.split("_", 1)
    return method, int(seed[1:])


def read_csv(path):
    if not Path(path).is_file():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def legend(fig, methods):
    handles = [plt.Line2D([], [], color=METHODS[m][1], lw=3, label=METHODS[m][0]) for m in METHODS if m in methods]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.12))


def curves(runs_dir, out, window=40):
    panels = (("selfplay_good_wr", "Good's win rate,\nagent against itself"),
              ("evalA", "Win rate as good\nagainst Hard bots (sanity check)"),
              ("evalB", "Win rate as evil\nagainst Hard bots (sanity check)"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    seen = set()
    for path in sorted(Path(runs_dir).glob("*/log.csv")):
        method, _ = split(path.parent.name.split("_", 1)[1])
        rows = read_csv(path)
        if method not in METHODS or len(rows) < 2:
            continue
        seen.add(method)
        for ax, (col, _) in zip(axes, panels):
            pts = [(num(r["steps"]) / 1e6, num(r[col])) for r in rows if r.get(col) not in ("", None)]
            if len(pts) < 2:
                continue
            x, y = map(np.array, zip(*pts))
            w = window if col == "selfplay_good_wr" else 3
            if len(y) >= w:
                y = np.convolve(y, np.ones(w) / w, mode="valid")
                x = x[w - 1:]
            ax.plot(x, y, color=METHODS[method][1], lw=1.6, alpha=0.85)
    for ax, (_, title) in zip(axes, panels):
        ax.set_title(title)
        ax.set_xlabel("Training decisions (millions)")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Win rate")
    legend(fig, seen)
    fig.text(0.5, -0.17, "One line per training seed, smoothed. DQN was trained for 10M decisions.",
             ha="center", color=MUTED, fontsize=10)
    fig.savefig(out / "curves.png")
    plt.close(fig)


def by_method(rows, key):
    groups = defaultdict(list)
    for r in rows:
        method, _ = split(r["run"])
        if method in METHODS and not np.isnan(num(r[key])):
            groups[method].append(num(r[key]))
    return groups


def bar_panel(ax, groups, title, chance=None, ylim=(0, 1)):
    methods = [m for m in METHODS if m in groups]
    for i, m in enumerate(methods):
        vals = groups[m]
        ax.bar(i, np.mean(vals), width=0.62, color=METHODS[m][1], zorder=2)
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)) * (len(vals) > 1), vals,
                   s=26, color="white", edgecolor=INK, linewidth=1, zorder=3)
        ax.text(i, max(vals) + 0.03 * (ylim[1] - ylim[0]), f"{np.mean(vals):.2f}",
                ha="center", va="bottom", fontsize=10, color=INK)
    if chance is not None:
        ax.axhline(chance, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(len(methods) - 0.55, chance, "chance", va="bottom", ha="right", fontsize=9, color=MUTED)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([METHODS[m][0].replace(", ", ",\n") for m in methods], fontsize=9)
    ax.set_ylim(ylim[0], ylim[1] * 1.1)
    ax.set_yticks(np.arange(0, ylim[1] + 1e-9, 0.2 if ylim[1] >= 1 else 0.25))
    ax.set_title(title, fontsize=11)


def behavior(rows, out):
    panels = (("assassin_acc", "Assassin picks Merlin", 1 / 3),
              ("merlin_readable", "A classifier picks Merlin\nfrom public behavior", 1 / 3),
              ("vote_entropy_merlin_dirty", "Merlin's randomness when voting\non a team with evil (entropy, max 0.69)", None),
              ("reject_merlin_dirty", "Merlin rejects a team with evil", None),
              ("reject_servant_dirty", "Servant rejects a team with evil", None),
              ("evil_fail_q1", "Evil plays Fail on quest 1", None),
              ("reject_evil_clean", "Evil rejects a team without evil", None),
              ("good_win", "Good's win rate, agent against itself", None))
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for ax, (key, title, chance) in zip(axes.flat, panels):
        bar_panel(ax, by_method(rows, key), title, chance, (0, 0.75) if "entropy" in key else (0, 1))
    fig.text(0.5, 0.01, "Bars are the mean over training seeds; dots are single seeds. One agent plays all five seats.",
             ha="center", color=MUTED, fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.5)
    fig.savefig(out / "behavior.png")
    plt.close(fig)


def talk(rows, out):
    rows = [r for r in rows if not np.isnan(num(r["good_win_good_deaf"]))]
    if not rows:
        return
    panels = (("sus_merlin_hits_evil", "Merlin's accusations\nthat name an evil player"),
              ("sus_servant_hits_evil", "Servants' accusations\nthat name an evil player"),
              ("sus_evil_hits_evil", "Evil's accusations\nthat name an evil player"))
    methods = [m for m in METHODS if m in by_method(rows, "good_win")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), gridspec_kw=dict(width_ratios=[1.5, 1, 1, 1]))
    ax = axes[0]
    conditions = (("good_win", "Everyone\nhears talk"), ("good_win_good_deaf", "Good hears\nrandom talk"),
                  ("good_win_evil_deaf", "Evil hears\nrandom talk"))
    for m in methods:
        y = [np.mean(by_method(rows, k)[m]) for k, _ in conditions]
        ax.plot(range(3), y, color=METHODS[m][1], lw=2, marker="o", ms=8, mec="white", mew=2)
        ax.text(2.12, y[-1], METHODS[m][0], color=INK, va="center", fontsize=9)
    ax.set_xticks(range(3))
    ax.set_xticklabels([c for _, c in conditions], fontsize=9)
    ax.set_xlim(-0.3, 3.2)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Good's win rate")
    ax.set_title("Does anyone listen to talk?", fontsize=11)
    for ax, (key, title) in zip(axes[1:], panels):
        bar_panel(ax, by_method(rows, key), title)
    fig.text(0.5, -0.03, "Means over training seeds; dots are single seeds. An accusation picked at random would name "
             "an evil player half the time for a good speaker.", ha="center", color=MUTED, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "talk.png")
    plt.close(fig)


def crossplay(rows, out):
    rows = [r for r in rows if r["talk"] == "True"]
    order = sorted({r["good"] for r in rows}, key=lambda k: (list(METHODS).index(split(k)[0]), split(k)[1]))
    if len(order) < 2:
        return
    cell = {(r["good"], r["evil"]): num(r["good_win"]) for r in rows}
    table = np.array([[cell.get((g, e), np.nan) for e in order] for g in order])
    names = [f"{METHODS[split(k)[0]][0]} #{split(k)[1]}" for k in order]
    n = len(order)
    fig, ax = plt.subplots(figsize=(1.6 + 0.78 * n, 1.2 + 0.62 * n))
    ax.imshow(table, cmap=BLUES, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if not np.isnan(table[i, j]):
                ax.text(j, i, f"{table[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if table[i, j] > 0.55 else INK)
    ax.set_xticks(range(n))
    ax.set_xticklabels(names, rotation=40, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(names)
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Evil team")
    ax.set_ylabel("Good team")
    ax.set_title("Good's win rate in cross-play")
    fig.savefig(out / "crossplay.png")
    plt.close(fig)


def exploit(pattern, out):
    results = [json.load(open(f)) for f in sorted(glob.glob(pattern))]
    if not results:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, side, title in ((axes[0], "evil", "A new evil player trained against the frozen good team"),
                            (axes[1], "good", "A new good team trained against the frozen evil players")):
        groups = defaultdict(list)
        for r in results:
            if r["exploiter_side"] == side:
                groups[split(r["target"].split("_", 1)[1])[0]].append(r["exploiter_win"])
        bar_panel(ax, groups, title)
    axes[0].set_ylabel("New opponent's win rate")
    fig.text(0.5, -0.02, "Higher means the frozen agent is easier to exploit.", ha="center", color=MUTED, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "exploit.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--csv", default="results/csv")
    ap.add_argument("--exploit", default="results/exploit")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    curves(args.runs, out)
    rows = read_csv(Path(args.csv) / "behavior.csv")
    if rows:
        behavior(rows, out)
        talk(rows, out)
    crossplay(read_csv(Path(args.csv) / "crossplay.csv"), out)
    exploit(f"{args.exploit}/*.json", out)
    print(f"Figures in {out}: " + " ".join(sorted(p.name for p in out.glob("*.png"))))


if __name__ == "__main__":
    main()
