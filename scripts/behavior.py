"""Behavior metrics for every finished run, from games where one agent plays all five seats.

Usage: python -m scripts.behavior [--runs results/runs] [--games 1000] [--tags _ppo _dqn] [--workers 2]
Each run's metrics are cached in results/cache, so a rerun only plays the new runs.
Writes results/csv/behavior.csv (one row per run) and prints the main metrics.
"""

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from avalon.analysis import behavior_metrics, find_runs, load_agent, merlin_readability, play_many
from avalon.env import EVIL, GOOD

SHOW = ("good_win", "assassin_acc", "merlin_readable", "reject_merlin_dirty", "reject_servant_dirty",
        "vote_entropy_merlin_dirty", "reject_evil_clean", "evil_fail_q1", "sus_merlin_hits_evil",
        "sus_servant_hits_evil", "sus_evil_hits_evil", "good_win_good_deaf", "good_win_evil_deaf")


def one_run(task):
    label, path, cfg, games, seed, cache = task
    torch.set_num_threads(1)
    agent = load_agent(path, cfg, np.random.default_rng(seed))
    talk = cfg.get("talk", True)
    records = play_many(lambda env: [agent] * 5, games, seed, talk)
    m = dict(run=label, **behavior_metrics(records))
    m["merlin_readable"] = merlin_readability(records)
    # Do listeners use talk? Replace what one side hears with random statements.
    for name, side in (("good_deaf", GOOD), ("evil_deaf", EVIL)):
        m[f"good_win_{name}"] = float("nan")
        if talk:
            deaf = play_many(lambda env: [agent] * 5, games, seed, talk, scramble=(side,))
            m[f"good_win_{name}"] = behavior_metrics(deaf)["good_win"]
    cache.write_text(json.dumps(m))
    return label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--tags", nargs="*")
    ap.add_argument("--seed", type=int, default=555)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", default="results/cache")
    ap.add_argument("--out", default="results/csv")
    args = ap.parse_args()
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    runs = find_runs(args.runs, args.tags)
    files = {k: Path(args.cache) / f"behavior_{k}_{args.games}.json" for k in runs}
    tasks = [(k, p, cfg, args.games, args.seed, files[k]) for k, (p, cfg) in runs.items() if not files[k].exists()]
    with Pool(args.workers) as pool:
        for label in pool.imap_unordered(one_run, tasks):
            print(f"played {label}", flush=True)
    rows = [json.loads(files[k].read_text()) for k in runs]
    if not rows:
        return print("No finished runs.")

    width = max(len(r["run"]) for r in rows) + 2
    print("\n" + f"{'metric':<28}" + "".join(f"{r['run']:>{width}}" for r in rows))
    for k in SHOW:
        print(f"{k:<28}" + "".join(f"{r[k]:>{width}.2f}" for r in rows))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / "behavior.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
