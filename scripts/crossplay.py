"""Cross-play: every run's good team against every run's evil team.

Usage: python -m scripts.crossplay [--runs results/runs] [--games 400] [--tags _ppo _dqn] [--workers 2]
Runs trained without the talk round only meet each other, since they never saw it.
Each matchup is cached in results/cache, so a rerun only plays the new ones.
Writes results/csv/crossplay.csv with one row per (good run, evil run).
"""

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from avalon.analysis import behavior_metrics, load_agent, find_runs, play_many

KEEP = ("good_win", "assassin_reached", "assassin_acc", "end_three_fails")


def one_cell(task):
    g, e, good, evil, talk, games, seed, cache = task
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    ga, ea = load_agent(*good, rng), load_agent(*evil, rng)
    records = play_many(lambda env: [ea if s in env.evil else ga for s in range(5)], games, seed, talk)
    m = behavior_metrics(records)
    cache.write_text(json.dumps(dict(good=g, evil=e, talk=talk, games=games, **{k: round(m[k], 4) for k in KEEP})))
    return g, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--tags", nargs="*")
    ap.add_argument("--seed", type=int, default=321)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", default="results/cache")
    ap.add_argument("--out", default="results/csv")
    args = ap.parse_args()
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    runs = find_runs(args.runs, args.tags)
    groups = {talk: [k for k, (_, cfg) in runs.items() if cfg.get("talk", True) == talk] for talk in (True, False)}
    files = {(g, e): Path(args.cache) / f"cross_{g}__{e}_{args.games}.json"
             for names in groups.values() for g in names for e in names}
    tasks = [(g, e, runs[g], runs[e], runs[g][1].get("talk", True), args.games, args.seed, f)
             for (g, e), f in files.items() if not f.exists()]
    with Pool(args.workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(one_cell, tasks), 1):
            if n % 20 == 0:
                print(f"played {n} of {len(tasks)} matchups", flush=True)

    rows = []
    for talk, names in groups.items():
        if not names:
            continue
        cells = {pair: json.loads(files[pair].read_text()) for pair in files if pair[0] in names}
        rows += cells.values()
        table = np.array([[cells[g, e]["good_win"] for e in names] for g in names])
        width = max(len(n) for n in names) + 2
        print(f"\nGood win rate, talk={talk}. Rows: good team. Columns: evil team.")
        print(" " * width + "".join(f"{n:>{width}}" for n in names) + f"{'mean':>8}")
        for i, g in enumerate(names):
            print(f"{g:>{width}}" + "".join(f"{v:>{width}.2f}" for v in table[i]) + f"{table[i].mean():>8.2f}")
        print(f"{'mean':>{width}}" + "".join(f"{v:>{width}.2f}" for v in table.mean(0)), flush=True)
    if not rows:
        return print("No finished runs.")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / "crossplay.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
