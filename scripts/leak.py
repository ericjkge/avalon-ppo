"""Where does Merlin leak? Accuracy of the Merlin classifier when it sees only one
kind of public behavior (votes, proposals or talk), per run.

Usage: python -m scripts.leak [--runs results/runs] [--games 3000] [--tags _ppo] [--workers 4]
Writes results/csv/leak.csv and prints the table. Chance is 0.33.
"""

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from avalon.analysis import FEATURES, find_runs, load_agent, merlin_readability, play_many

GROUPS = {
    "votes": ("rej_dirty", "app_dirty", "rej_clean", "app_clean"),
    "proposals": ("prop_dirty", "prop_clean"),
    "talk": ("sus_evil", "sus_good", "res_evil", "res_good", "pass"),
}


def one_run(task):
    label, path, cfg, games, seed, cache = task
    torch.set_num_threads(1)
    agent = load_agent(path, cfg, np.random.default_rng(seed))
    records = play_many(lambda env: [agent] * 5, games, seed, cfg.get("talk", True))
    m = dict(run=label, games=games, all=merlin_readability(records))
    for name, feats in GROUPS.items():
        cols = [FEATURES.index(f) for f in feats]
        m[f"only_{name}"] = merlin_readability(records, cols=cols)
        rest = [i for i in range(len(FEATURES)) if i not in cols]
        m[f"without_{name}"] = merlin_readability(records, cols=rest)
    cache.write_text(json.dumps(m))
    return label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--tags", nargs="*")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="results/cache")
    ap.add_argument("--out", default="results/csv")
    args = ap.parse_args()
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    runs = find_runs(args.runs, args.tags)
    files = {k: Path(args.cache) / f"leak_{k}_{args.games}.json" for k in runs}
    tasks = [(k, p, cfg, args.games, args.seed, files[k]) for k, (p, cfg) in runs.items() if not files[k].exists()]
    with Pool(args.workers) as pool:
        for label in pool.imap_unordered(one_run, tasks):
            print(f"played {label}", flush=True)
    rows = [json.loads(files[k].read_text()) for k in runs]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "leak.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cols = [c for c in rows[0] if c not in ("run", "games")]
    print(f"\n{'run':<14}" + "".join(f"{c:>18}" for c in cols))
    for r in rows:
        print(f"{r['run']:<14}" + "".join(f"{r[c]:>18.2f}" for c in cols))


if __name__ == "__main__":
    main()
