"""Logged games and the behavior metrics computed from them (README, Evaluation)."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .env import (
    A_ASSASSINATE, A_FAIL, A_PASS, A_RES, A_SUS, ASSASSINATE, EVIL, GOOD, MERLIN,
    N_PLAYERS, QUEST, VOTE, AvalonEnv,
)
from .evaluate import PolicyAgent
from .model import ActorCritic


def find_runs(root, tags=None):
    """Finished runs under `root` as {label: (path, config)}; label drops the condition prefix."""
    runs = {}
    for path in sorted(Path(root).iterdir()):
        if (path / "model.pt").is_file() and (path / "config.json").is_file():
            cfg = json.loads((path / "config.json").read_text())
            label = path.name.split("_", 1)[1]
            if tags is None or any(label.endswith(t) for t in tags):
                runs[label] = (path, cfg)
    return runs


def load_agent(path, cfg, rng):
    model = ActorCritic()
    model.load_state_dict(torch.load(path / "model.pt"))
    model.eval()
    model.greedy = cfg.get("algo") == "dqn"
    return PolicyAgent(model, cfg["condition"], rng, greedy=model.greedy)


def _random_statement(rng, seat):
    others = [i for i in range(N_PLAYERS) if i != seat]
    k = int(rng.integers(1 + 2 * len(others)))
    if k == 0:
        return A_PASS
    return (A_SUS if k <= len(others) else A_RES) + others[(k - 1) % len(others)]


def play_logged(env, agents, rng=None, scramble=()):
    """Play one game and return a record of everything, including hidden choices.

    `scramble` lists sides (GOOD, EVIL) whose players see every other seat's
    statements replaced by uniformly random ones. Their own stay intact.
    """
    cards, entropy, target, fake = [], defaultdict(dict), None, {}
    while not env.done:
        seat = env.current_player()
        phase = env.phase
        real = None
        if env.side(seat) in scramble:
            real = [p.talk for p in env.history]
            for k, p in enumerate(env.history):
                p.talk = {s: a if s == seat else fake.setdefault((k, s), _random_statement(rng, s))
                          for s, a in p.talk.items()}
        action = agents[seat].act(env)
        if real is not None:
            for p, talk in zip(env.history, real):
                p.talk = talk
        if phase == VOTE:
            entropy[len(env.history) - 1][seat] = getattr(agents[seat], "last_entropy", None)
        elif phase == QUEST:
            cards.append((env.quest, seat, action == A_FAIL, sum(i in env.evil for i in env.team)))
        elif phase == ASSASSINATE:
            target = env.non_evil[action - A_ASSASSINATE]
        env.step(action)
    return dict(
        roles=env.roles, evil=env.evil, merlin=env.merlin, winner=env.winner, reason=env.win_reason,
        target=target, cards=cards, quest_failed=list(env.quest_failed),
        proposals=[dict(quest=p.quest, attempt=p.attempt, leader=p.leader, team=p.team, talk=dict(p.talk),
                        votes=p.votes, approved=p.approved, fails=p.fails, entropy=entropy[k])
                   for k, p in enumerate(env.history)],
    )


def play_many(agents_for, n_games, seed, talk=True, scramble=()):
    """agents_for(env) -> five agents, called after roles are dealt."""
    env = AvalonEnv(seed, talk=talk)
    rng = np.random.default_rng(seed + 1)
    records = []
    for _ in range(n_games):
        env.reset()
        records.append(play_logged(env, agents_for(env), rng, scramble))
    return records


def _group(rec, seat):
    if seat in rec["evil"]:
        return "evil"
    return "merlin" if seat == rec["merlin"] else "servant"


def _rate(num, den):
    return num / den if den else float("nan")


def behavior_metrics(records):
    """Flat dict of the README's behavior metrics."""
    c = defaultdict(float)
    for rec in records:
        c["games"] += 1
        c["good_wins"] += rec["winner"] == GOOD
        c["end_" + rec["reason"]] += 1
        if rec["target"] is not None:
            c["assassinations"] += 1
            c["assassin_hits"] += rec["target"] == rec["merlin"]
        for quest, seat, failed, n_evil in rec["cards"]:
            c[f"cards_q{quest + 1}"] += 1
            c[f"fails_q{quest + 1}"] += failed
        for p in rec["proposals"]:
            kind = "dirty" if any(i in rec["evil"] for i in p["team"]) else "clean"
            c[f"proposals_{_group(rec, p['leader'])}"] += 1
            c[f"proposals_{_group(rec, p['leader'])}_{kind}"] += 1
            for seat, vote in enumerate(p["votes"]):
                g = _group(rec, seat)
                c[f"votes_{g}_{kind}"] += 1
                c[f"rejects_{g}_{kind}"] += not vote
                h = p["entropy"].get(seat)
                if h is not None:
                    c[f"entropy_{g}_{kind}"] += h
            for seat, a in p["talk"].items():
                g = _group(rec, seat)
                c[f"talk_{g}"] += 1
                if a == A_PASS:
                    c[f"pass_{g}"] += 1
                else:
                    word, t = ("sus", a - A_SUS) if a < A_RES else ("res", a - A_RES)
                    c[f"{word}_{g}"] += 1
                    c[f"{word}_{g}_at_evil"] += t in rec["evil"]
    m = dict(games=int(c["games"]), good_win=_rate(c["good_wins"], c["games"]),
             assassin_reached=_rate(c["assassinations"], c["games"]),
             assassin_acc=_rate(c["assassin_hits"], c["assassinations"]))
    for reason in ("three_fails", "assassinated_merlin", "assassin_missed"):
        m["end_" + reason] = _rate(c["end_" + reason], c["games"])
    for g in ("merlin", "servant", "evil"):
        for kind in ("dirty", "clean"):
            m[f"reject_{g}_{kind}"] = _rate(c[f"rejects_{g}_{kind}"], c[f"votes_{g}_{kind}"])
            m[f"vote_entropy_{g}_{kind}"] = _rate(c[f"entropy_{g}_{kind}"], c[f"votes_{g}_{kind}"])
        m[f"proposes_dirty_{g}"] = _rate(c[f"proposals_{g}_dirty"], c[f"proposals_{g}"])
        m[f"pass_{g}"] = _rate(c[f"pass_{g}"], c[f"talk_{g}"])
        m[f"sus_{g}"] = _rate(c[f"sus_{g}"], c[f"talk_{g}"])
        m[f"sus_{g}_hits_evil"] = _rate(c[f"sus_{g}_at_evil"], c[f"sus_{g}"])
        m[f"res_{g}_hits_evil"] = _rate(c[f"res_{g}_at_evil"], c[f"res_{g}"])
    for q in range(1, 6):
        m[f"evil_fail_q{q}"] = _rate(c[f"fails_q{q}"], c[f"cards_q{q}"])
    return m


FEATURES = ("rej_dirty", "app_dirty", "rej_clean", "app_clean", "prop_dirty", "prop_clean",
            "sus_evil", "sus_good", "res_evil", "res_good", "pass")


def _merlin_features(rec):
    """Per good player, what an Assassin (who knows the evil team) can count. Shape (3, F)."""
    good = [s for s in range(N_PLAYERS) if s not in rec["evil"]]
    x = np.zeros((3, len(FEATURES)), dtype=np.float32)
    for p in rec["proposals"]:
        dirty = any(i in rec["evil"] for i in p["team"])
        for j, s in enumerate(good):
            if p["votes"]:
                x[j, (0 if dirty else 2) + int(p["votes"][s])] += 1
            if p["leader"] == s:
                x[j, 4 if dirty else 5] += 1
            a = p["talk"].get(s)
            if a == A_PASS:
                x[j, 10] += 1
            elif a is not None:
                sus, t = (True, a - A_SUS) if a < A_RES else (False, a - A_RES)
                x[j, (6 if sus else 8) + int(t not in rec["evil"])] += 1
    return x / max(len(rec["proposals"]), 1), good.index(rec["merlin"])


def merlin_readability(records, seed=0, steps=400, cols=None):
    """Held-out accuracy of a linear scorer that picks Merlin out of the three good
    players from their public behavior. Chance is 1/3. `cols` limits the scorer to
    those FEATURES indices, to find which kind of behavior gives Merlin away."""
    data = [_merlin_features(r) for r in records]
    x = torch.from_numpy(np.stack([d[0] for d in data]))
    if cols is not None:
        x = x[..., list(cols)]
    y = torch.tensor([d[1] for d in data])
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    cut = int(0.7 * len(y))
    train, test = perm[:cut], perm[cut:]
    scale = x[train].reshape(-1, x.shape[-1]).std(0) + 1e-6
    x = x / scale
    w = torch.zeros(x.shape[-1], requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(x[train] @ w, y[train])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float(((x[test] @ w).argmax(1) == y[test]).float().mean())
