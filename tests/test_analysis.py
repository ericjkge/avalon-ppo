import numpy as np
import torch

from avalon.analysis import behavior_metrics, merlin_readability, play_logged, play_many
from avalon.bots import Bot
from avalon.env import A_PASS, EVIL, GOOD, AvalonEnv
from avalon.evaluate import PolicyAgent
from avalon.model import ActorCritic
from avalon.pool import OpponentPool
from avalon.ppo import Collector


def test_metrics_on_bot_games_match_known_bot_behavior():
    bot = Bot("medium", np.random.default_rng(0))
    records = play_many(lambda env: [bot] * 5, 300, seed=0)
    m = behavior_metrics(records)
    assert m["games"] == 300
    assert m["reject_merlin_dirty"] > 0.6 and m["reject_merlin_clean"] == 0  # except forced fifth approvals
    assert m["reject_evil_dirty"] == 0
    assert m["sus_evil_hits_evil"] == 0  # evil bots never accuse their partner
    assert abs(m["end_three_fails"] + m["end_assassinated_merlin"] + m["end_assassin_missed"] - 1) < 1e-9
    assert merlin_readability(records) > 0.6  # Medium Merlin does not hide


def test_scrambling_changes_only_what_the_chosen_side_hears():
    env = AvalonEnv(0)
    rng = np.random.default_rng(0)

    class Spy:
        heard = []

        def act(self, env):
            Spy.heard.append((env.side(env.current_player()), [dict(p.talk) for p in env.history]))
            return int(np.flatnonzero(env.legal_mask())[0])  # everyone passes

    rec = play_logged(env, [Spy()] * 5, rng, scramble=(EVIL,))
    assert all(a == A_PASS for p in rec["proposals"] for a in p["talk"].values())
    good = [a for side, talks in Spy.heard if side == GOOD for t in talks for a in t.values()]
    evil = [a for side, talks in Spy.heard if side == EVIL for t in talks for a in t.values()]
    assert set(good) == {A_PASS} and len(set(evil)) > 3


def test_fixed_opponent_games_train_one_side_only():
    torch.manual_seed(0)
    frozen, model = ActorCritic(hidden=16), ActorCritic(hidden=16)
    frozen.greedy = True
    collector = Collector(model, OpponentPool(), "deductive", 4, seed=0, fixed=(frozen, EVIL))
    batch = collector.collect(200)
    role = batch["obs"][:, :4]
    assert (role[:, 2] + role[:, 3] == 1).all()  # every trained decision is an evil seat's
    assert collector.pop_stats()["pool_games"] >= 4
    agent = PolicyAgent(model, "deductive", np.random.default_rng(0))
    agent.act(AvalonEnv(0))
    assert agent.last_entropy > 0
