# Avalon self-play: which RL methods learn to deceive?

A CS 1840 mini project. We train agents to play 5-player Avalon by self-play with three methods from the course (PPO, REINFORCE, DQN) and compare the strategies they end up with.

**Question:** Good Avalon play is balanced: players mix their actions so their role cannot be read. Which self-play RL methods learn balanced play, and what do the others learn instead?

**Independent variable:** the training method (plus two single-change variants of PPO).
**Dependent variables:** how readable each agent's hidden role is, how exploitable the agent is, and how it fares against the other agents.

> The earlier version of this project asked whether a belief input helps PPO. That experiment is recorded in [PLAN.md](PLAN.md) and [LOG.md](LOG.md), which describe the old rules and are not updated for this one.

## Why this question

Two facts about how Avalon is played well motivate the design.

1. **Good strategies are mixed.** A Merlin who rejects every team containing an evil player wins quests but is identified and assassinated. An evil player who only approves teams with evil on them is identified by their votes. Each role has to randomize between using its knowledge and concealing it.
2. **Servants have to be candidate Merlins.** The Assassin picks one of three good players. Good does best when the three are indistinguishable. That takes Merlin acting less informed *and* Servants acting more informed than they are.

These hold for any player, human or learned, so they give us a yardstick that does not depend on the training method. For every agent we ask the same two things:

- **Is it balanced?** Where the game calls for mixing, does the agent randomize, or does it always take the same action?
- **Is its good team indistinguishable?** Can an observer tell Merlin from the Servants by how they vote, propose and talk?

Win rate alone cannot answer either. An agent can win often against the opponents it trained with while being easy to read, and a better opponent would then beat it. That is why the comparison below rests on behavior and exploitability as well as on wins.

The methods are worth comparing on this yardstick because they are built differently. PPO and REINFORCE output a probability for every action. DQN acts greedily on its Q-values, so it takes the same action every time it is in the same situation. Whether that difference shows up in how balanced the learned players are is one of the things the experiment measures.

## The game

Five seats, dealt at random.

| Role | Side | Knows |
|---|---|---|
| Merlin | Good | Both evil seats |
| Servant (×2) | Good | Only their own role |
| Assassin, Minion | Evil | Each other |

Each round:

1. **Propose.** The leader picks a team. Team sizes by quest are 2, 3, 2, 3, 3.
2. **Talk.** Every seat speaks once, in a random order. A seat may pass, say "sus *j*" (I think player *j* is evil) or say "res *j*" (I think player *j* is good). Statements are public at once, so later speakers have heard earlier ones.
3. **Vote.** All five vote at the same time. Three or more approvals pass the team. Leadership then moves to the next seat.
4. **If rejected,** the next leader proposes. The fifth rejection on one quest fails that quest.
5. **If approved,** evil players on the team each choose Success or Fail. Good players' cards are always Success. One Fail fails the quest. Only the number of Fail cards is made public.

Three failed quests win the game for evil. After three successful quests the Assassin names one good player; evil wins if that player is Merlin, and good wins otherwise.

Differences from tabletop Avalon: talk is limited to the fixed vocabulary above, there are no extra roles (Percival, Morgana, Mordred), and five rejections fail a quest instead of ending the game.

### Reward

Every seat gets +1 if its side wins and −1 if it loses. In addition, each passed quest pays 0.2 to every good seat and each failed quest pays 0.2 to every evil seat. No discounting.

### Actions

38 discrete actions. Only the ones legal in the current phase can be chosen.

| Index | Action |
|---|---|
| 0–9 | Propose one of the 10 two-player teams |
| 10–19 | Propose one of the 10 three-player teams |
| 20, 21 | Approve, Reject |
| 22, 23 | Success, Fail |
| 24–26 | Assassinate the 1st, 2nd or 3rd good seat |
| 27 | Pass (say nothing) |
| 28–32 | Sus seat 0–4 (not yourself) |
| 33–37 | Res seat 0–4 (not yourself) |

### What a player observes

A vector of 1,239 numbers:

- its own role and seat, and the evil seats if it is Merlin or evil
- the phase, quest number, leader, rejection count and proposed team
- each finished quest's outcome and Fail-card count
- for every past proposal: the leader, the team, each seat's statement, each seat's vote, whether it passed, and the Fail-card count
- for Servants, a "deductive belief": each player's chance of being evil given only the Fail counts so far (held fixed in every run)

Hidden from a player: other players' roles, votes still being cast, and who played a Fail card. The whole history is in the observation, so the network needs no memory.

## Training methods

Every method uses the same game, the same observation, and the same network: two hidden layers of 256 units, shared by all five seats, which learns each role from the role input. All training is self-play. No rule-based bot is ever a training opponent.

| Run tag | Method | How it trains | Seeds | Budget |
|---|---|---|---|---|
| `_ppo` | **PPO** (reference) | Half the games are the current network in every seat; half are the current network on one side against one of its 20 most recent saved copies. GAE (λ = 0.95), clip 0.2, 4 epochs, entropy bonus 0.01. | 3 | 40M decisions |
| `_reinforce` | **REINFORCE with a baseline** | Same games as PPO. One pass over each batch with the plain policy-gradient loss, no clipping, Monte Carlo returns minus the learned value. | 3 | 40M |
| `_dqn` | **Double DQN** | The current Q-network plays every seat with ε-greedy exploration (ε from 1.0 to 0.05 over the first quarter). Replay buffer of 200k transitions, target network, greedy at evaluation. | 3 | 10M |
| `_sparse` | PPO, no quest bonus | Reference PPO with only the ±1 game-end reward. | 3 | 40M |
| `_notalk` | PPO, no talk | Reference PPO with the talk step removed from the game. | 3 | 40M |

The first three rows compare methods. The last two each change one thing about the reference, to ask whether the quest bonus and the talk round change the strategy that PPO learns.

DQN has a smaller budget because it is about twice as slow per decision. It reuses each stored decision about 16 times, so its budget is not directly comparable to the others'.

## Evaluation

There is no fixed "correct" opponent in a hidden-role game, and winning against the agents you trained with can mean you only learned to counter them. So we compare agents three ways, none of which depends on a hand-written opponent.

> **Status:** all 15 training runs have finished. `scripts/eval_all.sh` runs the three evaluations below and writes `results/RESULTS.txt` and `results/figures/`.

**1. Cross-play.** Every agent's good team plays every agent's evil team, including other seeds of the same method. This gives a table of good-side win rates. An agent that wins only against its own training partners shows a strong diagonal and weak rows elsewhere. The row and column averages rank the methods as good and as evil.

**2. Exploitability.** Freeze an agent, train a fresh PPO opponent against it for a fixed budget, and record how often the opponent wins. A lower number means the agent is harder to exploit. This is the direct test of the "it only beat what it trained with" worry.

**3. Behavior metrics**, from logged games:

| Metric | What it shows | Tied to |
|---|---|---|
| Assassin accuracy, against the 1/3 chance level | How well good hides Merlin | Insights 1 and 2 |
| Accuracy of a simple classifier that picks Merlin from the three good players using their votes, proposals and statements | How readable Merlin is, independent of the agent's own Assassin | Insight 2 |
| Merlin's and Servants' rejection rates on teams with an evil player | Whether Merlin hides, and whether Servants cover for Merlin | Insights 1 and 2 |
| Policy entropy at those vote decisions | Whether the agent mixes at all | Insight 1 |
| Evil's Fail rate by quest number | Whether evil passes early quests to gain trust | Insight 1 |
| Evil's approval rate on teams without evil | Whether evil blends its votes | Insight 1 |
| Share of sus statements that name an evil player, by the speaker's role | Whether talk is truthful, and whether Merlin leaks through it | Talk |
| Change in win rate when statements are scrambled at test time | Whether anyone listens to talk | Talk |
| How games end (three failed quests, Merlin assassinated, Assassin missed) | Where each side's wins come from | All |

### What we expect

Written before the results, so they can be checked.

- **PPO** learns a mixed strategy: Merlin rejects fewer bad teams than full knowledge allows, and Assassin accuracy sits above 1/3 but well below 1.
- **REINFORCE** learns the same kind of strategy more slowly, because it uses each batch once and its gradient estimates are noisier. At the same budget it should be closer to random play.
- **DQN** is the most readable and the most exploitable, since it cannot mix. It may also be unstable, because its replay buffer holds games against older versions of its opponents.
- **Without the quest bonus,** evil passes more early quests and good protects Merlin more, because nothing pays for quest results on their own.
- **Talk** carries little information among trained agents: an evil player can say whatever a good player would. If Merlin's accusations are more accurate than a Servant's, talk gives the Assassin an extra clue.

### Sanity check only

The repo has rule-based Easy, Medium and Hard bots ([avalon/bots.py](avalon/bots.py)) from the earlier experiment. Training logs each run's win rate against the Hard bots as a quick sign that the run is improving. These numbers are not part of the comparison.

## Results

All 15 runs finished. Full tables are in [results/RESULTS.txt](results/RESULTS.txt), raw numbers in [results/csv/](results/csv/), figures in [results/figures/](results/figures/). Behavior numbers come from 1,000 games per run with one agent in all five seats. Cross-play uses 400 games per matchup.

### 1. PPO is the only method that reliably learns the good side

Good's win rate in cross-play, averaged over every opposing evil team:

| Good team | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| PPO | 0.59 | 0.59 | 0.60 |
| PPO, no quest bonus | 0.45 | 0.43 | 0.44 |
| PPO, no talk (played only against no-talk evil) | 0.44 | 0.40 | 0.45 |
| REINFORCE | 0.05 | 0.50 | 0.41 |
| DQN | 0.02 | 0.04 | 0.01 |

![Cross-play](results/figures/crossplay.png)

- **REINFORCE is unstable.** Seed 0 collapsed. Seed 1 wins by approving nearly everything: its Merlin rejects 12% of teams with an evil player. Seed 2 lands in between. The training curves swing between 0 and 0.4.
- **DQN's good side never learns.** 92–98% of its games end in three failed quests. Its evil side is no weaker than the others: the column averages of the table are all 0.31–0.38.
- **The quest bonus helps good.** Removing it lowers PPO's good win rate from about 0.59 to 0.44.

![Training curves](results/figures/curves.png)

### 2. Every good team is highly exploitable, including PPO's

Win rate of a new PPO opponent trained for 5M decisions against the frozen seed-0 agent:

| Frozen agent | New evil wins | New good wins |
|---|---|---|
| PPO | 0.92 | 0.63 |
| PPO, no quest bonus | 0.92 | 0.55 |
| PPO, no talk | 0.94 | 0.74 |
| REINFORCE | 1.00 | 0.77 |
| DQN | 1.00 | 0.72 |

PPO's good team wins about 0.59 against every evil team that came out of self-play, and loses 92% of games to an evil team trained against it. Cross-play win rate alone would have ranked PPO's good team as strong.

![Exploitability](results/figures/exploit.png)

### 3. No method learned balanced play

| | PPO | REINFORCE | DQN |
|---|---|---|---|
| Classifier picks Merlin (chance 0.33) | 0.60–0.69 | 0.57–0.72 | 0.39–0.42 |
| The agent's own Assassin picks Merlin (chance 0.33) | 0.34–0.38 | 0.37–0.41 | 0.17–0.43 |
| Merlin's vote randomness on a team with evil (max 0.69) | 0.11–0.13 | 0.04–0.20 | 0.00 |

- **Merlin is readable but not read.** A simple classifier finds PPO's Merlin about 65% of the time from public behavior. PPO's own Assassin does no better than chance. Self-play did not push good to hide Merlin, because its own evil side never learned to punish the leak.
- **The main leak is proposals.** PPO's Merlin puts an evil player on the team 21–26% of the time. Servants do so 48–55% of the time. As leaders, Servants are not acting as candidate Merlins.
- **Votes leak less, because Servants already vote like Merlin.** PPO's Merlin rejects 79–85% of teams with evil on them and Servants reject 75–81%. On teams without evil, both reject about half.

Accuracy of the classifier when it sees only one kind of behavior (PPO, 3,000 games per seed, chance 0.33, from `scripts/leak.py`):

| Classifier sees | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Everything | 0.62 | 0.73 | 0.73 |
| Proposals only | 0.60 | 0.71 | 0.63 |
| Votes only | 0.50 | 0.44 | 0.54 |
| Talk only | 0.42 | 0.43 | 0.36 |

- **Votes are close to deterministic** for every method, and exactly deterministic for DQN.
- DQN's low classifier score is not concealment. Its good team loses so early that there is little behavior to read.

![Behavior](results/figures/behavior.png)

### 4. Talk is used, but not to accuse truthfully

- Merlin's and Servants' accusations name an evil player about half the time, which is the rate for random picks. Merlin does not leak through accusations.
- PPO's good win rate still falls from 0.36 to 0.18 when good hears random statements in place of the real ones. Evil hearing random statements changes little. Agents pass only 0–7% of the time.
- Each PPO good team does worse against the evil it trained with (0.31–0.46) than against any other run's evil (0.56–0.67).

Our reading, which nothing here tests directly: each good team settles on its own talk convention, and only the evil side that trained alongside it has adapted to it.

![Talk](results/figures/talk.png)

### How the predictions held up

| Prediction | Outcome |
|---|---|
| PPO learns a mixed strategy | Wrong. Its votes are nearly deterministic and its Merlin is readable. |
| REINFORCE learns the same strategy more slowly | Wrong in kind. It is unstable, and its three seeds end in three different places. |
| DQN is the most readable and most exploitable | Half right. It is fully exploitable (new evil wins 1.00), but it fails because its good side never learns, not because a deterministic Merlin is read. |
| Without the quest bonus, evil passes more early quests and good protects Merlin more | First half holds (evil plays Fail on quest 1 in 79% of chances, against 98%). Good wins less overall. |
| Talk carries little information | Wrong for PPO. Scrambling what good hears halves its win rate. |

### Limits

- Exploitability was measured on seed 0 only, with one exploiter per side, so those numbers have no spread.
- DQN trained for 10M decisions and the others for 40M.
- The no-talk runs can only play each other, so their cross-play numbers are not against the same opponents as the other rows.
- The Merlin classifier is linear on 11 hand-picked features. A stronger classifier could only read Merlin more often.

## How to run

```bash
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest

sh scripts/run_all.sh        # all 15 training runs, 5 at a time
```

Single runs:

```bash
.venv/bin/python -m scripts.train --seed 0 --steps 40000000 --tag _ppo
.venv/bin/python -m scripts.train --algo reinforce --seed 0 --steps 40000000 --tag _reinforce
.venv/bin/python -m scripts.train --quest-bonus 0 --seed 0 --steps 40000000 --tag _sparse
.venv/bin/python -m scripts.train --no-talk --seed 0 --steps 40000000 --tag _notalk
.venv/bin/python -m scripts.train_dqn --seed 0 --steps 10000000 --tag _dqn
```

Each run writes `config.json`, `log.csv`, periodic checkpoints and a final `model.pt` to `results/runs/deductive_s<seed><tag>/`. A run refuses to start if its folder is not empty, so delete a half-finished folder before rerunning. `scripts/run_all.sh` skips runs that already have a `model.pt`.

On an 8-core laptop with five runs in parallel, a 40M-decision run takes six to eight hours.

Evaluation:

```bash
sh scripts/eval_all.sh       # everything below, then results/RESULTS.txt and results/figures/

.venv/bin/python -m scripts.behavior --games 1000     # behavior metrics per run
.venv/bin/python -m scripts.crossplay --games 400     # good team x evil team win rates
.venv/bin/python -m scripts.exploit --target results/runs/deductive_s0_ppo --side evil --steps 5000000
.venv/bin/python -m scripts.figures                   # plots from the above
```

`eval_all.sh` can be started while training is still running. It refreshes the summary each time a run finishes and trains the exploiters once the queue is empty. Behavior and cross-play results are cached in `results/cache/`.

## Repo layout

```
avalon/
  env.py        game rules, phases, legal-action mask
  obs.py        observation vector
  belief.py     deductive belief input; Bayesian belief used by the Hard bots
  bots.py       Easy / Medium / Hard rule-based bots (sanity check only)
  model.py      the shared network
  ppo.py        parallel self-play games, GAE, PPO and REINFORCE updates
  pool.py       saved copies of the network used as opponents
  evaluate.py   game runner and win-rate helpers
  analysis.py   loads trained runs, logs games, computes the behavior metrics
scripts/
  train.py      PPO and REINFORCE
  train_dqn.py  Double DQN
  run_all.sh    the full queue of runs
  behavior.py   behavior metrics and the scrambled-talk test
  crossplay.py  good team x evil team win-rate table
  exploit.py    trains a new PPO opponent against one frozen run
  leak.py       which behavior (votes, proposals, talk) gives Merlin away
  figures.py    plots
  eval_all.sh   runs all of the evaluation
  eval.py, plot.py, bot_table.py   from the earlier experiment
tests/          rules, talk round, bots, rollouts, analysis
results/        RESULTS.txt, csv/ and figures/ are in git; runs, logs and caches are not
```
