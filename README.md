# Avalon self-play: which RL methods learn balanced play?

We train agents to play 5-player Avalon by self-play with three methods from CS 1840 (PPO, REINFORCE and DQN) and compare the strategies they learn.

Good Avalon play is **balanced**: each player mixes its actions so its hidden role can't be read. Two facts make this necessary:

1. **Good strategies are mixed.** A Merlin who rejects every team with an evil player wins quests but gets assassinated. An evil player who only approves teams containing evil is exposed by their votes. Every role has to randomize between using its knowledge and hiding it.
2. **Servants must look like Merlin.** The Assassin picks one of the three good players, so good does best when the three are indistinguishable. That requires Merlin to act less informed and Servants to act more informed than they are.

Win rate can't measure this. An agent can beat the opponents it trained with while being easy to read, and a better opponent would then beat it. The methods also differ in whether they can mix at all: PPO and REINFORCE output action probabilities, while DQN acts greedily and always takes the same action in the same situation.

**Question:** which self-play RL methods learn balanced play, and what do the others learn instead?

- **Independent variable:** the training method (PPO, REINFORCE, DQN), plus two PPO variants that each change one thing.
- **Dependent variables:** win rate against other agents (cross-play), exploitability, and how readable each agent's hidden role is.

**Finding:** with our settings, only PPO reliably learned to play the good side, but no method learned balanced play. PPO's Merlin can be picked out from public behavior about 65% of the time, and a new opponent trained against PPO's good team wins 0.92 of games.

## Setup

### Game

Five seats, dealt at random:

| Role | Side | Knows |
|---|---|---|
| Merlin | Good | Both evil players |
| Servant (×2) | Good | Only their own role |
| Assassin, Minion | Evil | Each other |

Each round:

1. **Propose.** The leader picks a team. Team sizes by quest are 2, 3, 2, 3, 3.
2. **Talk.** Each player makes one public statement, in random order: pass, "sus *j*" (*j* is evil) or "res *j*" (*j* is good).
3. **Vote.** Everyone votes at once; three approvals pass the team. Leadership moves to the next seat. The fifth rejection on a quest fails that quest.
4. **Quest.** Evil players on the team choose Success or Fail; good players always play Success. One Fail fails the quest, and only the number of Fail cards is revealed.

Evil wins with three failed quests. After three successful quests, the Assassin names a good player; evil wins if it's Merlin.

Differences from tabletop Avalon: talk uses only the vocabulary above, there are no optional roles (Percival, Morgana, Mordred), and five rejections fail a quest instead of ending the game.

**Reward:** +1 for a win, −1 for a loss, plus 0.2 to each player on the side that wins a quest. No discounting.

**Agent:** one network (two hidden layers of 256 units) plays all five seats and learns each role from a role input. It chooses from 38 actions (propose a team, talk, vote, quest card, assassination target), with illegal actions masked. Its input is a vector of 1,239 numbers: its role, what that role knows, and the full public history of proposals, statements, votes and quest results, so it needs no memory. Servants also get a fixed "deductive belief": each player's probability of being evil, given only the Fail counts so far.

### Methods

All runs use the same game, observation and network, and train only by self-play. Three seeds each, 15 runs in total.

| Method | Training | Budget |
|---|---|---|
| **PPO** (reference) | Half the games against itself, half against one of its 20 most recent saved copies. GAE (λ = 0.95), clip 0.2, 4 epochs per batch, entropy bonus 0.01. | 40M decisions |
| **REINFORCE** with a baseline | Same games as PPO. One pass per batch with the plain policy-gradient loss, Monte Carlo returns minus a learned value, no clipping. | 40M |
| **Double DQN** | ε-greedy self-play (ε from 1.0 to 0.05 over the first quarter), 200k replay buffer, target network, greedy at evaluation. | 10M |
| PPO, no quest bonus | Only the ±1 game reward. | 40M |
| PPO, no talk | Talk step removed from the game. | 40M |

DQN is about twice as slow per decision and reuses each stored decision about 16 times, so its budget isn't directly comparable. PPO's hyperparameters were tuned in an earlier version of the project. REINFORCE reuses them, and DQN uses a single untuned configuration.

### Evaluation

A hidden-role game has no single correct opponent, so we compare agents three ways, none of which uses a hand-written bot:

1. **Cross-play.** Every agent's good team plays every agent's evil team, 400 games per matchup. An agent that only beats its own training partners shows up as a weak diagonal.
2. **Exploitability.** Freeze an agent, train a new PPO opponent against it for 5M decisions, and measure how often the opponent wins. Higher means easier to exploit. Run on seed 0.
3. **Behavior,** from 1,000 games per run with one agent in all five seats:
   - how often the agent's own Assassin picks Merlin (chance: 0.33)
   - how often a linear classifier picks Merlin from the good players' public votes, proposals and statements (chance: 0.33)
   - how random Merlin's votes are on teams with evil (entropy, maximum 0.69)
   - how good's win rate changes when one side hears random statements in place of the real ones

## Results

Full tables: [results/RESULTS.txt](results/RESULTS.txt). Raw numbers: [results/csv/](results/csv/). Figures: [results/figures/](results/figures/).

### 1. Only PPO reliably learns the good side

Good's win rate in cross-play, averaged over all opposing evil teams:

| Good team | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| PPO | 0.59 | 0.59 | 0.60 |
| PPO, no quest bonus | 0.45 | 0.43 | 0.44 |
| PPO, no talk (vs. no-talk evil only) | 0.44 | 0.40 | 0.45 |
| REINFORCE | 0.05 | 0.50 | 0.41 |
| DQN | 0.02 | 0.04 | 0.01 |

![Cross-play](results/figures/crossplay.png)

- **REINFORCE is unstable.** Seed 0 collapsed, seed 1 wins by approving nearly every team (its Merlin rejects only 0.12 of teams with evil), and seed 2 lands in between. Its training curves swing between 0 and 0.4.
- **DQN's good side never learns.** 0.92–0.98 of its games end in three failed quests. Its evil side is as strong as the others': every evil team holds good to 0.31–0.38 on average.
- **The quest bonus helps good.** Removing it lowers PPO's good win rate from 0.59 to 0.44.

![Training curves](results/figures/curves.png)

### 2. Every good team is easy to exploit, including PPO's

Win rate of a new PPO opponent trained against the frozen seed-0 agent:

| Frozen agent | New evil wins | New good wins |
|---|---|---|
| PPO | 0.92 | 0.63 |
| PPO, no quest bonus | 0.92 | 0.55 |
| PPO, no talk | 0.94 | 0.74 |
| REINFORCE | 1.00 | 0.77 |
| DQN | 1.00 | 0.72 |

Self-play evil teams win only 0.41 against PPO's seed-0 good team on average; an evil opponent trained against it wins 0.92. Cross-play alone would have ranked PPO's good team as strong.

![Exploitability](results/figures/exploit.png)

### 3. No method learns balanced play

| | PPO | REINFORCE | DQN |
|---|---|---|---|
| Classifier picks Merlin (chance 0.33) | 0.60–0.69 | 0.57–0.72 | 0.39–0.42 |
| Own Assassin picks Merlin (chance 0.33) | 0.34–0.38 | 0.37–0.41 | 0.17–0.43 |
| Merlin's vote entropy on teams with evil (max 0.69) | 0.11–0.13 | 0.04–0.20 | 0.00 |

- **Merlin is readable but not read.** The classifier finds PPO's Merlin about 65% of the time, but PPO's own Assassin is at chance. Because its own evil side never punished the leak, self-play never pushed good to hide Merlin.
- **Proposals leak the most.** PPO's Merlin puts an evil player on its team 0.21–0.26 of the time; Servants do 0.48–0.55. As leaders, Servants don't act like candidate Merlins.
- **Votes leak less, because Servants already vote like Merlin.** On teams with evil, Merlin rejects 0.79–0.85 and Servants 0.75–0.81. On clean teams, both reject about half.
- **Votes are nearly deterministic** for every method, and fully deterministic for DQN. DQN's low classifier score isn't concealment: its good team loses so early that there's little to read.

Classifier accuracy when it sees only one kind of behavior (PPO, 3,000 games per seed, chance 0.33):

| Classifier sees | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Everything | 0.62 | 0.73 | 0.73 |
| Proposals only | 0.60 | 0.71 | 0.63 |
| Votes only | 0.50 | 0.44 | 0.54 |
| Talk only | 0.42 | 0.43 | 0.36 |

![Behavior](results/figures/behavior.png)

### 4. Talk matters, but not as truthful accusation

- Merlin's and Servants' accusations name an evil player about half the time, the same as random picks, so Merlin doesn't leak through accusations.
- PPO's good win rate drops from 0.36 to 0.18 when good hears random statements. When evil hears random statements, good's win rate rises from 0.36 to 0.41, so evil uses talk too, but less. Agents pass only 0.00–0.07 of the time.
- Each PPO good team does worse against the evil it trained with (0.31–0.46) than against any other run's evil (0.56–0.67).

Our reading, which nothing here tests directly: each good team develops its own talk convention, and only the evil team trained alongside it has adapted to it.

![Talk](results/figures/talk.png)

## How to run

```bash
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest

sh scripts/run_all.sh     # all 15 training runs, 5 at a time (6–8 hours each on an 8-core laptop)
sh scripts/eval_all.sh    # all evaluation -> results/RESULTS.txt and results/figures/
```

A single run: `.venv/bin/python -m scripts.train --seed 0 --steps 40000000 --tag _ppo`. Add `--algo reinforce`, `--quest-bonus 0` or `--no-talk` for the other methods, or use `scripts.train_dqn` for DQN. Each run writes its config, training log and final `model.pt` to `results/runs/deductive_s<seed><tag>/`; the `deductive_` prefix names the observation every run uses.

## Repo layout

```
avalon/
  env.py        game rules, phases, legal-action mask
  obs.py        observation vector
  belief.py     deductive belief; Bayesian belief for the Hard bots
  bots.py       rule-based bots (progress check only)
  model.py      shared network
  ppo.py        parallel self-play games, GAE, PPO and REINFORCE updates
  pool.py       saved network copies used as opponents
  evaluate.py   game runner and win-rate helpers
  analysis.py   game logging and behavior metrics
scripts/
  train.py      PPO and REINFORCE
  train_dqn.py  Double DQN
  run_all.sh    all training runs
  behavior.py   behavior metrics and the scrambled-talk test
  crossplay.py  cross-play win-rate table
  exploit.py    trains a new opponent against one frozen run
  leak.py       which behavior gives Merlin away
  figures.py    plots
  eval_all.sh   all evaluation
tests/          rules, talk round, bots, rollouts, analysis
results/        RESULTS.txt, csv/, figures/, runs/, exploit/, logs/, cache/
```
