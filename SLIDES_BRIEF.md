# Brief: slides for a CS 1840 mini-project presentation

You are helping build a short slide deck for a class presentation in Harvard CS 1840 (a reinforcement learning course). Everything you need is in this brief. Do not invent numbers, runs or findings; if something is not stated here, leave it out.

## What to produce

- A deck of **9 main slides plus 1 backup slide**, in the order given under "Slide plan".
- For each slide: a title that states the slide's point as a sentence, at most 3 short bullets or one table, and a figure placeholder where one is listed.
- Speaker notes of 2 to 4 sentences per slide.
- Write figure placeholders exactly as `[FIGURE: <file>]` and table placeholders as `[TABLE: <name>]` followed by the table. We will insert the image files ourselves.

Style:

- One idea per slide. A viewer should get the point from the title and the figure alone.
- Plain words. Define a term the first time it appears (exploitability, cross-play, balanced).
- Every number on a slide must come from this brief. Give chance levels next to accuracies.
- No filler slides (no agenda, no "thank you"). No paragraphs on slides.
- State limits honestly. Do not claim more than the evidence below supports.

Three things the deck must contain. Check each before you finish:

1. **How the deductive belief is calculated**, with the worked example from "The deductive belief" below, on slide 3.
2. **How Merlin leaks**: the leak-by-channel table and the proposal and vote rates from R4, on slide 7.
3. **For every method, the same three steps in the same order: why we chose it and what we predicted, what happened, and why.** Where a method failed to produce good players (REINFORCE, DQN) or failed to produce balanced play (PPO), the explanation of why goes on the slide that shows the failure, right after the result. Do not save all the explanations for the end.

## How it is graded

Four criteria, 10 points each. The top band for each is:

| Criterion | Top band | Where the deck earns it |
|---|---|---|
| Question and motivation | A clear, specific, well-motivated question that builds on course concepts | Slides 1–2 |
| Experimental design | A well-designed experiment with obvious independent and dependent variables that compares to the appropriate baseline | Slides 3–4 |
| Technical understanding and analysis | Fully correct explanations of technical concepts in appropriate detail | Slides 3, 5–8 |
| Communication | Clear presentation with intuitive visual aids | Every slide: one point, one figure |

Slide 4 must name the independent variable, the dependent variables and the baselines in those words.

## The project

### Question

Good Avalon play is *balanced*: players mix their actions so their hidden role cannot be read. **Which self-play RL methods learn balanced play, and what do the others learn instead?**

### Motivation

Two facts about playing Avalon well, true for any player, human or learned:

1. **Good strategies are mixed.** A Merlin who rejects every team with an evil player on it wins quests but is identified and assassinated. Each role has to randomize between using its knowledge and hiding it.
2. **Servants have to be candidate Merlins.** The Assassin picks one of three good players. Good does best when the three are indistinguishable, which takes Merlin acting less informed and Servants acting more informed.

These give a yardstick that does not depend on the training method: is the agent balanced, and is its good team indistinguishable? Win rate cannot answer this. An agent can win against the opponents it trained with while being easy to read, and a better opponent would then beat it.

The link to the course: policy-gradient methods (PPO, REINFORCE) output a probability for every action, so they can represent a mixed strategy. DQN acts greedily on Q-values, so it takes the same action every time in the same situation and cannot mix. Self-play also makes the environment non-stationary, because the opponent changes as the agent learns.

### The game

Five seats dealt at random: Merlin (good, knows both evil seats), two Servants (good, know only their own role), and an Assassin and a Minion (evil, know each other).

Each round:

1. **Propose.** The leader picks a team. Team sizes by quest are 2, 3, 2, 3, 3.
2. **Talk.** Every seat speaks once, in random order: pass, "sus *j*" (I think *j* is evil) or "res *j*" (I think *j* is good). Statements are public.
3. **Vote.** All five vote at once. Three approvals send the team. The fifth rejection on one quest fails that quest.
4. **Quest.** Evil players on the team choose Success or Fail. One Fail fails the quest. Only the number of Fail cards is public.

Three failed quests win for evil. After three passed quests the Assassin names one good player; evil wins if it is Merlin.

**Reward:** +1 for winning and −1 for losing, plus 0.2 to every good seat per passed quest and 0.2 to every evil seat per failed quest. No discounting.

**Agent:** one network (two hidden layers of 256 units) plays all five seats and learns each role from a role input. It has 38 discrete actions with illegal ones masked. Its observation is the full public history (proposals, statements, votes, quest results), its own role, and what its role knows. Servants also get a "deductive belief", described next.

### The deductive belief

A Servant's observation includes five numbers: the chance that each player is evil, deduced from the quest results alone.

How it is calculated:

1. List the 6 possible evil pairs among the other four players (the Servant knows it is good).
2. Remove every pair that contradicts a quest result. A quest with *k* Fail cards had at least *k* evil players on it. A passed quest removes nothing, because evil can play Success.
3. Weight the remaining pairs equally. A player's number is the share of remaining pairs that contain that player.

Worked example, from seat 0's view. At the start all 6 pairs remain and each of players 1–4 is in 3 of them, so each is at 0.50. A quest with team {1, 2} then shows one Fail card. The pair {3, 4} is removed, leaving 5 pairs. Players 1 and 2 are each in 3 of the 5, so they go to 0.60. Players 3 and 4 are each in 2 of the 5, so they go to 0.40.

Points to get right:

- The game code computes it. The network does not learn it and does not update it; it is recalculated from the quest results every time an observation is built.
- It uses Fail counts only. It ignores votes, proposals and talk, so anything subtler the network has to learn from the raw history.
- Only Servants get a deduced value. Merlin and the evil players already know the evil seats and get the truth in the same slot.
- It is identical in all 15 runs, so it is not a variable in this experiment.

### Methods and why each was chosen

All training is self-play. Three seeds per row, 15 runs in total.

| Run | What it is | Budget | Why it is in the experiment |
|---|---|---|---|
| **PPO** (reference) | Half the games against itself, half against one of its 20 most recent saved copies. GAE (λ = 0.95), clip 0.2, 4 epochs per batch, entropy bonus 0.01. | 40M decisions | The course's standard stable policy-gradient method. It outputs probabilities, so it can mix. The entropy bonus pushes toward mixing, and the pool of past copies guards against cycling in self-play. |
| **REINFORCE with a baseline** | The same games as PPO. One plain policy-gradient pass per batch, Monte Carlo returns minus a learned value, no clipping. | 40M | The simplest policy-gradient method from the course, and the **baseline** for PPO: it also outputs probabilities, so any difference from PPO comes from PPO's clipping, GAE and repeated epochs. |
| **Double DQN** | ε-greedy self-play (ε from 1.0 to 0.05), replay buffer of 200k, target network, greedy at evaluation. | 10M | The course's value-based method. Its greedy policy cannot mix, which tests fact 1 directly. Its replay buffer holds games against older versions of itself, which tests how value-based learning copes with a changing opponent. |
| PPO, no quest bonus | PPO with only the ±1 reward. | 40M | Single-change ablation: does the shaping reward change the strategy? |
| PPO, no talk | PPO with the talk step removed. | 40M | Single-change ablation: does the talk round matter? |

Why not other methods: model-based planning from the course (value iteration, tree search) needs the full state, which no player has here. The methods built for hidden-role games (counterfactual regret minimization, as in DeepRole) are outside the course. The point is to see what the course's model-free methods do in this setting.

DQN's smaller budget: it is about twice as slow per decision and reuses each stored decision about 16 times, so its budget is not directly comparable.

### Experimental design

- **Independent variable:** the training method (PPO, REINFORCE, DQN), plus two single-change variants of PPO.
- **Held fixed:** the game, the observation, the network, the reward (except in the no-bonus run), self-play.
- **Dependent variables:**
  1. *Cross-play win rate.* Every agent's good team plays every agent's evil team, 400 games per matchup.
  2. *Exploitability.* Freeze an agent, train a new PPO opponent against it for 5M decisions, record how often the new opponent wins. Higher means easier to exploit. Run on seed 0 of each row.
  3. *Behavior* from 1,000 logged games per run with one agent in all five seats: how often a simple classifier picks Merlin out of the three good players from public behavior, how often the agent's own Assassin does, how random Merlin's votes are (entropy, maximum 0.69), and the change in win rate when one side hears random statements in place of the real ones.
- **Baselines:** REINFORCE is the baseline method. PPO is the reference for the two ablations. Chance (1/3) is the baseline for picking Merlin. Three seeds per row show run-to-run spread.

### Predictions, written before the results

| # | Prediction | Outcome |
|---|---|---|
| 1 | PPO learns a mixed strategy | **Wrong.** Its votes are nearly deterministic and its Merlin is readable. |
| 2 | REINFORCE learns the same strategy more slowly | **Wrong in kind.** It is unstable; its three seeds end in three different places. |
| 3 | DQN is the most readable and most exploitable | **Half right.** It is fully exploitable, but because its good side never learns, not because a deterministic Merlin is read. |
| 4 | Without the quest bonus, evil passes more early quests and good protects Merlin more | **First half holds.** Evil plays Fail on quest 1 in 79% of chances, against 98% with the bonus. Good wins less overall. |
| 5 | Talk carries little information | **Wrong for PPO.** Scrambling what good hears halves its win rate. |

### Results

**R1. Only PPO reliably learns to play good.**

`[TABLE: cross-play summary]` Good's win rate in cross-play, averaged over every opposing evil team:

| Good team | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| PPO | 0.59 | 0.59 | 0.60 |
| PPO, no quest bonus | 0.45 | 0.43 | 0.44 |
| PPO, no talk (against no-talk evil only) | 0.44 | 0.40 | 0.45 |
| REINFORCE | 0.05 | 0.50 | 0.41 |
| DQN | 0.02 | 0.04 | 0.01 |

- REINFORCE's training curves swing between 0 and 0.4. Seed 0 collapsed. Seed 1 wins by approving nearly every team (its Merlin rejects 12% of teams with an evil player).
- 92–98% of DQN's games end in three failed quests. Its evil side is as strong as the others': every evil team holds good to an average win rate of 0.31–0.38.
- Removing the quest bonus costs good about 0.15 of win rate.

Figures: `crossplay.png` (the full matrix), `curves.png` (training curves).

**R2. Every good team is highly exploitable.**

`[TABLE: exploitability]` Win rate of a new PPO opponent trained against the frozen seed-0 agent:

| Frozen agent | New evil wins | New good wins |
|---|---|---|
| PPO | 0.92 | 0.63 |
| PPO, no quest bonus | 0.92 | 0.55 |
| PPO, no talk | 0.94 | 0.74 |
| REINFORCE | 1.00 | 0.77 |
| DQN | 1.00 | 0.72 |

PPO's good team wins about 0.59 against every evil team that came out of self-play and loses 92% of games to an evil team trained against it. Cross-play alone would have ranked it as strong.

Figure: `exploit.png`.

**R3. No method learned balanced play.**

| | PPO | REINFORCE | DQN |
|---|---|---|---|
| Classifier picks Merlin (chance 0.33) | 0.60–0.69 | 0.57–0.72 | 0.39–0.42 |
| The agent's own Assassin picks Merlin (chance 0.33) | 0.34–0.38 | 0.37–0.41 | 0.17–0.43 |
| Merlin's vote randomness on a team with evil (max 0.69) | 0.11–0.13 | 0.04–0.20 | 0.00 |

- PPO's Merlin is readable but not read: a simple classifier finds it about 65% of the time, and PPO's own Assassin is at chance.
- DQN's low classifier score is not concealment. Its good team loses so early that there is little behavior to read.

Figure: `behavior.png`.

**R4. How PPO's Merlin leaks: mostly through proposals, less through votes.**

`[TABLE: leak by channel]` Accuracy of the classifier when it sees only one kind of behavior (PPO, 3,000 games per seed, chance 0.33):

| Classifier sees | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Everything | 0.62 | 0.73 | 0.73 |
| Proposals only | 0.60 | 0.71 | 0.63 |
| Votes only | 0.50 | 0.44 | 0.54 |
| Talk only | 0.42 | 0.43 | 0.36 |

- Proposals: Merlin puts an evil player on the team 21–26% of the time, Servants 48–55%.
- Votes: Servants vote almost like Merlin. Merlin rejects 79–85% of teams with evil on them and Servants reject 75–81%. On teams without evil both reject about half. So fact 2 (Servants as candidate Merlins) partly holds for votes and fails for proposals.

**R5. Talk is used, but not for truthful accusations.**

- Merlin's and Servants' accusations name an evil player about half the time, the same as random picks.
- PPO's good win rate against itself falls from 0.36 to 0.18 when good hears random statements. When evil hears random statements it changes little. Agents pass only 0–7% of the time.
- Each PPO good team does worse against the evil it trained with (0.31–0.46) than against any other run's evil (0.56–0.67).

Figure: `talk.png`.

### Analysis: why each method ended where it did

Present these as explanations consistent with the data, not as proven causes. Each one belongs on the slide that shows the result it explains (see the slide plan), in the order: why we chose the method and what we predicted, what happened, why.

- **Why PPO did not learn to hide Merlin.** In self-play the pressure to hide comes only from the agent's own Assassin. That Assassin stayed at chance, so a readable Merlin was never punished and there was no gradient toward hiding. Both sides sit in a spot where neither forces the other to improve. Self-play finds strategies that hold up against the current opponent, which is not the same as strategies no opponent can beat. The exploiter shows the gap: a fresh opponent with one fixed target reaches 92%.
- **Why the entropy bonus did not produce mixing.** It rewards randomness everywhere by a small amount. Balanced play needs randomness at specific decisions, in specific proportions, and only an opponent who exploits predictability supplies that signal.
- **Why REINFORCE is unstable.** Monte Carlo returns over a whole game are high-variance, and with no clipping a single large update can wreck the policy. In self-play the damage compounds, because the wrecked policy is also the opponent. PPO's clipped objective limits how far one update can move the policy, and that is the difference between the two rows.
- **Why DQN's good side fails.** Good has to coordinate five votes through a long game for a late reward. DQN's targets come from a replay buffer of games against older opponents, so the values it bootstraps from describe opponents that no longer exist. Evil has the easier problem: play Fail when on a team. DQN also trained for a quarter of the budget, so part of the gap may be budget.
- **Why the quest bonus helps good.** It pays good for each passed quest directly, instead of only at the end of the game after the assassination.
- **Talk.** Our reading, which nothing here tests directly: each good team settles on its own convention for what statements mean, and only the evil that trained alongside it has adapted to it. That would explain both the drop when good hears random statements and the lower win rate against a team's own evil.

### Limits

- Exploitability was measured on seed 0 only, with one exploiter per side, so those numbers have no spread.
- DQN trained for 10M decisions and the others for 40M.
- The no-talk runs can only play each other, so their cross-play numbers are not against the same opponents as the other rows.
- The Merlin classifier is linear on 11 counts of votes, proposals and statements. A stronger classifier could only read Merlin more often.
- Talk is a fixed vocabulary of 11 statements, far less than table talk in the real game.

## Slide plan

| # | Slide's point (use as the title, reworded if needed) | Content | Visual |
|---|---|---|---|
| 1 | Good Avalon play is balanced, and win rate cannot show it | The two facts; the question | None, or a small diagram of the five roles |
| 2 | The methods from class differ in whether they can mix | PPO and REINFORCE output probabilities, DQN is greedy; self-play makes the opponent change | Small three-row table: method, policy type, can it mix |
| 3 | The game and the agent | Round structure, reward, one network for all seats. The deductive belief: the three calculation steps and the worked example (0.50 each, then 0.60 / 0.60 / 0.40 / 0.40 after one Fail on team {1, 2}), and that the game code computes it, not the network | Diagram of one round: propose, talk, vote, quest. Small diagram of the worked example: 6 pairs, one crossed out |
| 4 | Design: one variable, three measurements | Independent variable, dependent variables, baselines. For each method: why we chose it and what we predicted | `[TABLE: methods]` condensed to run, why chosen, prediction |
| 5 | Only PPO reliably learns to play good | R1. Then, for each method that failed, why: REINFORCE (high-variance returns, no clipping, the wrecked policy is also the opponent) and DQN (replay buffer of games against opponents that no longer exist, long coordination for a late reward, smaller budget). Then why the quest bonus helps | `[FIGURE: crossplay.png]` and `[FIGURE: curves.png]` (the curves show REINFORCE's swings) |
| 6 | Yet every good team is easy to exploit | R2. Why: self-play only finds strategies that hold against the current opponent | `[FIGURE: exploit.png]` |
| 7 | No method learned balanced play; Merlin leaks through proposals | R3 and R4, including the leak-by-channel table and the proposal and vote rates. Why PPO did not hide Merlin (its own Assassin stayed at chance, so the leak was never punished) and why the entropy bonus did not produce mixing | `[FIGURE: behavior.png]` and `[TABLE: leak by channel]` |
| 8 | Talk is used, but as a private convention | R5, with the reading marked as untested | `[FIGURE: talk.png]` |
| 9 | Predictions against outcomes, and the one lesson | Predictions and outcomes table. The lesson: in self-play, an agent is only pushed to fix weaknesses its own opponent finds. Limits in one line | `[TABLE: predictions and outcomes]` |
| Backup | Details | Full limits list, hyperparameters, per-seed cross-play | `[TABLE: cross-play summary]` |

If slide 5 or slide 7 gets crowded, split it into a result slide followed by a "why" slide. Do not drop the explanation.

Figure files, all in `results/figures/`: `crossplay.png`, `curves.png`, `exploit.png`, `behavior.png`, `talk.png`.
