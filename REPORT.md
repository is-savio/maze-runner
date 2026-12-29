# Technical Report: Maze Runner with Q-Learning

## 1. Introduction

This project asks whether an AI agent can learn to navigate a maze without being told which path to take. I built a grid-world environment and trained an agent with tabular **Q-Learning**, a reinforcement learning (RL) algorithm. The agent only receives numerical rewards and penalties after each move, and must discover a good strategy through repeated trial and error.

The agent starts at the top-left corner and must reach the bottom-right corner of an 8 x 8 maze with 13 walls. The shortest possible route is **14 steps** (verified independently with breadth-first search).

**Main result:** after training, the agent follows the optimal 14-step path in 10 out of 10 independent runs (random seeds), typically learning it within about 73 episodes.

## 2. Background: Reinforcement Learning and Q-Learning

In RL, an **agent** interacts with an **environment** in a loop: it observes a **state**, picks an **action**, and the environment returns a **reward** and the next state. One full attempt from start to finish is an **episode**. The agent's behaviour is described by a **policy**, a rule mapping states to actions. The goal is a policy that maximizes the total (discounted) reward.

### 2.1 The Q-table

Q-Learning stores a value **Q(s, a)** for every state-action pair: the expected total future reward of taking action *a* in state *s* and acting well afterwards. In this project there are 64 states and 4 actions, so the Q-table has 64 x 4 = 256 entries, initialized to zero. Once learned, the policy is to take the action with the highest Q-value in each state.

### 2.2 The update rule

After every step the agent experiences a transition (s, a, r, s') and updates one table entry:

```
Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
```

- `r + gamma * max Q(s', a')` is the **target**: the reward just received plus the discounted value of the best action from the next state.
- The bracket (target minus current estimate) is the **temporal-difference (TD) error**.
- **alpha** (learning rate) controls how far each update moves the estimate toward the target.
- **gamma** (discount factor) controls how much future reward matters relative to immediate reward.

For a terminal transition (reaching the goal) there is no future, so the target is just `r`.

Worked example: with Q = 2, alpha = 0.5, gamma = 0.9, r = -1 and max Q(s') = 4, the target is -1 + 0.9 * 4 = 2.6, the TD error is 0.6, and the new Q is 2 + 0.5 * 0.6 = 2.3.

Reward information spreads **backwards** from the goal: first the cell next to the goal learns that moving into it is good, then the cell before that, and so on. This is why many episodes are needed.

### 2.3 Exploration with epsilon-greedy

If the agent always exploited its current estimates it could lock onto a poor path, and if it always acted randomly it would never use what it learned. **Epsilon-greedy** balances the two: with probability epsilon the agent takes a random action (explore), otherwise it takes the action with the highest Q-value (exploit). Epsilon starts at 1.0 and decays by a factor of 0.995 per episode down to a floor of 0.05. The floor is reached after about 600 episodes (0.995^598 = 0.05).

### 2.4 Off-policy learning

Q-Learning is **off-policy**. The update uses `max Q(s', a')`, the value of the greedy action, regardless of which action the agent actually took next. So the agent behaves epsilon-greedily while the Q-values describe the *greedy* policy. This has an important consequence observed in the experiments: the learned policy can be correct long before the agent's training behaviour (which still contains random moves) looks good.

## 3. The Environment

### 3.1 State, actions, and layout

- **Grid:** 8 x 8, with 0 = free cell and 1 = wall (13 walls).
- **Start:** (0, 0). **Goal:** (7, 7).
- **State:** the agent's position (row, col), encoded as a single integer `row * n_cols + col`. This encoding is unique because the column index never exceeds `n_cols - 1`, so each row occupies its own block of numbers. It is reversible with `divmod(state, n_cols)`.
- **Actions:** up, down, left, right (integers 0 to 3).
- **Movement rules:** the agent cannot leave the grid or enter a wall. An illegal move leaves the agent where it is.

The maze used throughout:

```
[0, 0, 0, 0, 0, 1, 0, 0]
[1, 1, 0, 0, 0, 1, 0, 0]
[0, 0, 1, 0, 0, 0, 0, 0]
[1, 0, 0, 1, 0, 0, 0, 0]
[0, 0, 0, 1, 0, 0, 0, 1]
[0, 0, 0, 0, 0, 0, 0, 1]
[1, 0, 0, 1, 0, 0, 0, 0]
[0, 0, 1, 0, 0, 0, 0, 0]
```

### 3.2 Reward system

| Event | Reward | Purpose |
|---|---|---|
| Reaching the goal | +10 | The objective |
| Each normal move | -1 | Encourages short paths |
| Bumping into a wall or boundary | -5 | Discourages illegal moves |

The reward values are constructor arguments of `MazeEnv`, which made the reward experiments in Section 6 easy to run.

### 3.3 Episode termination

An episode ends when the goal is reached or after `max_steps = 100`. The environment distinguishes the two cases through `info["reached_goal"]` and `info["truncated"]`. Only reaching the goal is a true **terminal** state. A timeout is just a cutoff, and the agent's situation is not actually over, so the update rule drops the future term only for `reached_goal`, not for every `done`.

### 3.4 Verification

`tests/test_env.py` checks that a known optimal path yields the expected total reward (13 step penalties + 10 = -3 for this maze), that bumping a wall gives -5 and leaves the position unchanged, that the step limit triggers truncation, and that the state encoding round-trips for every cell.

## 4. Implementation

| File | Responsibility |
|---|---|
| `src/maze_env.py` | `MazeEnv` with `reset()` and `step(action)` returning `(state, reward, done, info)` |
| `src/agent.py` | `QLearningAgent`: Q-table, `choose_action`, `update`, `decay_epsilon` |
| `src/train.py` | `train()` loop recording rewards, steps, and success per episode; `run_greedy()` for evaluation |
| `src/visualize.py` | Maze drawing, path overlay, GIF animation, learning curves, Q-value heatmap |
| `src/evaluate.py` | BFS shortest path, greedy evaluation, multi-seed experiment runner |
| `src/maze_maker.py` | Generates random solvable mazes |

Design decisions worth noting:

- **Random tie-breaking.** When several actions share the highest Q-value (for example, all zeros at the start), the agent picks one at random. Plain `argmax` always returns the first index, which would bias the untrained agent toward "up".
- **Each agent owns its random generator** (`np.random.default_rng(seed)`), so experiments are reproducible and independent.
- **Learning happens online:** the Q-table is updated after every single step rather than at the end of an episode.
- **Greedy evaluation.** The learned policy is evaluated with exploration switched off, because training metrics are always contaminated by the epsilon-random moves.

## 5. Hyperparameters

| Parameter | Value | Reasoning |
|---|---|---|
| Learning rate alpha | 0.1 | Standard starting value; fast enough without being unstable |
| Discount factor gamma | 0.95 | Close to 1 so that the goal reward is still visible from 14 steps away |
| Epsilon (start / floor / decay) | 1.0 / 0.05 / 0.995 | Explore fully at first, then mostly exploit; keeps 5% exploration |
| Episodes | 2000 (demo), 1500 (experiments) | Well past convergence |
| Max steps per episode | 100 | Several times the 14-step optimum |

These were chosen as common defaults and then tested in the experiments of Section 6.

## 6. Results and Experiments

### 6.1 Training behaviour (seed 42)

| Episode | Epsilon | Avg reward | Avg steps | Success |
|---|---|---|---|---|
| 500 | 0.082 | -39.7 | 30.4 | 0.91 |
| 1000 | 0.050 | -4.75 | 14.9 | 1.00 |
| 1500 | 0.050 | -4.60 | 14.8 | 1.00 |
| 2000 | 0.050 | -4.37 | 14.6 | 1.00 |

![training curves](results/training_curves.png)

Rewards rise from strongly negative to close to the optimum, and episode length falls from the 100-step limit to about 14.6. The training average stays slightly above 14 steps and below the optimal return of -3 because with epsilon = 0.05 about one move in twenty is random, which costs a detour or a wall bump. The greedy policy, with no randomness, achieves the optimum exactly.

### 6.2 Before and after training

| | Reached goal | Steps | Return |
|---|---|---|---|
| Before training (all-zero Q-table) | No | 100 (timeout) | -204 |
| After training | Yes | 14 | -3.0 (the best possible) |

After training, the greedy path is: (0,0), (0,1), (0,2), (1,2), (1,3), (1,4), (2,4), (3,4), (4,4), (5,4), (6,4), (7,4), (7,5), (7,6), (7,7).

![before and after](results/before_after.png)

A return of -204 before training means that roughly half the random moves were wall bumps. Success rate alone is a weak metric here. In an early log, success was already above 0.9 while the average episode still lasted 30 steps, because a 100-step limit lets even a mostly random walk stumble onto the goal. Steps per episode and return measure path quality.

### 6.3 What the agent learned

![Q-values](results/q_values.png)

Cells closer to the goal have higher values, and the arrows form a connected chain from the start to the goal. Values decrease with distance from the goal by a factor of gamma and an extra -1 per step. For example, the cell adjacent to the goal has a value of exactly 10 and its predecessor has `-1 + 0.95 * 10 = 8.5`. Cells far off the optimal path have less reliable estimates, because the agent rarely visits them.

### 6.4 Evaluation across seeds

Ten independent agents (seeds 0 to 9) were trained for 1000 episodes, with the greedy policy tested every 10 episodes.

- **Final result:** the greedy path is optimal (14 steps, return -3.0) in **10 of 10 seeds**.
- **Episodes until the greedy policy became optimal and stayed optimal:** 60, 60, 60, 50, 60, 110, 50, 130, 80, 70 (**mean 73, range 50 to 130**).

![evaluation](results/stage6_evaluation.png)

The policy converges after tens of episodes, while the training reward curve only flattens at about episode 600. The two differ because epsilon is still high during the first few hundred episodes, so the agent *behaves* randomly even though its Q-table already encodes the right path. The curve flattens when epsilon reaches its floor, not when learning finishes. The spread between seeds (50 to 130) shows why single runs are not enough to report results.

### 6.5 Experiment A: reward structure

Each row changes one setting of the baseline (goal +10, step -1, wall -5). 10 seeds, 1500 episodes each. "Converge" is the mean episode at which the greedy policy became optimal (measured every 10 episodes).

| Setting | Optimal policies (of 10) | Mean converge episode | Train steps (last 100) | Train success |
|---|---|---|---|---|
| Baseline | 10 | 73 | 14.7 | 1.00 |
| No step penalty (0) | 10 | 32 | 14.7 | 1.00 |
| Small step penalty (-0.1) | 10 | 46 | 14.7 | 1.00 |
| **No wall penalty (0)** | **0** | none | 100.0 | **0.00** |
| Huge wall penalty (-20) | 10 | 72 | 14.7 | 1.00 |
| Big goal reward (100) | 10 | 45 | 14.6 | 1.00 |

![reward experiments](results/stage7_reward_structure.png)

**Removing the wall penalty makes learning fail completely.** With a wall bump costing 0 and a normal move costing -1, the best-looking action in the start cell is to bump into a wall and stay put. In a check on one agent trained this way, the greedy policy bumped into a wall on all 100 steps and never left the start cell. This is **reward hacking**: the agent optimizes exactly the reward it was given, which differs from what was intended. The lesson is that the *relative ordering* of rewards matters. Bumping must be strictly worse than moving.

**A step penalty is not strictly necessary.** With no step penalty the agent still found the optimal path in all 10 seeds. Because gamma < 1, a goal reached sooner is worth more (10 * gamma^(k-1) decreases as the path length k grows), so discounting alone favours shorter paths. It also converged faster in this maze (32 vs 73 episodes). I did not isolate the cause of the speed-up; a plausible explanation is that without a step penalty, only cells on paths to the goal acquire positive values, which makes the greedy choice cleaner early on. I treat this as a hypothesis.

**Reward scale matters less than ordering.** Making the wall penalty four times larger (-20) gave virtually the same behaviour as the baseline, and a goal reward of 100 sped up convergence (45 vs 73 episodes), likely because the goal signal stands out more against the step penalties.

### 6.6 Experiment B: hyperparameters

| Setting | Optimal (of 10) | Mean converge episode | Train steps (last 100) | Train success |
|---|---|---|---|---|
| alpha = 0.01 | 10 | 1144 | 14.7 | 1.00 |
| alpha = 0.1 (baseline) | 10 | 73 | 14.7 | 1.00 |
| alpha = 0.5 | 10 | 30 | 14.7 | 1.00 |
| alpha = 1.0 | 10 | 27 | 14.8 | 1.00 |
| gamma = 0.0 | 0 | none | 89.3 | 0.31 |
| gamma = 0.5 | 10 | 165 | 14.7 | 1.00 |
| gamma = 0.9 | 10 | 74 | 14.7 | 1.00 |
| gamma = 0.95 (baseline) | 10 | 73 | 14.7 | 1.00 |
| gamma = 0.99 | 10 | 74 | 14.7 | 1.00 |
| epsilon decay 0.90 | 10 | 113 | 14.7 | 1.00 |
| epsilon decay 0.99 | 10 | 102 | 14.7 | 1.00 |
| epsilon decay 0.995 (baseline) | 10 | 73 | 14.7 | 1.00 |
| epsilon decay 0.999 | 10 | 90 | 18.2 | 1.00 |
| epsilon decay 1.0 (no decay) | 10 | 143 | 97.4 | 0.10 |

**Learning rate.** A very small alpha (0.01) is about 15 times slower than the baseline. Larger values (0.5 and 1.0) converge fastest. alpha = 1.0 works only because this environment is **deterministic**: the same action always leads to the same result, so there is no noise to average out. In a stochastic environment, alpha = 1.0 would overwrite the estimate with every random outcome and be unstable.

**Discount factor.** gamma = 0 fails (0 of 10 optimal). The target is then just the immediate reward, so the +10 at the goal is never propagated back, and every free move looks equally good. For gamma between 0.9 and 0.99 results are nearly identical. gamma = 0.5 still works but takes more than twice as long (165 episodes). A likely explanation is that the goal reward is discounted by roughly 0.5^13 over the 14-step path, so it is almost invisible from the start cell. Longer paths therefore need a larger gamma.

**Exploration decay.** All decay rates yielded an optimal greedy policy, but they differ in how the agent *behaves* during training. With no decay (epsilon stays at 1.0) the policy is still learned, but training behaviour is poor (97.4 steps per episode, 10% success), since the agent never uses what it knows. With very slow decay (0.999) training episodes are longer (18.2 steps). A very fast decay (0.90) ends exploration after only about 30 episodes and converged slower (113). The baseline 0.995 had the lowest mean convergence time (73), but the differences between 0.99, 0.995 and 0.999 (73 to 102) are of the same order as the seed-to-seed spread (50 to 130 for the baseline), so I do not claim that one of them is clearly best.

## 7. Observations

1. **Knowing versus behaving.** The greedy policy is optimal after about 50 to 130 episodes, while training performance only plateaus when epsilon bottoms out near episode 600. Learning and behaviour are separate: with no epsilon decay, the policy is correct but the agent still acts randomly.
2. **Reward design is critical.** The no-wall-penalty case shows that a plausible-looking reward function can produce a degenerate optimum. The agent does exactly what the rewards say.
3. **Discounting does real work.** It propagates goal information backwards (gamma = 0 fails) and it also makes shorter paths preferable even without a step penalty.
4. **Success rate is a weak metric** in a small maze with a generous step limit. Path length and return reveal path quality.
5. **Results vary between seeds.** Convergence ranged from 50 to 130 episodes for the same settings, so conclusions need multiple runs.

## 8. Limitations

- **Small, fixed, deterministic maze.** Results (for example, that alpha = 1.0 works) may not transfer to larger or stochastic environments.
- **Tabular representation.** The Q-table grows with the number of states. It is trivial here (256 entries) but infeasible for very large or continuous state spaces, where function approximation (for example, neural networks as in Deep Q-Networks) is needed.
- **Sparse reward.** The agent only receives a strong signal at the goal. In larger mazes, random exploration would rarely reach it, and learning would slow down sharply.
- **One maze, ten seeds.** Differences between similar settings (for example, the epsilon decay rates) are within the run-to-run variation and should not be over-interpreted. I report means over seeds but did not compute confidence intervals.
- **Convergence measured every 10 episodes**, so reported convergence episodes are rounded up to multiples of 10.
- **Hypotheses not tested.** The explanations for the faster convergence without a step penalty and for the slow convergence at gamma = 0.5 are plausible but were not verified directly.

## 9. Conclusion

A tabular Q-Learning agent with epsilon-greedy exploration learns to solve the maze from rewards alone. It found the shortest 14-step path in every one of ten independent runs, usually within about 73 episodes. The experiments show which design choices matter most: the **relative ordering of rewards** (a missing wall penalty breaks learning entirely), a **non-zero discount factor** (gamma = 0 breaks learning), and a **sufficiently large learning rate**. Other choices, such as the exact reward scale or epsilon decay rate, have a smaller effect on the final policy. The main extensions I would pursue are larger and stochastic mazes (the included maze generator supports this), a comparison with SARSA (on-policy learning), and deep Q-learning for larger state spaces.

## 10. How to reproduce

See [README.md](README.md). In short:

```bash
pip install -r requirements.txt
python -m src.demo                              # figures and GIFs
python -m experiments.stage6_eval               # multi-seed evaluation
python -m experiments.stage7_experiments        # reward and hyperparameter experiments
```