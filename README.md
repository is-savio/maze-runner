# Maze Runner: Training an AI Agent with Q-Learning

A reinforcement learning agent that learns to navigate a grid maze from the top-left corner to the bottom-right corner **by trial and error only**. Nobody tells it which path to take. It receives rewards and penalties and gradually learns a policy using tabular **Q-Learning** with an epsilon-greedy exploration strategy.

| Before training | After training |
|---|---|
| ![before](results/before.gif) | ![after](results/after.gif) |

Before training, the agent wanders randomly, bumps into walls, and times out (100 steps, return -204). After training it takes the shortest possible route (14 steps, return -3).

![before and after](results/before_after.png)

## Features

- Grid-world environment with walls, start, goal, and configurable rewards (`src/maze_env.py`)
- Tabular Q-Learning agent with epsilon-greedy exploration and random tie-breaking (`src/agent.py`)
- Training loop and greedy evaluation rollout (`src/train.py`)
- Visualizations with Matplotlib: maze, path, animated GIFs, learning curves, Q-value heatmap (`src/visualize.py`)
- Evaluation tools: BFS shortest path, multi-seed evaluation, convergence detection (`src/evaluate.py`)
- Random solvable maze generator (`src/maze_maker.py`)
- Experiments on reward structure and hyperparameters (`experiments/`)

## Project structure

```
maze-runner/
├── src/
│   ├── __init__.py
│   ├── maze_env.py        # environment: grid, actions, rewards, step()/reset()
│   ├── agent.py           # Q-learning agent
│   ├── train.py           # training loop and greedy rollout
│   ├── visualize.py       # all plotting and animation functions
│   ├── evaluate.py        # BFS optimum, multi-seed evaluation helpers
│   ├── maze_maker.py      # random solvable maze generator (CLI)
│   └── demo.py            # before/after demo, produces most figures
├── experiments/
│   ├── __init__.py
│   ├── stage6_eval.py     # 10-seed evaluation of the baseline agent
│   └── stage7_experiments.py  # reward and hyperparameter experiments
├── tests/
│   ├── __init__.py
│   └── test_env.py        # environment sanity checks
├── results/               # generated plots, GIFs, summary tables
├── REPORT.md              # technical report
├── requirements.txt
└── README.md
```

## Installation

Requires Python 3.9 or newer.

```bash
git clone <your-repo-url>
cd maze-runner

# create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\activate

pip install -r requirements.txt
```

`requirements.txt` contains only `numpy` and `matplotlib` (GIF export uses Pillow, which Matplotlib installs automatically).

## How to run

Run everything from the repository root, using `python -m` so that imports resolve.

| Goal | Command | Output |
|---|---|---|
| Check the environment | `python -m tests.test_env` | prints and asserts checks |
| Train and print the before/after result | `python -m src.train` | training log, final greedy path |
| Full demo with all figures | `python -m src.demo` | `results/before_after.png`, `training_curves.png`, `q_values.png`, `before.gif`, `after.gif` |
| Evaluate across 10 seeds | `python -m experiments.stage6_eval` | `results/stage6_evaluation.png` plus console summary |
| Reward and hyperparameter experiments | `python -m experiments.stage7_experiments` | `results/stage7_*.png`, `results/stage7_summary.md` |
| Generate a random maze | `python -m src.maze_maker 10 --seed 7 --preview` | prints a grid to paste into `maze_env.py` |

Make sure the `results/` folder exists before running the scripts that save figures. Experiments take about one to two minutes.

## Changing the maze

Edit `DEFAULT_MAZE` in `src/maze_env.py` (0 = free cell, 1 = wall). The start is `(0, 0)` and the goal defaults to the bottom-right corner. Or generate a random solvable maze:

```bash
python -m src.maze_maker 10 --seed 7
```

and paste the printed `DEFAULT_MAZE` into `maze_env.py`. For larger mazes, raise `max_steps` (the generator suggests `3 * n * n`). The Q-table depends on the maze, so retrain after any change.

## Default configuration

| Setting | Value |
|---|---|
| Maze | 8 x 8, 13 walls, shortest path 14 steps |
| Rewards | goal +10, each step -1, wall bump -5 |
| Learning rate (alpha) | 0.1 |
| Discount factor (gamma) | 0.95 |
| Epsilon | 1.0 decaying by 0.995 per episode to a floor of 0.05 |
| Max steps per episode | 100 |
| Episodes | 2000 (training demo) / 1500 (experiments) |

## Results summary

- The agent finds the **optimal 14-step path in 10 of 10 random seeds**.
- The greedy policy becomes optimal after about **73 episodes on average (range 50 to 130)**, although the training reward curve only flattens around episode 600, when epsilon reaches its floor.
- Removing the wall penalty makes the agent **fail completely** (it learns to stand still bumping into a wall), and gamma = 0 also fails. Details are in [REPORT.md](REPORT.md).

![training curves](results/training_curves.png)

## Reproducibility

All randomness goes through `numpy.random.default_rng(seed)`. Running the same script with the same seed gives identical results. Experiments average over 10 seeds (0 to 9).

## Documentation

The full technical report (theory, reward system, implementation, hyperparameters, experiments, limitations) is in [REPORT.md](REPORT.md).