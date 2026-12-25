import numpy as np
import matplotlib.pyplot as plt
from src.evaluate import run_experiment, first_optimal_checkpoint, shortest_path_length
from src.maze_env import MazeEnv
from src.visualize import moving_average

N_SEEDS, EPISODES, EVAL_EVERY = 10, 1000, 10
print("Shortest possible path (BFS):", shortest_path_length(MazeEnv()), "steps")

runs = [run_experiment(s, EPISODES, EVAL_EVERY) for s in range(N_SEEDS)]

# ---- final greedy performance per seed ----
final = [r["checkpoints"][-1] for r in runs]
print("\nFinal greedy policy per seed:")
for s, f in enumerate(final):
    print(f"  seed {s}: reached={f['reached']} steps={f['steps']} return={f['return']:.1f} optimal={f['optimal']}")
print(f"Optimal in {sum(f['optimal'] for f in final)}/{N_SEEDS} seeds")

conv = [first_optimal_checkpoint(r["checkpoints"], EVAL_EVERY) for r in runs]
print("Episodes until greedy policy is optimal (and stays):", conv)
ok = [c for c in conv if c is not None]
print(f"  mean = {np.mean(ok):.0f}, min = {min(ok)}, max = {max(ok)}")

# ---- plots ----
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
x_eval = np.arange(1, EPISODES // EVAL_EVERY + 1) * EVAL_EVERY

# (a) training reward, mean +- std across seeds
W = 50
R = np.array([moving_average(r["history"]["rewards"], W) for r in runs])
x = np.arange(W - 1, EPISODES)
axes[0].plot(x, R.mean(0), color="tab:red", label="mean over seeds")
axes[0].fill_between(x, R.mean(0) - R.std(0), R.mean(0) + R.std(0), alpha=0.25, color="tab:red", label="± 1 std")
axes[0].set_title("Training reward (smoothed, 10 seeds)"); axes[0].set_xlabel("Episode"); axes[0].legend()

# (b) fraction of seeds with an optimal greedy policy
opt_frac = np.mean([[c["optimal"] for c in r["checkpoints"]] for r in runs], axis=0)
axes[1].plot(x_eval, opt_frac, color="tab:green")
axes[1].set_title("Fraction of seeds whose greedy policy is optimal")
axes[1].set_xlabel("Episode"); axes[1].set_ylim(-0.05, 1.05)

# (c) greedy steps per seed
for r in runs:
    axes[2].plot(x_eval, [c["steps"] for c in r["checkpoints"]], alpha=0.4)
axes[2].axhline(10, color="black", linestyle="--", label="optimal = 10")
axes[2].set_title("Greedy path length per seed"); axes[2].set_xlabel("Episode"); axes[2].set_yscale("log"); axes[2].legend()
fig.tight_layout(); fig.savefig("results/stage6_evaluation.png", dpi=130)