"""Stage 7: change ONE thing at a time, run many seeds, compare.

Run from the repo root:  python -m experiments.stage7_experiments
"""
import numpy as np
import matplotlib.pyplot as plt
from src.maze_env import MazeEnv
from src.evaluate import run_experiment, first_optimal_checkpoint, shortest_path_length
from src.visualize import moving_average

N_SEEDS, EPISODES, EVAL_EVERY = 10, 1500, 10

# Each group: name -> {label: (env_kwargs, agent_kwargs)}.  The baseline is always first.
GROUPS = {
    "reward_structure": {
        "baseline (goal 10, step -1, wall -5)": ({}, {}),
        "no step penalty (0)":                  ({"step_penalty": 0.0}, {}),
        "small step penalty (-0.1)":            ({"step_penalty": -0.1}, {}),
        "no wall penalty (0)":                  ({"wall_penalty": 0.0}, {}),
        "huge wall penalty (-20)":              ({"wall_penalty": -20.0}, {}),
        "big goal reward (100)":                ({"goal_reward": 100.0}, {}),
    },
    "learning_rate_alpha": {
        "alpha 0.01": ({}, {"alpha": 0.01}),
        "alpha 0.1 (baseline)": ({}, {"alpha": 0.1}),
        "alpha 0.5": ({}, {"alpha": 0.5}),
        "alpha 1.0": ({}, {"alpha": 1.0}),
    },
    "discount_gamma": {
        "gamma 0.0": ({}, {"gamma": 0.0}),
        "gamma 0.5": ({}, {"gamma": 0.5}),
        "gamma 0.9": ({}, {"gamma": 0.9}),
        "gamma 0.95 (baseline)": ({}, {"gamma": 0.95}),
        "gamma 0.99": ({}, {"gamma": 0.99}),
    },
    "exploration_decay": {
        "decay 0.90": ({}, {"epsilon_decay": 0.90}),
        "decay 0.99": ({}, {"epsilon_decay": 0.99}),
        "decay 0.995 (baseline)": ({}, {"epsilon_decay": 0.995}),
        "decay 0.999": ({}, {"epsilon_decay": 0.999}),
        "decay 1.0 (never)": ({}, {"epsilon_decay": 1.0}),
    },
}


def run_config(env_kw, agent_kw):
    return [run_experiment(s, EPISODES, EVAL_EVERY, env_kw, agent_kw) for s in range(N_SEEDS)]


def summarize(runs):
    final_opt = np.mean([r["checkpoints"][-1]["optimal"] for r in runs])
    conv = [first_optimal_checkpoint(r["checkpoints"], EVAL_EVERY) for r in runs]
    conv_ok = [c for c in conv if c is not None]
    late_steps = np.mean([np.mean(r["history"]["steps"][-100:]) for r in runs])
    late_succ = np.mean([np.mean(r["history"]["success"][-100:]) for r in runs])
    return {
        "optimal_seeds": final_opt,
        "converge_mean": np.mean(conv_ok) if conv_ok else float("nan"),
        "converge_n": len(conv_ok),
        "train_steps_last100": late_steps,
        "train_success_last100": late_succ,
    }


def plot_group(name, results, optimal_steps):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x_eval = np.arange(1, EPISODES // EVAL_EVERY + 1) * EVAL_EVERY
    W = 50
    x_tr = np.arange(W - 1, EPISODES)
    for label, runs in results.items():
        frac = np.mean([[c["optimal"] for c in r["checkpoints"]] for r in runs], axis=0)
        axes[0].plot(x_eval, frac, label=label)
        steps = np.mean([moving_average(r["history"]["steps"], W) for r in runs], axis=0)
        axes[1].plot(x_tr, steps, label=label)
    axes[0].set_title("Fraction of seeds with an optimal greedy policy")
    axes[0].set_xlabel("Episode"); axes[0].set_ylim(-0.05, 1.05)
    axes[1].set_title(f"Training steps per episode (mean of {N_SEEDS} seeds, smoothed)")
    axes[1].set_xlabel("Episode"); axes[1].set_yscale("log")
    axes[1].axhline(optimal_steps, color="black", linestyle="--", linewidth=1)
    axes[0].legend(fontsize=8)
    fig.suptitle(name.replace("_", " "))
    fig.tight_layout()
    fig.savefig(f"results/stage7_{name}.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    opt = shortest_path_length(MazeEnv())
    print(f"Shortest path on this maze: {opt} steps | {N_SEEDS} seeds x {EPISODES} episodes\n")
    lines = []
    for gname, configs in GROUPS.items():
        print(f"=== {gname} ===")
        header = f"{'setting':40s} | optimal | converge ep (n) | train steps | train success"
        print(header); print("-" * len(header))
        results = {}
        lines.append(f"\n### {gname}\n\n| Setting | Optimal (of {N_SEEDS}) | Mean converge episode | Train steps (last 100) | Train success (last 100) |\n|---|---|---|---|---|")
        for label, (ekw, akw) in configs.items():
            runs = run_config(ekw, akw)
            results[label] = runs
            s = summarize(runs)
            print(f"{label:40s} | {s['optimal_seeds']*N_SEEDS:4.0f}/{N_SEEDS} | {s['converge_mean']:8.0f} ({s['converge_n']:2d}) | {s['train_steps_last100']:11.1f} | {s['train_success_last100']:.2f}")
            lines.append(f"| {label} | {s['optimal_seeds']*N_SEEDS:.0f} | {s['converge_mean']:.0f} | {s['train_steps_last100']:.1f} | {s['train_success_last100']:.2f} |")
        plot_group(gname, results, opt)
        print()
    with open("results/stage7_summary.md", "w") as f:
        f.write("\n".join(lines))
    print("Saved plots results/stage7_*.png and results/stage7_summary.md")
