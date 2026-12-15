import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def draw_maze(ax, env, path=None, title=None):
    """Draw walls, start, goal and (optionally) a path on the given Axes."""
    ax.imshow(env.grid, cmap="gray_r", vmin=0, vmax=1)   # 0 = white, 1 = black

    # light grid lines between cells
    ax.set_xticks(np.arange(-0.5, env.n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.n_rows, 1), minor=True)
    ax.grid(which="minor", color="lightgray", linewidth=1)
    ax.set_xticks([])
    ax.set_yticks([])

    # start and goal: note x = column, y = row
    ax.scatter(env.start[1], env.start[0], c="green", s=250, marker="o", zorder=3)
    ax.scatter(env.goal[1], env.goal[0], c="gold", s=350, marker="*",
               edgecolors="black", zorder=3)

    if path is not None:
        cols = [p[1] for p in path]
        rows = [p[0] for p in path]
        ax.plot(cols, rows, color="red", linewidth=2.5, marker="o",
                markersize=5, alpha=0.8, zorder=2)
    if title:
        ax.set_title(title)


def moving_average(x, window):
    x = np.asarray(x, dtype=float)
    return np.convolve(x, np.ones(window) / window, mode="valid")


def plot_training(history, window=50, save_path=None):
    """Three panels: reward, steps, success rate per episode (raw + smoothed)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    series = [
        ("Episode reward", history["rewards"]),
        ("Steps per episode", history["steps"]),
        ("Success rate", history["success"]),
    ]
    for ax, (name, data) in zip(axes, series):
        data = np.asarray(data, dtype=float)
        ax.plot(data, alpha=0.25, color="tab:blue", label="raw")
        smooth = moving_average(data, window)
        ax.plot(np.arange(window - 1, len(data)), smooth, color="tab:red",
                label=f"moving avg ({window})")
        ax.set_title(name)
        ax.set_xlabel("Episode")
        ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_before_after(env, path_before, ok_before, ret_before,
                      path_after, ok_after, ret_after, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    draw_maze(axes[0], env, path_before,
              f"BEFORE training\nreached={ok_before}, steps={len(path_before)-1}, return={ret_before:.0f}")
    draw_maze(axes[1], env, path_after,
              f"AFTER training\nreached={ok_after}, steps={len(path_after)-1}, return={ret_after:.0f}")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def animate_path(env, path, save_path, title="Agent", fps=3):
    """Save a GIF of the agent walking along `path`."""
    fig, ax = plt.subplots(figsize=(5, 5))

    def update(frame):
        ax.clear()
        draw_maze(ax, env, path[: frame + 1], f"{title} - step {frame}")
        r, c = path[frame]
        ax.scatter(c, r, c="blue", s=200, zorder=4)   # the agent itself

    anim = FuncAnimation(fig, update, frames=len(path), interval=1000 // fps)
    anim.save(save_path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def plot_q_values(env, agent, save_path=None):
    """Heatmap of max Q per cell, with an arrow for the greedy action."""
    q = agent.q_table.reshape(env.n_rows, env.n_cols, env.n_actions)
    v = q.max(axis=2).astype(float)
    v[env.grid == 1] = np.nan                      # hide walls
    v[env.goal] = np.nan                           # goal is terminal: no Q to show
    arrows = {0: (0, -0.3), 1: (0, 0.3), 2: (-0.3, 0), 3: (0.3, 0)}  # (dx, dy)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(v, cmap="viridis")
    fig.colorbar(im, ax=ax, label="max Q(s, a)")
    for r in range(env.n_rows):
        for c in range(env.n_cols):
            if env.grid[r, c] == 0 and (r, c) != env.goal:
                dx, dy = arrows[int(np.argmax(q[r, c]))]
                ax.arrow(c, r, dx, dy, head_width=0.12, color="white")
    ax.set_title("Learned values and greedy policy")
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig