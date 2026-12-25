"""Generate a random, solvable n x n maze and print it ready to paste into maze_env.py.

Usage (from the repo root):
    python -m src.maze_maker 8                      # 8x8, default wall density
    python -m src.maze_maker 10 --density 0.3       # more walls
    python -m src.maze_maker 10 --seed 7            # reproducible maze
    python -m src.maze_maker 10 --preview           # also show a picture
    python -m src.maze_maker 10 --save results/maze10.png
"""
import argparse
import numpy as np
from src.maze_env import MazeEnv
from src.evaluate import shortest_path_length


def generate_maze(n, density=0.25, seed=None, max_tries=10000):
    """Random n x n grid (0 = free, 1 = wall) where start (0,0) can reach goal (n-1,n-1)."""
    if n < 2:
        raise ValueError("n must be at least 2")
    if not 0 <= density < 1:
        raise ValueError("density must be in [0, 1)")
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        grid = (rng.random((n, n)) < density).astype(int)
        grid[0, 0] = 0                    # start must be free
        grid[n - 1, n - 1] = 0            # goal must be free
        if shortest_path_length(MazeEnv(grid=grid)) is not None:
            return grid
    raise RuntimeError(f"No solvable maze found in {max_tries} tries. Lower --density.")


def format_maze(grid, name="DEFAULT_MAZE"):
    """Turn the grid into a Python list literal you can paste into maze_env.py."""
    rows = ",\n".join("    [" + ", ".join(str(v) for v in row) + "]" for row in grid)
    return f"{name} = [\n{rows},\n]"


def main():
    p = argparse.ArgumentParser(description="Random solvable maze generator")
    p.add_argument("n", type=int, help="grid size (n x n)")
    p.add_argument("--density", type=float, default=0.25, help="fraction of cells that are walls (default 0.25)")
    p.add_argument("--seed", type=int, default=None, help="seed for a reproducible maze")
    p.add_argument("--preview", action="store_true", help="show the maze in a window")
    p.add_argument("--save", type=str, default=None, help="save a picture to this path")
    args = p.parse_args()

    grid = generate_maze(args.n, args.density, args.seed)
    env = MazeEnv(grid=grid, max_steps=3 * args.n * args.n)

    print(format_maze(grid))
    print(f"\nsize: {args.n}x{args.n} | start: (0, 0) | goal: ({args.n - 1}, {args.n - 1})")
    print(f"walls: {int(grid.sum())} of {grid.size} cells ({grid.mean():.0%})")
    print(f"shortest path (BFS): {shortest_path_length(env)} steps")
    print(f"suggested max_steps: {3 * args.n * args.n}")

    if args.preview or args.save:
        import matplotlib.pyplot as plt
        from src.visualize import draw_maze
        fig, ax = plt.subplots(figsize=(5, 5))
        draw_maze(ax, env, title=f"{args.n}x{args.n} maze")
        if args.save:
            fig.savefig(args.save, dpi=150)
        if args.preview:
            plt.show()


if __name__ == "__main__":
    main()