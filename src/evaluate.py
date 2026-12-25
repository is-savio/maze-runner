from collections import deque
import numpy as np
from src.maze_env import MazeEnv
from src.agent import QLearningAgent
from src.train import train, run_greedy


def shortest_path_length(env):
    """BFS from start to goal. Returns number of steps, or None if unreachable."""
    queue = deque([(env.start, 0)])
    seen = {env.start}
    while queue:
        (r, c), dist = queue.popleft()
        if (r, c) == env.goal:
            return dist
        for dr, dc in env.ACTIONS.values():
            nr, nc = r + dr, c + dc
            if env._is_free(nr, nc) and (nr, nc) not in seen:
                seen.add((nr, nc))
                queue.append(((nr, nc), dist + 1))
    return None


def evaluate_greedy(env, agent, optimal_steps):
    """Run the greedy policy once. Returns a dict of metrics."""
    path, reached, ret = run_greedy(env, agent)
    steps = len(path) - 1
    return {"reached": reached, "steps": steps, "return": ret,
            "optimal": reached and steps == optimal_steps}


def run_experiment(seed, episodes=1000, eval_every=10, env_kwargs=None, agent_kwargs=None):
    """Train one agent, pausing every `eval_every` episodes to test the greedy policy."""
    env = MazeEnv(**(env_kwargs or {}))
    agent = QLearningAgent(env.n_states, env.n_actions, seed=seed, **(agent_kwargs or {}))
    opt = shortest_path_length(env)

    history = {"rewards": [], "steps": [], "success": []}
    checkpoints = []                      # (episodes_done, eval dict)
    for _ in range(episodes // eval_every):
        h = train(env, agent, episodes=eval_every, log_every=10**9)   # silent chunk
        for k in history:
            history[k].extend(h[k])
        checkpoints.append(evaluate_greedy(env, agent, opt))
    return {"history": history, "checkpoints": checkpoints, "agent": agent, "env": env}


def first_optimal_checkpoint(checkpoints, eval_every):
    """Episodes after which greedy was optimal AND stayed optimal. None if never."""
    flags = [c["optimal"] for c in checkpoints]
    for i in range(len(flags)):
        if all(flags[i:]):
            return (i + 1) * eval_every
    return None