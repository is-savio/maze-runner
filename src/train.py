import numpy as np
from src.maze_env import MazeEnv
from src.agent import QLearningAgent


def train(env, agent, episodes=2000, log_every=200):
    history = {"rewards": [], "steps": [], "success": []}

    for ep in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action = agent.choose_action(state)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, info["reached_goal"])
            state = next_state
            total_reward += reward

        agent.decay_epsilon()
        history["rewards"].append(total_reward)
        history["steps"].append(env.steps)
        history["success"].append(info["reached_goal"])

        if (ep + 1) % log_every == 0:
            recent = slice(-log_every, None)
            print(f"ep {ep + 1:5d} | eps {agent.epsilon:.3f} | "
                  f"avg reward {np.mean(history['rewards'][recent]):7.2f} | "
                  f"avg steps {np.mean(history['steps'][recent]):6.1f} | "
                  f"success {np.mean(history['success'][recent]):.2f}")
    return history


def run_greedy(env, agent):
    """Play one episode with no exploration. Returns (path, reached_goal, total_reward)."""
    state = env.reset()
    path = [env.agent_pos]
    total_reward, done = 0.0, False
    while not done:
        action = agent.choose_action(state, greedy=True)
        state, reward, done, info = env.step(action)
        path.append(env.agent_pos)
        total_reward += reward
    return path, info["reached_goal"], total_reward


if __name__ == "__main__":
    env = MazeEnv()
    agent = QLearningAgent(env.n_states, env.n_actions, seed=42)

    path, ok, ret = run_greedy(env, agent)
    print(f"BEFORE training: reached={ok}, steps={len(path) - 1}, return={ret}")

    history = train(env, agent, episodes=2000)

    path, ok, ret = run_greedy(env, agent)
    print(f"AFTER training:  reached={ok}, steps={len(path) - 1}, return={ret}")
    print("path:", path)