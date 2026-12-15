import matplotlib.pyplot as plt
from src.maze_env import MazeEnv
from src.agent import QLearningAgent
from src.train import train, run_greedy
from src import visualize as viz

env = MazeEnv()
agent = QLearningAgent(env.n_states, env.n_actions, seed=42)

path_b, ok_b, ret_b = run_greedy(env, agent)          # before training
history = train(env, agent, episodes=1000)
path_a, ok_a, ret_a = run_greedy(env, agent)          # after training

viz.plot_before_after(env, path_b, ok_b, ret_b, path_a, ok_a, ret_a,
                      save_path="results/before_after.png")
viz.plot_training(history, window=50, save_path="results/training_curves.png")
viz.plot_q_values(env, agent, save_path="results/q_values.png")
viz.animate_path(env, path_b, "results/before.gif", title="Before training")
viz.animate_path(env, path_a, "results/after.gif", title="After training")
plt.show()