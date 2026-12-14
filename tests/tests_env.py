from src.maze_env import MazeEnv

env = MazeEnv()
state = env.reset()
print("start state:", state, "| n_states:", env.n_states)

# 1) Walk the known solution path: right, right, down, down, right x3, down, down
path = [3, 3, 1, 1, 3, 3, 3, 1, 1]
total = 0
for a in path:
    state, r, done, info = env.step(a)
    total += r
    print(f"{env.ACTION_NAMES[a]:>5} -> pos={env.agent_pos}, reward={r}, done={done}")
print("total reward:", total, info)

# 2) Wall / boundary bump
env.reset()
_, r, _, _ = env.step(0)   # up from (0,0) -> outside the grid
print("bump reward:", r, "| pos still", env.agent_pos)

# 3) Step-limit truncation
env = MazeEnv(max_steps=3)
env.reset()
for _ in range(3):
    _, _, done, info = env.step(0)
print("truncated:", info)