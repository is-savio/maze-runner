import numpy as np

# 0 = free cell, 1 = wall
DEFAULT_MAZE = [
    [0, 0, 0, 0, 0, 1, 0, 0],
    [1, 1, 0, 0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0],
    [1, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0, 0],
]



class MazeEnv:
    # action id -> (row change, column change)
    ACTIONS = {
        0: (-1, 0),   # up
        1: (1, 0),    # down
        2: (0, -1),   # left
        3: (0, 1),    # right
    }
    ACTION_NAMES = ["up", "down", "left", "right"]

    def __init__(self, grid=None, start=(0, 0), goal=None, max_steps=100,
                 goal_reward=10.0, step_penalty=-1.0, wall_penalty=-5.0):
        self.grid = np.array(DEFAULT_MAZE if grid is None else grid)
        self.n_rows, self.n_cols = self.grid.shape
        self.start = start
        self.goal = goal if goal is not None else (self.n_rows - 1, self.n_cols - 1)
        self.max_steps = max_steps

        # reward structure (kept as parameters so Stage 7 experiments are easy)
        self.goal_reward = goal_reward
        self.step_penalty = step_penalty
        self.wall_penalty = wall_penalty

        self.n_states = self.n_rows * self.n_cols
        self.n_actions = len(self.ACTIONS)

        self.agent_pos = self.start
        self.steps = 0


    # ---------- helpers ----------
    def _to_state(self, pos):
        """(row, col) -> single integer index."""
        return pos[0] * self.n_cols + pos[1]

    def _to_pos(self, state):
        """Integer index -> (row, col). Reverse of _to_state."""
        return divmod(state, self.n_cols)

    def _is_free(self, r, c):
        """True if (r, c) is inside the grid and not a wall."""
        inside = 0 <= r < self.n_rows and 0 <= c < self.n_cols
        return inside and self.grid[r, c] == 0

    # ---------- the RL interface ----------
    def reset(self):
        self.agent_pos = self.start
        self.steps = 0
        return self._to_state(self.agent_pos)

    def step(self, action):
        r, c = self.agent_pos
        dr, dc = self.ACTIONS[action]
        new_r, new_c = r + dr, c + dc
        self.steps += 1

        if self._is_free(new_r, new_c):
            self.agent_pos = (new_r, new_c)
            reward = self.step_penalty
        else:
            reward = self.wall_penalty      # bumped: position unchanged

        reached_goal = self.agent_pos == self.goal
        if reached_goal:
            reward = self.goal_reward

        truncated = (not reached_goal) and self.steps >= self.max_steps
        done = reached_goal or truncated
        info = {"reached_goal": reached_goal, "truncated": truncated}
        return self._to_state(self.agent_pos), reward, done, info