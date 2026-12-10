"""Speed-oriented bot-only Rust vector environment.

This keeps the Rust Gym-RTS semantics but not every Gym-MicroRTS training
detail. It uses preallocated uint8 buffers, per-environment reset, and a
minimal ``(rewards, dones)`` step surface.
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np

from .common import make_env, resolve_ai, resolve_map_path, winner_of


class FastMicroRTSVecEnv:
    metadata = {"render_modes": []}

    def __init__(
        self,
        map_path: str = "maps/16x16/basesWorkers16x16.xml",
        num_envs: int = 1,
        *,
        opponent: str = "CoacAIJava",
        max_steps: int = 2000,
        partial_obs: bool = False,
        reward_weights: np.ndarray | None = None,
        seed: int | None = None,
        reference_dynamics: bool = False,
        window_games: int = 100,
    ):
        self.num_envs = int(num_envs)
        self.opponent = resolve_ai(opponent)
        self.max_steps = int(max_steps)
        self.partial_obs = bool(partial_obs)
        self.reward_weights = reward_weights
        self.reference_dynamics = bool(reference_dynamics)
        self.seed = int(seed) if seed is not None else None
        self.rolling = deque(maxlen=window_games)
        self.map_path = resolve_map_path(map_path)
        if self.seed is None:
            seeds = [None] * self.num_envs
        elif self.reference_dynamics:
            seeds = [self.seed] * self.num_envs
        else:
            seeds = [self.seed + index for index in range(self.num_envs)]
        self.envs = [
            make_env(
                self.map_path,
                self.opponent,
                self.max_steps,
                self.partial_obs,
                env_seed,
                self.reward_weights,
            )
            for env_seed in seeds
        ]
        first = self.envs[0]
        self.height = first.height
        self.width = first.width
        self.channels = first.channels
        self.cells = self.height * self.width
        self.action_dims = tuple(first.action_dims)
        self.mask_dim = first.action_mask_values
        self.obs = np.empty(
            (self.num_envs, self.height, self.width, self.channels), dtype=np.uint8
        )
        self.mask = np.empty(
            (self.num_envs, self.cells, self.mask_dim), dtype=np.uint8
        )
        self.source = np.empty((self.num_envs, self.cells), dtype=np.uint8)
        self.action_plane_space = gym.spaces.MultiDiscrete(self.action_dims)
        self.action_space = gym.spaces.MultiDiscrete(
            np.tile(np.asarray(self.action_dims, dtype=np.int64), self.cells)
        )
        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,
            shape=(self.height, self.width, self.channels),
            dtype=np.uint8,
        )
        self.reset()

    def _refresh(self, index: int) -> None:
        env = self.envs[index]
        self.mask[index] = env.action_mask().reshape(self.cells, self.mask_dim)
        self.source[index] = env.source_mask().reshape(self.cells)

    def reset(self):
        for index, env in enumerate(self.envs):
            self.obs[index], _ = env.reset()
            self._refresh(index)
        return self.obs

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.int64).reshape(
            self.num_envs, self.cells, len(self.action_dims)
        )
        rewards = np.empty(self.num_envs, dtype=np.float32)
        dones = np.empty(self.num_envs, dtype=bool)
        for index, (env, action) in enumerate(zip(self.envs, actions)):
            observation, reward, terminated, truncated, info = env.step(
                action.reshape(-1)
            )
            if terminated:
                self.rolling.append(winner_of(info))
            elif truncated:
                self.rolling.append(-1)
            if terminated or truncated:
                observation, _ = env.reset()
            self.obs[index] = observation
            self._refresh(index)
            rewards[index] = reward
            dones[index] = bool(terminated or truncated)
        return rewards, dones

    def action_mask(self):
        return self.mask

    def source_mask(self):
        return self.source

    def rolling_winrate(self):
        total = len(self.rolling)
        if total == 0:
            return None
        wins = sum(1 for winner in self.rolling if winner == 0)
        losses = sum(1 for winner in self.rolling if winner == 1)
        return wins / total, wins, losses, total - wins - losses

    def close(self):
        for env in self.envs:
            env.close()
