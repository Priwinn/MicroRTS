"""Behavior-preserving Gymnasium-style Rust backend (bot only).

This does not try to be a drop-in class. It keeps the original Gym-MicroRTS
observation/action/reward/mask semantics while returning Gymnasium 5-tuples.
"""

from __future__ import annotations

from collections import deque
from itertools import cycle
from pathlib import Path

import gymnasium as gym
import numpy as np

from .common import make_env, raw_rewards, resolve_ai, resolve_map_path, winner_of


class MicroRTSVecEnv:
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
        cycle_maps: list[str] | None = None,
        window_games: int = 100,
    ):
        self.num_envs = int(num_envs)
        self.opponent = resolve_ai(opponent)
        self.max_steps = int(max_steps)
        self.partial_obs = bool(partial_obs)
        self.reward_weights = reward_weights
        self.seed = int(seed) if seed is not None else None
        self.rolling = deque(maxlen=window_games)
        self.cycle_maps = [resolve_map_path(path) for path in (cycle_maps or [])]
        self.next_map = cycle(self.cycle_maps)
        self.map_paths = [resolve_map_path(map_path) for _ in range(self.num_envs)]
        self.envs = [
            make_env(
                self.map_paths[index],
                self.opponent,
                self.max_steps,
                self.partial_obs,
                self.seed,
                self.reward_weights,
            )
            for index in range(self.num_envs)
        ]
        first = self.envs[0]
        self.height = first.height
        self.width = first.width
        self.channels = first.channels
        self.cells = self.height * self.width
        self.action_dims = tuple(first.action_dims)
        self.mask_dim = first.action_mask_values
        self.action_plane_space = gym.spaces.MultiDiscrete(self.action_dims)
        self.action_space = gym.spaces.MultiDiscrete(
            np.tile(np.asarray(self.action_dims, dtype=np.int64), self.cells)
        )
        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,
            shape=(self.height, self.width, self.channels),
            dtype=np.int32,
        )
        self.obs = np.empty(
            (self.num_envs, self.height, self.width, self.channels), dtype=np.int32
        )
        self.mask = np.empty(
            (self.num_envs, self.cells, self.mask_dim), dtype=np.uint8
        )
        self.source = np.empty((self.num_envs, self.cells), dtype=np.uint8)
        self.reset()

    def _refresh(self, index: int) -> None:
        env = self.envs[index]
        self.mask[index] = env.action_mask().reshape(self.cells, self.mask_dim)
        self.source[index] = env.source_mask().reshape(self.cells)

    def reset(self, *, seed=None, options=None):
        if seed is not None and int(seed) != self.seed:
            self.seed = int(seed)
            for index, env in enumerate(self.envs):
                env.close()
                self.envs[index] = make_env(
                    self.map_paths[index],
                    self.opponent,
                    self.max_steps,
                    self.partial_obs,
                    self.seed,
                    self.reward_weights,
                )
        observations = []
        for index, env in enumerate(self.envs):
            observation, _ = env.reset()
            self.obs[index] = np.asarray(observation, dtype=np.int32)
            self._refresh(index)
            observations.append(self.obs[index])
        return np.stack(observations), [{} for _ in range(self.num_envs)]

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.int64).reshape(
            self.num_envs, self.cells, len(self.action_dims)
        )
        observations = []
        rewards = np.empty(self.num_envs, dtype=np.float32)
        terminated = np.empty(self.num_envs, dtype=bool)
        truncated = np.empty(self.num_envs, dtype=bool)
        infos = []

        for index, (env, action) in enumerate(zip(self.envs, actions)):
            observation, reward, term, trunc, info = env.step(action.reshape(-1))
            done = bool(term or trunc)
            infos.append(
                {
                    "raw_rewards": raw_rewards(info),
                    "winner": winner_of(info),
                    "truncated": bool(trunc),
                }
            )
            if term:
                self.rolling.append(winner_of(info))
            elif trunc:
                self.rolling.append(-1)
            if done:
                if self.cycle_maps:
                    self.map_paths[index] = next(self.next_map)
                    self.envs[index] = make_env(
                        self.map_paths[index],
                        self.opponent,
                        self.max_steps,
                        self.partial_obs,
                        self.seed,
                        self.reward_weights,
                    )
                    observation, _ = self.envs[index].reset()
                else:
                    observation, _ = env.reset()
            self.obs[index] = np.asarray(observation, dtype=np.int32)
            self._refresh(index)
            observations.append(self.obs[index])
            rewards[index] = reward
            terminated[index] = term
            truncated[index] = trunc

        return np.stack(observations), rewards, terminated, truncated, infos

    def action_mask(self):
        for index in range(self.num_envs):
            self._refresh(index)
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
