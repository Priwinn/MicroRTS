"""Fast Rust-backed Gym-RTS environment.

The native module is ``microrts_gym._native``; this package provides the
Gymnasium wrapper, a simple vector env, and access to the Rust AI registry.
"""

from __future__ import annotations

import secrets
from typing import Any, Iterable, Sequence

import gymnasium as gym
import numpy as np

from . import _native
from .sampling import sample_active_actions

__all__ = [
    "MicroRTSEnv",
    "MicroRTSVecEnv",
    "Agent",
    "run_match",
    "list_agents",
    "sample_active_actions",
    "version",
]

Agent = _native.Agent
run_match = _native.run_match
list_agents = _native.list_agents
version = _native.version


class MicroRTSEnv(gym.Env):
    """Single-agent microRTS environment.

    Actions use the Gym-RTS compact layout: ``(height, width, 7)`` values per
    step (action type, move, harvest, return, produce direction, produce type,
    attack target). The action mask has the full 78-value per-cell layout.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        map_path: str = "maps/8x8/basesWorkers8x8.xml",
        *,
        max_steps: int = 2000,
        partial_obs: bool = False,
        opponent: str = "passive",
        seed: int | None = None,
        utt_version: int = 1,
        conflict_policy: int = 1,
        agent_player: int = 0,
        reward_weights: Sequence[float] | None = None,
    ) -> None:
        self._args = dict(
            map_path=map_path,
            max_steps=max_steps,
            partial_obs=partial_obs,
            opponent=opponent,
            utt_version=utt_version,
            conflict_policy=conflict_policy,
            agent_player=agent_player,
            reward_weights=None if reward_weights is None else list(map(float, reward_weights)),
        )
        self._seed = int(seed) if seed is not None else secrets.randbits(63)
        self._env = _native.GymRtsEnv(seed=self._seed, **self._args)

        height = int(self._env.height)
        width = int(self._env.width)
        channels = int(self._env.channels)
        self.height = height
        self.width = width
        self.channels = channels
        self._dims = [int(value) for value in self._env.action_dims]
        self.action_mask_values = int(sum(self._dims))

        self.observation_space = gym.spaces.Box(
            low=0,
            high=1,
            shape=(height, width, channels),
            dtype=np.uint8,
        )
        self.action_space = gym.spaces.MultiDiscrete(
            np.tile(np.asarray(self._dims, dtype=np.int64), height * width)
        )

    def _rebuild(self, seed: int) -> None:
        self._seed = int(seed)
        self._env = _native.GymRtsEnv(seed=self._seed, **self._args)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None and int(seed) != self._seed:
            self._rebuild(int(seed))
        observation = np.asarray(self._env.reset(), dtype=np.uint8).reshape(
            self.height, self.width, self.channels
        )
        return observation, {}

    def step(self, action):
        flat = np.asarray(action, dtype=np.int64).reshape(-1)
        expected = self.height * self.width * 7
        if flat.size != expected:
            raise ValueError(f"action has {flat.size} values, expected {expected}")
        observation, reward, terminated, truncated, info = self._env.step(flat)
        observation = np.asarray(observation, dtype=np.uint8).reshape(
            self.height, self.width, self.channels
        )
        return observation, float(reward), bool(terminated), bool(truncated), info

    def action_mask(self) -> np.ndarray:
        """Full per-cell action mask, shape ``(h, w, 78)`` for UTT v1."""
        return np.asarray(self._env.action_mask(), dtype=np.uint8).reshape(
            self.height, self.width, self.action_mask_values
        )

    def source_mask(self) -> np.ndarray:
        """Per-cell mask of agent units that can act, shape ``(h, w)``."""
        return np.asarray(self._env.source_mask(), dtype=np.uint8).reshape(
            self.height, self.width
        )

    def observation(self) -> np.ndarray:
        return np.asarray(self._env.observation(), dtype=np.uint8).reshape(
            self.height, self.width, self.channels
        )

    @property
    def action_dims(self) -> tuple[int, ...]:
        """Per-cell action component sizes, e.g. ``(6, 4, 4, 4, 4, 7, 49)``."""
        return tuple(self._dims)

    @property
    def time(self) -> int:
        return int(self._env.time)

    @property
    def winner(self) -> int:
        return int(self._env.winner)

    def render(self):
        raise NotImplementedError("the Rust environment is headless")

    def close(self) -> None:
        pass


class MicroRTSVecEnv:
    """Minimal sequential vector env over independent :class:`MicroRTSEnv`s."""

    def __init__(self, envs: Iterable[MicroRTSEnv]) -> None:
        self.envs = list(envs)
        if not self.envs:
            raise ValueError("at least one environment is required")
        self.num_envs = len(self.envs)

    def reset(self):
        observations = []
        infos = []
        for env in self.envs:
            observation, info = env.reset()
            observations.append(observation)
            infos.append(info)
        return np.stack(observations), infos

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.int64)
        if actions.shape[0] != self.num_envs:
            raise ValueError(f"expected {self.num_envs} action batches, got {actions.shape[0]}")
        observations = []
        rewards = []
        terminated = []
        truncated = []
        infos = []
        for env, action in zip(self.envs, actions):
            observation, reward, done, cut, info = env.step(action)
            observations.append(observation)
            rewards.append(reward)
            terminated.append(done)
            truncated.append(cut)
            infos.append(info)
        return (
            np.stack(observations),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(terminated, dtype=bool),
            np.asarray(truncated, dtype=bool),
            infos,
        )

    def action_mask(self):
        return np.stack([env.action_mask() for env in self.envs])

    def source_mask(self):
        return np.stack([env.source_mask() for env in self.envs])

    def close(self) -> None:
        for env in self.envs:
            env.close()
