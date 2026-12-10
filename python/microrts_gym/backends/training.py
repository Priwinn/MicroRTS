"""Common training-facing adapter for the three bot-only backends."""

from __future__ import annotations

from collections import deque

import numpy as np

from .behavior import MicroRTSVecEnv
from .dropin import MicroRTSGridModeVecEnv
from .fast import FastMicroRTSVecEnv


class TrainingEnv:
    """Expose the arrays and 2-tuple step used by the PPO example."""

    def __init__(
        self,
        backend: str,
        *,
        map_path: str,
        num_envs: int,
        opponent: str,
        max_steps: int,
        partial_obs: bool,
        reward_weights: np.ndarray | None,
        seed: int | None,
        reference_dynamics: bool,
        window_games: int = 100,
    ) -> None:
        self.backend = backend
        self.num_envs = int(num_envs)
        self.reference_dynamics = bool(reference_dynamics)
        self.rolling = deque(maxlen=window_games)

        if backend == "dropin":
            self.env = MicroRTSGridModeVecEnv(
                num_selfplay_envs=0,
                num_bot_envs=self.num_envs,
                partial_obs=partial_obs,
                max_steps=max_steps,
                ai2s=[opponent] * self.num_envs,
                map_paths=[map_path],
                reward_weight=(
                    np.asarray(reward_weights, dtype=np.float32)
                    if reward_weights is not None
                    else np.array([10.0, 1.0, 1.0, 0.2, 1.0, 4.0])
                ),
                seed=seed,
            )
        elif backend == "behavior":
            self.env = MicroRTSVecEnv(
                map_path,
                self.num_envs,
                opponent=opponent,
                max_steps=max_steps,
                partial_obs=partial_obs,
                reward_weights=reward_weights,
                seed=seed,
                window_games=window_games,
            )
        elif backend == "fast":
            self.env = FastMicroRTSVecEnv(
                map_path,
                self.num_envs,
                opponent=opponent,
                max_steps=max_steps,
                partial_obs=partial_obs,
                reward_weights=reward_weights,
                seed=seed,
                reference_dynamics=reference_dynamics,
                window_games=window_games,
            )
        else:
            raise ValueError(f"unknown backend {backend!r}")

        self.height = self.env.height
        self.width = self.env.width
        self.channels = self.env.channels
        self.cells = self.env.cells
        self.action_dims = tuple(self.env.action_dims)
        self.mask_dim = self.env.mask_dim
        self.obs = np.empty(
            (self.num_envs, self.height, self.width, self.channels), dtype=np.uint8
        )
        self.mask = np.empty(
            (self.num_envs, self.cells, self.mask_dim), dtype=np.uint8
        )
        self.source = np.empty((self.num_envs, self.cells), dtype=np.uint8)
        self.reset()

    def _set_buffers(self, obs, mask, source) -> None:
        self.obs[:] = np.asarray(obs, dtype=np.uint8)
        self.mask[:] = np.asarray(mask, dtype=np.uint8).reshape(
            self.num_envs, self.cells, self.mask_dim
        )
        self.source[:] = np.asarray(source, dtype=np.uint8).reshape(
            self.num_envs, self.cells
        )

    def reset(self):
        if self.backend == "dropin":
            obs = self.env.reset()
            mask = self.env.get_action_mask()
            source = self.env.source_unit_mask
        elif self.backend == "behavior":
            obs, _ = self.env.reset()
            mask = self.env.action_mask()
            source = self.env.source
        else:
            obs = self.env.reset()
            mask = self.env.mask
            source = self.env.source
        self._set_buffers(obs, mask, source)
        return self.obs

    def step(self, actions):
        if self.backend == "dropin":
            obs, rewards, dones, infos = self.env.step(actions)
            for index, info in enumerate(infos):
                if dones[index]:
                    self.rolling.append(
                        -1 if info.get("truncated") else int(info.get("winner", -1))
                    )
            self._set_buffers(obs, self.env.get_action_mask(), self.env.source_unit_mask)
        elif self.backend == "behavior":
            obs, rewards, terminated, truncated, infos = self.env.step(actions)
            dones = np.logical_or(terminated, truncated)
            for index, info in enumerate(infos):
                if dones[index]:
                    self.rolling.append(
                        -1 if truncated[index] else int(info.get("winner", -1))
                    )
            self._set_buffers(obs, self.env.action_mask(), self.env.source)
        else:
            rewards, dones = self.env.step(actions)
            self.obs[:] = self.env.obs
            self.mask[:] = self.env.mask
            self.source[:] = self.env.source
        return rewards, dones

    def rolling_winrate(self):
        if self.backend == "fast":
            return self.env.rolling_winrate()
        total = len(self.rolling)
        if total == 0:
            return None
        wins = sum(1 for winner in self.rolling if winner == 0)
        losses = sum(1 for winner in self.rolling if winner == 1)
        return wins / total, wins, losses, total - wins - losses

    def close(self):
        self.env.close()
