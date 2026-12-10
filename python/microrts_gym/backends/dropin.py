"""Drop-in bot-only replacement for ``gym_microrts.MicroRTSGridModeVecEnv``.

This keeps the old Gym-MicroRTS constructor/step/reset/get_action_mask surface
but uses the Rust engine. Self-play is intentionally not implemented.
"""

from __future__ import annotations

from itertools import cycle
from pathlib import Path

import numpy as np

try:  # gym_microrts used the old gym API; gymnasium is the fallback here.
    import gym
    from gym import spaces
except ImportError:  # pragma: no cover - depends on the environment
    import gymnasium as gym
    from gymnasium import spaces

from .common import make_env, raw_rewards, resolve_ai, resolve_map_path, winner_of


class MicroRTSGridModeVecEnv:
    metadata = {"render.modes": ["human", "rgb_array"], "video.frames_per_second": 150}

    def __init__(
        self,
        num_selfplay_envs,
        num_bot_envs,
        partial_obs=False,
        max_steps=2000,
        render_theme=2,
        frame_skip=0,
        ai2s=[],
        map_paths=["maps/10x10/basesTwoWorkers10x10.xml"],
        reward_weight=np.array([0.0, 1.0, 0.0, 0.0, 0.0, 5.0]),
        cycle_maps=[],
        autobuild=True,
        jvm_args=[],
        seed=None,
    ):
        if int(num_selfplay_envs) != 0:
            raise NotImplementedError("the Rust adapter is bot-only; use num_selfplay_envs=0")
        self.num_selfplay_envs = 0
        self.num_bot_envs = int(num_bot_envs)
        self.num_envs = self.num_bot_envs
        if self.num_bot_envs != len(ai2s):
            raise ValueError("for each bot environment, one ai2 must be provided")
        self.partial_obs = bool(partial_obs)
        self.max_steps = int(max_steps)
        self.render_theme = render_theme
        self.frame_skip = frame_skip
        self.ai2s = list(ai2s)
        self.ai_names = [resolve_ai(ai) for ai in self.ai2s]
        self.seed = int(seed) if seed is not None else None
        self.reward_weight = np.asarray(reward_weight, dtype=np.float32)
        self.microrts_path = Path(__file__).resolve().parents[3]

        if len(map_paths) == 1:
            self.map_paths = [resolve_map_path(map_paths[0]) for _ in range(self.num_envs)]
        elif len(map_paths) == self.num_envs:
            self.map_paths = [resolve_map_path(path) for path in map_paths]
        else:
            raise ValueError("provide one map or one map per environment")
        self.cycle_maps = [resolve_map_path(path) for path in cycle_maps]
        self.next_map = cycle(self.cycle_maps)

        self.envs = [
            make_env(
                self.map_paths[index],
                self.ai_names[index],
                self.max_steps,
                self.partial_obs,
                self.seed,
                self.reward_weight,
            )
            for index in range(self.num_envs)
        ]
        first = self.envs[0]
        self.height = first.height
        self.width = first.width
        self.channels = first.channels
        self.cells = self.height * self.width
        self.action_space_dims = list(first.action_dims)
        self.action_dims = tuple(self.action_space_dims)
        self.action_dim = len(self.action_space_dims)
        self.mask_dim = first.action_mask_values

        self.num_planes = [5, 5, 3, 8, 6, 2]
        if self.partial_obs:
            self.num_planes += [1, 1]
        self.num_planes_len = len(self.num_planes)
        self.num_planes_prefix_sum = [0]
        for count in self.num_planes:
            self.num_planes_prefix_sum.append(self.num_planes_prefix_sum[-1] + count)

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.height, self.width, self.channels),
            dtype=np.int32,
        )
        self.action_space = spaces.MultiDiscrete(
            np.tile(np.asarray(self.action_space_dims, dtype=np.int64), self.cells)
        )
        self.action_plane_space = spaces.MultiDiscrete(self.action_space_dims)
        self.source_unit_idxs = np.tile(
            np.arange(self.cells), (self.num_envs, 1)
        ).reshape(self.num_envs, self.cells, 1)

        self.rfs = [
            "win_loss",
            "resource_gather",
            "produce_worker",
            "produce_building",
            "attack",
            "produce_combat",
        ]
        self.action_mask = np.zeros(
            (self.num_envs, self.cells, self.mask_dim), dtype=np.int32
        )
        self.source_unit_mask = np.zeros((self.num_envs, self.cells), dtype=np.int32)
        self._pending_actions = None
        self.reset()

    def _refresh(self, index: int) -> None:
        env = self.envs[index]
        self.action_mask[index] = env.action_mask().reshape(self.cells, self.mask_dim)
        self.source_unit_mask[index] = env.source_mask().reshape(self.cells)

    def reset(self):
        observations = []
        for index, env in enumerate(self.envs):
            observation, _ = env.reset()
            observations.append(np.asarray(observation, dtype=np.int32))
            self._refresh(index)
        return np.stack(observations)

    def step_async(self, actions):
        self._pending_actions = np.asarray(actions, dtype=np.int64).reshape(
            self.num_envs, self.cells, -1
        )

    def step_wait(self):
        if self._pending_actions is None:
            raise RuntimeError("step_wait called before step_async")
        return self.step(self._pending_actions)

    def step(self, actions):  # noqa: F811 - keep old Gym-MicroRTS surface
        actions = np.asarray(actions, dtype=np.int64).reshape(
            self.num_envs, self.cells, self.action_dim
        )
        observations = []
        rewards = np.empty(self.num_envs, dtype=np.float32)
        dones = np.empty(self.num_envs, dtype=bool)
        infos = []
        for index, (env, action) in enumerate(zip(self.envs, actions)):
            observation, reward, terminated, truncated, info = env.step(
                action.reshape(-1)
            )
            done = bool(terminated or truncated)
            infos.append(
                {
                    "raw_rewards": raw_rewards(info),
                    "winner": winner_of(info),
                    "truncated": bool(truncated),
                }
            )
            if done:
                if self.cycle_maps:
                    self.map_paths[index] = next(self.next_map)
                    self.envs[index] = make_env(
                        self.map_paths[index],
                        self.ai_names[index],
                        self.max_steps,
                        self.partial_obs,
                        self.seed,
                        self.reward_weight,
                    )
                    observation, _ = self.envs[index].reset()
                else:
                    observation, _ = env.reset()
            self._refresh(index)
            observations.append(np.asarray(observation, dtype=np.int32))
            rewards[index] = reward
            dones[index] = done
        return np.stack(observations), rewards, dones, infos

    def get_action_mask(self):
        for index in range(self.num_envs):
            self._refresh(index)
        return self.action_mask

    def close(self):
        for env in self.envs:
            env.close()

    def render(self, *args, **kwargs):
        raise NotImplementedError("the Rust backend is headless")
