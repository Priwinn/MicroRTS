"""Minimal GPU PPO example for the Rust Gym-RTS environment.

The example demonstrates two Python-side optimizations that matter for the
Gym-RTS action space:

* sample only source cells, and sample them on the CPU (the active set is
  usually a handful of cells per environment, so CUDA sampling overhead
  dominates);
* use a large PPO minibatch (the full rollout by default) to amortize
  per-minibatch Python and CUDA launch overhead.

The default configuration also changes PPO dynamics relative to a
minibatch-512 baseline: full-rollout updates, per-env auto-reset, independent
seeds and active-cell loss normalization. See the "Training dynamics" section
in ``docs/ai/gym/GYM_RTS.md``.

Pass ``--reference-dynamics`` to keep the baseline PPO settings (minibatch 512,
shuffled epochs, reset-all, uniform seeding, batch-mean losses) while retaining
the dynamics-neutral CPU sampler and buffer improvements.

Usage:
    python python/examples/ppo.py
    python python/examples/ppo.py --reference-dynamics
    python python/examples/ppo.py --envs 16 --rollout 32 --updates 4
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.distributions import Categorical
except ImportError as exc:  # pragma: no cover - example dependency check
    raise SystemExit("this example needs PyTorch: pip install torch") from exc

from microrts_gym import MicroRTSEnv, sample_active_actions


@dataclass
class Config:
    map_path: str = "maps/16x16/basesWorkers16x16.xml"
    opponent: str = "CoacAI"
    num_envs: int = 32
    rollout: int = 64
    updates: int = 8
    epochs: int = 2
    minibatch: int = 0  # 0 means one full-rollout minibatch
    width: int = 32
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 0
    reference_dynamics: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class Policy(nn.Module):
    def __init__(self, channels: int, action_dims: tuple[int, ...], width: int) -> None:
        super().__init__()
        self.action_dims = action_dims
        self.conv1 = nn.Conv2d(channels, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        self.heads = nn.ModuleList([nn.Linear(width, dim) for dim in action_dims])
        self.value = nn.Linear(width, 1)

    def forward(self, observations: torch.Tensor):
        features = F.relu(self.conv1(observations))
        features = F.relu(self.conv2(features))
        height, width = features.shape[-2:]
        features = features.permute(0, 2, 3, 1).reshape(
            observations.shape[0], height * width, -1
        )
        logits = [head(features) for head in self.heads]
        value = self.value(features.mean(dim=1)).squeeze(-1)
        return logits, value


class Batch(NamedTuple):
    observations: torch.Tensor
    masks: torch.Tensor
    sources: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    last_value: torch.Tensor
    mean_active_cells: float


class VecEnv:
    """Auto-resetting vector wrapper over independent Rust environments."""

    def __init__(self, config: Config) -> None:
        self.reference_dynamics = config.reference_dynamics
        seeds = (
            [config.seed] * config.num_envs
            if self.reference_dynamics
            else [config.seed + index for index in range(config.num_envs)]
        )
        self.envs = [
            MicroRTSEnv(
                config.map_path,
                opponent=config.opponent,
                max_steps=1_000_000,
                seed=seed,
            )
            for seed in seeds
        ]
        self.num_envs = len(self.envs)
        first = self.envs[0]
        self.height = first.height
        self.width = first.width
        self.channels = first.channels
        self.cells = self.height * self.width
        self.action_dims = first.action_dims
        self.mask_dim = first.action_mask_values
        self.obs = np.empty(
            (self.num_envs, self.height, self.width, self.channels), dtype=np.uint8
        )
        self.mask = np.empty((self.num_envs, self.cells, self.mask_dim), dtype=np.uint8)
        self.source = np.empty((self.num_envs, self.cells), dtype=np.uint8)
        self.reset()

    def reset(self) -> None:
        for index, env in enumerate(self.envs):
            self.obs[index], _ = env.reset()
            self._refresh_masks(index, env)

    def _refresh_masks(self, index: int, env: MicroRTSEnv) -> None:
        self.mask[index] = env.action_mask().reshape(self.cells, self.mask_dim)
        self.source[index] = env.source_mask().reshape(self.cells)

    def step(self, actions: np.ndarray):
        rewards = np.empty(self.num_envs, dtype=np.float32)
        dones = np.empty(self.num_envs, dtype=bool)
        for index, (env, action) in enumerate(zip(self.envs, actions)):
            observation, reward, terminated, truncated, _ = env.step(action.reshape(-1))
            done = bool(terminated or truncated)
            if done and not self.reference_dynamics:
                observation, _ = env.reset()
            self.obs[index] = observation
            self._refresh_masks(index, env)
            rewards[index] = reward
            dones[index] = done
        if self.reference_dynamics and dones.any():
            # Match the baseline benchmark: reset every lane when any ends.
            self.reset()
            dones[:] = True
        return rewards, dones


def sample_actions(policy, env: VecEnv, rng: np.random.Generator):
    """Forward once, gather active rows, then sample them with NumPy."""
    device = next(policy.parameters()).device
    active = np.flatnonzero(env.source.reshape(-1))
    active_index = torch.from_numpy(active).to(device)
    with torch.inference_mode():
        observations = (
            torch.from_numpy(env.obs).permute(0, 3, 1, 2).to(device).float()
        )
        logits, value = policy(observations)
        active_logits = (
            torch.cat(
                [
                    logits[head]
                    .reshape(env.num_envs * env.cells, dim)[active_index]
                    for head, dim in enumerate(env.action_dims)
                ],
                dim=-1,
            )
            .cpu()
            .numpy()
        )
    active_actions, active_log_probs = sample_active_actions(
        active_logits,
        env.mask.reshape(-1, env.mask_dim)[active],
        env.action_dims,
        rng=rng,
    )
    actions = np.zeros((env.num_envs * env.cells, len(env.action_dims)), dtype=np.int64)
    actions[active] = active_actions
    log_probs = np.bincount(
        active // env.cells, weights=active_log_probs, minlength=env.num_envs
    ).astype(np.float32)
    return actions.reshape(env.num_envs, env.cells, -1), log_probs, value


def collect(policy, env: VecEnv, config: Config, rng: np.random.Generator) -> Batch:
    device = next(policy.parameters()).device
    steps, envs = config.rollout, config.num_envs
    observations = np.empty(
        (steps, envs, env.height, env.width, env.channels), dtype=np.uint8
    )
    masks = np.empty((steps, envs, env.cells, env.mask_dim), dtype=np.uint8)
    sources = np.empty((steps, envs, env.cells), dtype=np.uint8)
    actions = np.empty((steps, envs, env.cells, len(env.action_dims)), dtype=np.int64)
    log_probs = np.empty((steps, envs), dtype=np.float32)
    values = np.empty((steps, envs), dtype=np.float32)
    rewards = np.empty((steps, envs), dtype=np.float32)
    dones = np.empty((steps, envs), dtype=bool)
    active_total = 0

    for step in range(steps):
        observations[step] = env.obs
        masks[step] = env.mask
        sources[step] = env.source
        active_total += int(env.source.sum())
        actions[step], log_probs[step], value = sample_actions(policy, env, rng)
        values[step] = value.cpu().numpy()
        rewards[step], dones[step] = env.step(actions[step])

    with torch.inference_mode():
        last_observation = (
            torch.from_numpy(env.obs).permute(0, 3, 1, 2).to(device).float()
        )
        _, last_value = policy(last_observation)

    return Batch(
        observations=(
            torch.from_numpy(observations).permute(0, 1, 4, 2, 3).to(device).float()
        ),
        masks=torch.from_numpy(masks).to(device).bool(),
        sources=torch.from_numpy(sources).to(device).bool().reshape(steps * envs, -1),
        actions=torch.from_numpy(actions).to(device),
        log_probs=torch.from_numpy(log_probs).to(device),
        values=torch.from_numpy(values).to(device),
        rewards=torch.from_numpy(rewards).to(device),
        dones=torch.from_numpy(dones).to(device),
        last_value=last_value,
        mean_active_cells=active_total / steps / envs,
    )


def ppo_update(policy, optimizer, batch: Batch, env: VecEnv, config: Config) -> None:
    device = next(policy.parameters()).device
    steps, envs = config.rollout, config.num_envs
    total = steps * envs

    advantages = torch.zeros(steps, envs, device=device)
    gae = torch.zeros(envs, device=device)
    next_value = batch.last_value
    for step in reversed(range(steps)):
        nonterminal = 1.0 - batch.dones[step].float()
        delta = (
            batch.rewards[step]
            + config.gamma * next_value * nonterminal
            - batch.values[step]
        )
        gae = delta + config.gamma * config.gae_lambda * nonterminal * gae
        advantages[step] = gae
        next_value = batch.values[step]
    returns = advantages + batch.values
    advantages = advantages.reshape(-1)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    returns = returns.reshape(-1)

    observations = batch.observations.reshape(total, *batch.observations.shape[2:])
    masks = batch.masks.reshape(total, env.cells, env.mask_dim)
    actions = batch.actions.reshape(total, env.cells, len(env.action_dims))
    log_probs = batch.log_probs.reshape(total)

    minibatch = 512 if config.reference_dynamics else (config.minibatch or total)
    epochs = 2 if config.reference_dynamics else config.epochs
    for _ in range(epochs):
        order = (
            torch.randperm(total, device=device)
            if config.reference_dynamics
            else None
        )
        for start in range(0, total, minibatch):
            end = min(start + minibatch, total)
            index = order[start:end] if order is not None else slice(start, end)
            source = batch.sources[index].reshape(-1)
            active = source.nonzero(as_tuple=False).squeeze(1)
            active_mask = masks[index].reshape(-1, env.mask_dim)[active]
            active_action = actions[index].reshape(-1, len(env.action_dims))[active]
            active_env = active // env.cells

            logits, new_values = policy(observations[index])
            new_log_probs = torch.zeros(end - start, device=device)
            entropy = torch.zeros(end - start, device=device)
            offset = 0
            for head, dim in enumerate(env.action_dims):
                head_logits = logits[head].reshape((end - start) * env.cells, dim)[active]
                distribution = Categorical(
                    logits=masked_logits(
                        head_logits, active_mask[:, offset : offset + dim]
                    )
                )
                new_log_probs.index_add_(
                    0, active_env, distribution.log_prob(active_action[:, head])
                )
                entropy.index_add_(0, active_env, distribution.entropy())
                offset += dim

            ratio = torch.exp(new_log_probs - log_probs[index])
            advantage = advantages[index]
            surrogate = torch.min(
                ratio * advantage,
                torch.clamp(ratio, 1.0 - config.clip, 1.0 + config.clip) * advantage,
            )
            value_loss = F.mse_loss(new_values, returns[index])
            if config.reference_dynamics:
                policy_loss = -surrogate.mean()
                entropy_mean = entropy.mean()
            else:
                active_env_mask = torch.zeros(
                    end - start, dtype=torch.bool, device=device
                )
                active_env_mask[active_env] = True
                if active_env_mask.any():
                    policy_loss = -surrogate[active_env_mask].mean()
                    entropy_mean = entropy.sum() / active.numel()
                else:
                    policy_loss = torch.zeros((), device=device)
                    entropy_mean = torch.zeros((), device=device)
            loss = (
                policy_loss
                + config.value_coef * value_loss
                - config.entropy_coef * entropy_mean
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, -1e9)


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", dest="map_path", default=Config.map_path)
    parser.add_argument("--opponent", default=Config.opponent)
    parser.add_argument("--envs", dest="num_envs", type=int, default=Config.num_envs)
    parser.add_argument("--rollout", type=int, default=Config.rollout)
    parser.add_argument("--updates", type=int, default=Config.updates)
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument(
        "--minibatch",
        type=int,
        default=Config.minibatch,
        help="0 uses one minibatch per rollout (recommended)",
    )
    parser.add_argument("--width", type=int, default=Config.width)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--device", default=Config.device)
    parser.add_argument(
        "--reference-dynamics",
        action="store_true",
        help="keep the original PPO dynamics: minibatch 512, shuffled epochs, "
        "reset-all, uniform seeding and batch-mean losses; overrides "
        "--minibatch and --epochs",
    )
    return Config(**vars(parser.parse_args()))


def main() -> None:
    config = parse_args()
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    device = torch.device(config.device)

    env = VecEnv(config)
    policy = Policy(env.channels, env.action_dims, config.width).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)

    # Warm up CUDA kernels and the optimizer before timing.
    ppo_update(policy, optimizer, collect(policy, env, config, rng), env, config)
    if device.type == "cuda":
        torch.cuda.synchronize()

    rollout_seconds = 0.0
    update_seconds = 0.0
    for _ in range(config.updates):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        batch = collect(policy, env, config, rng)
        if device.type == "cuda":
            torch.cuda.synchronize()
        collected = time.perf_counter()
        ppo_update(policy, optimizer, batch, env, config)
        if device.type == "cuda":
            torch.cuda.synchronize()
        finished = time.perf_counter()
        rollout_seconds += collected - start
        update_seconds += finished - collected

    elapsed = rollout_seconds + update_seconds
    steps = config.updates * config.rollout * config.num_envs
    effective_minibatch = (
        512
        if config.reference_dynamics
        else (config.minibatch or config.rollout * config.num_envs)
    )
    print(
        f"device={device} preset={'reference' if config.reference_dynamics else 'fast'} "
        f"envs={config.num_envs} rollout={config.rollout} "
        f"epochs={2 if config.reference_dynamics else config.epochs} "
        f"minibatch={effective_minibatch} steps={steps} elapsed={elapsed:.3f}s "
        f"steps_per_sec={steps / elapsed:,.0f} "
        f"rollout_s={rollout_seconds:.3f} update_s={update_seconds:.3f} "
        f"active_cells_per_env={batch.mean_active_cells:.2f}"
    )


if __name__ == "__main__":
    main()
