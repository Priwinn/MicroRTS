"""Minimal GPU PPO example for the Rust Gym-RTS environment.

The example demonstrates two Python-side optimizations that matter for the
Gym-RTS action space:

* sample only source cells, and sample them on the CPU (the active set is
  usually a handful of cells per environment, so CUDA sampling overhead
  dominates);
* use a large PPO minibatch (the full rollout by default) to amortize
  per-minibatch Python and CUDA launch overhead.

The default configuration also changes PPO dynamics relative to a
minibatch-512 baseline: full-rollout updates, per-env auto-reset, optional
independent env seeds and active-cell loss normalization. See the "Training
dynamics" section in ``docs/ai/gym/GYM_RTS.md``.

Pass ``--reference-dynamics`` to use batch-mean losses, shuffled epochs and
uniform env seeds (when ``--env-seed`` is set). ``--minibatch 0`` keeps the
reference default of 512, and ``--epochs`` is respected, so paper settings
such as ``--minibatch 3072 --epochs 4`` can be selected.

The fast preset divides active-cell entropy by the batch size, so
``--entropy-coef`` keeps the paper's per-batch entropy scale. Use
``--train-hours`` for a wall-clock training budget and ``--eval-games`` to
measure the win rate against the configured opponent after training.

Usage:
    python python/examples/ppo.py
    python python/examples/ppo.py --reference-dynamics
    python python/examples/ppo.py --envs 16 --rollout 32 --updates 4
"""

from __future__ import annotations

import argparse
import time
from collections import deque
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
    opponent: str = "CoacAIJava"
    num_envs: int = 32
    rollout: int = 64
    max_steps: int = 2000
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
    env_seed: int | None = None
    reference_dynamics: bool = False
    backend: str = "native"
    train_hours: float = 0.0
    window_games: int = 100
    eval_games: int = 0
    eval_max_steps: int = 2000
    eval_seed: int = 10_000
    save_model: str = ""
    pinned_transfer: bool = True
    manual_entropy: bool = True
    fused_adam: bool = True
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


def build_optimizer(policy: Policy, config: Config, device: torch.device):
    kwargs = {"lr": config.learning_rate, "eps": 1e-5}
    if config.fused_adam and device.type == "cuda":
        try:
            return torch.optim.Adam(policy.parameters(), fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.Adam(policy.parameters(), **kwargs)


class Batch(NamedTuple):
    observations: torch.Tensor
    # Active cells are kept compact on the host: only these rows are needed by
    # the PPO loss, so the full mask/action tensors are never copied to the GPU.
    active_rows: torch.Tensor
    active_cells: torch.Tensor
    active_actions: torch.Tensor
    active_masks: torch.Tensor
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
        self.rolling = deque(maxlen=config.window_games)
        self.rolling_shaped = deque(maxlen=config.window_games)
        self.episode_returns = np.zeros(config.num_envs, dtype=np.float64)
        self.finished_winners: list[int] = []
        if config.env_seed is None:
            seeds = [None] * config.num_envs
        elif self.reference_dynamics:
            seeds = [config.env_seed] * config.num_envs
        else:
            seeds = [config.env_seed + index for index in range(config.num_envs)]
        self.envs = [
            MicroRTSEnv(
                config.map_path,
                opponent=config.opponent,
                max_steps=config.max_steps,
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
        self.episode_returns.fill(0.0)
        for index, env in enumerate(self.envs):
            self.obs[index], _ = env.reset()
            self._refresh_masks(index, env)

    def _refresh_masks(self, index: int, env: MicroRTSEnv) -> None:
        self.mask[index] = env.action_mask().reshape(self.cells, self.mask_dim)
        self.source[index] = env.source_mask().reshape(self.cells)

    def step(self, actions: np.ndarray):
        rewards = np.empty(self.num_envs, dtype=np.float32)
        dones = np.empty(self.num_envs, dtype=bool)
        self.finished_winners = []
        for index, (env, action) in enumerate(zip(self.envs, actions)):
            observation, reward, terminated, truncated, _ = env.step(action.reshape(-1))
            self.episode_returns[index] += float(reward)
            done = bool(terminated or truncated)
            if terminated:
                self.finished_winners.append(int(env.winner))
            elif truncated:
                # A max-step truncation is scored as a draw.
                self.finished_winners.append(-1)
            if done:
                self.rolling_shaped.append(float(self.episode_returns[index]))
                self.episode_returns[index] = 0.0
                observation, _ = env.reset()
            self.obs[index] = observation
            self._refresh_masks(index, env)
            rewards[index] = reward
            dones[index] = done
        self.rolling.extend(self.finished_winners)
        return rewards, dones

    def rolling_winrate(self):
        """Return (winrate, wins, losses, draws) over finished training games.

        Max-step truncations are included as draws.
        """
        total = len(self.rolling)
        if total == 0:
            return None
        wins = sum(1 for winner in self.rolling if winner == 0)
        losses = sum(1 for winner in self.rolling if winner == 1)
        return wins / total, wins, losses, total - wins - losses

    def rolling_shaped_return(self):
        """Mean shaped return over the last ``window_games`` finished games."""
        if not self.rolling_shaped:
            return None
        return float(np.mean(self.rolling_shaped))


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


def _concat_active(parts, width: int, dtype) -> torch.Tensor:
    if not parts:
        return torch.empty((0, width), dtype=dtype)
    return torch.from_numpy(np.concatenate(parts, axis=0))


def collect(policy, env: VecEnv, config: Config, rng: np.random.Generator) -> Batch:
    device = next(policy.parameters()).device
    steps, envs = config.rollout, config.num_envs
    cells = env.cells
    action_dim = len(env.action_dims)
    observation_shape = (steps, envs, env.height, env.width, env.channels)
    if config.pinned_transfer and device.type == "cuda":
        # Keep the rollout in pinned host memory so the single transfer at the
        # end of collection can run asynchronously.
        observation_storage = torch.empty(
            observation_shape, dtype=torch.uint8, pin_memory=True
        )
        observations = observation_storage.numpy()
    else:
        observation_storage = None
        observations = np.empty(observation_shape, dtype=np.uint8)
    log_probs = np.empty((steps, envs), dtype=np.float32)
    values = np.empty((steps, envs), dtype=np.float32)
    rewards = np.empty((steps, envs), dtype=np.float32)
    dones = np.empty((steps, envs), dtype=bool)
    active_rows: list[np.ndarray] = []
    active_cells: list[np.ndarray] = []
    active_actions: list[np.ndarray] = []
    active_masks: list[np.ndarray] = []
    active_total = 0

    for step in range(steps):
        observations[step] = env.obs
        source = env.source.reshape(-1)
        active = np.flatnonzero(source)
        if active.size:
            rows = step * envs + active // cells
            active_rows.append(rows.astype(np.int64))
            active_cells.append((active % cells).astype(np.int64))
            active_masks.append(env.mask.reshape(-1, env.mask_dim)[active])
        active_total += int(active.size)
        actions_step, log_probs[step], value = sample_actions(policy, env, rng)
        if active.size:
            active_actions.append(
                actions_step.reshape(-1, action_dim)[active]
            )
        values[step] = value.cpu().numpy()
        rewards[step], dones[step] = env.step(actions_step)

    with torch.inference_mode():
        last_observation = (
            torch.from_numpy(env.obs).permute(0, 3, 1, 2).to(device).float()
        )
        _, last_value = policy(last_observation)

    return Batch(
        observations=(
            (
                observation_storage
                if observation_storage is not None
                else torch.from_numpy(observations)
            )
            .permute(0, 1, 4, 2, 3)
            .to(device, non_blocking=True)
            .float()
        ),
        active_rows=torch.from_numpy(
            np.concatenate(active_rows) if active_rows else np.empty(0, dtype=np.int64)
        ),
        active_cells=torch.from_numpy(
            np.concatenate(active_cells) if active_cells else np.empty(0, dtype=np.int64)
        ),
        active_actions=_concat_active(active_actions, action_dim, torch.int64),
        active_masks=_concat_active(active_masks, env.mask_dim, torch.uint8).bool(),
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
    if not config.reference_dynamics:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    returns = returns.reshape(-1)

    observations = batch.observations.reshape(total, *batch.observations.shape[2:])
    log_probs = batch.log_probs.reshape(total)
    active_rows = batch.active_rows
    active_cells = batch.active_cells
    active_actions = batch.active_actions
    active_masks = batch.active_masks

    minibatch = config.minibatch or (512 if config.reference_dynamics else total)
    epochs = config.epochs
    for _ in range(epochs):
        order = torch.randperm(total) if config.reference_dynamics else None
        for start in range(0, total, minibatch):
            end = min(start + minibatch, total)
            if order is None:
                index_gpu = slice(start, end)
                lo = int(torch.searchsorted(active_rows, start))
                hi = int(torch.searchsorted(active_rows, end))
                selected = slice(lo, hi)
                local_rows = active_rows[lo:hi] - start
                local_cells = active_cells[lo:hi]
            else:
                index_cpu = order[start:end]
                index_gpu = index_cpu.to(device, non_blocking=True)
                row_to_local = torch.full((total,), -1, dtype=torch.long)
                row_to_local[index_cpu] = torch.arange(
                    end - start, dtype=torch.long
                )
                local = row_to_local[active_rows]
                selected = local >= 0
                local_rows = local[selected]
                local_cells = active_cells[selected]

            flat_local = (local_rows * env.cells + local_cells).to(
                device, non_blocking=True
            )
            active_env = local_rows.to(device, non_blocking=True)
            active_action = active_actions[selected].to(device, non_blocking=True)
            active_mask = active_masks[selected].to(device, non_blocking=True)

            logits, new_values = policy(observations[index_gpu])
            new_log_probs = torch.zeros(end - start, device=device)
            entropy = torch.zeros(end - start, device=device)
            if active_env.numel():
                offset = 0
                for head, dim in enumerate(env.action_dims):
                    head_logits = logits[head].reshape(
                        (end - start) * env.cells, dim
                    )[flat_local]
                    masked = masked_logits(
                        head_logits, active_mask[:, offset : offset + dim]
                    )
                    if config.manual_entropy:
                        head_log_probs = masked - torch.logsumexp(
                            masked, dim=-1, keepdim=True
                        )
                        chosen = head_log_probs.gather(
                            1, active_action[:, head].unsqueeze(1)
                        ).squeeze(1)
                        new_log_probs.index_add_(0, active_env, chosen)
                        head_probs = head_log_probs.exp()
                        head_entropy = -(head_probs * head_log_probs).sum(dim=-1)
                        entropy.index_add_(0, active_env, head_entropy)
                    else:
                        distribution = Categorical(logits=masked)
                        new_log_probs.index_add_(
                            0,
                            active_env,
                            distribution.log_prob(active_action[:, head]),
                        )
                        entropy.index_add_(0, active_env, distribution.entropy())
                    offset += dim

            ratio = torch.exp(new_log_probs - log_probs[index_gpu])
            advantage = advantages[index_gpu]
            if config.reference_dynamics:
                advantage = (advantage - advantage.mean()) / (
                    advantage.std() + 1e-8
                )
            surrogate = torch.min(
                ratio * advantage,
                torch.clamp(ratio, 1.0 - config.clip, 1.0 + config.clip) * advantage,
            )
            value_loss = 0.5 * F.mse_loss(new_values, returns[index_gpu])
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
                else:
                    policy_loss = torch.zeros((), device=device)
                # Divide by the batch size, not the active-cell count, so
                # --entropy-coef keeps the paper's per-batch entropy scale.
                entropy_mean = entropy.sum() / (end - start)
            loss = (
                policy_loss
                + config.value_coef * value_loss
                - config.entropy_coef * entropy_mean
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()


def evaluate(policy, config: Config, device: torch.device) -> None:
    """Play deterministic games against the configured opponent."""
    env = MicroRTSEnv(
        config.map_path,
        opponent=config.opponent,
        max_steps=config.eval_max_steps,
        seed=config.eval_seed,
    )
    cells = env.height * env.width
    mask_dim = env.action_mask_values
    action_dims = env.action_dims
    wins = losses = draws = 0
    shaped_returns: list[float] = []

    for game in range(config.eval_games):
        observation, _ = env.reset(seed=config.eval_seed + game)
        done = False
        episode_reward = 0.0
        while not done:
            source = env.source_mask().reshape(-1)
            active = np.flatnonzero(source)
            actions = np.zeros((cells, len(action_dims)), dtype=np.int64)
            if len(active):
                mask = env.action_mask().reshape(-1, mask_dim)
                active_index = torch.from_numpy(active).to(device)
                with torch.inference_mode():
                    observations = (
                        torch.from_numpy(observation)
                        .permute(2, 0, 1)
                        .to(device)
                        .float()
                        .unsqueeze(0)
                    )
                    logits, _ = policy(observations)
                    offset = 0
                    for head, dim in enumerate(action_dims):
                        head_logits = logits[head].reshape(cells, dim)[active_index]
                        head_mask = (
                            torch.from_numpy(mask[active, offset : offset + dim])
                            .to(device)
                            .bool()
                        )
                        chosen = head_logits.masked_fill(~head_mask, -1e9).argmax(dim=-1)
                        actions[active, head] = chosen.cpu().numpy()
                        offset += dim
            observation, reward, terminated, truncated, _ = env.step(
                actions.reshape(-1)
            )
            episode_reward += float(reward)
            done = bool(terminated or truncated)

        shaped_returns.append(episode_reward)
        if truncated and not terminated:
            draws += 1
        else:
            winner = int(env.winner)
            if winner == 0:
                wins += 1
            elif winner == 1:
                losses += 1
            else:
                draws += 1
        if (game + 1) % 10 == 0:
            print(
                f"eval_progress={game + 1}/{config.eval_games} "
                f"wins={wins} losses={losses} draws={draws} "
                f"shaped_return={np.mean(shaped_returns):.2f}",
                flush=True,
            )

    env.close()
    total = max(1, config.eval_games)
    mean_shaped = float(np.mean(shaped_returns)) if shaped_returns else 0.0
    print(
        f"eval_games={config.eval_games} wins={wins} losses={losses} "
        f"draws={draws} winrate={wins / total:.3f} "
        f"shaped_return={mean_shaped:.2f}",
        flush=True,
    )


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, -1e9)


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", dest="map_path", default=Config.map_path)
    parser.add_argument("--opponent", default=Config.opponent)
    parser.add_argument("--envs", dest="num_envs", type=int, default=Config.num_envs)
    parser.add_argument("--rollout", type=int, default=Config.rollout)
    parser.add_argument("--max-steps", type=int, default=Config.max_steps)
    parser.add_argument("--updates", type=int, default=Config.updates)
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument(
        "--minibatch",
        type=int,
        default=Config.minibatch,
        help="0 uses the mode default (full rollout for fast, 512 for reference)",
    )
    parser.add_argument("--width", type=int, default=Config.width)
    parser.add_argument("--lr", dest="learning_rate", type=float, default=Config.learning_rate)
    parser.add_argument("--gamma", type=float, default=Config.gamma)
    parser.add_argument("--gae-lambda", dest="gae_lambda", type=float, default=Config.gae_lambda)
    parser.add_argument("--clip", type=float, default=Config.clip)
    parser.add_argument("--entropy-coef", type=float, default=Config.entropy_coef)
    parser.add_argument("--value-coef", type=float, default=Config.value_coef)
    parser.add_argument("--max-grad-norm", type=float, default=Config.max_grad_norm)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument(
        "--env-seed",
        type=int,
        default=Config.env_seed,
        help="seed the Rust env/opponents; default is unseeded",
    )
    parser.add_argument("--device", default=Config.device)
    parser.add_argument(
        "--no-fused-adam",
        dest="fused_adam",
        action="store_false",
        help="use the standard Adam implementation instead of the CUDA fused one",
    )
    parser.add_argument(
        "--no-pinned-transfer",
        dest="pinned_transfer",
        action="store_false",
        help="use pageable host memory for the rollout transfer",
    )
    parser.add_argument(
        "--no-manual-entropy",
        dest="manual_entropy",
        action="store_false",
        help="use torch.distributions.Categorical instead of manual log-probs",
    )
    parser.add_argument(
        "--backend",
        choices=["native", "dropin", "behavior", "fast"],
        default=Config.backend,
        help="native Rust wrapper or one of the bot-only compatibility backends",
    )
    parser.add_argument(
        "--train-hours",
        type=float,
        default=Config.train_hours,
        help="stop training after this many hours (0 uses --updates)",
    )
    parser.add_argument(
        "--window-games",
        type=int,
        default=Config.window_games,
        help="rolling training win-rate window; 0 disables",
    )
    parser.add_argument("--eval-games", type=int, default=Config.eval_games)
    parser.add_argument("--eval-max-steps", type=int, default=Config.eval_max_steps)
    parser.add_argument("--eval-seed", type=int, default=Config.eval_seed)
    parser.add_argument("--save-model", default=Config.save_model)
    parser.add_argument(
        "--reference-dynamics",
        action="store_true",
        help="batch-mean losses, shuffled epochs and uniform seeding; "
        "--minibatch 0 keeps 512 and --epochs is respected",
    )
    return Config(**vars(parser.parse_args()))


def main() -> None:
    config = parse_args()
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    device = torch.device(config.device)

    if config.backend == "native":
        env = VecEnv(config)
    else:
        from microrts_gym.backends import TrainingEnv

        env = TrainingEnv(
            config.backend,
            map_path=config.map_path,
            num_envs=config.num_envs,
            opponent=config.opponent,
            max_steps=config.max_steps,
            partial_obs=False,
            reward_weights=None,
            seed=config.env_seed,
            reference_dynamics=config.reference_dynamics,
            window_games=config.window_games,
        )
    policy = Policy(env.channels, env.action_dims, config.width).to(device)
    optimizer = build_optimizer(policy, config, device)

    # Warm up CUDA kernels and the optimizer before timing.
    ppo_update(policy, optimizer, collect(policy, env, config, rng), env, config)
    if device.type == "cuda":
        torch.cuda.synchronize()

    rollout_seconds = 0.0
    update_seconds = 0.0
    updates_done = 0
    training_start = time.perf_counter()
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
        updates_done += 1
        steps_done = updates_done * config.rollout * config.num_envs
        elapsed_so_far = rollout_seconds + update_seconds
        rolling = env.rolling_winrate()
        rolling_text = (
            ""
            if rolling is None
            else f" winrate={rolling[0]:.3f} ({rolling[1]}W/{rolling[2]}L/{rolling[3]}D)"
        )
        shaped = env.rolling_shaped_return()
        shaped_text = "" if shaped is None else f" shaped_return={shaped:.2f}"
        print(
            f"update={updates_done} steps={steps_done} "
            f"steps_per_sec={steps_done / elapsed_so_far:,.0f} "
            f"rollout_s={rollout_seconds:.1f} update_s={update_seconds:.1f}"
            f"{rolling_text}{shaped_text}",
            flush=True,
        )
        if (
            config.train_hours > 0
            and time.perf_counter() - training_start >= config.train_hours * 3600
        ):
            break

    elapsed = rollout_seconds + update_seconds
    steps = updates_done * config.rollout * config.num_envs
    effective_minibatch = config.minibatch or (
        512 if config.reference_dynamics else config.rollout * config.num_envs
    )
    shaped = env.rolling_shaped_return()
    shaped_text = "" if shaped is None else f" shaped_return={shaped:.2f}"
    print(
        f"device={device} preset={'reference' if config.reference_dynamics else 'fast'} "
        f"backend={config.backend} envs={config.num_envs} rollout={config.rollout} "
        f"epochs={config.epochs} "
        f"minibatch={effective_minibatch} updates={updates_done} "
        f"steps={steps} elapsed={elapsed:.3f}s "
        f"steps_per_sec={steps / elapsed:,.0f} "
        f"rollout_s={rollout_seconds:.3f} update_s={update_seconds:.3f} "
        f"active_cells_per_env={batch.mean_active_cells:.2f}"
        f"{shaped_text}",
        flush=True,
    )
    if config.save_model:
        torch.save(policy.state_dict(), config.save_model)
        print(f"saved_model={config.save_model}", flush=True)
    if config.eval_games > 0:
        evaluate(policy, config, device)


if __name__ == "__main__":
    main()
