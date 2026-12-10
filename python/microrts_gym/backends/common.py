"""Shared helpers for the Rust-backed bot-only Gym-MicroRTS backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from microrts_gym import MicroRTSEnv, list_agents

REWARD_KEYS = (
    "win_loss",
    "resource_gather",
    "produce_worker",
    "produce_building",
    "attack",
    "produce_combat",
)

_AI_ALIASES = {
    # Original gym_microrts callables name faithful Java ports.
    "coacAI": "CoacAIJava",
    "workerRushAI": "WorkerRushJava",
    "lightRushAI": "LightRushJava",
    "heavyRushAI": "HeavyRushJava",
    "rangedRushAI": "RangedRushJava",
    "passiveAI": "PassiveAI",
    "mixedBot": "MixedBotJava",
    "rojo": "GuidedRojoA3NJava",
    "mayariBot": "MayariJava",
    "droplet": "DropletJava",
    "izanagi": "IzanagiJava",
    "tiamat": "TiamatJava",
    "naiveMCTSAI": "NaiveMCTS",
    "POLightRush": "LightRushJava",
    "POWorkerRush": "WorkerRushJava",
    "POHeavyRush": "HeavyRushJava",
    "PORangedRush": "RangedRushJava",
}

_REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_ai(ai: Any) -> str:
    """Map a gym_microrts AI callable/name to a Rust registry name."""
    if callable(ai):
        name = getattr(ai, "__name__", str(ai))
    else:
        name = str(ai)
    name = _AI_ALIASES.get(name, name)
    available = set(list_agents())
    if name not in available:
        raise ValueError(
            f"unsupported bot opponent {name!r}; available: {sorted(available)}"
        )
    return name


def resolve_map_path(map_path: str | Path) -> str:
    """Resolve a map path relative to the repo root when necessary."""
    path = Path(map_path)
    if path.exists():
        return str(path)
    candidate = _REPO_ROOT / path
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError(f"map not found: {map_path}")


def make_env(
    map_path: str,
    opponent: str,
    max_steps: int,
    partial_obs: bool,
    seed: int | None,
    reward_weights: np.ndarray | None,
) -> MicroRTSEnv:
    return MicroRTSEnv(
        map_path,
        opponent=opponent,
        max_steps=max_steps,
        partial_obs=partial_obs,
        seed=seed,
        reward_weights=None if reward_weights is None else list(map(float, reward_weights)),
    )


def raw_rewards(info: dict) -> np.ndarray:
    components = info.get("reward_components", {})
    return np.asarray([components.get(key, 0.0) for key in REWARD_KEYS], dtype=np.float32)


def winner_of(info: dict) -> int:
    return int(info.get("winner", -1))
