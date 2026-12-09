"""Active-cell action sampling for fast Python training loops.

The GPU is efficient at the policy forward pass but inefficient at sampling
thousands of tiny categorical distributions: every policy component launches
several CUDA kernels, and the fixed launch overhead dominates when only a few
map cells contain units. The helpers here implement the CPU half of the
active-cell optimization:

1. gather logits for cells with ``source_mask == 1`` only,
2. copy that small matrix to the host once,
3. sample all components with NumPy.

For the default 16x16 map this is typically a handful of rows per environment
instead of all 256 cells, and avoids the per-component CUDA sampling overhead.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["sample_active_actions"]

_NEG_INF = -1e9


def sample_active_actions(
    logits: np.ndarray,
    mask: np.ndarray,
    action_dims: Sequence[int],
    *,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample one action per component from masked per-cell logits.

    Parameters
    ----------
    logits:
        Array of shape ``(n, sum(action_dims))`` containing the policy logits
        for ``n`` active cells. Rows must already be restricted to cells where
        the source mask is set.
    mask:
        Same shape as ``logits``; non-zero entries mark valid component
        choices. Values are interpreted as booleans.
    action_dims:
        Number of choices for each action component, for example
        ``[6, 4, 4, 4, 4, 7, 49]`` for UTT v1.
    rng:
        Optional NumPy generator. Pass a seeded generator for reproducible
        rollouts.

    Returns
    -------
    actions:
        ``(n, len(action_dims))`` ``int64`` array of sampled component
        indices.
    log_probs:
        ``(n,)`` ``float32`` array with the sum of the component log
        probabilities for each row.

    Notes
    -----
    Components are sampled independently, matching the per-component masks
    exposed by Gym-RTS. When a component has no valid entries (for example a
    direction that is irrelevant to the chosen action type), index 0 is
    returned and its log-probability is ``-log(dim)``, matching a uniform
    ``Categorical`` over an all-masked head. Sampling uses the Gumbel-max
    trick, which is distributionally equivalent to ``Categorical.sample()``
    and avoids constructing one distribution object per component.

    Examples
    --------
    >>> logits = np.array([[0.0, 1.0, 0.0, 0.5, 0.0, 2.0]], dtype=np.float32)
    >>> mask = np.array([[1, 1, 0, 1, 1, 0]], dtype=np.uint8)
    >>> actions, log_probs = sample_active_actions(
    ...     logits, mask, [3, 3], rng=np.random.default_rng(0)
    ... )
    >>> actions.shape, log_probs.shape
    ((1, 2), (1,))
    >>> bool(mask[0, actions[0, 0]]) and bool(mask[0, 3 + actions[0, 1]])
    True
    """
    logits = np.asarray(logits, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    dims = tuple(int(dim) for dim in action_dims)
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2-D, got shape {logits.shape}")
    if mask.shape != logits.shape:
        raise ValueError(f"mask shape {mask.shape} does not match logits {logits.shape}")
    if sum(dims) != logits.shape[1]:
        raise ValueError(
            f"action_dims sum to {sum(dims)}, but logits have {logits.shape[1]} columns"
        )
    if not dims or any(dim <= 0 for dim in dims):
        raise ValueError(f"action_dims must be positive, got {dims}")
    if logits.shape[0] == 0:
        return (
            np.empty((0, len(dims)), dtype=np.int64),
            np.empty(0, dtype=np.float32),
        )

    rows = np.arange(logits.shape[0])
    actions = np.empty((logits.shape[0], len(dims)), dtype=np.int64)
    log_probs = np.zeros(logits.shape[0], dtype=np.float32)

    if rng is None:
        rng = np.random.default_rng()
    noise = rng.random(logits.shape, dtype=np.float32)
    np.maximum(noise, 1e-7, out=noise)
    np.log(noise, out=noise)
    np.negative(noise, out=noise)
    np.log(noise, out=noise)
    np.negative(noise, out=noise)

    offset = 0
    for head, dim in enumerate(dims):
        component = logits[:, offset : offset + dim]
        valid = mask[:, offset : offset + dim]
        masked = component.copy()
        masked[~valid] = _NEG_INF

        sampled = (masked + noise[:, offset : offset + dim]).argmax(axis=1)
        chosen = masked[rows, sampled]
        peak = masked.max(axis=1)
        masked -= peak[:, None]
        np.exp(masked, out=masked)
        log_normalizer = peak + np.log(masked.sum(axis=1))

        actions[:, head] = sampled
        log_probs += chosen - log_normalizer
        offset += dim

    return actions, log_probs
