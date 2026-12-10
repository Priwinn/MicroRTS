# microrts-gym (Python)

Gymnasium bindings for the Rust Gym-RTS environment and AI registry.

## Build

```powershell
python -m pip install maturin
cd python
python -m maturin build --release
python -m pip install --force-reinstall --no-deps `
  ../rust/target/wheels/microrts_gym-*.whl
```

## Use

```python
import numpy as np
from microrts_gym import MicroRTSEnv, MicroRTSVecEnv, Agent, run_match, list_agents

env = MicroRTSEnv("maps/16x16/basesWorkers16x16.xml", opponent="WorkerRushJava")
obs, info = env.reset()          # (h, w, 29); unseeded unless seed= is passed
mask = env.action_mask()         # (h, w, 78) full per-cell mask
source = env.source_mask()       # (h, w) cells with an idle agent unit
action = env.action_space.sample()  # MultiDiscrete(h*w*7), compact Gym-RTS layout
obs, reward, terminated, truncated, info = env.step(action)

agent = Agent("CoacAIJava")
print(agent.name)
print(run_match("WorkerRushJava", "CoacAIJava", "maps/8x8/basesWorkers8x8.xml", 500))
print(list_agents())
```

- `MicroRTSEnv` is a Gymnasium `Env`; `action_space` is the compact
  `(h*w*7)` MultiDiscrete and `action_mask()` is the full 78-value per-cell
  mask.
- `MicroRTSVecEnv` batches independent envs sequentially.
- `Agent` exposes a registry AI; `run_match()` plays two agents by name.
- Registry naming: `XJava` is the faithful Java port, `X` is the corrected
  variant. For example, `CoacAIJava` reproduces the Java bot and `CoacAI`
  applies the documented fixes. AIs and the environment accept `seed=None`
  (default, entropy) or an integer seed.
- `python/examples/bench.py` measures Python-side step throughput.

## Training

`sample_active_actions()` samples only cells with `source_mask == 1`, on the
CPU. This avoids launching seven tiny CUDA sampling kernels for every map cell;
on a 16x16 map the active set is usually a few cells per environment.

```python
import numpy as np
from microrts_gym import MicroRTSEnv, sample_active_actions

env = MicroRTSEnv("maps/16x16/basesWorkers16x16.xml", opponent="CoacAIJava")
obs, _ = env.reset()
source = env.source_mask()
active = np.flatnonzero(source.reshape(-1))
# active_logits: (len(active), 78) float32 rows from your policy
actions, log_probs = sample_active_actions(
    active_logits, env.action_mask().reshape(-1, 78)[active], env.action_dims
)
```

`python/examples/ppo.py` is a complete GPU PPO example using this sampler and
a full-rollout minibatch. It typically reaches 9,000-9,900 steps/s with 32
environments on an RTX 3080, versus 2,835 for the same network sampling every
cell.

The example also changes PPO dynamics (full-rollout updates, per-env reset,
independent seeds, active-cell loss normalization). See "Training dynamics" in
`docs/ai/gym/GYM_RTS.md`; the throughput numbers are not a sample-efficiency
claim.

For controlled comparisons, add `--reference-dynamics`. It keeps the original
minibatch-512, shuffled, uniform-seed and batch-mean settings while retaining
the CPU sampler and buffers. `--seed` controls Python/Torch/action sampling;
`--env-seed` controls the Rust environment and opponents. Both default to
unseeded, matching the original wrapper, which passed player IDs rather than
seeds to `reset([0] * N)`.

## Backend implementations

Three bot-only Rust-backed alternatives live in `microrts_gym.backends`:

| Backend | Class / import | Surface |
| --- | --- | --- |
| Drop-in | `microrts_gym.backends.MicroRTSGridModeVecEnv` | Old Gym-MicroRTS 4-tuple API, `get_action_mask`, `action_plane_space`, `source_unit_mask` |
| Behavior | `microrts_gym.backends.MicroRTSVecEnv` | Gymnasium 5-tuple, same observations/actions/rewards/masks |
| Fast | `microrts_gym.backends.FastMicroRTSVecEnv` | Preallocated uint8 buffers, 2-tuple `(rewards, dones)` |

The drop-in class is a separate implementation; it does not modify the
vendored `gym_microrts` package. Self-play is not implemented, and rendering is
unsupported. Use the common training adapter through the example:

```bash
python python/examples/ppo.py --backend dropin
python python/examples/ppo.py --backend behavior
python python/examples/ppo.py --backend fast
```

`--reference-dynamics` applies to all three. Short 32-env comparison
(64-step rollout, 10 updates; median of 3 runs, relative numbers only):

| Backend | Steps/s | Range |
| --- | ---: | ---: |
| native | 9,521 | 9,457-9,548 |
| drop-in | 7,235 | 7,227-7,427 |
| behavior | 8,484 | 8,293-8,512 |
| fast | 9,399 | 9,179-9,475 |

The drop-in/behavior wrappers pay for the old int32/stacked API; the fast
wrapper keeps the preallocated uint8 path and is within ~1% of native.

The native module is built from `rust/crates/microrts-py` by maturin. See
`docs/ai/gym/GYM_RTS.md` for the full observation/action/reward contract.
