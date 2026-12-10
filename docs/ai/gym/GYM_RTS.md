# Rust Gym-RTS environment

`rust/crates/microrts-gym` is a fast, Gymnasium-style environment around the
Rust microRTS engine. It targets the Gym-RTS observation/action/reward shapes
but is **not** a bit-faithful port of the Python/Java wrapper: the priority is
correct, masked RL stepping with minimal per-step overhead.

Vendored Python reference: `third_party/MicroRTS-Py` (upstream commit
`91ae6f54`). The Rust crate does not use JPype or Java.

## Quick start

```rust
use microrts_gym::{EnvConfig, GymRtsEnv};

let config = EnvConfig {
    map_path: "maps/8x8/basesWorkers8x8.xml".into(),
    max_steps: 2000,
    ..EnvConfig::default()
};
let mut env = GymRtsEnv::new(config)?;
let obs = env.reset();
assert_eq!(obs.shape(), (8, 8, 29));

let mut action = vec![0; env.height() * env.width() * env.action_dim()];
let result = env.step_grid(&action)?;
if result.is_done() {
    env.reset();
}
# Ok::<(), microrts::Error>(())
```

For training loops, read `env.action_mask()` and `env.source_mask()` after
every reset/step and set the action values to valid indices.

## Python

The Python package is `python/` and builds a native extension with maturin:

```powershell
python -m pip install maturin
cd python
python -m maturin build --release
python -m pip install --force-reinstall --no-deps `
  ../rust/target/wheels/microrts_gym-*.whl
```

```python
import numpy as np
from microrts_gym import MicroRTSEnv, Agent, run_match, list_agents

env = MicroRTSEnv(
    "maps/16x16/basesWorkers16x16.xml",
    opponent="WorkerRushJava",
    max_steps=2000,
)
obs, info = env.reset()               # (h, w, 29); unseeded by default
mask = env.action_mask()               # (h, w, 78)
source = env.source_mask()             # (h, w)
action = env.action_space.sample()     # MultiDiscrete(h*w*7)
obs, reward, terminated, truncated, info = env.step(action)

print(Agent("CoacAIJava").name)
print(run_match("WorkerRushJava", "CoacAIJava", "maps/8x8/basesWorkers8x8.xml", 500))
print(list_agents())
```

- `MicroRTSEnv` is a Gymnasium `Env`; `action_space` is the compact
  `(h*w*7)` MultiDiscrete and `action_mask()` is the full 78-value per-cell
  mask.
- `MicroRTSVecEnv` batches independent envs sequentially.
- `Agent(name)` exposes registry AIs; `run_match()` plays two agents;
  `list_agents()` lists every canonical name. `XJava` is the faithful Java
  port and `X` is the corrected variant (`CoacAIJava` / `CoacAI`).
- AIs and `MicroRTSEnv` accept `seed=None` (unseeded default) or an integer.
- `python/examples/bench.py` measures Python-side step throughput.

## Observation

Layout is `[y][x][channel]`, row-major, values are `u8` 0/1.

| Channels | Meaning |
| --- | --- |
| 0–4 | hit points: 0, 1, 2, 3, ≥4 |
| 5–9 | carried resources: 0, 1, 2, 3, ≥4 |
| 10–12 | owner: none, own (relative to the agent), opponent |
| 13–20 | type: none, Resource, Base, Barracks, Worker, Light, Heavy, Ranged |
| 21–26 | current action: none, move, harvest, return, produce, attack |
| 27–28 | terrain: free, wall |
| 29–30 | partial only: visible to agent, visible to opponent |

Unit types and terrain channels follow the `UnitTypeTable`; the ranges above
are for UTT version 1/2 (7 unit types). `ObservationLayout::new(type_count,
partial)` computes the offsets for other tables.

## Action

The flat action is `height * width * action_dim`, where `action_dim` is the sum
of:

| Component | Count | Values |
| --- | ---: | --- |
| action type | 6 | 0 noop, 1 move, 2 harvest, 3 return, 4 produce, 5 attack |
| move direction | 4 | 0 up, 1 right, 2 down, 3 left |
| harvest direction | 4 | same |
| return direction | 4 | same |
| produce direction | 4 | same |
| produce type | n | unit-type id (`Base`=1, `Barracks`=2, `Worker`=3, …) |
| attack target | (2r+1)² | relative `(dx,dy)` grid; 49 for max range 3 |

For UTT v1 the dimensions are `[6, 4, 4, 4, 4, 7, 49]` = **78 values per
cell**. Component offsets are `0, 6, 10, 14, 18, 22, 29`.

- `action_mask()` has one `u8` per component. A source cell is active when
  `source_mask()[cell] == 1`.
- `step_grid()` validates each selected action against the unit's legal action
  list. Invalid selections are skipped and counted in
  `StepResult::info.invalid_actions`.
- For native RL policies, `step_units()` accepts `(slot, UnitAction)` pairs
  directly, avoiding the grid encode/decode overhead.

## Rewards

Default weights match the usual Gym-RTS setup:
`[win/loss=10, resource=1, worker=1, building=0.2, attack=1, combat=4]`.

`RewardComponents` exposes the unweighted terms; `StepResult::reward` is the
weighted sum. Win/loss is applied only on game end. Harvest/return, production
and attacks are counted from the agent's submitted actions. `terminated` is the
engine game-over flag; `truncated` is the `max_steps` limit.

## Opponents and self-play

```rust
use microrts_gym::{EnvConfig, GymRtsEnv, OpponentConfig};

let mut env = GymRtsEnv::new(EnvConfig {
    map_path: "maps/16x16/basesWorkers16x16.xml".into(),
    opponent: OpponentConfig::Scripted("ai.abstraction.WorkerRush".into()),
    ..EnvConfig::default()
})?;
```

- `OpponentConfig::Passive` issues no actions.
- `OpponentConfig::Scripted(name)` resolves any registry AI (`CoacAIJava`,
  `MayariJava`, `mayariBot.mayari`, MCTS, etc.).
- `OpponentConfig::External` requires `step_grid_both()` / `step_units_both()`
  so a self-play policy can supply both sides.
- `VecEnv` batches independent environments sequentially; use one `VecEnv` per
  worker thread for parallel training.

## Performance

Measured with `cargo run --release -p microrts-gym --example gym_bench` on the
development machine (release, one env, mask/observation rebuilt every step):

| Map | Opponent | Steps/s | Avg step |
| --- | --- | ---: | ---: |
| 8x8 bases | Passive | ~2.0M | 0.50 µs |
| 16x16 bases | Passive | ~465k | 2.15 µs |
| 16x16 bases | WorkerRushJava | ~329k | 3.04 µs |
| 16x16 bases (Python) | Passive | ~249k | 4.0 µs |
| 16x16 bases (Python) | WorkerRushJava | ~219k | 4.6 µs |

The Rust rows are the raw step loop (no Python, rendering or logging). The
Python rows include the Gymnasium wrapper, NumPy observation conversion and
the native call; `action_mask()` costs about 0.7 µs per call.

## Python backend comparison: Rust vs JPype/Java

Measured through Python on the same machine, map, opponent and action policy:

- Map: `maps/16x16/basesWorkers16x16.xml`
- Opponent: `CoacAIJava`
- Policy: NOOP action for the agent; the opponent plays normally
- Every step calls the action mask once before `step`
- 300 warmup steps, then 2000 measured steps

| Metric | Python + Java (JPype) | Python + Rust | Speedup |
| --- | ---: | ---: | ---: |
| Initialization | 472 ms (JVM/client) | <1 ms | >400x |
| Reset | 1.06 ms | <0.01 ms | >100x |
| Full loop | **4,052 steps/s** | **150,962 steps/s** | **~37x** |
| Average step | 246.8 µs | 6.6 µs | ~37x |
| Action mask only | 38.6 µs | 0.71 µs | ~54x |
| Step only | 219.1 µs | 5.65 µs | ~39x |

Environment details:

- Java: Python 3.10, `gym==0.23.1`, `JPype1==1.4.1`, Java 21,
  MicroRTS-Py `MicroRTSGridModeVecEnv` with a prebuilt `microrts.jar`.
- Rust: Python 3.13, `gymnasium==1.4`, NumPy 2.5, PyO3 extension over the
  Rust engine.

The Java side pays JVM/JNI conversion, Python 3.10/old-Gym overhead, int32
observation tensors and a batched `(1, h, w, c)` API. The Rust side returns
`uint8` arrays, uses Gymnasium’s 5-tuple API and keeps the whole step in native
code. The comparison is Python-level, not a pure engine benchmark: the opponent
AI runs inside each backend, and the Python versions differ because the old
MicroRTS-Py stack requires Python <3.10 and `gym` 0.23.

Feature differences at this point:

- Java MicroRTS-Py: old Gym API, PettingZoo wrapper, rendering, vector
  self-play envs; deprecated upstream.
- Rust package: Gymnasium API, native masks/observations, `MicroRTSVecEnv`,
  `Agent`/`run_match`/`list_agents`; no rendering or PettingZoo wrapper yet.

## Training throughput (PPO)

The env-step gain does not translate linearly into training throughput because
the CPU policy forward/backward dominates. Both runs use the same small CNN
(two 3x3 conv layers, 32 channels, seven per-cell policy heads plus a value
head), PPO with 2 epochs, gamma 0.99, lambda 0.95, clip 0.2 and entropy 0.01,
on CPU PyTorch with 4 threads.

### Single environment

Rollout 128 steps, minibatch 32, 8 updates (1024 steps total):

| Backend | Steps/s | Total | Rollout | Update |
| --- | ---: | ---: | ---: | ---: |
| Rust | **273.9** | 3.739 s | 2.454 s | 1.285 s |
| Java (JPype) | 201.6 | 5.080 s | 3.548 s | 1.531 s |
| Speedup | **1.36x** | 1.36x | 1.45x | 1.19x |

### Vectorized, 8 environments

32-step rollouts, minibatch 128, 8 updates (2048 steps total):

| Backend | Steps/s | Total | Rollout | Update |
| --- | ---: | ---: | ---: | ---: |
| Rust | **470.9** | 4.349 s | 2.091 s | 2.258 s |
| Java (JPype) | 405.8 | 5.047 s | 2.800 s | 2.246 s |
| Speedup | **1.16x** | 1.16x | 1.34x | ~1.00x |

With vectorization the learner is ~50% of the loop, so the env-only 37x
advantage shrinks to **1.16x end-to-end** on CPU. The rollout portion is 1.34x
faster; the PPO update is identical. A larger network or GPU training would
shift the balance further toward the learner; a smaller network or many
parallel CPU workers would expose more of the Rust env advantage.

### GPU, 32 environments

RTX 3080 12 GB, CUDA 12.8, torch 2.11.0+cu128 in both environments. 64-step
rollouts, minibatch 512, 8 updates (16,384 steps). CUDA synchronization is
included in every timing.

| Backend | Steps/s | Total | Rollout | Update | Init |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust | **2,835** | 5.780 s | 4.611 s | 1.169 s | 0.045 s |
| Java (JPype) | 1,695 | 9.669 s | 8.412 s | 1.256 s | 0.934 s |
| Speedup | **1.67x** | 1.67x | 1.82x | 1.07x | 20.8x |

The GPU update is ~2x faster than the CPU update, and the whole loop is
~6x faster for Rust and ~4.2x for Java compared with the 8-env CPU loop. The
backend difference is now clearer in rollout collection (1.82x), but the
policy forward and host↔device transfers still dominate: the Java env accounts
for roughly 3.8 s of its 9.7 s loop. Pinned-memory/async transfers and a larger
network would change the split, but the env-only 37x still does not translate
into a 37x training speedup.

### Python-side training optimizations

Profiling a 32-environment GPU step showed that the environment was not the
bottleneck:

| Component | Time |
| --- | ---: |
| `Categorical` sampling (seven heads, all 256 cells) | 4.70 ms |
| Policy forward | 0.51 ms |
| Env step + observation/mask/source stacking | 0.31 ms |
| Mask transfer | 0.08 ms |
| Total `sample_actions` | 5.44 ms |

Only about two cells per environment contain an idle unit at reset, but the
baseline sampled every map cell. Two changes remove that waste:

1. **Sample active cells on the CPU.** Index the source mask, gather only those
   logit rows to the host, and sample with NumPy. `Categorical` costs roughly
   380 us per head even for 64 rows because fixed CUDA launch overhead
   dominates; the NumPy path samples all seven components in about 150 us. The
   sampling step drops from 5.79 ms to 1.20 ms (~4.8x). The CPU log-probs match
   torch within 2e-6.
2. **Use a large PPO minibatch.** Per-minibatch Python/CUDA overhead dominates
   at 512 samples: 120 ms per update versus 60 ms at 2048 with two epochs.
   Using the full rollout with sequential indices and active-row gathering
   reduces the update from 1.17 s to about 0.5 s per 16,384 steps.

End-to-end, with preallocated rollout buffers and active-row gathering in the
update:

| Configuration | Rust steps/s | Java steps/s |
| --- | ---: | ---: |
| Baseline (GPU sampling every cell, minibatch 512) | 2,835 | 1,695 |
| Active-cell CPU sampling, full-rollout minibatch | ~8,000 | 3,030 |
| Preallocated buffers + active-first update | **~9,500** (9,000-9,900) | not measured |

For Rust, the optimized loop spends about 1.22 s in rollout and 0.51 s in the
update for 16,384 steps, versus 4.61 s + 1.17 s at baseline. Java remains
rollout-bound at roughly 4.8 s because each JPype environment step costs far
more than Rust's.

`sample_active_actions` is exported from `microrts_gym`; the complete loop is
in `python/examples/ppo.py`. The active set grows with army size, so measure on
your map; CPU sampling cost scales with source cells rather than all map cells.

### Training dynamics

The throughput table mixes implementation changes with PPO and benchmark
changes. Only the implementation changes are dynamics-neutral:

- **Neutral:** active-cell CPU sampling, preallocated rollout buffers,
  active-row gathering, `inference_mode` and `zero_grad(set_to_none=True)`.
  Sampling is distributionally equivalent to the GPU path; the RNG stream and
  float ordering differ, giving log-prob differences around 2e-6.
- **Algorithmic or benchmark changes:** minibatch size, reset semantics,
  seeding, entropy normalization and policy-loss normalization.

Differences between the original baseline and `python/examples/ppo.py`:

| Change | Effect |
| --- | --- |
| Minibatch 512 -> full rollout (or `--minibatch`) | fewer, larger updates; lower gradient noise |
| Unseeded envs -> optional `--env-seed` | fast mode uses seed + index to decorrelate envs |
| `entropy.mean()` -> `entropy.sum() / batch_size` | same per-batch scale; inactive rows contribute zero |
| `surrogate.mean()` -> active-env mean | scales the policy gradient by batch / active-env count when envs are idle |
| Shuffle -> sequential minibatches | neutral for a full batch; matters for smaller minibatches |

Both modes reset only the finished environment, matching the vendored
MicroRTS-Py `step_wait`.

`python/examples/ppo.py --reference-dynamics` selects batch-mean losses,
shuffled epochs and uniform seeding. It keeps the CPU sampler and
preallocated buffers; `--minibatch 0` keeps the reference default of 512, and
`--epochs` is respected, so paper settings such as
`--minibatch 3072 --epochs 4` can be selected. The reference preset also uses
`max_steps=2000`, per-minibatch advantage normalization, `0.5 * MSE` value loss
and Adam `eps=1e-5`. It does not implement the paper's LR annealing, clipped
value loss, GridNet architecture or the 6x6 map; those are not in the current
source.

The original Java wrapper has no environment seed: `reset([0] * N)` passes
player ids, not seeds, and `ppo_gridnet.py` seeds only Python/NumPy/Torch. Java
CoacAI also falls back to a time-seeded `Random` on A* failure. The Rust port
now matches that default: `MicroRTSEnv(seed=None)` and both PPO seed flags are
unseeded. Passing `--env-seed` makes runs reproducible, with uniform seeds in
reference mode and `seed + index` in fast mode; a seeded faithful
`CoacAIJava` uses its `JavaRandom` fallback, while corrected `CoacAI` uses a
native Rust RNG.

| Preset | Rust steps/s | Relative to baseline |
| --- | ---: | ---: |
| Reference dynamics (`--reference-dynamics`) | 7,700-7,950 | ~2.7x |
| Fast default | 9,000-9,900 | ~3.35x |

Fast mode divides active-cell entropy by the batch size, so `--entropy-coef`
keeps the paper's per-batch scale. The policy loss still averages over active
environments. The reference preset is the one to use for controlled
comparisons; the fast preset's additional ~1.2x comes from the dynamics-changing
settings above. Use `--eval-games 100` to measure win rate against the
configured opponent after training, and `--train-hours` to stop long runs with
time left for evaluation.

Caveats: the CPU runs use Python 3.13 + torch 2.15 (Rust) and Python 3.10 +
torch 2.14 (Java); the GPU runs use torch 2.11.0+cu128 in both. One process,
one GPU. The Java numbers include JPype/JVM overhead while the Rust numbers
include PyO3/NumPy conversion. The PPO network is a small local benchmark, not
the full MicroRTS-Py gridnet architecture. The Rust figures are from
`python/examples/ppo.py` with and without `--reference-dynamics`; the Java
figure uses the same sampling and minibatch changes without the preallocated
buffers or the example's reset, seeding and loss-normalization changes.

## Relation to MicroRTS-Py

- Same 29-plane full observation concept and per-cell multi-discrete action.
- No JPype/JVM; state, masks and rewards are computed in Rust.
- Ownership planes are relative to the agent, and the action mask is
  type-aware; action validation is exact rather than advisory.
- No rendering, video recording or PettingZoo wrapper yet. The vendored
  Python package remains the API reference for those; the new Python bindings
  cover the Gymnasium env, `Agent`, `run_match` and the simple vector env.
- Not bit-faithful: this is a separate RL-oriented environment, not part of the
  Java-exact equivalence matrix.
