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

## Training

`python/examples/ppo.py` is the training example. It keeps the active-cell CPU
sampler and preallocated rollout buffers, and supports two presets:

- `--reference-dynamics`: batch-mean losses, shuffled epochs, uniform env
  seeds, per-minibatch advantage normalization, `0.5 * MSE` value loss and
  Adam `eps=1e-5`.
- fast default: full-rollout minibatch, sequential minibatches, and env seeds
  offset by environment index when `--env-seed` is set.

Both presets use per-env auto-reset and `max_steps=2000`. Training logs report
the rolling `shaped_return` over the last `--window-games` finished games, and
`--eval-games` reports the mean shaped return across evaluation games. `--seed`
controls Python/NumPy/Torch/action sampling; `--env-seed` controls the Rust
environment and opponents, and both default to unseeded. The reference preset does not
implement the paper's LR annealing, clipped value loss or GridNet architecture.
The released paper code defaults to `maps/16x16/basesWorkers16x16A.xml`, which
this repository provides; the paper text also mentions a 6x6 map.

The training loop keeps active-cell data compact on the host, so full action
masks and action tensors are never copied to the GPU and the update avoids a
per-minibatch GPU `nonzero`. It also uses pinned observation transfers, manual
log-prob/entropy computation, and CUDA fused Adam. The corresponding ablation
switches are `--no-pinned-transfer`, `--no-manual-entropy` and
`--no-fused-adam`.

Earlier throughput and training numbers from the superseded reference/fast
implementations have been removed. Rerun `python/examples/ppo.py` on this
commit for current measurements; use `--eval-games 100` for a post-training
win rate and `--save-model` to keep the policy.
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
