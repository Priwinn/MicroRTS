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

env = MicroRTSEnv("maps/16x16/basesWorkers16x16.xml", opponent="WorkerRush")
obs, info = env.reset()          # (h, w, 29)
mask = env.action_mask()         # (h, w, 78) full per-cell mask
source = env.source_mask()       # (h, w) cells with an idle agent unit
action = env.action_space.sample()  # MultiDiscrete(h*w*7), compact Gym-RTS layout
obs, reward, terminated, truncated, info = env.step(action)

agent = Agent("CoacAI")
print(agent.name)
print(run_match("WorkerRush", "CoacAI", "maps/8x8/basesWorkers8x8.xml", 500))
print(list_agents())
```

- `MicroRTSEnv` is a Gymnasium `Env`; `action_space` is the compact
  `(h*w*7)` MultiDiscrete and `action_mask()` is the full 78-value per-cell
  mask.
- `MicroRTSVecEnv` batches independent envs sequentially.
- `Agent` exposes a registry AI; `run_match()` plays two agents by name.
- `python/examples/bench.py` measures Python-side step throughput.

The native module is built from `rust/crates/microrts-py` by maturin. See
`docs/ai/gym/GYM_RTS.md` for the full observation/action/reward contract.
