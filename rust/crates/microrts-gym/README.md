# microrts-gym

Fast Gymnasium-style environment for microRTS reinforcement learning.

- 29-plane `(h, w, 29)` grid observation (31 with partial observability).
- Per-cell multi-discrete action mask (`[6, 4, 4, 4, 4, 7, 49]` for UTT v1).
- Weighted win/loss, resource, production and attack rewards.
- Passive, scripted (registry AI) or external/self-play opponents.
- Native `(slot, UnitAction)` stepping API and a sequential `VecEnv`.

```rust
use microrts_gym::{EnvConfig, GymRtsEnv};

# fn main() -> microrts::Result<()> {
let mut env = GymRtsEnv::new(EnvConfig {
    map_path: "maps/8x8/basesWorkers8x8.xml".into(),
    ..EnvConfig::default()
})?;
let obs = env.reset();
let mut action = vec![0; env.height() * env.width() * env.action_dim()];
let result = env.step_grid(&action)?;
assert_eq!(obs.channels, 29);
assert!(!result.terminated);
# Ok(())
# }
```

See [`docs/ai/gym/GYM_RTS.md`](../../../docs/ai/gym/GYM_RTS.md) for the full
observation/action/reward contract and benchmark numbers.

The Python MicroRTS-Py package is vendored under
[`third_party/MicroRTS-Py`](../../../third_party/MicroRTS-Py) as API reference;
this crate does not use JPype or Java.
