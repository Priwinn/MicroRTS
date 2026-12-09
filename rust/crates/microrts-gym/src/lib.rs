//! Fast Gymnasium-style environment around the Rust microRTS engine.
//!
//! The API is intentionally close to Gym-RTS / MicroRTS-Py:
//!
//! * observation: `(height, width, 29)` binary planes (`31` with partial
//!   observability),
//! * action: per-cell `[6, 4, 4, 4, 4, n_unit_types, (2r+1)^2]` multi-discrete
//!   components, flattened over the map,
//! * reward: weighted win/loss, resource gathering, production and attack
//!   events,
//! * `reset` / `step` / `action_mask`, plus a batched [`VecEnv`].
//!
//! Unlike the Python wrapper this implementation does not go through JPype or
//! Java: the state, legal-action masks, observation encoding and reward
//! accounting all run in Rust. The hot path reuses observation and mask
//! buffers; only the issued `PlayerAction` and its unit clones allocate.
//!
//! ```no_run
//! use microrts_gym::{EnvConfig, GymRtsEnv};
//!
//! # fn main() -> microrts::Result<()> {
//! let config = EnvConfig {
//!     map_path: "maps/8x8/basesWorkers8x8.xml".to_string(),
//!     ..EnvConfig::default()
//! };
//! let mut env = GymRtsEnv::new(config)?;
//! let obs = env.reset();
//! assert_eq!(obs.channels, 29);
//! let mask = env.action_mask();
//! assert_eq!(mask.len(), 8 * 8 * env.action_dim());
//! assert_eq!(env.action_dims().len(), 7);
//! # Ok(())
//! # }
//! ```

mod config;
mod env;
mod layout;
mod observation;

pub use config::{EnvConfig, OpponentConfig, RewardComponents, RewardConfig, StepInfo, StepResult};
pub use env::{GymRtsEnv, UnitActionCmd, VecEnv};
pub use layout::{ActionLayout, ACTION_TYPE_COUNT};
pub use observation::{Observation, ObservationLayout, FULL_CHANNELS, PARTIAL_CHANNELS};
