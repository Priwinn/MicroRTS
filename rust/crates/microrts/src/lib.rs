//! Rust port of the microRTS simulation core.
//!
//! The port is intentionally faithful to the Java implementation in `src/rts`.
//! See `docs/RUST_MIGRATION_PLAN.md` for the compatibility contract.

pub mod error;
pub mod xml;
pub mod json;
pub mod rng;
pub mod units;
pub mod pgs;
pub mod action;
pub mod state;
pub mod observation;

pub use action::{PlayerAction, ResourceUsage, UnitAction};
pub use error::{Error, Result};
pub use pgs::PhysicalGameState;
pub use state::{GameState, UnitActionAssignment};
pub use units::{Player, Unit, UnitType, UnitTypeTable};
