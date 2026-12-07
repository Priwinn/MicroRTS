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
pub mod trace;
pub mod ai;
pub mod game;

pub use action::{PlayerAction, ResourceUsage, UnitAction};
pub use error::{Error, Result};
pub use game::{Game, GameResult, GameSettings};
pub use pgs::PhysicalGameState;
pub use state::{GameState, UnitActionAssignment};
pub use trace::{Trace, TraceEntry};
pub use units::{Player, Unit, UnitType, UnitTypeTable};
