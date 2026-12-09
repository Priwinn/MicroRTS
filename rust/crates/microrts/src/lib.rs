//! Rust port of the microRTS simulation core.
//!
//! The port is intentionally faithful to the Java implementation in `src/rts`.
//! See `docs/migration/RUST_MIGRATION_PLAN.md` for the compatibility contract.

pub mod action;
pub mod ai;
pub mod error;
pub mod game;
pub mod json;
pub mod observation;
pub mod pathfinding;
pub mod pgs;
pub mod rng;
pub mod state;
pub mod trace;
pub mod units;
pub mod xml;

pub use action::{PlayerAction, ResourceUsage, UnitAction};
pub use error::{Error, Result};
pub use game::{Game, GameResult, GameSettings};
pub use pathfinding::{
    AStarPathFinder, BfsPathFinder, FloodFillPathFinder, GreedyPathFinder, OldAStarPathFinder,
    PathFinder, PathFinderKind,
};
pub use pgs::PhysicalGameState;
pub use state::{GameState, UnitActionAssignment};
pub use trace::{Trace, TraceEntry};
pub use units::{Player, Unit, UnitType, UnitTypeTable};
