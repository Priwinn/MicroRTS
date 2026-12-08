//! Headless Rust implementation of MicroRTS's game rules and map model.
//!
//! The Java engine remains the compatibility reference while this crate is
//! migrated. Coordinates and flattened positions use the original convention:
//! `position = x + y * width`, with up decreasing `y`.

mod action;
mod error;
mod game_state;
mod partial_observation;
mod pathfinding;
mod physical_game_state;
mod player_action;
mod player_action_generator;
mod random;
mod resource_usage;
mod serialization;
mod unit;
mod unit_type;

pub use action::{Direction, UnitAction};
pub use error::{EngineError, Result};
pub use game_state::{GameState, UnitActionAssignment};
pub use partial_observation::{PartiallyObservableGameState, VectorObservation};
pub use pathfinding::{AStarPathFinder, BfsPathFinder, PathFinder};
pub use physical_game_state::{PhysicalGameState, TERRAIN_NONE, TERRAIN_WALL};
pub use player_action::PlayerAction;
pub use player_action_generator::PlayerActionGenerator;
pub use resource_usage::ResourceUsage;
pub use unit::{Player, Unit};
pub use unit_type::{
    UnitType, UnitTypeId, UnitTypeTable, MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING,
    MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH, MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM,
    VERSION_EMPTY_TYPE_TABLE, VERSION_NON_DETERMINISTIC, VERSION_ORIGINAL,
    VERSION_ORIGINAL_FINETUNED,
};

/// A player's ID. `-1` is reserved for neutral units.
pub type PlayerId = i32;

/// A unit's stable ID within a game.
pub type UnitId = u64;
