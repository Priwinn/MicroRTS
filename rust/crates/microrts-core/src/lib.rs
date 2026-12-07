//! Headless microRTS simulation core.
//!
//! This crate is a faithful port of the Java reference implementation in
//! `src/rts` and `src/rts/units`. The port treats the Java code as the
//! specification: iteration order, unit IDs, resource reservation quirks and
//! serialization shapes are preserved even where a cleaner design is obvious.

#![forbid(unsafe_code)]

pub mod action;
pub mod error;
pub mod game_state;
pub mod map;
pub mod player;
pub mod player_action;
pub mod player_action_generator;
pub mod random;
pub mod resource_usage;
pub mod reward;
pub mod trace;
pub mod unit;
pub mod unit_type;
pub mod xml;

pub use action::{
    UnitAction, ACTION_NAMES, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_NONE, DIRECTION_OFFSET_X,
    DIRECTION_OFFSET_Y, DIRECTION_RIGHT, DIRECTION_UP, NUMBER_OF_ACTION_TYPES,
    TYPE_ATTACK_LOCATION, TYPE_HARVEST, TYPE_MOVE, TYPE_NONE, TYPE_PRODUCE, TYPE_RETURN,
};
pub use error::{Error, Result};
pub use game_state::{GameState, ObservationBuffer, UnitActionAssignment};
pub use map::{PhysicalGameState, TERRAIN_NONE, TERRAIN_WALL};
pub use player::Player;
pub use player_action::{ActionEntry, PlayerAction};
pub use player_action_generator::PlayerActionGenerator;
pub use random::JavaRandom;
pub use resource_usage::ResourceUsage;
pub use reward::{
    AttackRewardFunction, CloserToEnemyBaseRewardFunction, CloserToEnemyUnitRewardFunction,
    ProduceBuildingRewardFunction, ProduceCombatUnitRewardFunction, ProduceWorkerRewardFunction,
    ResourceGatherRewardFunction, RewardFunction, RewardFunctionInterface, WinLossRewardFunction,
};
pub use trace::{Trace, TraceAction, TraceEntry};
pub use unit::Unit;
pub use unit_type::{
    UnitType, UnitTypeTable, EMPTY_TYPE_TABLE, MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING,
    MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH, MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM,
    VERSION_NON_DETERMINISTIC, VERSION_ORIGINAL, VERSION_ORIGINAL_FINETUNED,
};
