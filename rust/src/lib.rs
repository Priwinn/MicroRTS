//! Rust port of the microRTS core simulation environment.
//!
//! The Java implementation on `master` is the behavioural specification:
//! action ordering, conflict resolution, IDs and timing quirks are preserved
//! deliberately. See `docs/MIGRATION_PLAN.md` for the migration contract.

pub mod map;
pub mod types;

pub use map::{MapData, PlayerData, UnitData};
pub use types::{
    Fnv64, JavaRandom, UnitType, UnitTypeTable, CANCEL_ALTERNATING, CANCEL_BOTH,
    CANCEL_RANDOM, VERSION_NON_DETERMINISTIC, VERSION_ORIGINAL, VERSION_ORIGINAL_FINETUNED,
};
