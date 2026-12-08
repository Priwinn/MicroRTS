//! `ai.asymmetric.ManagerUnits` subset used by GRojoA3N.
//!
//! The implementation lives in [`crate::ai::bots::common::manager`] because the
//! same Java class is used by MixedBot and Izanagi. This module only keeps the
//! bot-facing names so the generator and the public API stay unchanged.
//!
//! `A3NWithinGenerator` resolves the behaviour class by name at run time. The
//! competition controller only ever passes `"ManagerClosestEnemy"` (see
//! `GuidedA3NW(UnitTypeTable)` and `GuidedRojoA3N(UnitTypeTable)`), so that is
//! the only manager available.

use crate::ai::bots::common::manager;
use crate::units::Unit;

pub use crate::ai::bots::common::manager::{ManagerAbstraction, ManagerClosestEnemy};

/// Java's reflective `Class.forName("ai.asymmetric.ManagerUnits." + behavior)`
/// lookup. Only the manager used by GRojoA3N is available; the error keeps the
/// bot's original wording.
pub fn manager_by_name(
    behavior: &str,
    player_id: i32,
    num_units: usize,
) -> Result<Box<dyn ManagerAbstraction>, String> {
    manager::manager_by_name(behavior, player_id, num_units).map_err(|_| {
        format!(
            "GRojoA3N: asymmetric manager '{behavior}' is not ported (only ManagerClosestEnemy is used)"
        )
    })
}

/// Alias kept so existing imports keep working; the logic is shared.
pub fn control_units_for_ab(
    gs: &crate::state::GameState,
    player: i32,
    num_units: usize,
) -> Vec<Unit> {
    manager::control_units_for_ab(gs, player, num_units as i32)
}
