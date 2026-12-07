//! Trace replay and snapshot verification.
//!
//! This mirrors the replay loop used by the Java `TestTracesIntegrity` test,
//! but also compares the simulated state with every recorded snapshot. The
//! comparison deliberately checks unit order as well as per-unit state, since
//! `PhysicalGameState.units` is an ordered list in Java.

use microrts_core::{
    Error, GameState, PhysicalGameState, PlayerAction, Result, Trace, TraceEntry, TYPE_NONE,
};

/// Summary of a successful replay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplayReport {
    pub entries: usize,
    pub last_time: i32,
    pub game_over: bool,
}

/// Replay every entry of `trace`, starting from `initial_pgs`.
///
/// If `strict_ids` is false, the same position/type ID-synchronization
/// heuristic as `Trace.getGameStateAtCycle` is applied before every snapshot
/// comparison. This is required by historical traces whose unit IDs drifted.
pub fn replay_trace(
    trace: &Trace,
    initial_pgs: PhysicalGameState,
    strict_ids: bool,
) -> Result<ReplayReport> {
    let utt = trace.get_unit_type_table().clone();
    let mut gs = GameState::new(initial_pgs, utt);
    let mut game_over = false;
    let mut entries = 0usize;
    let mut last_time = 0i32;

    for entry in trace.get_entries() {
        while gs.get_time() < entry.time {
            if game_over {
                return Err(Error::Illegal(format!(
                    "game ended before trace entry {}",
                    entry.time
                )));
            }
            game_over = gs.cycle();
        }

        if !strict_ids {
            microrts_core::trace::sync_unit_ids(&mut gs, &entry.pgs);
        }
        entries += 1;
        last_time = entry.time;

        compare_snapshot(&gs, entry).map_err(|error| {
            Error::Illegal(format!("snapshot mismatch at time {}: {error}", entry.time))
        })?;

        let mut pa0 = PlayerAction::new();
        let mut pa1 = PlayerAction::new();
        let mut contains_real_actions = false;
        for trace_action in &entry.actions {
            let unit = entry.pgs.get_unit(trace_action.unit_id).ok_or_else(|| {
                Error::Illegal(format!(
                    "action for unknown unit {} at time {}",
                    trace_action.unit_id, entry.time
                ))
            })?;
            match unit.player {
                0 => pa0.add_unit_action(unit, trace_action.action.clone()),
                1 => pa1.add_unit_action(unit, trace_action.action.clone()),
                player => {
                    return Err(Error::Illegal(format!(
                        "action by neutral or invalid player {player} at time {}",
                        entry.time
                    )));
                }
            }
            contains_real_actions |= trace_action.action.action_type != TYPE_NONE;
        }

        let issued0 = gs.issue_safe(&mut pa0);
        let issued1 = gs.issue_safe(&mut pa1);
        if contains_real_actions != (issued0 || issued1) {
            return Err(Error::Illegal(format!(
                "issueSafe result differs from trace at time {}",
                entry.time
            )));
        }
    }

    Ok(ReplayReport {
        entries,
        last_time,
        game_over,
    })
}

/// Compare the live game state against a recorded trace entry.
///
/// IDs must already be synchronized when the historical heuristic is desired.
/// Player resources and unit-list order are part of the contract.
pub fn compare_snapshot(gs: &GameState, entry: &TraceEntry) -> Result<()> {
    let simulated = gs.get_physical_game_state();
    let recorded = &entry.pgs;

    if simulated.get_width() != recorded.get_width()
        || simulated.get_height() != recorded.get_height()
    {
        return Err(Error::Illegal(format!(
            "map size differs: simulated {}x{}, trace {}x{}",
            simulated.get_width(),
            simulated.get_height(),
            recorded.get_width(),
            recorded.get_height()
        )));
    }
    if simulated.terrain_string() != recorded.terrain_string() {
        return Err(Error::Illegal("terrain differs".to_string()));
    }
    if simulated.unit_count() != recorded.unit_count() {
        return Err(Error::Illegal(format!(
            "unit count differs: simulated {}, trace {}",
            simulated.unit_count(),
            recorded.unit_count()
        )));
    }

    for (index, unit) in recorded.get_units().iter().enumerate() {
        let other = simulated.get_unit(unit.id).ok_or_else(|| {
            Error::Illegal(format!(
                "missing unit {} at ({}, {})",
                unit.id, unit.x, unit.y
            ))
        })?;
        if simulated.get_units()[index].id != unit.id {
            return Err(Error::Illegal(format!(
                "unit order differs at index {index}: simulated {}, trace {}",
                simulated.get_units()[index].id,
                unit.id
            )));
        }
        if other.x != unit.x || other.y != unit.y {
            return Err(Error::Illegal(format!(
                "unit {} position differs: simulated ({}, {}), trace ({}, {})",
                unit.id, other.x, other.y, unit.x, unit.y
            )));
        }
        if other.unit_type != unit.unit_type || other.player != unit.player {
            return Err(Error::Illegal(format!(
                "unit {} type/player differs: simulated ({}, {}), trace ({}, {})",
                unit.id, other.unit_type, other.player, unit.unit_type, unit.player
            )));
        }
        if other.hitpoints != unit.hitpoints {
            return Err(Error::Illegal(format!(
                "unit {} HP differs: simulated {}, trace {}",
                unit.id, other.hitpoints, unit.hitpoints
            )));
        }
        if other.resources != unit.resources {
            return Err(Error::Illegal(format!(
                "unit {} carried resources differ: simulated {}, trace {}",
                unit.id, other.resources, unit.resources
            )));
        }
    }

    if simulated.get_players().len() != recorded.get_players().len() {
        return Err(Error::Illegal(format!(
            "player count differs: simulated {}, trace {}",
            simulated.get_players().len(),
            recorded.get_players().len()
        )));
    }
    for (simulated_player, recorded_player) in
        simulated.get_players().iter().zip(recorded.get_players())
    {
        if simulated_player.id != recorded_player.id {
            return Err(Error::Illegal(format!(
                "player order differs: simulated {}, trace {}",
                simulated_player.id, recorded_player.id
            )));
        }
        if simulated_player.resources != recorded_player.resources {
            return Err(Error::Illegal(format!(
                "player {} resources differ: simulated {}, trace {}",
                recorded_player.id, simulated_player.resources, recorded_player.resources
            )));
        }
    }

    Ok(())
}
