//! `ai.mcts.believestatemcts`.
//!
//! The belief-state AIs subclass `NaiveMCTS` and replace the state passed to the
//! search with a sampled world reconstructed from the fog-of-war observations.
//! Rust's `AI::get_action` receives `&GameState`; the partial-observation view is
//! marked with `GameState::observer` by `PartiallyObservableGameState`, so the
//! `instanceof PartiallyObservableGameState` checks can be reproduced.

#![allow(non_camel_case_types)]

use crate::action::{TYPE_ATTACK_LOCATION, TYPE_MOVE, TYPE_PRODUCE};
use crate::ai::AI;
use crate::observation::PartiallyObservableGameState;
use crate::state::GameState;
use crate::units::Unit;

pub mod bs1;
pub mod bs2;
pub mod bs3;

pub use bs1::{BS1_NaiveMCTS, BS1_NaiveMCTSFixed};
pub use bs2::{BS2_NaiveMCTS, BS2_NaiveMCTSFixed};
pub use bs3::{BS3_NaiveMCTS, BS3_NaiveMCTSFixed};

/// Java's `ai.mcts.believestatemcts.AIWithBelieveState`.
pub trait AIWithBelieveState: AI {
    fn set_initial_believe_state(
        &mut self,
        player: i32,
        gs: &GameState,
        pogs: &PartiallyObservableGameState,
    );

    fn get_believe_units(&self) -> Vec<Unit>;

    /// Java's static `AIWithBelieveState.getJaccardIndex`.
    fn get_jaccard_index(
        &self,
        player: i32,
        gs: &GameState,
        pogs: &PartiallyObservableGameState,
        believe_units: &[Unit],
    ) -> f64 {
        jaccard_index(player, gs, pogs, believe_units)
    }
}

/// Java's `getJaccardIndex`, including its mutable `A` accumulator (which is
/// incremented for each visible friendly unit even though it starts at the
/// number of believed units).
pub fn jaccard_index(
    player: i32,
    gs: &GameState,
    pogs: &PartiallyObservableGameState,
    believe_units: &[Unit],
) -> f64 {
    let max_dist = (gs.pgs().width() + gs.pgs().height() + 1) as f64;
    let mut ab_intersection = 0.0f64;
    let mut a = believe_units.len() as f64;
    let mut b = 0.0f64;
    let mut unit_seen = vec![false; believe_units.len()];

    for unit in gs.get_units() {
        if unit.player != player {
            continue;
        }
        b += 1.0;
        if pogs.observable(unit.x, unit.y) {
            ab_intersection += 1.0;
            a += 1.0;
        } else {
            let mut closest: Option<usize> = None;
            let mut min_dist = max_dist;
            for (index, believed) in believe_units.iter().enumerate() {
                if unit_seen[index] {
                    continue;
                }
                if believed.id == unit.id {
                    closest = Some(index);
                    min_dist = ((believed.x - unit.x).abs() + (believed.y - unit.y).abs()) as f64;
                    break;
                } else if believed.type_id == unit.type_id {
                    let distance =
                        ((believed.x - unit.x).abs() + (believed.y - unit.y).abs()) as f64;
                    if min_dist > distance {
                        closest = Some(index);
                        min_dist = distance;
                    }
                }
            }
            if let Some(index) = closest {
                unit_seen[index] = true;
                let norm_dist = 1.0 - (min_dist / max_dist);
                ab_intersection += norm_dist;
            }
        }
    }

    let denominator = a + b - ab_intersection;
    if denominator == 0.0 {
        f64::NAN
    } else {
        ab_intersection / denominator
    }
}

/// Java's `wasUnderAttack`.
pub(crate) fn was_under_attack(last_observed_game: &GameState, unit: &Unit) -> bool {
    last_observed_game.unit_actions.iter().any(|assignment| {
        assignment.action.action_type == TYPE_ATTACK_LOCATION
            && assignment.action.x == unit.x
            && assignment.action.y == unit.y
    })
}

/// Java's `wasVisibleOpponentMovingTo`.
pub(crate) fn was_visible_opponent_moving_to(
    last_observed_game: &GameState,
    opponent: i32,
    x: i32,
    y: i32,
) -> bool {
    if !last_observed_game.free(x, y) {
        return true;
    }
    for unit in last_observed_game.get_units() {
        if unit.player != opponent {
            continue;
        }
        let Some(assignment) = last_observed_game.get_action_assignment(unit) else {
            continue;
        };
        if assignment.action.action_type != TYPE_MOVE {
            continue;
        }
        let (offset_x, offset_y) = direction_offset(assignment.action.parameter);
        if unit.x + offset_x == x && unit.y + offset_y == y {
            return true;
        }
    }
    false
}

pub(crate) fn direction_offset(direction: i32) -> (i32, i32) {
    match direction {
        crate::action::DIRECTION_UP => (0, -1),
        crate::action::DIRECTION_RIGHT => (1, 0),
        crate::action::DIRECTION_DOWN => (0, 1),
        crate::action::DIRECTION_LEFT => (-1, 0),
        _ => (0, 0),
    }
}

/// Whether a position is free in the belief state (no last-known or inferred
/// unit occupies it).
pub(crate) fn believe_free(last_known: &[Unit], infered: &[Unit], x: i32, y: i32) -> bool {
    !last_known.iter().any(|u| u.x == x && u.y == y)
        && !infered.iter().any(|u| u.x == x && u.y == y)
}

/// Java's `getClosestNotObservableLocationNear`: the exact clockwise spiral
/// (down, right, up, left) used by `BS3_NaiveMCTS`.
pub(crate) fn get_closest_not_observable_location_near(
    gs: &GameState,
    unit: &mut Unit,
    start_x: i32,
    start_y: i32,
    last_known: &[Unit],
    infered: &[Unit],
) -> bool {
    let mut x = start_x;
    let mut y = start_y;
    let mut length = 1i32;
    let mut j = 0i32;
    let mut first = true;
    let mut dx = 0i32;
    let mut dy = 1i32;
    let max_length = gs.pgs().width().max(gs.pgs().height());

    while length < max_length {
        if x >= 0
            && x < gs.pgs().width()
            && y >= 0
            && y < gs.pgs().height()
            && !gs.observable(x, y)
            && gs.free(x, y)
            && believe_free(last_known, infered, x, y)
        {
            unit.x = x;
            unit.y = y;
            return true;
        }

        x += dx;
        y += dy;
        j += 1;
        if j == length {
            j = 0;
            if !first {
                length += 1;
            }
            first = !first;
            if dx == 0 {
                dx = dy;
                dy = 0;
            } else {
                dy = -dx;
                dx = 0;
            }
        }
    }
    false
}

/// Corrected relocation search: covers every cell on the map, ordered by
/// Manhattan distance from the start (row-major within a distance). Java's
/// bounded spiral stops after `max(width, height)` steps and can miss valid fog
/// cells even when one exists.
pub(crate) fn get_closest_not_observable_location_near_full(
    gs: &GameState,
    unit: &mut Unit,
    start_x: i32,
    start_y: i32,
    last_known: &[Unit],
    infered: &[Unit],
) -> bool {
    let width = gs.pgs().width();
    let height = gs.pgs().height();
    let max_distance = start_x.max(width - 1 - start_x) + start_y.max(height - 1 - start_y);
    for distance in 0..=max_distance {
        for y in 0..height {
            for x in 0..width {
                if (x - start_x).abs() + (y - start_y).abs() != distance {
                    continue;
                }
                if !gs.observable(x, y)
                    && gs.free(x, y)
                    && believe_free(last_known, infered, x, y)
                {
                    unit.x = x;
                    unit.y = y;
                    return true;
                }
            }
        }
    }
    false
}

/// Moves a unit into the fog of war if the Java move-assignment logic says it
/// went out of sight.
pub(crate) fn move_into_fog(last_observed_game: &GameState, gs: &GameState, unit: &Unit) -> bool {
    let Some(assignment) = last_observed_game.get_action_assignment(unit) else {
        return false;
    };
    if assignment.action.action_type != TYPE_MOVE {
        return false;
    }
    let (offset_x, offset_y) = direction_offset(assignment.action.parameter);
    !gs.observable(unit.x + offset_x, unit.y + offset_y)
}

/// Java's `TYPE_PRODUCE` conflict check also uses the direction.
pub(crate) fn is_move_or_produce(unit_action_type: i32) -> bool {
    unit_action_type == TYPE_MOVE || unit_action_type == TYPE_PRODUCE
}

/// Shared helper: remove a unit from a list by public ID.
pub(crate) fn remove_unit_by_id(units: &mut Vec<Unit>, id: u64) {
    if let Some(position) = units.iter().position(|unit| unit.id == id) {
        units.remove(position);
    }
}

/// Shared helper: first unsupported unit type index, if `type_seen` is stale.
pub(crate) fn ensure_type_seen(type_seen: &mut Vec<bool>, unit_count: usize) {
    if type_seen.len() < unit_count {
        type_seen.resize(unit_count, false);
    }
}
