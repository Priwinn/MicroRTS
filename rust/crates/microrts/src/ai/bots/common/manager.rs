//! `ai.asymmetric.ManagerUnits` â€” the unit-selection managers used by the
//! asymmetric CMAB generators.
//!
//! `ManagerClosestEnemy` is byte-for-byte the same class in the Tiamat,
//! Izanagi, MixedBot and GRojoA3N jars (only the package prefix differs), and
//! all four ports had their own copy. The single implementation lives here.
//!
//! Java quirks preserved:
//! - `ManagerClosestEnemy` starts from the first own unit and only replaces it
//!   on a strictly smaller squared Euclidean distance, so ties keep the first
//!   unit in game-state order.
//! - The "closest enemy" used for the distance is chosen with Manhattan
//!   distance and a strict `<` update, again keeping the first enemy on ties.
//! - If the player has no more units than `numUnits`, the selected set is
//!   cleared and *all* player units are returned (not just `numUnits`).
//! - `numUnits == 0` returns an empty set.
//! - The insertion sort in `sortUnits` uses `>=` in its shift test, so equal
//!   distances keep the later unit first.

use crate::state::GameState;
use crate::units::Unit;

/// `ai.asymmetric.ManagerUnits.IManagerAbstraction`.
pub trait ManagerAbstraction {
    fn control_units_for_ab(&mut self, gs: &GameState, units: &mut Vec<Unit>);
    fn name(&self) -> &'static str;
}

/// `ai.asymmetric.ManagerUnits.ManagerClosestEnemy`.
#[derive(Clone, Debug)]
pub struct ManagerClosestEnemy {
    player_id: i32,
    num_units: usize,
}

impl ManagerClosestEnemy {
    pub fn new(player_id: i32, num_units: usize) -> Self {
        Self {
            player_id,
            num_units,
        }
    }

    fn units_player(gs: &GameState, player: i32) -> Vec<Unit> {
        gs.pgs()
            .units
            .iter()
            .filter(|u| u.player == player)
            .cloned()
            .collect()
    }

    fn closest_enemy(gs: &GameState, ally: &Unit, player: i32) -> Option<Unit> {
        let mut closest: Option<Unit> = None;
        let mut closest_distance = 0;
        for other in &gs.pgs().units {
            if other.player < 0 || other.player == player {
                continue;
            }
            let d = (other.x - ally.x).abs() + (other.y - ally.y).abs();
            if closest.is_some() && d >= closest_distance {
                continue;
            }
            closest = Some(other.clone());
            closest_distance = d;
        }
        closest
    }

    fn id_unit_more_closest(&self, gs: &GameState) -> Option<u64> {
        let units = Self::units_player(gs, self.player_id);
        let mut chosen = units.first()?.clone();
        let mut min_distance = 1_000_000.0f64;
        for unit in &units {
            let Some(enemy) = Self::closest_enemy(gs, unit, self.player_id) else {
                continue;
            };
            let dx = (unit.x - enemy.x) as f64;
            let dy = (unit.y - enemy.y) as f64;
            let distance_sq = dx * dx + dy * dy;
            if distance_sq < min_distance {
                min_distance = distance_sq;
                chosen = unit.clone();
            }
        }
        Some(chosen.id)
    }

    fn unit_exist_in_array(unit: &Unit, units: &[Unit]) -> bool {
        units.iter().any(|u| u.id == unit.id)
    }

    fn exist_units_to_add(gs: &GameState, player: i32, units: &[Unit]) -> bool {
        Self::units_player(gs, player)
            .iter()
            .any(|u| !Self::unit_exist_in_array(u, units))
    }

    fn id_unit_add(&self, gs: &GameState, units: &[Unit]) -> Option<u64> {
        let mut remaining: Vec<Unit> = Self::units_player(gs, self.player_id)
            .into_iter()
            .filter(|u| !Self::unit_exist_in_array(u, units))
            .collect();
        if remaining.is_empty() {
            return None;
        }
        // Java insertion sort: ascending distance to the unit's closest enemy;
        // `>=` in the shift condition keeps the later unit first on ties.
        for i in 1..remaining.len() {
            let key = remaining[i].clone();
            let enemy_key = Self::closest_enemy(gs, &key, self.player_id);
            let mut j = i as isize - 1;
            let mut enemy_j = Self::closest_enemy(gs, &remaining[j as usize], self.player_id);
            let distance = |u: &Unit, e: &Option<Unit>| -> f64 {
                let Some(e) = e else { return f64::INFINITY };
                let dx = (u.x - e.x) as f64;
                let dy = (u.y - e.y) as f64;
                dx * dx + dy * dy
            };
            while j >= 0 && distance(&remaining[j as usize], &enemy_j) >= distance(&key, &enemy_key)
            {
                remaining[(j + 1) as usize] = remaining[j as usize].clone();
                j -= 1;
                if j >= 0 {
                    enemy_j = Self::closest_enemy(gs, &remaining[j as usize], self.player_id);
                }
            }
            remaining[(j + 1) as usize] = key;
        }
        Some(remaining[0].id)
    }
}

impl ManagerAbstraction for ManagerClosestEnemy {
    fn control_units_for_ab(&mut self, gs: &GameState, units: &mut Vec<Unit>) {
        units.clear();
        if self.num_units == 0 {
            return;
        }
        if let Some(id) = self.id_unit_more_closest(gs) {
            if let Some(unit) = gs.get_unit(id) {
                units.push(unit.clone());
            }
        }
        let total = Self::units_player(gs, self.player_id).len();
        if total <= self.num_units {
            units.clear();
            units.extend(
                gs.get_units()
                    .iter()
                    .filter(|u| u.player == self.player_id)
                    .cloned(),
            );
            return;
        }
        if units.len() >= self.num_units {
            return;
        }
        // Java loops at most 20 times, whether or not a unit was added.
        for _ in 0..20 {
            if units.len() >= self.num_units || !Self::exist_units_to_add(gs, self.player_id, units)
            {
                break;
            }
            let Some(id) = self.id_unit_add(gs, units) else {
                break;
            };
            let Some(unit) = gs.get_unit(id) else {
                continue;
            };
            units.push(unit.clone());
        }
    }

    fn name(&self) -> &'static str {
        "ManagerClosestEnemy"
    }
}

/// Convenience form of `controlUnitsForAB` for callers that build a fresh list
/// (MixedBot and Izanagi both use this shape).
pub fn control_units_for_ab(gs: &GameState, player: i32, num_units: i32) -> Vec<Unit> {
    let mut controlled = Vec::new();
    if num_units <= 0 {
        return controlled;
    }
    ManagerClosestEnemy::new(player, num_units as usize).control_units_for_ab(gs, &mut controlled);
    controlled
}

/// Java's reflective `Class.forName("ai.asymmetric.ManagerUnits." + behavior)`.
///
/// Only the manager used by the ported bots is available. The error string is
/// returned so each bot can word its "not ported" diagnostic as before.
pub fn manager_by_name(
    behavior: &str,
    player_id: i32,
    num_units: usize,
) -> Result<Box<dyn ManagerAbstraction>, String> {
    match behavior {
        "ManagerClosestEnemy" => Ok(Box::new(ManagerClosestEnemy::new(player_id, num_units))),
        other => Err(format!(
            "asymmetric manager '{other}' is not ported (only ManagerClosestEnemy is used)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pgs::PhysicalGameState;
    use crate::units::UnitTypeTable;
    use std::path::Path;

    fn state() -> GameState {
        let utt = UnitTypeTable::new(1, 1);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .join("maps")
            .join("8x8")
            .join("basesWorkers8x8.xml");
        let pgs = PhysicalGameState::load(path.to_str().unwrap(), &utt).unwrap();
        GameState::new(pgs, utt)
    }

    #[test]
    fn closest_enemy_manager_matches_java_selection() {
        let gs = state();
        assert!(control_units_for_ab(&gs, 1, 0).is_empty());

        // More own units than requested: only the unit closest to an enemy.
        let one = control_units_for_ab(&gs, 1, 1);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].player, 1);
        assert_eq!(
            one[0].type_id,
            gs.utt().index_of_name("Base").unwrap(),
            "the base is closest to the enemy on this map"
        );

        // Fewer/equal own units than requested: every own unit is returned.
        let all = control_units_for_ab(&gs, 1, 10);
        assert_eq!(
            all.len(),
            gs.pgs().units.iter().filter(|u| u.player == 1).count()
        );
        assert!(all.iter().all(|unit| unit.player == 1));
    }

    #[test]
    fn manager_by_name_reports_unsupported_managers() {
        let gs = state();
        let mut manager = manager_by_name("ManagerClosestEnemy", 0, 1).unwrap();
        let mut units = Vec::new();
        manager.control_units_for_ab(&gs, &mut units);
        assert_eq!(units.len(), 1);
        assert_eq!(manager.name(), "ManagerClosestEnemy");
        assert!(manager_by_name("ManagerRandom", 0, 1).is_err());
    }
}
