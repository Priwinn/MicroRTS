//! `ai.asymmetric.ManagerUnits` subset used by GRojoA3N.
//!
//! `A3NWithinGenerator` resolves the behaviour class by name at run time. The
//! competition controller only ever passes `"ManagerClosestEnemy"` (see
//! `GuidedA3NW(UnitTypeTable)` and `GuidedRojoA3N(UnitTypeTable)`), so that is
//! the only manager ported here. The other managers in the jar are unused by
//! this bot and are intentionally left for a shared asymmetric-search module.
//!
//! Java quirks preserved:
//! - `ManagerClosestEnemy` starts from the first own unit and only replaces it
//!   on a strictly smaller squared Euclidean distance, so ties keep the first
//!   unit in game-state order.
//! - The "closest enemy" used for the distance is chosen with Manhattan
//!   distance and a strict `<` update, again keeping the first enemy on ties.
//! - If the player has no more units than `numUnits`, the selected set is
//!   cleared and *all* player units are returned (not just `numUnits`).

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
        if units.is_empty() {
            if let Some(id) = self.id_unit_more_closest(gs) {
                if let Some(unit) = gs.get_unit(id) {
                    units.push(unit.clone());
                }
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

/// Java's reflective `Class.forName("ai.asymmetric.ManagerUnits." + behavior)`
/// lookup. Only the manager used by GRojoA3N is available.
pub fn manager_by_name(
    behavior: &str,
    player_id: i32,
    num_units: usize,
) -> Result<Box<dyn ManagerAbstraction>, String> {
    match behavior {
        "ManagerClosestEnemy" => Ok(Box::new(ManagerClosestEnemy::new(player_id, num_units))),
        other => Err(format!(
            "GRojoA3N: asymmetric manager '{other}' is not ported (only ManagerClosestEnemy is used)"
        )),
    }
}
