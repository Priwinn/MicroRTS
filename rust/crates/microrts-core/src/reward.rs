//! Reward functions from `src/ai/reward`.
//!
//! These are intentionally thin ports, including the reference quirks:
//! `CloserToEnemyUnitRewardFunction` is identical to
//! `CloserToEnemyBaseRewardFunction`, and `ResourceGatherRewardFunction`
//! reports `done` as soon as no resource remains.

use crate::action::{TYPE_ATTACK_LOCATION, TYPE_HARVEST, TYPE_PRODUCE, TYPE_RETURN};
use crate::game_state::GameState;
use crate::trace::TraceEntry;

/// Common contract of the Java `RewardFunctionInterface`.
pub trait RewardFunctionInterface {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        minplayer: i32,
        te: &TraceEntry,
        after_gs: &GameState,
    );
    fn get_reward(&self) -> f64;
    fn is_done(&self) -> bool;
    fn name(&self) -> &'static str;
}

/// Alias matching the shorter name used in the migration plan.
pub use RewardFunctionInterface as RewardFunction;

#[derive(Clone, Debug, Default)]
pub struct WinLossRewardFunction {
    pub reward: f64,
    pub done: bool,
}

impl RewardFunctionInterface for WinLossRewardFunction {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        _minplayer: i32,
        _te: &TraceEntry,
        after_gs: &GameState,
    ) {
        self.reward = 0.0;
        self.done = false;
        if after_gs.gameover() {
            self.done = true;
            self.reward = if after_gs.winner() == maxplayer {
                1.0
            } else {
                -1.0
            };
        }
    }
    fn get_reward(&self) -> f64 {
        self.reward
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn name(&self) -> &'static str {
        "WinLossRewardFunction"
    }
}

pub const ATTACK_REWARD: f64 = 1.0;

#[derive(Clone, Debug, Default)]
pub struct AttackRewardFunction {
    pub reward: f64,
    pub done: bool,
}

impl RewardFunctionInterface for AttackRewardFunction {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        minplayer: i32,
        te: &TraceEntry,
        _after_gs: &GameState,
    ) {
        self.reward = 0.0;
        self.done = false;
        for action in &te.actions {
            let Some(unit) = te.pgs.get_unit(action.unit_id) else {
                continue;
            };
            if unit.player == maxplayer && action.action.action_type == TYPE_ATTACK_LOCATION {
                if let Some(other) = te.pgs.get_unit_at(action.action.x, action.action.y) {
                    if other.player == minplayer {
                        self.reward += ATTACK_REWARD;
                    } else if other.player == maxplayer {
                        self.reward -= ATTACK_REWARD;
                    }
                }
            }
        }
    }
    fn get_reward(&self) -> f64 {
        self.reward
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn name(&self) -> &'static str {
        "AttackRewardFunction"
    }
}

pub const BUILDING_PRODUCE_REWARD: f64 = 1.0;

#[derive(Clone, Debug, Default)]
pub struct ProduceBuildingRewardFunction {
    pub reward: f64,
    pub done: bool,
}

impl RewardFunctionInterface for ProduceBuildingRewardFunction {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        _minplayer: i32,
        te: &TraceEntry,
        after_gs: &GameState,
    ) {
        self.reward = 0.0;
        self.done = false;
        let utt = after_gs.get_unit_type_table();
        for action in &te.actions {
            let Some(unit) = te.pgs.get_unit(action.unit_id) else {
                continue;
            };
            if unit.player != maxplayer || action.action.action_type != TYPE_PRODUCE {
                continue;
            }
            let Some(index) = action.action.unit_type else {
                continue;
            };
            let Some(unit_type) = utt.get_unit_type(index) else {
                continue;
            };
            if unit_type.name == "Barracks" || unit_type.name == "Base" {
                self.reward += BUILDING_PRODUCE_REWARD;
            }
        }
    }
    fn get_reward(&self) -> f64 {
        self.reward
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn name(&self) -> &'static str {
        "ProduceBuildingRewardFunction"
    }
}

pub const COMBAT_UNITS_PRODUCE_REWARD: f64 = 1.0;

#[derive(Clone, Debug, Default)]
pub struct ProduceCombatUnitRewardFunction {
    pub reward: f64,
    pub done: bool,
}

impl RewardFunctionInterface for ProduceCombatUnitRewardFunction {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        _minplayer: i32,
        te: &TraceEntry,
        after_gs: &GameState,
    ) {
        self.reward = 0.0;
        self.done = false;
        let utt = after_gs.get_unit_type_table();
        for action in &te.actions {
            let Some(unit) = te.pgs.get_unit(action.unit_id) else {
                continue;
            };
            if unit.player != maxplayer || action.action.action_type != TYPE_PRODUCE {
                continue;
            }
            let Some(index) = action.action.unit_type else {
                continue;
            };
            let Some(unit_type) = utt.get_unit_type(index) else {
                continue;
            };
            if unit_type.name == "Light" || unit_type.name == "Heavy" || unit_type.name == "Ranged"
            {
                self.reward += COMBAT_UNITS_PRODUCE_REWARD;
            }
        }
    }
    fn get_reward(&self) -> f64 {
        self.reward
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn name(&self) -> &'static str {
        "ProduceCombatUnitRewardFunction"
    }
}

pub const WORKER_PRODUCE_REWARD: f64 = 1.0;

#[derive(Clone, Debug, Default)]
pub struct ProduceWorkerRewardFunction {
    pub reward: f64,
    pub done: bool,
}

impl RewardFunctionInterface for ProduceWorkerRewardFunction {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        _minplayer: i32,
        te: &TraceEntry,
        after_gs: &GameState,
    ) {
        self.reward = 0.0;
        self.done = false;
        let utt = after_gs.get_unit_type_table();
        for action in &te.actions {
            let Some(unit) = te.pgs.get_unit(action.unit_id) else {
                continue;
            };
            if unit.player != maxplayer || action.action.action_type != TYPE_PRODUCE {
                continue;
            }
            let Some(index) = action.action.unit_type else {
                continue;
            };
            let Some(unit_type) = utt.get_unit_type(index) else {
                continue;
            };
            if unit_type.name == "Worker" {
                self.reward += WORKER_PRODUCE_REWARD;
            }
        }
    }
    fn get_reward(&self) -> f64 {
        self.reward
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn name(&self) -> &'static str {
        "ProduceWorkerRewardFunction"
    }
}

pub const RESOURCE_RETURN_REWARD: f64 = 1.0;
pub const RESOURCE_HARVEST_REWARD: f64 = 1.0;

#[derive(Clone, Debug, Default)]
pub struct ResourceGatherRewardFunction {
    pub reward: f64,
    pub done: bool,
}

impl RewardFunctionInterface for ResourceGatherRewardFunction {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        _minplayer: i32,
        te: &TraceEntry,
        after_gs: &GameState,
    ) {
        self.reward = 0.0;
        for action in &te.actions {
            let Some(unit) = te.pgs.get_unit(action.unit_id) else {
                continue;
            };
            if unit.player == maxplayer && action.action.action_type == TYPE_HARVEST {
                self.reward += RESOURCE_HARVEST_REWARD;
            } else if unit.player == maxplayer && action.action.action_type == TYPE_RETURN {
                self.reward += RESOURCE_RETURN_REWARD;
            }
        }
        self.done = true;
        let pgs = after_gs.get_physical_game_state();
        let utt = after_gs.get_unit_type_table();
        for unit in pgs.get_units() {
            if unit.unit_type(utt).name == "Resource" && unit.resources > 0 {
                self.done = false;
                return;
            }
        }
    }
    fn get_reward(&self) -> f64 {
        self.reward
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn name(&self) -> &'static str {
        "ResourceGatherRewardFunction"
    }
}

fn is_combat_or_worker(name: &str) -> bool {
    name == "Light" || name == "Heavy" || name == "Ranged" || name == "Worker"
}

fn closest_distance_to_base(
    pgs: &crate::map::PhysicalGameState,
    maxplayer: i32,
    base_x: i32,
    base_y: i32,
    utt: &crate::unit_type::UnitTypeTable,
) -> f64 {
    let mut minimum = 2_000_000_000.0f64;
    for unit in pgs.get_units() {
        if unit.player == maxplayer && is_combat_or_worker(&unit.unit_type(utt).name) {
            let dx = (base_x - unit.x) as f64;
            let dy = (base_y - unit.y) as f64;
            let distance = (dx * dx + dy * dy).sqrt();
            if distance < minimum {
                minimum = distance;
            }
        }
    }
    minimum
}

#[derive(Clone, Debug, Default)]
pub struct CloserToEnemyBaseRewardFunction {
    pub reward: f64,
    pub done: bool,
}

impl RewardFunctionInterface for CloserToEnemyBaseRewardFunction {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        minplayer: i32,
        te: &TraceEntry,
        after_gs: &GameState,
    ) {
        self.reward = 0.0;
        self.done = false;
        let utt = after_gs.get_unit_type_table();
        let enemey_base = te
            .pgs
            .get_units()
            .iter()
            .find(|unit| unit.player == minplayer && unit.unit_type(utt).name == "Base");
        let Some(enemy_base) = enemey_base else {
            return;
        };
        let old_distance =
            closest_distance_to_base(&te.pgs, maxplayer, enemy_base.x, enemy_base.y, utt);
        let new_distance = closest_distance_to_base(
            after_gs.get_physical_game_state(),
            maxplayer,
            enemy_base.x,
            enemy_base.y,
            utt,
        );
        self.reward = old_distance - new_distance;
    }
    fn get_reward(&self) -> f64 {
        self.reward
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn name(&self) -> &'static str {
        "CloserToEnemyBaseRewardFunction"
    }
}

/// The Java `CloserToEnemyUnitRewardFunction` is a verbatim copy of
/// `CloserToEnemyBaseRewardFunction`; preserve that behavior.
#[derive(Clone, Debug, Default)]
pub struct CloserToEnemyUnitRewardFunction {
    pub reward: f64,
    pub done: bool,
}

impl RewardFunctionInterface for CloserToEnemyUnitRewardFunction {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        minplayer: i32,
        te: &TraceEntry,
        after_gs: &GameState,
    ) {
        self.reward = 0.0;
        self.done = false;
        let utt = after_gs.get_unit_type_table();
        let enemy_base = te
            .pgs
            .get_units()
            .iter()
            .find(|unit| unit.player == minplayer && unit.unit_type(utt).name == "Base");
        let Some(enemy_base) = enemy_base else {
            return;
        };
        let old_distance =
            closest_distance_to_base(&te.pgs, maxplayer, enemy_base.x, enemy_base.y, utt);
        let new_distance = closest_distance_to_base(
            after_gs.get_physical_game_state(),
            maxplayer,
            enemy_base.x,
            enemy_base.y,
            utt,
        );
        self.reward = old_distance - new_distance;
    }
    fn get_reward(&self) -> f64 {
        self.reward
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn name(&self) -> &'static str {
        "CloserToEnemyUnitRewardFunction"
    }
}
