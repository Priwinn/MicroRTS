//! Reward functions (`ai.reward`).

use crate::action::{TYPE_ATTACK_LOCATION, TYPE_HARVEST, TYPE_PRODUCE, TYPE_RETURN};
use crate::state::GameState;
use crate::trace::TraceEntry;
use crate::units::Unit;

pub trait RewardFunction {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        minplayer: i32,
        te: &TraceEntry,
        after_gs: &GameState,
    );
    fn reward(&self) -> f64;
    fn is_done(&self) -> bool;
    fn name(&self) -> &'static str;
}

fn promotion_names(te: &TraceEntry, after_gs: &GameState, maxplayer: i32) -> Vec<String> {
    let mut names = Vec::new();
    for (unit, action) in &te.actions {
        if unit.player != maxplayer || action.action_type != TYPE_PRODUCE {
            continue;
        }
        if let Some(type_id) = action.unit_type {
            if let Some(unit_type) = after_gs.utt().get_unit_type(type_id) {
                names.push(unit_type.name.clone());
            }
        }
    }
    names
}

pub struct AttackRewardFunction {
    pub attack_reward: f64,
    reward: f64,
    done: bool,
}

impl Default for AttackRewardFunction {
    fn default() -> Self {
        Self {
            attack_reward: 1.0,
            reward: 0.0,
            done: false,
        }
    }
}

impl RewardFunction for AttackRewardFunction {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        minplayer: i32,
        te: &TraceEntry,
        _after_gs: &GameState,
    ) {
        self.reward = 0.0;
        self.done = false;
        for (unit, action) in &te.actions {
            if unit.player != maxplayer || action.action_type != TYPE_ATTACK_LOCATION {
                continue;
            }
            if let Some(target) = te.pgs.get_unit_at(action.x, action.y) {
                if target.player == minplayer {
                    self.reward += self.attack_reward;
                } else if target.player == maxplayer {
                    self.reward -= self.attack_reward;
                }
            }
        }
    }
    fn reward(&self) -> f64 {
        self.reward
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn name(&self) -> &'static str {
        "AttackRewardFunction"
    }
}

fn closest_to_enemy_base(
    maxplayer: i32,
    minplayer: i32,
    te: &TraceEntry,
    after_gs: &GameState,
) -> f64 {
    let Some(base) = te.pgs.units.iter().find(|u| {
        u.player == minplayer
            && after_gs
                .utt()
                .get_unit_type(u.type_id)
                .is_some_and(|t| t.name == "Base")
    }) else {
        return 0.0;
    };
    let distance_named = |units: &[Unit], utt: &crate::units::UnitTypeTable| {
        units
            .iter()
            .filter(|u| {
                u.player == maxplayer
                    && utt.get_unit_type(u.type_id).is_some_and(|t| {
                        matches!(t.name.as_str(), "Light" | "Heavy" | "Ranged" | "Worker")
                    })
            })
            .map(|u| {
                let dx = (base.x - u.x) as f64;
                let dy = (base.y - u.y) as f64;
                (dx * dx + dy * dy).sqrt()
            })
            .fold(f64::INFINITY, f64::min)
    };
    let old = distance_named(&te.pgs.units, after_gs.utt());
    let new = distance_named(&after_gs.pgs().units, after_gs.utt());
    if old.is_finite() && new.is_finite() {
        old - new
    } else {
        0.0
    }
}

pub struct CloserToEnemyBaseRewardFunction {
    reward: f64,
    done: bool,
}
pub struct CloserToEnemyUnitRewardFunction {
    reward: f64,
    done: bool,
}
impl Default for CloserToEnemyBaseRewardFunction {
    fn default() -> Self {
        Self {
            reward: 0.0,
            done: false,
        }
    }
}
impl Default for CloserToEnemyUnitRewardFunction {
    fn default() -> Self {
        Self {
            reward: 0.0,
            done: false,
        }
    }
}
impl RewardFunction for CloserToEnemyBaseRewardFunction {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        minplayer: i32,
        te: &TraceEntry,
        after_gs: &GameState,
    ) {
        self.reward = closest_to_enemy_base(maxplayer, minplayer, te, after_gs);
        self.done = false;
    }
    fn reward(&self) -> f64 {
        self.reward
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn name(&self) -> &'static str {
        "CloserToEnemyBaseRewardFunction"
    }
}
impl RewardFunction for CloserToEnemyUnitRewardFunction {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        minplayer: i32,
        te: &TraceEntry,
        after_gs: &GameState,
    ) {
        self.reward = closest_to_enemy_base(maxplayer, minplayer, te, after_gs);
        self.done = false;
    }
    fn reward(&self) -> f64 {
        self.reward
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn name(&self) -> &'static str {
        "CloserToEnemyUnitRewardFunction"
    }
}

pub struct ProduceBuildingRewardFunction {
    pub reward_per_action: f64,
    reward: f64,
    done: bool,
}
pub struct ProduceCombatUnitRewardFunction {
    pub reward_per_action: f64,
    reward: f64,
    done: bool,
}
pub struct ProduceWorkerRewardFunction {
    pub reward_per_action: f64,
    reward: f64,
    done: bool,
}

macro_rules! produce_reward {
    ($name:ident, $label:literal, $predicate:expr) => {
        impl Default for $name {
            fn default() -> Self {
                Self {
                    reward_per_action: 1.0,
                    reward: 0.0,
                    done: false,
                }
            }
        }
        impl RewardFunction for $name {
            fn compute_reward(
                &mut self,
                maxplayer: i32,
                _minplayer: i32,
                te: &TraceEntry,
                after_gs: &GameState,
            ) {
                self.reward = promotion_names(te, after_gs, maxplayer)
                    .iter()
                    .filter(|name| $predicate(name.as_str()))
                    .count() as f64
                    * self.reward_per_action;
                self.done = false;
            }
            fn reward(&self) -> f64 {
                self.reward
            }
            fn is_done(&self) -> bool {
                self.done
            }
            fn name(&self) -> &'static str {
                $label
            }
        }
    };
}

produce_reward!(
    ProduceBuildingRewardFunction,
    "ProduceBuildingRewardFunction",
    |name: &str| name == "Barracks" || name == "Base"
);
produce_reward!(
    ProduceCombatUnitRewardFunction,
    "ProduceCombatUnitRewardFunction",
    |name: &str| matches!(name, "Light" | "Heavy" | "Ranged")
);
produce_reward!(
    ProduceWorkerRewardFunction,
    "ProduceWorkerRewardFunction",
    |name: &str| name == "Worker"
);

pub struct ResourceGatherRewardFunction {
    pub harvest_reward: f64,
    pub return_reward: f64,
    reward: f64,
    done: bool,
}
impl Default for ResourceGatherRewardFunction {
    fn default() -> Self {
        Self {
            harvest_reward: 1.0,
            return_reward: 1.0,
            reward: 0.0,
            done: false,
        }
    }
}
impl RewardFunction for ResourceGatherRewardFunction {
    fn compute_reward(
        &mut self,
        maxplayer: i32,
        _minplayer: i32,
        te: &TraceEntry,
        after_gs: &GameState,
    ) {
        self.reward = 0.0;
        for (unit, action) in &te.actions {
            if unit.player != maxplayer {
                continue;
            }
            if action.action_type == TYPE_HARVEST {
                self.reward += self.harvest_reward;
            } else if action.action_type == TYPE_RETURN {
                self.reward += self.return_reward;
            }
        }
        self.done = !after_gs.pgs().units.iter().any(|unit| {
            after_gs
                .utt()
                .get_unit_type(unit.type_id)
                .is_some_and(|t| t.is_resource && unit.resources > 0)
        });
    }
    fn reward(&self) -> f64 {
        self.reward
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn name(&self) -> &'static str {
        "ResourceGatherRewardFunction"
    }
}

pub struct WinLossRewardFunction {
    reward: f64,
    done: bool,
}
impl Default for WinLossRewardFunction {
    fn default() -> Self {
        Self {
            reward: 0.0,
            done: false,
        }
    }
}
impl RewardFunction for WinLossRewardFunction {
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
    fn reward(&self) -> f64 {
        self.reward
    }
    fn is_done(&self) -> bool {
        self.done
    }
    fn name(&self) -> &'static str {
        "WinLossRewardFunction"
    }
}
