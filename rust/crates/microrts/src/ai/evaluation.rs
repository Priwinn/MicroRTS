//! Board evaluation functions (`ai.evaluation`).

use crate::state::GameState;
use crate::units::Unit;

pub const VICTORY: f32 = 10_000.0;

pub trait EvaluationFunction {
    fn evaluate(&self, maxplayer: i32, minplayer: i32, gs: &GameState) -> f32;
    fn upper_bound(&self, gs: &GameState) -> f32;
    fn name(&self) -> &'static str;
}

fn unit_max_hp(gs: &GameState, unit: &Unit) -> f32 {
    gs.utt()
        .get_unit_type(unit.type_id)
        .map(|t| t.hp as f32)
        .unwrap_or(1.0)
}

fn unit_cost(gs: &GameState, unit: &Unit) -> f32 {
    gs.utt()
        .get_unit_type(unit.type_id)
        .map(|t| t.cost as f32)
        .unwrap_or(0.0)
}

fn resources(gs: &GameState, player: i32) -> f32 {
    gs.get_player(player)
        .map(|p| p.resources as f32)
        .unwrap_or(0.0)
}

/// `SimpleEvaluationFunction`; `SimpleOpt` is the same shape with tuned weights.
pub struct SimpleEvaluationFunction {
    pub resource: f32,
    pub resource_in_worker: f32,
    pub unit_bonus_multiplier: f32,
}

impl Default for SimpleEvaluationFunction {
    fn default() -> Self {
        Self {
            resource: 20.0,
            resource_in_worker: 10.0,
            unit_bonus_multiplier: 40.0,
        }
    }
}

impl SimpleEvaluationFunction {
    pub fn optimized() -> Self {
        Self {
            resource: 0.19059792,
            resource_in_worker: 0.605_135_3,
            unit_bonus_multiplier: 0.30983887,
        }
    }

    pub fn base_score(&self, player: i32, gs: &GameState) -> f32 {
        let mut score = resources(gs, player) * self.resource;
        for unit in &gs.pgs().units {
            if unit.player != player {
                continue;
            }
            score += unit.resources as f32 * self.resource_in_worker;
            score += self.unit_bonus_multiplier
                * (unit_cost(gs, unit) * unit.hitpoints as f32 / unit_max_hp(gs, unit));
        }
        score
    }
}

impl EvaluationFunction for SimpleEvaluationFunction {
    fn evaluate(&self, maxplayer: i32, minplayer: i32, gs: &GameState) -> f32 {
        self.base_score(maxplayer, gs) - self.base_score(minplayer, gs)
    }

    fn upper_bound(&self, gs: &GameState) -> f32 {
        let mut free_resources = 0.0;
        let mut player_resources = [resources(gs, 0), resources(gs, 1)];
        for unit in &gs.pgs().units {
            match unit.player {
                -1 => free_resources += unit.resources as f32,
                0 => player_resources[0] += unit.resources as f32 + unit_cost(gs, unit),
                1 => player_resources[1] += unit.resources as f32 + unit_cost(gs, unit),
                _ => {}
            }
        }
        (free_resources + player_resources[0].max(player_resources[1])) * self.unit_bonus_multiplier
    }

    fn name(&self) -> &'static str {
        "SimpleEvaluationFunction"
    }
}

pub struct SimpleOptEvaluationFunction {
    inner: SimpleEvaluationFunction,
}

impl Default for SimpleOptEvaluationFunction {
    fn default() -> Self {
        Self {
            inner: SimpleEvaluationFunction::optimized(),
        }
    }
}

impl EvaluationFunction for SimpleOptEvaluationFunction {
    fn evaluate(&self, maxplayer: i32, minplayer: i32, gs: &GameState) -> f32 {
        self.inner.evaluate(maxplayer, minplayer, gs)
    }
    fn upper_bound(&self, gs: &GameState) -> f32 {
        self.inner.upper_bound(gs)
    }
    fn name(&self) -> &'static str {
        "SimpleOptEvaluationFunction"
    }
}

pub struct SimpleSqrtEvaluationFunction {
    pub resource: f32,
    pub resource_in_worker: f32,
    pub unit_bonus_multiplier: f32,
    pub victory_bonus: bool,
    pub normalized: bool,
}

impl Default for SimpleSqrtEvaluationFunction {
    fn default() -> Self {
        Self {
            resource: 20.0,
            resource_in_worker: 10.0,
            unit_bonus_multiplier: 40.0,
            victory_bonus: false,
            normalized: false,
        }
    }
}

impl SimpleSqrtEvaluationFunction {
    pub fn number2() -> Self {
        Self {
            victory_bonus: true,
            ..Self::default()
        }
    }
    pub fn number3() -> Self {
        Self {
            normalized: true,
            ..Self::default()
        }
    }

    pub fn base_score(&self, player: i32, gs: &GameState) -> f32 {
        let mut score = resources(gs, player) * self.resource;
        let mut any_unit = false;
        for unit in &gs.pgs().units {
            if unit.player != player {
                continue;
            }
            any_unit = true;
            score += unit.resources as f32 * self.resource_in_worker;
            let hp_ratio = unit.hitpoints as f32 / unit_max_hp(gs, unit);
            let factor = if self.victory_bonus {
                (unit.hitpoints as f32).sqrt() / unit_max_hp(gs, unit)
            } else {
                hp_ratio.sqrt()
            };
            score += self.unit_bonus_multiplier * unit_cost(gs, unit) * factor;
        }
        if !any_unit {
            return 0.0;
        }
        score
    }
}

impl EvaluationFunction for SimpleSqrtEvaluationFunction {
    fn evaluate(&self, maxplayer: i32, minplayer: i32, gs: &GameState) -> f32 {
        let s1 = self.base_score(maxplayer, gs);
        let s2 = self.base_score(minplayer, gs);
        if self.normalized {
            if s1 + s2 == 0.0 {
                return 0.5;
            }
            return 2.0 * s1 / (s1 + s2) - 1.0;
        }
        if self.victory_bonus {
            if s1 == 0.0 && s2 != 0.0 {
                return -VICTORY;
            }
            if s1 != 0.0 && s2 == 0.0 {
                return VICTORY;
            }
        }
        s1 - s2
    }

    fn upper_bound(&self, gs: &GameState) -> f32 {
        if self.normalized {
            return 1.0;
        }
        SimpleEvaluationFunction::default().upper_bound(gs)
    }

    fn name(&self) -> &'static str {
        if self.normalized {
            "SimpleSqrtEvaluationFunction3"
        } else if self.victory_bonus {
            "SimpleSqrtEvaluationFunction2"
        } else {
            "SimpleSqrtEvaluationFunction"
        }
    }
}

pub struct LanchesterEvaluationFunction;

impl LanchesterEvaluationFunction {
    const W_BASE: [f32; 2] = [0.12900641, 0.48944974];
    const W_RAX: [f32; 2] = [0.23108197, 0.55022866];
    const W_WORKER: [f32; 2] = [0.18122298, -0.00785147];
    const W_LIGHT: [f32; 2] = [1.7496678, 0.125_872_4];
    const W_RANGE: [f32; 2] = [1.679384, 0.02991837];
    const W_HEAVY: [f32; 2] = [3.9012442, 0.1641424];
    const W_MINERALS_CARRIED: [f32; 2] = [0.35662296, 0.010614901];
    const W_MINERALS_MINED: [f32; 2] = [0.30141655, 0.38643843];
    const ORDER: f32 = 1.7;

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    pub fn base_score(&self, player: i32, gs: &GameState) -> f32 {
        let index = if gs.pgs().width() == 128 { 1 } else { 0 };
        let mut score = 0.0;
        let mut score_buildings = 0.0;
        let mut nr_units: f32 = 0.0;
        let mut res_carried = 0.0;
        for unit in &gs.pgs().units {
            if unit.player != player {
                continue;
            }
            res_carried += unit.resources as f32;
            let name = gs
                .utt()
                .get_unit_type(unit.type_id)
                .map(|t| t.name.as_str())
                .unwrap_or("");
            let max_hp = unit_max_hp(gs, unit).max(1.0);
            match name {
                "Base" => score_buildings += Self::W_BASE[index] * unit.hitpoints as f32,
                "Barracks" => score_buildings += Self::W_RAX[index] * unit.hitpoints as f32,
                "Worker" => {
                    nr_units += 1.0;
                    score += Self::W_WORKER[index] * unit.hitpoints as f32;
                }
                "Light" => {
                    nr_units += 1.0;
                    score += Self::W_LIGHT[index] * unit.hitpoints as f32 / max_hp;
                }
                "Ranged" => {
                    nr_units += 1.0;
                    score += Self::W_RANGE[index] * unit.hitpoints as f32;
                }
                "Heavy" => {
                    nr_units += 1.0;
                    score += Self::W_HEAVY[index] * unit.hitpoints as f32 / max_hp;
                }
                _ => {}
            }
        }
        score * nr_units.powf(Self::ORDER - 1.0)
            + score_buildings
            + res_carried * Self::W_MINERALS_CARRIED[index]
            + resources(gs, player) * Self::W_MINERALS_MINED[index]
    }
}

impl EvaluationFunction for LanchesterEvaluationFunction {
    fn evaluate(&self, maxplayer: i32, minplayer: i32, gs: &GameState) -> f32 {
        2.0 * Self::sigmoid(self.base_score(maxplayer, gs) - self.base_score(minplayer, gs)) - 1.0
    }
    fn upper_bound(&self, _gs: &GameState) -> f32 {
        2.0
    }
    fn name(&self) -> &'static str {
        "LanchesterEvaluationFunction"
    }
}

pub struct EvaluationFunctionForwarding {
    pub base: Box<dyn EvaluationFunction>,
}

impl EvaluationFunction for EvaluationFunctionForwarding {
    fn evaluate(&self, maxplayer: i32, minplayer: i32, gs: &GameState) -> f32 {
        let mut after = gs.clone();
        let _ = after.force_execute_all_actions();
        self.base.evaluate(maxplayer, minplayer, gs)
            + self.base.evaluate(maxplayer, minplayer, &after) * 0.5
    }
    fn upper_bound(&self, gs: &GameState) -> f32 {
        self.base.upper_bound(gs) * 1.5
    }
    fn name(&self) -> &'static str {
        "EvaluationFunctionForwarding"
    }
}
