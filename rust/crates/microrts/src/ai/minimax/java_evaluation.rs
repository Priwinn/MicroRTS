//! Java-compatible evaluation used by the minimax family.
//!
//! `ai.evaluation.SimpleSqrtEvaluationFunction` (and its `...2`/`...3`
//! subclasses) computes the hit-point factor as
//! `Math.sqrt(u.getHitPoints() / u.getMaxHitPoints())`, where both operands are
//! `int`. Java therefore performs **integer division**: any damaged unit whose
//! hit points are below its maximum contributes `sqrt(0) == 0`, not a partial
//! bonus. The general Rust `ai::evaluation` port uses floating-point division;
//! that is a real behavioural difference, so minimax keeps this local,
//! exact copy instead of silently changing the shared module.

use crate::ai::evaluation::{EvaluationFunction, VICTORY};
use crate::state::GameState;

pub struct SimpleSqrtEvaluationFunction3;

impl SimpleSqrtEvaluationFunction3 {
    pub fn new() -> Self {
        Self
    }

    fn base_score(&self, player: i32, gs: &GameState) -> f32 {
        let mut score = gs
            .get_player(player)
            .map(|p| p.resources as f32 * 20.0)
            .unwrap_or(0.0);
        let mut any_unit = false;
        for unit in &gs.pgs().units {
            if unit.player != player {
                continue;
            }
            any_unit = true;
            score += unit.resources as f32 * 10.0;
            let Some(unit_type) = gs.utt().get_unit_type(unit.type_id) else {
                continue;
            };
            // Java integer division: 1 for an undamaged unit, 0 otherwise.
            let hp_ratio = (unit.hitpoints / unit_type.hp) as f32;
            score += 40.0 * unit_type.cost as f32 * hp_ratio.sqrt();
        }
        if !any_unit {
            return 0.0;
        }
        score
    }
}

impl Default for SimpleSqrtEvaluationFunction3 {
    fn default() -> Self {
        Self::new()
    }
}

impl EvaluationFunction for SimpleSqrtEvaluationFunction3 {
    fn evaluate(&self, maxplayer: i32, minplayer: i32, gs: &GameState) -> f32 {
        let s1 = self.base_score(maxplayer, gs);
        let s2 = self.base_score(minplayer, gs);
        if s1 + s2 == 0.0 {
            return 0.5;
        }
        2.0 * s1 / (s1 + s2) - 1.0
    }

    fn upper_bound(&self, _gs: &GameState) -> f32 {
        1.0
    }

    fn name(&self) -> &'static str {
        "SimpleSqrtEvaluationFunction3"
    }
}

/// `SimpleSqrtEvaluationFunction2` (not the default in the minimax family, but
/// kept here for parity tests): it returns the raw score difference with
/// `VICTORY` when one side has no units, and uses
/// `Math.sqrt(hitPoints) / maxHitPoints` (float division).
pub struct SimpleSqrtEvaluationFunction2;

impl SimpleSqrtEvaluationFunction2 {
    pub fn new() -> Self {
        Self
    }

    fn base_score(&self, player: i32, gs: &GameState) -> f32 {
        let mut score = gs
            .get_player(player)
            .map(|p| p.resources as f32 * 20.0)
            .unwrap_or(0.0);
        let mut any_unit = false;
        for unit in &gs.pgs().units {
            if unit.player != player {
                continue;
            }
            any_unit = true;
            score += unit.resources as f32 * 10.0;
            let Some(unit_type) = gs.utt().get_unit_type(unit.type_id) else {
                continue;
            };
            score += 40.0
                * (unit_type.cost as f32 * (unit.hitpoints as f32).sqrt() / unit_type.hp as f32);
        }
        if !any_unit {
            return 0.0;
        }
        score
    }
}

impl Default for SimpleSqrtEvaluationFunction2 {
    fn default() -> Self {
        Self::new()
    }
}

impl EvaluationFunction for SimpleSqrtEvaluationFunction2 {
    fn evaluate(&self, maxplayer: i32, minplayer: i32, gs: &GameState) -> f32 {
        let s1 = self.base_score(maxplayer, gs);
        let s2 = self.base_score(minplayer, gs);
        if s1 == 0.0 && s2 != 0.0 {
            return -VICTORY;
        }
        if s1 != 0.0 && s2 == 0.0 {
            return VICTORY;
        }
        s1 - s2
    }

    fn upper_bound(&self, gs: &GameState) -> f32 {
        let mut free_resources = 0i64;
        let mut player_resources = [
            gs.get_player(0).map(|p| p.resources as i64).unwrap_or(0),
            gs.get_player(1).map(|p| p.resources as i64).unwrap_or(0),
        ];
        for unit in &gs.pgs().units {
            match unit.player {
                -1 => free_resources += unit.resources as i64,
                0 | 1 => {
                    let cost = gs
                        .utt()
                        .get_unit_type(unit.type_id)
                        .map(|t| t.cost as i64)
                        .unwrap_or(0);
                    player_resources[unit.player as usize] += unit.resources as i64 + cost;
                }
                _ => {}
            }
        }
        (free_resources + player_resources[0].max(player_resources[1])) as f32 * 40.0
    }

    fn name(&self) -> &'static str {
        "SimpleSqrtEvaluationFunction2"
    }
}
