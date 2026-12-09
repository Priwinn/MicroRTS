//! Board evaluation functions (`ai.evaluation`).
//!
//! Numeric behavior mirrors the Java reference, including its integer
//! arithmetic:
//!
//! * `SimpleSqrtEvaluationFunction`/`3` compute
//!   `Math.sqrt(getHitPoints() / getMaxHitPoints())`; both operands are Java
//!   `int`s, so damaged units contribute `sqrt(0) == 0`. Only
//!   `SimpleSqrtEvaluationFunction2` uses `sqrt(hp) / maxHP`.
//! * `SimpleEvaluationFunction`/`SimpleOptEvaluationFunction` multiply
//!   `cost * hitPoints` as `int` before converting to `float`.
//! * `upperBound` accumulates `int` resource counts before converting.
//! * `LanchesterEvaluationFunction` keeps Java's `float` weight literals and
//!   computes `Math.pow` in `double`.
//!
//! One implementation detail can still differ in the last bit: Java's
//! `Math.pow` is fdlibm, while Rust's `f64::powf` delegates to the platform
//! libm. The Java-golden tests cover the reachable `Lanchester` inputs used by
//! the port (including the 128-wide weight column) and match bit-for-bit; a
//! platform with a differently-rounded `pow` is the only residual risk.
//!
//! The faithful types above are not changed. Corrected controllers use the
//! opt-in [`SimpleSqrtEvaluationFunction3Fixed`], which performs the intended
//! floating-point `hitPoints / maxHitPoints` division before `sqrt`.

use crate::state::GameState;
use crate::units::Unit;

pub const VICTORY: f32 = 10_000.0;

pub trait EvaluationFunction {
    fn evaluate(&self, maxplayer: i32, minplayer: i32, gs: &GameState) -> f32;
    fn upper_bound(&self, gs: &GameState) -> f32;
    fn name(&self) -> &'static str;
}

/// Java `Unit.getCost()`/`Unit.getMaxHitPoints()` are `int`; keep the integer
/// values so that call sites can reproduce Java's integer division and
/// `int`-to-`float` conversion order.
fn unit_cost_max_hp(gs: &GameState, unit: &Unit) -> (i32, i32) {
    gs.utt()
        .get_unit_type(unit.type_id)
        .map(|t| (t.cost, t.hp))
        .unwrap_or((0, 1))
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
            // Java's 0.60513535f; shortest `f32` spelling is identical.
            resource_in_worker: 0.6051353,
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
            let (cost, max_hp) = unit_cost_max_hp(gs, unit);
            // Java: UNIT_BONUS_MULTIPLIER * (getCost() * getHitPoints())
            //       / (float) getMaxHitPoints()
            // `getCost() * getHitPoints()` is an int multiplication first.
            let hp_bonus = self.unit_bonus_multiplier * (cost.wrapping_mul(unit.hitpoints) as f32)
                / (max_hp as f32);
            score += hp_bonus;
        }
        score
    }
}

impl EvaluationFunction for SimpleEvaluationFunction {
    fn evaluate(&self, maxplayer: i32, minplayer: i32, gs: &GameState) -> f32 {
        self.base_score(maxplayer, gs) - self.base_score(minplayer, gs)
    }

    fn upper_bound(&self, gs: &GameState) -> f32 {
        let mut free_resources: i32 = 0;
        let mut player_resources = [
            gs.get_player(0).map(|p| p.resources).unwrap_or(0),
            gs.get_player(1).map(|p| p.resources).unwrap_or(0),
        ];
        for unit in &gs.pgs().units {
            match unit.player {
                -1 => free_resources = free_resources.wrapping_add(unit.resources),
                player @ (0 | 1) => {
                    let (cost, _) = unit_cost_max_hp(gs, unit);
                    let slot = &mut player_resources[player as usize];
                    *slot = slot.wrapping_add(unit.resources).wrapping_add(cost);
                }
                _ => {}
            }
        }
        (free_resources.wrapping_add(player_resources[0].max(player_resources[1]))) as f32
            * self.unit_bonus_multiplier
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
            let (cost, max_hp) = unit_cost_max_hp(gs, unit);
            // Java computes the HP term in `double` and the compound `score +=`
            // casts the sum back to `float` once per unit.
            let hp_bonus = if self.victory_bonus {
                // SimpleSqrtEvaluationFunction2:
                // UNIT_BONUS_MULTIPLIER * (cost * Math.sqrt(hp) / max_hp)
                self.unit_bonus_multiplier as f64
                    * (cost as f64 * (unit.hitpoints as f64).sqrt() / max_hp as f64)
            } else {
                // SimpleSqrtEvaluationFunction1/3:
                // Math.sqrt(getHitPoints() / getMaxHitPoints()) is *integer*
                // division in Java: 1 for an undamaged unit, 0 otherwise.
                let ratio = (unit.hitpoints / max_hp) as f64;
                if self.normalized {
                    // SimpleSqrtEvaluationFunction3:
                    // UNIT_BONUS_MULTIPLIER * cost * Math.sqrt(ratio)
                    ((self.unit_bonus_multiplier * (cost as f32)) as f64) * ratio.sqrt()
                } else {
                    // SimpleSqrtEvaluationFunction:
                    // UNIT_BONUS_MULTIPLIER * (cost * Math.sqrt(ratio))
                    (self.unit_bonus_multiplier as f64) * (cost as f64 * ratio.sqrt())
                }
            };
            score = (score as f64 + hp_bonus) as f32;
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

/// Corrected `SimpleSqrtEvaluationFunction3` for the `*Fixed` controllers.
///
/// Java writes `Math.sqrt(u.getHitPoints() / u.getMaxHitPoints())`. Both
/// operands are `int`, so every damaged unit contributes `sqrt(0) == 0` and
/// only undamaged units contribute a bonus. The class documentation describes
/// the HP term as a proportion, so the corrected variant divides in `f64`:
/// `sqrt(hp as f64 / maxHp as f64)`.
///
/// The faithful [`SimpleSqrtEvaluationFunction::number3`] remains unchanged and
/// keeps the integer division. Everything else (weights, resource terms,
/// per-unit `f32` rounding, normalized `2*s1/(s1+s2)-1` output and
/// `upperBound == 1`) matches the faithful implementation. This evaluator
/// intentionally diverges from Java and must not be used in exact-equivalence
/// fixtures.
#[derive(Clone, Copy, Debug)]
pub struct SimpleSqrtEvaluationFunction3Fixed {
    pub resource: f32,
    pub resource_in_worker: f32,
    pub unit_bonus_multiplier: f32,
}

impl Default for SimpleSqrtEvaluationFunction3Fixed {
    fn default() -> Self {
        Self {
            resource: 20.0,
            resource_in_worker: 10.0,
            unit_bonus_multiplier: 40.0,
        }
    }
}

impl SimpleSqrtEvaluationFunction3Fixed {
    pub fn base_score(&self, player: i32, gs: &GameState) -> f32 {
        let mut score = resources(gs, player) * self.resource;
        let mut any_unit = false;
        for unit in &gs.pgs().units {
            if unit.player != player {
                continue;
            }
            any_unit = true;
            score += unit.resources as f32 * self.resource_in_worker;
            let (cost, max_hp) = unit_cost_max_hp(gs, unit);
            let ratio = unit.hitpoints as f64 / max_hp as f64;
            // Java computes `UNIT_BONUS_MULTIPLIER * cost` in `float`, then
            // multiplies by the `double` square root and folds it back into
            // `float` through the compound assignment.
            let hp_bonus = ((self.unit_bonus_multiplier * cost as f32) as f64) * ratio.sqrt();
            score = (score as f64 + hp_bonus) as f32;
        }
        if !any_unit {
            return 0.0;
        }
        score
    }
}

impl EvaluationFunction for SimpleSqrtEvaluationFunction3Fixed {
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
        "SimpleSqrtEvaluationFunction3Fixed"
    }
}

pub struct LanchesterEvaluationFunction;

impl LanchesterEvaluationFunction {
    // Java's float literals rounded to their shortest `f32` representation.
    const W_BASE: [f32; 2] = [0.12900642, 0.48944974];
    const W_RAX: [f32; 2] = [0.23108198, 0.55022866];
    const W_WORKER: [f32; 2] = [0.18122299, -0.007851469];
    const W_LIGHT: [f32; 2] = [1.7496678, 0.12587242];
    const W_RANGE: [f32; 2] = [1.679384, 0.029918374];
    const W_HEAVY: [f32; 2] = [3.9012442, 0.1641424];
    const W_MINERALS_CARRIED: [f32; 2] = [0.35662296, 0.010614901];
    const W_MINERALS_MINED: [f32; 2] = [0.30141655, 0.38643843];
    const ORDER: f32 = 1.7;

    fn sigmoid(x: f32) -> f32 {
        // Java: (float) (1.0f / (1.0f + Math.pow(Math.E, (0.0f - x))))
        let exponent = (0.0f32 - x) as f64;
        (1.0f64 / (1.0f64 + std::f64::consts::E.powf(exponent))) as f32
    }

    pub fn base_score(&self, player: i32, gs: &GameState) -> f32 {
        let index = if gs.pgs().width() == 128 { 1 } else { 0 };
        let mut score = 0.0f32;
        let mut score_buildings = 0.0f32;
        let mut nr_units: f32 = 0.0;
        let mut res_carried = 0.0f32;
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
            let (_, max_hp) = unit_cost_max_hp(gs, unit);
            let hit_points = unit.hitpoints as f32;
            match name {
                "Base" => score_buildings += Self::W_BASE[index] * hit_points,
                "Barracks" => score_buildings += Self::W_RAX[index] * hit_points,
                "Worker" => {
                    nr_units += 1.0;
                    score += Self::W_WORKER[index] * hit_points;
                }
                "Light" => {
                    nr_units += 1.0;
                    score += Self::W_LIGHT[index] * hit_points / max_hp as f32;
                }
                "Ranged" => {
                    nr_units += 1.0;
                    score += Self::W_RANGE[index] * hit_points;
                }
                "Heavy" => {
                    nr_units += 1.0;
                    score += Self::W_HEAVY[index] * hit_points / max_hp as f32;
                }
                _ => {}
            }
        }
        // Java: (float) (score * Math.pow(nr_units, order - 1))
        let exponent = (Self::ORDER - 1.0f32) as f64;
        let mut final_score = ((score as f64) * (nr_units as f64).powf(exponent)) as f32;
        // Java: score += score_buildings + res_carried * W + resources * W
        let extra = score_buildings
            + res_carried * Self::W_MINERALS_CARRIED[index]
            + resources(gs, player) * Self::W_MINERALS_MINED[index];
        final_score += extra;
        final_score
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
