//! Compatibility wrappers for the minimax family.
//!
//! Java's `SimpleSqrtEvaluationFunction2`/`3` are now reproduced exactly by the
//! shared `ai::evaluation` module, including `Math.sqrt(getHitPoints() /
//! getMaxHitPoints())` integer division for functions 1 and 3. These wrappers
//! keep the minimax-local `new()` constructors while delegating all arithmetic
//! to the shared implementation, so minimax and the other search AIs cannot
//! drift apart again.

use crate::ai::evaluation::{
    EvaluationFunction, SimpleSqrtEvaluationFunction as SharedSimpleSqrtEvaluationFunction,
};
use crate::state::GameState;

/// Java `ai.evaluation.SimpleSqrtEvaluationFunction3`.
pub struct SimpleSqrtEvaluationFunction3(SharedSimpleSqrtEvaluationFunction);

impl SimpleSqrtEvaluationFunction3 {
    pub fn new() -> Self {
        Self(SharedSimpleSqrtEvaluationFunction::number3())
    }
}

impl Default for SimpleSqrtEvaluationFunction3 {
    fn default() -> Self {
        Self::new()
    }
}

impl EvaluationFunction for SimpleSqrtEvaluationFunction3 {
    fn evaluate(&self, maxplayer: i32, minplayer: i32, gs: &GameState) -> f32 {
        self.0.evaluate(maxplayer, minplayer, gs)
    }

    fn upper_bound(&self, gs: &GameState) -> f32 {
        self.0.upper_bound(gs)
    }

    fn name(&self) -> &'static str {
        self.0.name()
    }
}

/// Java `ai.evaluation.SimpleSqrtEvaluationFunction2`.
pub struct SimpleSqrtEvaluationFunction2(SharedSimpleSqrtEvaluationFunction);

impl SimpleSqrtEvaluationFunction2 {
    pub fn new() -> Self {
        Self(SharedSimpleSqrtEvaluationFunction::number2())
    }
}

impl Default for SimpleSqrtEvaluationFunction2 {
    fn default() -> Self {
        Self::new()
    }
}

impl EvaluationFunction for SimpleSqrtEvaluationFunction2 {
    fn evaluate(&self, maxplayer: i32, minplayer: i32, gs: &GameState) -> f32 {
        self.0.evaluate(maxplayer, minplayer, gs)
    }

    fn upper_bound(&self, gs: &GameState) -> f32 {
        self.0.upper_bound(gs)
    }

    fn name(&self) -> &'static str {
        self.0.name()
    }
}
