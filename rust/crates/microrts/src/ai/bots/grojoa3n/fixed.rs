//! Corrected GRojoA3N variants.
//!
//! The faithful [`GuidedRojoA3N`], [`GuidedA3NW`] and [`Rojo`] implementations
//! remain unchanged. These wrappers enable [`GrojoFixes::ALL`]:
//!
//! * `build(...)` counts the produced structure type and charges that
//!   structure's cost;
//! * `lessHealthy`/`mostHealthy` use current hit points;
//! * `GuidedA3NW.reset` rebuilds scripts with the same corrections;
//! * `GuidedA3NW.clone` is usable and carries the UTT/behavior/scripts;
//! * idle-frame search interruptions start a tree on the new game state;
//! * the `GuidedRojoA3N` wrapper resets its underlying search;
//! * `PlayoutLookahead` reports the real lookahead.
//!
//! These types must not be added to the Java-exact equivalence matrix.

use crate::ai::core::{AIWithComputationBudget, InterruptibleAI, ParameterSpecification};
use crate::ai::AI;
use crate::error::Result;
use crate::state::GameState;
use crate::units::UnitTypeTable;
use crate::PlayerAction;

use super::fixes::GrojoFixes;
use super::guided_a3n::{GuidedA3NW, GuidedRojoA3N};
use super::rojo::Rojo;

/// Corrected `ai.CMAB.GuidedA3NW`.
pub struct GuidedA3NWFixed {
    inner: GuidedA3NW,
}

impl GuidedA3NWFixed {
    pub fn with_utt(utt: &UnitTypeTable) -> Self {
        Self::with_utt_seed(utt, 0)
    }

    pub fn with_utt_seed(utt: &UnitTypeTable, seed: i64) -> Self {
        Self {
            inner: GuidedA3NW::with_utt_seed_and_fixes(utt, seed, GrojoFixes::ALL),
        }
    }

    pub fn fixes(&self) -> GrojoFixes {
        self.inner.fixes
    }

    pub fn inner(&self) -> &GuidedA3NW {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut GuidedA3NW {
        &mut self.inner
    }

    pub fn clone_fixed(&self) -> Self {
        Self {
            inner: self.inner.clone_internal(),
        }
    }
}

impl AI for GuidedA3NWFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.inner.reset_with_utt(utt);
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_fixed())
    }

    fn name(&self) -> &'static str {
        "GuidedA3NWFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }
}

impl AIWithComputationBudget for GuidedA3NWFixed {
    fn time_budget(&self) -> i32 {
        self.inner.time_budget_ms
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.inner.time_budget_ms = milliseconds;
    }

    fn iterations_budget(&self) -> i32 {
        self.inner.iterations
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.inner.iterations = iterations;
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_fixed())
    }
}

impl InterruptibleAI for GuidedA3NWFixed {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        GuidedA3NW::start_new_computation(&mut self.inner, player, gs)
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.inner.compute_during_one_game_frame()
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        self.inner.get_best_action_so_far()
    }

    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_fixed())
    }
}

/// Corrected `ai.competition.GRojoA3N.GuidedRojoA3N`.
pub struct GuidedRojoA3NFixed {
    inner: GuidedRojoA3N,
}

impl GuidedRojoA3NFixed {
    pub fn new(utt: &UnitTypeTable) -> Self {
        Self::with_seed(utt, 0)
    }

    pub fn with_seed(utt: &UnitTypeTable, seed: i64) -> Self {
        Self {
            inner: GuidedRojoA3N::with_seed_and_fixes(utt, seed, GrojoFixes::ALL),
        }
    }

    pub fn fixes(&self) -> GrojoFixes {
        self.inner.fixes
    }

    pub fn base_ai(&self) -> Option<&GuidedA3NW> {
        self.inner.base_ai()
    }

    pub fn base_ai_mut(&mut self) -> Option<&mut GuidedA3NW> {
        self.inner.base_ai_mut()
    }

    pub fn set_time_budget(&mut self, milliseconds: i32) {
        self.inner.set_time_budget(milliseconds);
    }

    pub fn set_iterations_budget(&mut self, iterations: i32) {
        self.inner.set_iterations_budget(iterations);
    }

    pub fn set_playout_lookahead(&mut self, lookahead: i32) {
        self.inner.set_playout_lookahead(lookahead);
    }

    pub fn set_max_tree_depth(&mut self, depth: i32) {
        self.inner.set_max_tree_depth(depth);
    }

    pub fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }
}

impl AI for GuidedRojoA3NFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.inner.reset_with_utt(utt);
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        let mut cloned = GuidedRojoA3NFixed::with_seed(&self.inner.utt, self.inner.seed);
        cloned.inner.time_budget = self.inner.time_budget;
        cloned.inner.iterations_budget = self.inner.iterations_budget;
        if let (Some(target), Some(source)) =
            (cloned.inner.base_ai.as_mut(), self.inner.base_ai.as_ref())
        {
            *target = source.clone_internal();
        }
        Box::new(cloned)
    }

    fn name(&self) -> &'static str {
        "GuidedRojoA3NFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }
}

/// Corrected standalone `ai.competition.rojobot.Rojo` script.
pub struct RojoFixed {
    inner: Rojo,
}

impl RojoFixed {
    pub fn new(utt: &UnitTypeTable) -> Self {
        Self::with_seed(utt, 0)
    }

    pub fn with_seed(utt: &UnitTypeTable, seed: i64) -> Self {
        Self {
            inner: Rojo::with_seed_and_fixes(utt, seed, GrojoFixes::ALL),
        }
    }

    pub fn fixes(&self) -> GrojoFixes {
        self.inner.fixes()
    }

    pub fn inner(&self) -> &Rojo {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut Rojo {
        &mut self.inner
    }
}

impl AI for RojoFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        // Rojo's Java clone keeps the script configuration; do the same rather
        // than dropping the correction set.
        let cloned =
            Rojo::with_seed_and_fixes(self.inner.utt(), self.inner.seed(), self.inner.fixes());
        Box::new(RojoFixed { inner: cloned })
    }

    fn name(&self) -> &'static str {
        "RojoFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }
}
