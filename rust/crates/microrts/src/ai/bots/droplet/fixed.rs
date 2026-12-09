//! Corrected Droplet/GNS variant (`DropletFixed`).
//!
//! [`crate::ai::bots::droplet::Droplet`] and the GNS abstraction layer stay
//! faithful to `Droplet.jar`. This module adds the separate controller that
//! enables [`DropletFixes::ALL`]:
//!
//! * the building scan uses the stock `-l..=l` order and a failed placement is
//!   not stored as a `(-1, 0)` Build;
//! * a carrying worker's Harvest ends when its return base dies;
//! * the `nextInt(5) == 4` harvest fallback still checks adjacency;
//! * the economy guide only uses its low-worker mode on maps up to 16x16;
//! * guide scripts are reset once per decision, not before every proposal;
//! * the Barracks-based guide selection uses the acting player;
//! * `reset` discards the previous search tree and statistics;
//! * search clone keeps a non-default global strategy.
//!
//! The faithful wrapper, search, guide and tests are unchanged. This controller
//! must not be added to the Java-exact equivalence matrix.

use std::sync::Arc;

use crate::ai::abstraction::{RangedRush, WorkerRushPlusPlus};
use crate::ai::bots::droplet::economy_light_rush::EconomyLightRush;
use crate::ai::bots::droplet::fixes::DropletFixes;
use crate::ai::bots::droplet::guided::GuidedGreedyNaiveMCTS;
use crate::ai::core::{AIWithComputationBudget, ParameterSpecification};
use crate::ai::evaluation::SimpleSqrtEvaluationFunction;
use crate::ai::{RandomBiasedAI, AI};
use crate::error::Result;
use crate::state::GameState;
use crate::units::UnitTypeTable;
use crate::PlayerAction;

pub struct DropletFixed {
    utt: UnitTypeTable,
    started: bool,
    ai: Option<GuidedGreedyNaiveMCTS>,
    time_budget_ms: i32,
    iterations_budget: i32,
    search_iterations: i32,
    seed: i64,
    fixes: DropletFixes,
}

impl DropletFixed {
    /// Java's 100 ms / unlimited-iteration wrapper with all corrections.
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::with_options(utt, 100, -1, -1, 0, DropletFixes::ALL)
    }

    pub fn with_seed(utt: UnitTypeTable, seed: i64) -> Self {
        Self::with_options(utt, 100, -1, -1, seed, DropletFixes::ALL)
    }

    /// Same budget fields as `Droplet::with_budget`, with all corrections.
    pub fn with_budget(
        utt: UnitTypeTable,
        time_budget: i32,
        iterations_budget: i32,
        seed: i64,
    ) -> Self {
        Self::with_options(
            utt,
            time_budget,
            iterations_budget,
            -1,
            seed,
            DropletFixes::ALL,
        )
    }

    /// Deterministic test hook: finite search iterations, all corrections.
    pub fn with_search_budget(
        utt: UnitTypeTable,
        time_budget: i32,
        search_iterations: i32,
        seed: i64,
    ) -> Self {
        Self::with_options(
            utt,
            time_budget,
            -1,
            search_iterations,
            seed,
            DropletFixes::ALL,
        )
    }

    /// Explicit correction set, mostly for differential tests.
    pub fn with_fixes(utt: UnitTypeTable, seed: i64, fixes: DropletFixes) -> Self {
        Self::with_options(utt, 100, -1, -1, seed, fixes)
    }

    fn with_options(
        utt: UnitTypeTable,
        time_budget_ms: i32,
        iterations_budget: i32,
        search_iterations: i32,
        seed: i64,
        fixes: DropletFixes,
    ) -> Self {
        Self {
            utt,
            started: false,
            ai: None,
            time_budget_ms,
            iterations_budget,
            search_iterations,
            seed,
            fixes,
        }
    }

    pub fn fixes(&self) -> DropletFixes {
        self.fixes
    }

    pub fn search(&self) -> Option<&GuidedGreedyNaiveMCTS> {
        self.ai.as_ref()
    }

    pub fn search_mut(&mut self) -> Option<&mut GuidedGreedyNaiveMCTS> {
        self.ai.as_mut()
    }

    fn ensure_search(&mut self) {
        if self.started {
            return;
        }
        let guides: Vec<Box<dyn AI>> = vec![
            Box::new(EconomyLightRush::with_fixes(
                self.utt.clone(),
                self.seed.wrapping_add(1),
                self.fixes,
            )),
            Box::new(WorkerRushPlusPlus::new(self.utt.clone())),
            Box::new(RangedRush::new(self.utt.clone())),
        ];
        let mut search = GuidedGreedyNaiveMCTS::with_short_parameters(
            self.time_budget_ms,
            self.search_iterations,
            100,
            100,
            0.2,
            0.0,
            0.6,
            0.75,
            Box::new(RandomBiasedAI::new(self.seed)),
            Arc::new(SimpleSqrtEvaluationFunction::number3()),
            guides,
            true,
            self.seed,
        );
        search.fixes = self.fixes;
        self.ai = Some(search);
        self.started = true;
    }
}

impl AI for DropletFixed {
    fn reset(&mut self) {
        if self.fixes.wrapper_reset_search {
            // Drop the whole search. The next decision constructs a fresh tree
            // and guide state instead of silently reusing the old statistics.
            self.ai = None;
            self.started = false;
        } else {
            self.started = false;
        }
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            self.ensure_search();
            self.ai
                .as_mut()
                .expect("search initialized")
                .get_action(player, gs)
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self::with_options(
            self.utt.clone(),
            self.time_budget_ms,
            self.iterations_budget,
            self.search_iterations,
            self.seed,
            self.fixes,
        ))
    }

    fn name(&self) -> &'static str {
        "DropletFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        Vec::new()
    }
}

impl AIWithComputationBudget for DropletFixed {
    fn time_budget(&self) -> i32 {
        self.time_budget_ms
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget_ms = milliseconds;
    }

    fn iterations_budget(&self) -> i32 {
        self.iterations_budget
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations_budget = iterations;
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(Self::with_options(
            self.utt.clone(),
            self.time_budget_ms,
            self.iterations_budget,
            self.search_iterations,
            self.seed,
            self.fixes,
        ))
    }
}
