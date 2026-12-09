//! `GNS.Droplet`, the script-guided NaiveMCTS bot from `lib/bots/Droplet.jar`.
//!
//! The wrapper is intentionally small: on the first frame where the player can
//! act it constructs a `GuidedGreedyNaiveMCTS` with Droplet's parameters and
//! three guide scripts (`EconomyLightRush`, `WorkerRushPlusPlus`, `RangedRush`),
//! then delegates every frame. `reset()` only clears the lazy-start flag; the
//! search object and its statistics are kept.
//!
//! Reference: <https://github.com/zuozhiyang/Droplet> at commit
//! `f470f2097d07628a299300528d5d7067a241f07b`. The local jar only packages the
//! twelve `GNS` classes (other directory entries are empty); `javap -c` and a
//! CFR 0.152 decompilation confirmed that its class bodies match that source
//! commit. The runtime therefore uses the current microRTS core, not classes
//! embedded in the jar.

pub mod abstraction;
pub mod economy_light_rush;
pub mod fixed;
pub mod fixes;
pub mod guided;

pub use economy_light_rush::EconomyLightRush;
pub use fixed::DropletFixed;
pub use fixes::DropletFixes;
pub use guided::{guide_index, GuidedGreedyNaiveMCTS, GuidedGreedyNaiveMCTSNode};

use std::sync::Arc;

use crate::ai::abstraction::{RangedRush, WorkerRushPlusPlus};
use crate::ai::core::{AIWithComputationBudget, ParameterSpecification};
use crate::ai::evaluation::SimpleSqrtEvaluationFunction;
use crate::ai::RandomBiasedAI;
use crate::ai::AI;
use crate::error::Result;
use crate::state::GameState;
use crate::units::UnitTypeTable;
use crate::PlayerAction;

pub struct Droplet {
    utt: UnitTypeTable,
    started: bool,
    ai: Option<GuidedGreedyNaiveMCTS>,
    time_budget_ms: i32,
    iterations_budget: i32,
    /// Java's wrapper always passes `-1` to the search. Tests can set a finite
    /// value through `with_search_budget` to avoid wall-clock dependence.
    search_iterations: i32,
    seed: i64,
}

impl Droplet {
    /// `new Droplet(utt)`: 100 ms per decision, unlimited search iterations.
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::with_options(utt, 100, -1, -1, 0)
    }

    pub fn with_seed(utt: UnitTypeTable, seed: i64) -> Self {
        Self::with_options(utt, 100, -1, -1, seed)
    }

    /// Java's `Droplet(int, int)` budget fields plus a unit type table. The
    /// search still receives `-1` iterations, like the Java wrapper.
    pub fn with_budget(
        utt: UnitTypeTable,
        time_budget: i32,
        iterations_budget: i32,
        seed: i64,
    ) -> Self {
        Self::with_options(utt, time_budget, iterations_budget, -1, seed)
    }

    /// Rust-only deterministic test hook: passes a finite iteration budget to
    /// the underlying search. The default constructor keeps Java's `-1`.
    pub fn with_search_budget(
        utt: UnitTypeTable,
        time_budget: i32,
        search_iterations: i32,
        seed: i64,
    ) -> Self {
        Self::with_options(utt, time_budget, -1, search_iterations, seed)
    }

    fn with_options(
        utt: UnitTypeTable,
        time_budget_ms: i32,
        iterations_budget: i32,
        search_iterations: i32,
        seed: i64,
    ) -> Self {
        Self {
            utt,
            started: false,
            ai: None,
            time_budget_ms,
            iterations_budget,
            search_iterations,
            seed,
        }
    }

    fn ensure_search(&mut self) {
        if self.started {
            return;
        }
        let guides: Vec<Box<dyn AI>> = vec![
            Box::new(EconomyLightRush::new(
                self.utt.clone(),
                self.seed.wrapping_add(1),
            )),
            Box::new(WorkerRushPlusPlus::new(self.utt.clone())),
            Box::new(RangedRush::new(self.utt.clone())),
        ];
        let search = GuidedGreedyNaiveMCTS::with_short_parameters(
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
        self.ai = Some(search);
        self.started = true;
    }
}

impl AI for Droplet {
    fn reset(&mut self) {
        // Java only clears the lazy-start flag. Any existing search object is
        // retained (and therefore reused on the next call).
        self.started = false;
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
        // Java's clone constructs `new Droplet(utt)`: the 100/-1 budget is
        // restored and the lazy search is not copied. The Rust seed is kept so
        // cloned seeded runs stay reproducible.
        Box::new(Self::with_options(self.utt.clone(), 100, -1, -1, self.seed))
    }

    fn name(&self) -> &'static str {
        "Droplet"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        // Java returns null; an empty list is the Rust equivalent.
        Vec::new()
    }
}

impl AIWithComputationBudget for Droplet {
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
        Box::new(Self::with_options(self.utt.clone(), 100, -1, -1, self.seed))
    }
}
