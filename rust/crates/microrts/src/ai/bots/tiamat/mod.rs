//! Tiamat (`ai.competition.tiamat.Tiamat`), the 2023 competition entry by
//! Julian, Rubens and Levi.
//!
//! Reference source: `jr9Hernandez/TiamatBot` at commit
//! `e418c8ba9f8d9c85a5e45cd8bb8f1207565257f6`.  The local
//! `lib/bots/TiamatBot.jar` was decompiled with CFR 0.152; the live Tiamat
//! classes match that source.  The jar also ships `ai.asymmetric.ManagerUnits`
//! classes that are not referenced by Tiamat or SSS (only by each other), so
//! they are not part of this port.
//!
//! The controller is an SSS-style portfolio search over
//! `BasicExpandedConfigurableScript` instances.  Tiamat chooses five
//! map-size-specific script IDs, then delegates every decision to
//! `SSSmRTSScriptChoiceRandom`.
//!
//! Quirks preserved from the jar:
//! * `reset()` only clears `started`; the base AI (and its stateful scripts) is
//!   kept until the next decision, where it is replaced.
//! * `clone()` constructs a brand-new Tiamat from the unit type table (the
//!   Java two-argument constructor leaves `utt` null, so cloning such an
//!   instance throws a NullPointerException; the Rust budget-only constructor
//!   returns an error instead).
//! * `getParameters()` reports `PlayoutLookahead` from the *outer*
//!   `ITERATIONS_BUDGET` (200), even though the inner SSS lookahead is also
//!   200 only because of Tiamat's constructor call.
//! * Script objects are reused across frames and across resets because the SSS
//!   cache/final-action pass deliberately calls `getAction` multiple times on
//!   the same configurable script.
//! * `TiamatConfig` is a Rust-only test/tuning hook.  `clone_box` retains it;
//!   Java's `clone()` always calls the default `Tiamat(UnitTypeTable)`
//!   constructor.  For a default-constructed Tiamat the two are identical.
//! * `UnitScriptData` iterates a Java `HashMap` in Java; the Rust port keeps
//!   insertion (physical-game-state) order so decisions are reproducible.

mod adaptable;
mod behavior;
mod parameters;
mod script;
mod scripts;
mod sss;

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, AI,
};
use crate::error::{Error, Result};
use crate::state::GameState;
use crate::units::UnitTypeTable;
use crate::PlayerAction;

pub use adaptable::AdaptableStratType;
pub use parameters::Parameters;
pub use script::BasicExpandedConfigurableScript;
pub use scripts::ScriptsCreator;
pub use sss::{PortfolioScript, SssScriptChoiceRandom};

/// Rust-side configuration hook.  Java hard-codes these values in
/// `Tiamat(UnitTypeTable)`; the defaults here reproduce them exactly.
#[derive(Clone, Debug)]
pub struct TiamatConfig {
    /// Seed for the `RandomBiasedAI` used during SSS playouts.
    pub seed: i64,
    /// Outer `TIME_BUDGET` (Java: 100).
    pub time_budget: i32,
    /// Outer `ITERATIONS_BUDGET` (Java: 200).
    pub iterations_budget: i32,
    /// Inner SSS `TIME_BUDGET` (Java: 100).
    pub inner_time_budget: i32,
    /// Inner SSS `LOOKAHEAD` (Java: 200).
    pub lookahead: i32,
    /// SSS `qtdSumPlayout` (Java: 4).
    pub sum_playouts: usize,
}

impl Default for TiamatConfig {
    fn default() -> Self {
        TiamatConfig {
            seed: 0,
            time_budget: 100,
            iterations_budget: 200,
            inner_time_budget: 100,
            lookahead: 200,
            sum_playouts: 4,
        }
    }
}

pub struct Tiamat {
    utt: Option<UnitTypeTable>,
    base_ai: Option<SssScriptChoiceRandom>,
    scripts_complete_set: Vec<Rc<RefCell<PortfolioScript>>>,

    started: bool,
    player_for_this_computation: i32,
    gs_to_start_from: Option<GameState>,
    start_time: Instant,

    config: TiamatConfig,
    time_budget: i32,
    iterations_budget: i32,
}

impl Tiamat {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::with_config(utt, TiamatConfig::default())
    }

    pub fn with_config(utt: UnitTypeTable, config: TiamatConfig) -> Self {
        Self::try_new(utt, config).expect("Tiamat requires the standard microRTS unit type table")
    }

    pub fn try_new(utt: UnitTypeTable, config: TiamatConfig) -> Result<Self> {
        let creator = ScriptsCreator::new(&utt, 300)?;
        let scripts_complete_set = creator
            .scripts_mix_reduced_set()
            .iter()
            .map(|script| {
                Rc::new(RefCell::new(PortfolioScript::new(
                    script.java_to_string(),
                    Box::new(script.clone()),
                )))
            })
            .collect();
        Ok(Tiamat {
            utt: Some(utt),
            base_ai: None,
            scripts_complete_set,
            started: false,
            player_for_this_computation: 0,
            gs_to_start_from: None,
            start_time: Instant::now(),
            time_budget: config.time_budget,
            iterations_budget: config.iterations_budget,
            config,
        })
    }

    /// Java's `Tiamat(int time, int max_playouts)` constructor.  It leaves the
    /// unit type table null, so any actual `getAction` call fails; the Rust
    /// port reports that as an error instead of a NullPointerException.
    pub fn with_budget_only(time_budget: i32, max_playouts: i32) -> Self {
        let config = TiamatConfig {
            time_budget,
            iterations_budget: max_playouts,
            inner_time_budget: time_budget,
            ..TiamatConfig::default()
        };
        Tiamat {
            utt: None,
            base_ai: None,
            scripts_complete_set: Vec::new(),
            started: false,
            player_for_this_computation: 0,
            gs_to_start_from: None,
            start_time: Instant::now(),
            time_budget,
            iterations_budget: max_playouts,
            config,
        }
    }

    pub fn reset(&mut self) {
        self.started = false;
    }

    pub fn start_new_computation(&mut self, player: i32, gs: &GameState) {
        self.player_for_this_computation = player;
        self.gs_to_start_from = Some(gs.clone());
        self.start_time = Instant::now();
    }

    pub fn compute_during_one_game_frame(&mut self) {
        // Java method body is empty.
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        let base_ai = self.base_ai.as_mut().ok_or_else(|| {
            Error::Unsupported(
                "Tiamat has no base AI (Java would throw NullPointerException)".to_string(),
            )
        })?;
        let gs = self.gs_to_start_from.as_ref().ok_or_else(|| {
            Error::Invalid("Tiamat.getBestActionSoFar before startNewComputation".to_string())
        })?;
        base_ai.get_action(self.player_for_this_computation, gs)
    }

    fn initialize_ia(&mut self, gs: &GameState) -> Result<()> {
        let utt = self.utt.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "Tiamat was constructed without a UnitTypeTable; Java would throw NullPointerException"
                    .to_string(),
            )
        })?;
        let indices = map_script_indices(gs)?;
        let scripts = indices
            .into_iter()
            .map(|index| {
                self.scripts_complete_set
                    .get(index)
                    .cloned()
                    .ok_or_else(|| {
                        Error::Invalid(format!("Tiamat script index {index} out of range"))
                    })
            })
            .collect::<Result<Vec<_>>>()?;

        self.base_ai = Some(SssScriptChoiceRandom::new_with_scripts(
            utt.clone(),
            scripts,
            "Tiamat",
            self.config.sum_playouts,
            self.config.lookahead,
            self.config.inner_time_budget,
            self.config.seed,
        ));
        Ok(())
    }

    pub fn base_ai(&self) -> Option<&SssScriptChoiceRandom> {
        self.base_ai.as_ref()
    }

    pub fn base_ai_mut(&mut self) -> Option<&mut SssScriptChoiceRandom> {
        self.base_ai.as_mut()
    }
}

impl AI for Tiamat {
    fn reset(&mut self) {
        Tiamat::reset(self);
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if !gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }
        if !self.started {
            self.initialize_ia(gs)?;
            self.started = true;
        }
        self.start_new_computation(player, gs);
        self.get_best_action_so_far()
    }

    fn clone_box(&self) -> Box<dyn AI> {
        match &self.utt {
            Some(utt) => Box::new(Tiamat::with_config(utt.clone(), self.config.clone())),
            None => Box::new(Tiamat::with_budget_only(
                self.time_budget,
                self.iterations_budget,
            )),
        }
    }

    fn name(&self) -> &'static str {
        "Tiamat"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new(
                "TimeBudget",
                ParameterType::Int,
                ParameterValue::Int(self.time_budget as i64),
            ),
            ParameterSpecification::new(
                "IterationsBudget",
                ParameterType::Int,
                ParameterValue::Int(-1),
            ),
            ParameterSpecification::new(
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(self.iterations_budget as i64),
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::Custom("EvaluationFunction"),
                ParameterValue::String("SimpleSqrtEvaluationFunction3".to_string()),
            ),
            ParameterSpecification::new(
                "PathFinding",
                ParameterType::Custom("PathFinding"),
                ParameterValue::String("AStarPathFinding".to_string()),
            ),
        ]
    }
}

impl AIWithComputationBudget for Tiamat {
    fn time_budget(&self) -> i32 {
        self.time_budget
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        // Java's Tiamat does not forward this to the inner SSS instance.
        self.time_budget = milliseconds;
    }

    fn iterations_budget(&self) -> i32 {
        self.iterations_budget
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations_budget = iterations;
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        match &self.utt {
            Some(utt) => Box::new(Tiamat::with_config(utt.clone(), self.config.clone())),
            None => Box::new(Tiamat::with_budget_only(
                self.time_budget,
                self.iterations_budget,
            )),
        }
    }
}

fn map_script_indices(gs: &GameState) -> Result<Vec<usize>> {
    let pgs = gs.pgs();
    let (height, width) = (pgs.height(), pgs.width());
    let encoded = if height == 8 && width == 8 {
        "48;0;"
    } else if height == 8 && width == 9 {
        "203;3;"
    } else if (9..=16).contains(&height) && (9..=16).contains(&width) {
        "1;270;"
    } else if height > 16 && height <= 24 && width > 16 && width <= 24 {
        "93;45;264;211;42;"
    } else if height > 24 && height <= 32 && width > 24 && width <= 32 {
        "1;285;244;272;198;"
    } else {
        "297;158;256;"
    };
    decode_scripts(encoded)
}

fn decode_scripts(encoded: &str) -> Result<Vec<usize>> {
    encoded
        .split(';')
        .filter(|item| !item.is_empty())
        .map(|item| {
            item.parse::<usize>()
                .map_err(|_| Error::Invalid(format!("Tiamat: invalid script id '{item}'")))
        })
        .collect()
}

/// Testing hook for the JVM-global `AdaptableStratType` statics.
pub fn reset_adaptable_strat_type_state() {
    adaptable::AdaptableStratType::reset_state_for_tests();
}
