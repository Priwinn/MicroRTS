//! The Izanagi competition bot (`ai.competition.IzanagiBot.Izanagi`).
//!
//! Ported from `lib/bots/Izanagi.jar` (upstream `rubensolv/IzanagiBot`, commit
//! `f7f44cd07db0b928d0e35e3b934b582f98d5596f`). The controller is a
//! map-size-dependent dispatcher:
//!
//! * `8x8`: asymmetric CMAB-MCTS with scripts `48;0;`, depth 1, lookahead 100.
//! * `8x9`: `SSSmRTSScriptChoiceRandom` with scripts `203;3;`, 4 playouts per
//!   evaluation, lookahead 200.
//! * 9..16 square: coin flip between `LightSSSmRTSScriptChoice` (`281;`) and
//!   asymmetric CMAB-MCTS (`1;270;`).
//! * 17..24 square: coin flip between `LightSSSmRTSScriptChoice` (`281;`) and
//!   `LightPGSSCriptChoice` (`241;25;`).
//! * 25..32 square: coin flip between `SSSmRTSScriptChoiceRandom`
//!   (`1;285;244;272;198;`) and `LightSSSmRTSScriptChoice` (`233;273;`).
//! * Anything else: asymmetric CMAB-MCTS (`217;257;`), lookahead 50, depth 2.
//!
//! # Java quirks preserved
//!
//! * The base AI is chosen once, on the first call where the player can act,
//!   and is never re-created by `reset()` (`reset` only clears `started`).
//! * The chosen base AI is never reset between calls; its script portfolio and
//!   search statistics keep evolving for the whole game.
//! * `getParameters()` reports `PlayoutLookahead` using `ITERATIONS_BUDGET`
//!   (200) rather than the playout lookahead used by the base AIs, and reports
//!   `IterationsBudget` as -1.
//! * The second Java constructor `Izanagi(int time, int max_playouts)` leaves
//!   `utt`, `scriptsCompleteSet` and `baseAI` null, so it cannot be used for a
//!   game. It is intentionally not exposed.
//! * The script ids are indexes into the *reduced* ScriptsCreator set, despite
//!   the Java field being called `scriptsCompleteSet`.
//! * `decodeScripts` returns references to the shared script objects in Java;
//!   the Rust port clones them at decode time. Only one base AI is alive, and
//!   the creator set is never read again, so behavior is identical.
//! * Clone creates a brand-new Izanagi (fresh scripts, `started = false`) like
//!   Java. The Rust clone keeps the same seed so seeded tests are reproducible.
//!
//! Randomized: Java uses an unseedable `Random`; the Rust port takes an
//! explicit seed (default 0) and uses it for the branch coin flips and the
//! default policies. Exact action-stream parity with Java is not expected.

use std::sync::Arc;
use std::time::Instant;

use crate::action::PlayerAction;
use crate::ai::bots::izanagi_cmab::CmabAssymetricMCTS;
use crate::ai::bots::izanagi_portfolio::ScriptPortfolioAI;
use crate::ai::abstraction::POLightRush;
use crate::ai::bots::izanagi_scripts::{ConfigurableScript, ScriptsCreator};
use crate::ai::evaluation::SimpleSqrtEvaluationFunction;
use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, RandomBiasedAI,
    AI,
};
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::UnitTypeTable;

pub struct Izanagi {
    gs_to_start_from: Option<GameState>,
    player_for_this_computation: i32,
    start_time: Instant,
    started: bool,
    base_ai: Option<Box<dyn AIWithComputationBudget>>,
    utt: UnitTypeTable,
    scripts_complete_set: Vec<ConfigurableScript>,
    rand: JavaRandom,
    seed: i64,
    time_budget: i32,
    iterations_budget: i32,
    /// Rust-only fixed-work hook for benchmarks. `-1` preserves Java's
    /// hard-coded inner budgets.
    search_iterations: i32,
    /// Corrected-variant mode. The faithful `Izanagi` leaves this false.
    fixed: bool,
    /// The playout lookahead of the selected base AI, for correct parameter
    /// reporting in the fixed variant.
    playout_lookahead: i32,
}

impl Izanagi {
    /// Java `new Izanagi(UnitTypeTable)`, with a deterministic RNG seed.
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::with_seed(utt, 0)
    }

    pub fn with_seed(utt: UnitTypeTable, seed: i64) -> Self {
        let creator = ScriptsCreator::new(&utt, 300);
        let script_set = creator.mix_reduced_set;
        Self {
            gs_to_start_from: None,
            player_for_this_computation: 0,
            start_time: Instant::now(),
            started: false,
            base_ai: None,
            utt,
            scripts_complete_set: script_set,
            rand: JavaRandom::new(seed),
            seed,
            time_budget: 100,
            iterations_budget: 200,
            search_iterations: -1,
            fixed: false,
            playout_lookahead: 200,
        }
    }

    /// Corrected variant constructor. See [`IzanagiFixed`].
    pub fn with_seed_fixed(utt: UnitTypeTable, seed: i64) -> Self {
        let mut ai = Self::with_seed(utt, seed);
        ai.fixed = true;
        ai
    }

    /// Rust-only benchmark constructor: force the 8x8 CMAB branch to use a
    /// fixed iteration budget instead of Java's 100 ms wall-clock budget.
    pub fn with_search_iterations(utt: UnitTypeTable, iterations: i32, seed: i64) -> Self {
        let mut ai = Self::with_seed(utt, seed);
        ai.search_iterations = iterations;
        ai
    }

    /// Corrected variant with a fixed CMAB iteration budget.
    pub fn with_search_iterations_fixed(
        utt: UnitTypeTable,
        iterations: i32,
        seed: i64,
    ) -> Self {
        let mut ai = Self::with_seed_fixed(utt, seed);
        ai.search_iterations = iterations;
        ai
    }

    pub fn fixed_mode(&self) -> bool {
        self.fixed
    }

    pub fn utt(&self) -> &UnitTypeTable {
        &self.utt
    }

    pub fn seed(&self) -> i64 {
        self.seed
    }

    pub fn scripts_len(&self) -> usize {
        self.scripts_complete_set.len()
    }

    pub fn script_config(&self, index: usize) -> Option<String> {
        self.scripts_complete_set
            .get(index)
            .map(ConfigurableScript::config_string)
    }

    /// Name of the map-dependent base controller once it has been selected.
    pub fn base_ai_name(&self) -> Option<&'static str> {
        self.base_ai.as_ref().map(|ai| ai.name())
    }

    /// The Java field is called `scriptsCompleteSet` but it holds
    /// `ScriptsCreator.getScriptsMixReducedSet()`.
    fn decode_scripts(&self, spec: &str) -> Result<Vec<Box<dyn AI>>> {
        let mut result: Vec<Box<dyn AI>> = Vec::new();
        for element in spec.split(';') {
            if element.is_empty() {
                continue;
            }
            let Some(id) = parse_java_int(element) else {
                if self.fixed {
                    continue;
                }
                return Err(Error::Invalid(format!(
                    "invalid script id '{element}' in '{spec}'"
                )));
            };
            if id < 0 {
                if self.fixed {
                    continue;
                }
                return Err(Error::Invalid(format!("negative script id {id}")));
            }
            let Some(script) = self.scripts_complete_set.get(id as usize) else {
                if self.fixed {
                    continue;
                }
                return Err(Error::Invalid(format!("script id {id} out of range")));
            };
            result.push(Box::new(script.fresh_clone()));
        }
        if result.is_empty() && self.fixed {
            // Java would install `null` and crash on the first decision. Keep a
            // usable portfolio rather than aborting the game.
            result.push(Box::new(POLightRush::new(self.utt.clone())));
        }
        Ok(result)
    }

    fn inner_time_budget(&self) -> i32 {
        // The faithful dispatcher always passes Java's hard-coded 100 ms. The
        // corrected variant honours an outer budget set before the first call.
        if self.fixed {
            self.time_budget
        } else {
            100
        }
    }

    fn new_cmab(
        &self,
        scripts: Vec<Box<dyn AI>>,
        lookahead: i32,
        depth: i32,
        name: &str,
    ) -> Result<CmabAssymetricMCTS> {
        let mut ai = CmabAssymetricMCTS::java_asymmetric(
            self.inner_time_budget(),
            self.search_iterations,
            lookahead,
            depth,
            0.3,
            0.0,
            0.4,
            0,
            Box::new(RandomBiasedAI::new(self.seed)),
            Arc::new(SimpleSqrtEvaluationFunction::number3()),
            true,
            "ManagerClosestEnemy",
            1,
            scripts,
            name,
            self.seed,
        )?;
        if self.fixed {
            ai.enable_fixed_edge_cases();
        }
        Ok(ai)
    }

    fn finish_portfolio(&self, mut ai: ScriptPortfolioAI) -> Box<dyn AIWithComputationBudget> {
        if self.fixed {
            ai.set_time_budget(self.time_budget);
        }
        Box::new(ai)
    }

    fn initialize_ia(&mut self, _player: i32, gs: &GameState) -> Result<()> {
        let pgs = gs.pgs();
        let height = pgs.height();
        let width = pgs.width();
        let seed = self.seed;

        if height == 8 && width == 8 {
            self.playout_lookahead = 100;
            let scripts = self.decode_scripts("48;0;")?;
            let base: Box<dyn AIWithComputationBudget> =
                Box::new(self.new_cmab(scripts, 100, 1, "")?);
            self.base_ai = Some(base);
        } else if height == 8 && width == 9 {
            self.playout_lookahead = 200;
            let scripts = self.decode_scripts("203;3;")?;
            let ai = ScriptPortfolioAI::sss_random(
                self.utt.clone(),
                scripts,
                "Izanagi",
                4,
                200,
                seed,
            );
            self.base_ai = Some(self.finish_portfolio(ai));
        } else if (9..=16).contains(&height) && (9..=16).contains(&width) {
            let choice = self.rand.next_int(2);
            if choice == 0 {
                self.playout_lookahead = 200;
                let scripts = self.decode_scripts("281;")?;
                let ai =
                    ScriptPortfolioAI::light_sss(self.utt.clone(), scripts, 200, "Izanagi", seed);
                self.base_ai = Some(self.finish_portfolio(ai));
            } else {
                self.playout_lookahead = 100;
                let scripts = self.decode_scripts("1;270;")?;
                let base: Box<dyn AIWithComputationBudget> =
                    Box::new(self.new_cmab(scripts, 100, 1, "")?);
                self.base_ai = Some(base);
            }
        } else if (17..=24).contains(&height) && (17..=24).contains(&width) {
            let choice = self.rand.next_int(2);
            if choice == 0 {
                self.playout_lookahead = 200;
                let scripts = self.decode_scripts("281;")?;
                let ai =
                    ScriptPortfolioAI::light_sss(self.utt.clone(), scripts, 200, "Izanagi", seed);
                self.base_ai = Some(self.finish_portfolio(ai));
            } else {
                self.playout_lookahead = 200;
                let scripts = self.decode_scripts("241;25;")?;
                let ai =
                    ScriptPortfolioAI::light_pgs(self.utt.clone(), scripts, 200, "Izanagi", seed);
                self.base_ai = Some(self.finish_portfolio(ai));
            }
        } else if (25..=32).contains(&height) && (25..=32).contains(&width) {
            let choice = self.rand.next_int(2);
            if choice == 0 {
                self.playout_lookahead = 200;
                let scripts = self.decode_scripts("1;285;244;272;198;")?;
                let ai = ScriptPortfolioAI::sss_random(
                    self.utt.clone(),
                    scripts,
                    "Izanagi",
                    4,
                    200,
                    seed,
                );
                self.base_ai = Some(self.finish_portfolio(ai));
            } else {
                self.playout_lookahead = 200;
                let scripts = self.decode_scripts("233;273;")?;
                let ai =
                    ScriptPortfolioAI::light_sss(self.utt.clone(), scripts, 200, "Izanagi", seed);
                self.base_ai = Some(self.finish_portfolio(ai));
            }
        } else {
            self.playout_lookahead = 50;
            let scripts = self.decode_scripts("217;257;")?;
            let base: Box<dyn AIWithComputationBudget> =
                Box::new(self.new_cmab(scripts, 50, 2, "Izanagi")?);
            self.base_ai = Some(base);
        }
        Ok(())
    }

    pub fn start_new_computation(&mut self, player: i32, gs: &GameState) {
        self.player_for_this_computation = player;
        self.gs_to_start_from = Some(gs.clone());
        self.start_time = Instant::now();
    }

    pub fn compute_during_one_game_frame(&mut self) {}

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        let player = self.player_for_this_computation;
        let gs = self
            .gs_to_start_from
            .clone()
            .ok_or_else(|| Error::Invalid("Izanagi: no game state".to_string()))?;
        if self.base_ai.is_none() && self.fixed {
            // A direct `startNewComputation`/`getBestActionSoFar` sequence (or a
            // reset before the next state) must still produce an action.
            self.initialize_ia(player, &gs)?;
            self.started = true;
        }
        match self.base_ai.as_mut() {
            Some(base_ai) => base_ai.get_action(player, &gs),
            None => Ok(PlayerAction::new()),
        }
    }

    pub fn base_time_budget(&self) -> Option<i32> {
        self.base_ai.as_ref().map(|ai| ai.time_budget())
    }

    fn fresh_clone(&self) -> Self {
        // Java `clone()` constructs a new Izanagi(utt), i.e. default budgets.
        let mut clone = if self.fixed {
            Self::with_seed_fixed(self.utt.clone(), self.seed)
        } else {
            Self::with_seed(self.utt.clone(), self.seed)
        };
        clone.search_iterations = self.search_iterations;
        if self.fixed {
            clone.time_budget = self.time_budget;
            clone.iterations_budget = self.iterations_budget;
            clone.playout_lookahead = self.playout_lookahead;
        }
        clone
    }
}

fn parse_java_int(text: &str) -> Option<i32> {
    let text = text.trim();
    if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        return i32::from_str_radix(hex, 16).ok();
    }
    if let Some(hex) = text.strip_prefix('#') {
        return i32::from_str_radix(hex, 16).ok();
    }
    text.parse::<i32>().ok()
}

impl AI for Izanagi {
    fn reset(&mut self) {
        // Java: `started = false`; the base AI and its script state survive.
        // The corrected variant drops the stale base/search so the next game
        // starts from clean scripts and a fresh tree.
        self.started = false;
        if self.fixed {
            self.base_ai = None;
            self.gs_to_start_from = None;
            self.player_for_this_computation = 0;
            self.playout_lookahead = 200;
        }
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            if !self.started {
                self.initialize_ia(player, gs)?;
                self.started = true;
            }
            self.start_new_computation(player, gs);
            self.get_best_action_so_far()
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.fresh_clone())
    }

    fn name(&self) -> &'static str {
        "Izanagi"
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
            // Java reports `ITERATIONS_BUDGET` here, not the playout lookahead.
            // The corrected variant reports the selected base AI's actual
            // lookahead instead.
            ParameterSpecification::new(
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(if self.fixed {
                    self.playout_lookahead as i64
                } else {
                    self.iterations_budget as i64
                }),
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::String,
                ParameterValue::String("SimpleSqrtEvaluationFunction3".to_string()),
            ),
            ParameterSpecification::new(
                "PathFinding",
                ParameterType::String,
                ParameterValue::String("AStarPathFinding".to_string()),
            ),
        ]
    }
}

impl AIWithComputationBudget for Izanagi {
    fn time_budget(&self) -> i32 {
        self.time_budget
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget = milliseconds;
        if self.fixed {
            if let Some(base) = &mut self.base_ai {
                base.set_time_budget(milliseconds);
            }
        }
    }

    fn iterations_budget(&self) -> i32 {
        self.iterations_budget
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations_budget = iterations;
        if self.fixed {
            if let Some(base) = &mut self.base_ai {
                base.set_iterations_budget(iterations);
            }
        }
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.fresh_clone())
    }
}

/// Corrected Izanagi variant.
///
/// Changes relative to the faithful [`Izanagi`]:
/// * `reset()` also drops the base AI and its search tree, so a new game does
///   not inherit scripts/tree state from the previous one;
/// * an unparseable or out-of-range script id is skipped, and an empty decoded
///   portfolio falls back to `POLightRush` instead of crashing;
/// * the CMAB branches use guarded UCB1/statistics arithmetic and refuse to
///   return a child that has never been visited;
/// * `set_time_budget`/`set_iterations_budget` reach an already-created base AI
///   and are used when the map-dependent base AI is created;
/// * `getBestActionSoFar` initializes the base AI on demand;
/// * `getParameters` reports the selected base AI's actual playout lookahead.
pub struct IzanagiFixed {
    inner: Izanagi,
}

impl IzanagiFixed {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::with_seed(utt, 0)
    }

    pub fn with_seed(utt: UnitTypeTable, seed: i64) -> Self {
        Self {
            inner: Izanagi::with_seed_fixed(utt, seed),
        }
    }

    pub fn with_search_iterations(utt: UnitTypeTable, iterations: i32, seed: i64) -> Self {
        Self {
            inner: Izanagi::with_search_iterations_fixed(utt, iterations, seed),
        }
    }

    pub fn inner(&self) -> &Izanagi {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut Izanagi {
        &mut self.inner
    }

    pub fn seed(&self) -> i64 {
        self.inner.seed()
    }

    pub fn base_ai_name(&self) -> Option<&'static str> {
        self.inner.base_ai_name()
    }

    pub fn base_time_budget(&self) -> Option<i32> {
        self.inner.base_time_budget()
    }

    pub fn scripts_len(&self) -> usize {
        self.inner.scripts_len()
    }

    pub fn script_config(&self, index: usize) -> Option<String> {
        self.inner.script_config(index)
    }

    pub fn start_new_computation(&mut self, player: i32, gs: &GameState) {
        self.inner.start_new_computation(player, gs);
    }

    pub fn compute_during_one_game_frame(&mut self) {
        self.inner.compute_during_one_game_frame();
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        self.inner.get_best_action_so_far()
    }
}

impl AI for IzanagiFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            inner: self.inner.fresh_clone(),
        })
    }

    fn name(&self) -> &'static str {
        "IzanagiFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }
}

impl AIWithComputationBudget for IzanagiFixed {
    fn time_budget(&self) -> i32 {
        self.inner.time_budget()
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.inner.set_time_budget(milliseconds);
    }

    fn iterations_budget(&self) -> i32 {
        self.inner.iterations_budget()
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.inner.set_iterations_budget(iterations);
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(Self {
            inner: self.inner.fresh_clone(),
        })
    }
}
