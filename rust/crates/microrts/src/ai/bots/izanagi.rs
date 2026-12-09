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
    base_ai: Option<Box<dyn AI>>,
    utt: UnitTypeTable,
    scripts_complete_set: Vec<ConfigurableScript>,
    rand: JavaRandom,
    seed: i64,
    time_budget: i32,
    iterations_budget: i32,
    /// Rust-only fixed-work hook for benchmarks. `-1` preserves Java's
    /// hard-coded inner budgets.
    search_iterations: i32,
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
        }
    }

    /// Rust-only benchmark constructor: force the 8x8 CMAB branch to use a
    /// fixed iteration budget instead of Java's 100 ms wall-clock budget.
    pub fn with_search_iterations(utt: UnitTypeTable, iterations: i32, seed: i64) -> Self {
        let mut ai = Self::with_seed(utt, seed);
        ai.search_iterations = iterations;
        ai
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
            let id = parse_java_int(element).ok_or_else(|| {
                Error::Invalid(format!("invalid script id '{element}' in '{spec}'"))
            })?;
            if id < 0 {
                return Err(Error::Invalid(format!("negative script id {id}")));
            }
            let script = self
                .scripts_complete_set
                .get(id as usize)
                .ok_or_else(|| Error::Invalid(format!("script id {id} out of range")))?;
            result.push(Box::new(script.fresh_clone()));
        }
        Ok(result)
    }

    fn initialize_ia(&mut self, _player: i32, gs: &GameState) -> Result<()> {
        let pgs = gs.pgs();
        let height = pgs.height();
        let width = pgs.width();
        let seed = self.seed;

        if height == 8 && width == 8 {
            let scripts = self.decode_scripts("48;0;")?;
            self.base_ai = Some(Box::new(CmabAssymetricMCTS::java_asymmetric(
                100,
                self.search_iterations,
                100,
                1,
                0.3,
                0.0,
                0.4,
                0,
                Box::new(RandomBiasedAI::new(seed)),
                Arc::new(SimpleSqrtEvaluationFunction::number3()),
                true,
                "ManagerClosestEnemy",
                1,
                scripts,
                "",
                seed,
            )?));
        } else if height == 8 && width == 9 {
            let scripts = self.decode_scripts("203;3;")?;
            self.base_ai = Some(Box::new(ScriptPortfolioAI::sss_random(
                self.utt.clone(),
                scripts,
                "Izanagi",
                4,
                200,
                seed,
            )));
        } else if (9..=16).contains(&height) && (9..=16).contains(&width) {
            let choice = self.rand.next_int(2);
            if choice == 0 {
                let scripts = self.decode_scripts("281;")?;
                self.base_ai = Some(Box::new(ScriptPortfolioAI::light_sss(
                    self.utt.clone(),
                    scripts,
                    200,
                    "Izanagi",
                    seed,
                )));
            } else {
                let scripts = self.decode_scripts("1;270;")?;
                self.base_ai = Some(Box::new(CmabAssymetricMCTS::java_asymmetric(
                    100,
                    self.search_iterations,
                    100,
                    1,
                    0.3,
                    0.0,
                    0.4,
                    0,
                    Box::new(RandomBiasedAI::new(seed)),
                    Arc::new(SimpleSqrtEvaluationFunction::number3()),
                    true,
                    "ManagerClosestEnemy",
                    1,
                    scripts,
                    "",
                    seed,
                )?));
            }
        } else if (17..=24).contains(&height) && (17..=24).contains(&width) {
            let choice = self.rand.next_int(2);
            if choice == 0 {
                let scripts = self.decode_scripts("281;")?;
                self.base_ai = Some(Box::new(ScriptPortfolioAI::light_sss(
                    self.utt.clone(),
                    scripts,
                    200,
                    "Izanagi",
                    seed,
                )));
            } else {
                let scripts = self.decode_scripts("241;25;")?;
                self.base_ai = Some(Box::new(ScriptPortfolioAI::light_pgs(
                    self.utt.clone(),
                    scripts,
                    200,
                    "Izanagi",
                    seed,
                )));
            }
        } else if (25..=32).contains(&height) && (25..=32).contains(&width) {
            let choice = self.rand.next_int(2);
            if choice == 0 {
                let scripts = self.decode_scripts("1;285;244;272;198;")?;
                self.base_ai = Some(Box::new(ScriptPortfolioAI::sss_random(
                    self.utt.clone(),
                    scripts,
                    "Izanagi",
                    4,
                    200,
                    seed,
                )));
            } else {
                let scripts = self.decode_scripts("233;273;")?;
                self.base_ai = Some(Box::new(ScriptPortfolioAI::light_sss(
                    self.utt.clone(),
                    scripts,
                    200,
                    "Izanagi",
                    seed,
                )));
            }
        } else {
            let scripts = self.decode_scripts("217;257;")?;
            self.base_ai = Some(Box::new(CmabAssymetricMCTS::java_asymmetric(
                100,
                self.search_iterations,
                50,
                2,
                0.3,
                0.0,
                0.4,
                0,
                Box::new(RandomBiasedAI::new(seed)),
                Arc::new(SimpleSqrtEvaluationFunction::number3()),
                true,
                "ManagerClosestEnemy",
                1,
                scripts,
                "Izanagi",
                seed,
            )?));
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
        match self.base_ai.as_mut() {
            Some(base_ai) => base_ai.get_action(player, &gs),
            None => Ok(PlayerAction::new()),
        }
    }

    fn fresh_clone(&self) -> Self {
        // Java `clone()` constructs a new Izanagi(utt), i.e. default budgets.
        let mut clone = Self::with_seed(self.utt.clone(), self.seed);
        clone.search_iterations = self.search_iterations;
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
        self.started = false;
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
            ParameterSpecification::new(
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(self.iterations_budget as i64),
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
    }

    fn iterations_budget(&self) -> i32 {
        self.iterations_budget
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations_budget = iterations;
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.fresh_clone())
    }
}
