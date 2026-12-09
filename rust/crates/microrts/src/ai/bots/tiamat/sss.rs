//! `ai.asymmetric.SSS.SSSmRTSScriptChoiceRandom`.
//!
//! Tiamat's core search: pick a seed script for each side, then improve the
//! player's unit-to-script assignment one `AdaptableStratType` group at a time.
//! This is *not* MCTS; the evaluation is a fixed-lookahead playout with
//! `RandomBiasedAI` after the first `UnitScriptData` action.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use crate::ai::abstraction::{shared_path_finder, POLightRush};
use crate::ai::bots::common::unit_script::UnitScriptData as SharedUnitScriptData;
use crate::ai::core::InterruptibleAI;
use crate::ai::evaluation::{EvaluationFunction, SimpleSqrtEvaluationFunction};
use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, RandomBiasedAI,
    AI,
};
use crate::error::{Error, Result};
use crate::pathfinding::{AStarPathFinder, PathFinder};
use crate::state::GameState;
use crate::units::{Unit, UnitTypeTable};
use crate::PlayerAction;

use super::adaptable::{self, AdaptableStratType};
use crate::ai::bots::common::strat::AdaptableStratState;

/// `ai.asymmetric.common.UnitScriptData` specialised to Tiamat scripts.
type UnitScriptData = SharedUnitScriptData<PortfolioScript>;

/// Java's `UnitScriptData.getAIUnit(u).toString()` cache key.
fn ai_key(data: &UnitScriptData, slot: u64) -> Option<&str> {
    data.get_ai_unit(slot).map(|script| script.key.as_str())
}

/// A portfolio entry.  The key is the Java `AI.toString()` string used by
/// `SSSmRTSScriptChoiceRandom`'s cache; the AI is shared through
/// `Rc<RefCell<_>>` because Tiamat reuses the same script objects across
/// decisions (and even across `Tiamat.reset()`).
#[derive(Clone)]
pub struct PortfolioScript {
    pub key: String,
    pub ai: Box<dyn AI>,
}

impl PortfolioScript {
    pub fn new(key: impl Into<String>, ai: Box<dyn AI>) -> Self {
        PortfolioScript {
            key: key.into(),
            ai,
        }
    }

    fn clone_ai(&self) -> Box<dyn AI> {
        self.ai.clone_box()
    }
}

enum DefaultScript {
    Standalone(Box<dyn AI>),
    Shared(Rc<RefCell<PortfolioScript>>),
}

impl DefaultScript {
    fn clone_ai(&self) -> Box<dyn AI> {
        match self {
            DefaultScript::Standalone(ai) => ai.clone_box(),
            DefaultScript::Shared(script) => script.borrow().clone_ai(),
        }
    }
}

/// `ai.asymmetric.SSS.SSSmRTSScriptChoiceRandom`.
pub struct SssScriptChoiceRandom {
    pub(crate) lookahead: i32,
    pub(crate) i: i32,
    pub(crate) r: i32,
    evaluation: Arc<dyn EvaluationFunction>,
    pub(crate) scripts: Vec<Rc<RefCell<PortfolioScript>>>,
    pub(crate) utt: UnitTypeTable,
    pf: Rc<RefCell<Box<dyn PathFinder>>>,

    start_time: Instant,
    nplayouts: i32,
    player_for_this_computation: i32,

    number_types: i32,
    time_playout: f64,
    tupla_in_scripts: String,
    rand_ai: RandomBiasedAI,
    qtd_sum_playouts: usize,
    cache: HashMap<String, PlayerAction>,

    default_script: DefaultScript,
    gs_to_start_from: Option<GameState>,

    time_budget: i32,
    iterations_budget: i32,
    seed: i64,
    fixed: bool,
    /// Fixed variants keep their own guarded adaptation state instead of the
    /// Java static/thread-local state.
    adaptable: Option<AdaptableStratState>,
}

impl SssScriptChoiceRandom {
    pub fn new_with_scripts(
        utt: UnitTypeTable,
        scripts: Vec<Rc<RefCell<PortfolioScript>>>,
        tupla_in_scripts: &str,
        qtd_sum_playouts: usize,
        lookahead: i32,
        time_budget: i32,
        seed: i64,
    ) -> Self {
        let default_script = DefaultScript::Standalone(Box::new(POLightRush::new(utt.clone())));
        SssScriptChoiceRandom {
            lookahead,
            i: 4,
            r: 4,
            evaluation: Arc::new(SimpleSqrtEvaluationFunction::number3()),
            scripts,
            rand_ai: RandomBiasedAI::new(seed),
            utt: utt.clone(),
            pf: shared_path_finder(AStarPathFinder::default()),
            start_time: Instant::now(),
            nplayouts: 0,
            player_for_this_computation: 0,
            number_types: 0,
            time_playout: 0.0,
            tupla_in_scripts: tupla_in_scripts.to_string(),
            qtd_sum_playouts,
            cache: HashMap::new(),
            default_script,
            gs_to_start_from: None,
            time_budget,
            iterations_budget: -1,
            seed,
            fixed: false,
            adaptable: None,
        }
    }

    pub fn new_with_scripts_fixed(
        utt: UnitTypeTable,
        scripts: Vec<Rc<RefCell<PortfolioScript>>>,
        tupla_in_scripts: &str,
        qtd_sum_playouts: usize,
        lookahead: i32,
        time_budget: i32,
        seed: i64,
    ) -> Self {
        let mut ai = Self::new_with_scripts(
            utt,
            scripts,
            tupla_in_scripts,
            qtd_sum_playouts,
            lookahead,
            time_budget,
            seed,
        );
        ai.fixed = true;
        ai.adaptable = Some(AdaptableStratState::with_safe_hp_buckets());
        ai
    }

    pub fn fixed_mode(&self) -> bool {
        self.fixed
    }

    pub fn time_budget(&self) -> i32 {
        self.time_budget
    }

    pub fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget = milliseconds;
    }

    pub fn iterations_budget(&self) -> i32 {
        self.iterations_budget
    }

    pub fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations_budget = iterations;
    }

    pub fn playout_lookahead(&self) -> i32 {
        self.lookahead
    }

    pub fn set_playout_lookahead(&mut self, value: i32) {
        self.lookahead = value;
    }

    pub fn get_i(&self) -> i32 {
        self.i
    }

    pub fn set_i(&mut self, value: i32) {
        self.i = value;
    }

    pub fn get_r(&self) -> i32 {
        self.r
    }

    pub fn set_r(&mut self, value: i32) {
        self.r = value;
    }

    pub fn qtd_sum_playouts(&self) -> usize {
        self.qtd_sum_playouts
    }

    /// The Java `AI.toString()` keys of the current portfolio.  Tiamat uses
    /// this in its cache, and tests use it to verify map-size script selection.
    pub fn script_keys(&self) -> Vec<String> {
        self.scripts
            .iter()
            .map(|script| script.borrow().key.clone())
            .collect()
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) {
        self.player_for_this_computation = player;
        self.gs_to_start_from = Some(gs);
        self.nplayouts = 0;
        self.start_time = Instant::now();
        self.cache.clear();
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        if self.scripts.is_empty() && self.fixed {
            // A clone with an empty portfolio must not abort the game.
            return Ok(PlayerAction::new());
        }
        let Some(gs) = self.gs_to_start_from.clone() else {
            return Err(Error::Invalid(
                "Tiamat SSS: getBestActionSoFar before startNewComputation".to_string(),
            ));
        };
        self.get_cache(&gs)?;

        let seed_player = self
            .get_seed_player(self.player_for_this_computation, &gs)?
            .ok_or_else(|| Error::Invalid("Tiamat SSS: empty script portfolio".to_string()))?;
        let seed_enemy = self
            .get_seed_player(1 - self.player_for_this_computation, &gs)?
            .ok_or_else(|| Error::Invalid("Tiamat SSS: empty script portfolio".to_string()))?;

        self.default_script = DefaultScript::Shared(Rc::clone(&self.scripts[seed_player]));

        let mut current_script_data = UnitScriptData::new(self.player_for_this_computation);
        {
            let seed = self.scripts[seed_player].borrow();
            current_script_data.set_seed_units(seed.clone());
            self.set_all_scripts(
                self.player_for_this_computation,
                &mut current_script_data,
                &seed,
                &gs,
            );
        }

        self.number_types = 0;
        self.time_playout = 0.0;
        let seed_enemy_script = self.scripts[seed_enemy].borrow().clone();
        let finished = self.do_stratified_search(
            self.player_for_this_computation,
            &gs,
            &mut current_script_data,
            &seed_enemy_script,
        )?;
        if finished {
            self.increase_adaptation();
        } else {
            self.decrease_adaptation();
        }

        self.get_final_action(&gs, &current_script_data)
    }

    fn classify_unit(&self, unit: &Unit, gs: &GameState) -> AdaptableStratType {
        match &self.adaptable {
            Some(state) => state.classify(unit, gs),
            None => adaptable::classify(unit, gs),
        }
    }

    fn increase_adaptation(&mut self) {
        let time_playout = self.time_playout;
        let time_budget = self.time_budget;
        let portfolio_size = self.scripts.len();
        if let Some(state) = &mut self.adaptable {
            state.increase(time_playout, time_budget, portfolio_size);
        } else {
            adaptable::increase(time_playout, time_budget, portfolio_size);
        }
    }

    fn decrease_adaptation(&mut self) {
        let number_types = self.number_types;
        if let Some(state) = &mut self.adaptable {
            state.decrease(number_types.max(0) as usize);
        } else {
            adaptable::decrease(number_types);
        }
    }

    fn get_seed_player(&mut self, player: i32, gs: &GameState) -> Result<Option<usize>> {
        let mut seed = None;
        let mut best_eval = -9999.0;
        let enemy_ai = self.default_script.clone_ai();

        for index in 0..self.scripts.len() {
            let script = self.scripts[index].borrow().clone_ai();
            let t_eval = self.eval(player, gs, script.as_ref(), enemy_ai.as_ref())?;
            if t_eval > best_eval {
                best_eval = t_eval;
                seed = Some(index);
            }
            if self.start_time.elapsed().as_millis() as i64 > (self.time_budget - 5) as i64 {
                return Ok(seed);
            }
        }
        Ok(seed)
    }

    /// Java `eval(int, GameState, AI, AI)`.
    pub fn eval(
        &mut self,
        player: i32,
        gs: &GameState,
        ai_player: &dyn AI,
        ai_enemy: &dyn AI,
    ) -> Result<f64> {
        let mut ai1 = ai_player.clone_box();
        let mut ai2 = ai_enemy.clone_box();
        let mut gs2 = gs.clone();
        ai1.reset();
        ai2.reset();
        let time_limit = gs2.get_time() + self.lookahead;
        let mut gameover = false;
        while !gameover && gs2.get_time() < time_limit {
            if gs2.is_complete() {
                gameover = gs2.cycle()?;
            } else {
                let mut action1 = ai1.get_action(player, &gs2)?;
                gs2.issue(&mut action1);
                let mut action2 = ai2.get_action(1 - player, &gs2)?;
                gs2.issue(&mut action2);
            }
        }
        Ok(self.evaluation.evaluate(player, 1 - player, &gs2) as f64)
    }

    /// Java `eval(int, GameState, UnitScriptData, AI)`.
    fn eval_unit_script(
        &mut self,
        player: i32,
        gs: &GameState,
        unit_script_player: &UnitScriptData,
        ai_enemy: &PortfolioScript,
    ) -> Result<f64> {
        let mut ai2 = ai_enemy.clone_ai();
        ai2.reset();
        let mut gs2 = gs.clone();
        let mut script_action = self.get_actions_us_script(player, unit_script_player, &gs2);
        gs2.issue(&mut script_action);
        let mut enemy_action = ai2.get_action(1 - player, &gs2)?;
        gs2.issue(&mut enemy_action);

        let time_limit = gs2.get_time() + self.lookahead;
        let mut gameover = false;
        while !gameover && gs2.get_time() < time_limit {
            if gs2.is_complete() {
                gameover = gs2.cycle()?;
            } else {
                let mut action1 = self.rand_ai.get_action(player, &gs2)?;
                gs2.issue(&mut action1);
                let mut action2 = self.rand_ai.get_action(1 - player, &gs2)?;
                gs2.issue(&mut action2);
            }
        }
        Ok(self.evaluation.evaluate(player, 1 - player, &gs2) as f64)
    }

    fn set_all_scripts(
        &self,
        player: i32,
        current_script_data: &mut UnitScriptData,
        seed_player: &PortfolioScript,
        gs: &GameState,
    ) {
        current_script_data.reset();
        for unit in gs.get_units() {
            if unit.player == player {
                current_script_data.set_unit_script(unit.slot, seed_player.clone());
            }
        }
    }

    fn do_stratified_search(
        &mut self,
        player: i32,
        gs: &GameState,
        current_script_data: &mut UnitScriptData,
        seed_enemy: &PortfolioScript,
    ) -> Result<bool> {
        let mut number_evals = 0i32;
        let mut groups: Vec<(AdaptableStratType, Vec<Unit>)> = Vec::new();
        for unit in gs.get_units() {
            if unit.player != player {
                continue;
            }
            let strat_type = self.classify_unit(unit, gs);
            if let Some((_, units)) = groups
                .iter_mut()
                .find(|(existing, _)| *existing == strat_type)
            {
                units.push(unit.clone());
            } else {
                groups.push((strat_type, vec![unit.clone()]));
            }
        }
        self.number_types = groups.len() as i32;
        if groups.is_empty() {
            return Ok(false);
        }
        let mut has_finished_iteration = false;

        let loop_budget = self.time_budget - 4;
        while loop_budget > 0 && (self.start_time.elapsed().as_millis() as i64) < loop_budget as i64
        {
            let mut best_script_vec: Vec<Option<usize>> = vec![None; groups.len()];
            let mut best_score_vec: Vec<f64> = vec![0.0; groups.len()];

            for (type_index, (_, units)) in groups.iter().enumerate() {
                for s_index in 0..self.scripts.len() {
                    let script = Rc::clone(&self.scripts[s_index]);
                    {
                        let script = script.borrow();
                        for unit in units {
                            current_script_data.set_unit_script(unit.slot, script.clone());
                        }
                    }

                    let mut sum = 0.0;
                    let playouts = if self.fixed {
                        self.qtd_sum_playouts.max(1)
                    } else {
                        self.qtd_sum_playouts
                    };
                    for _ in 0..playouts {
                        sum +=
                            self.eval_unit_script(player, gs, current_script_data, seed_enemy)?;
                    }
                    let score = sum / playouts as f64;
                    number_evals += 1;
                    if s_index == 0 || score > best_score_vec[type_index] {
                        best_script_vec[type_index] = Some(s_index);
                        best_score_vec[type_index] = score;
                    }
                }

                let best = best_script_vec[type_index].ok_or_else(|| {
                    Error::Invalid("Tiamat SSS: empty script portfolio".to_string())
                })?;
                let script = Rc::clone(&self.scripts[best]);
                let script = script.borrow();
                for unit in units {
                    current_script_data.set_unit_script(unit.slot, script.clone());
                }

                if (self.start_time.elapsed().as_millis() as i64) > self.time_budget as i64 {
                    self.time_playout = if number_evals == 0 {
                        0.0
                    } else {
                        self.start_time.elapsed().as_millis() as f64 / number_evals as f64
                    };
                    return Ok(has_finished_iteration);
                }
            }

            has_finished_iteration = true;
        }

        let elapsed = self.start_time.elapsed().as_millis() as i64;
        self.time_playout = if number_evals == 0 {
            elapsed as f64
        } else {
            (elapsed / number_evals as i64) as f64
        };
        Ok(has_finished_iteration)
    }

    fn get_cache(&mut self, gs: &GameState) -> Result<()> {
        let player = self.player_for_this_computation;
        for script in &self.scripts {
            let action = {
                let mut entry = script.borrow_mut();
                entry.ai.get_action(player, gs)?
            };
            let key = script.borrow().key.clone();
            self.cache.insert(key, action);
        }
        Ok(())
    }

    fn get_final_action(
        &mut self,
        gs: &GameState,
        current_script_data: &UnitScriptData,
    ) -> Result<PlayerAction> {
        let player = self.player_for_this_computation;
        let mut actions: HashMap<String, PlayerAction> = HashMap::new();
        for script in &self.scripts {
            let action = {
                let mut entry = script.borrow_mut();
                entry.ai.get_action(player, gs)?
            };
            let key = script.borrow().key.clone();
            actions.insert(key, action);
        }

        let mut player_action = PlayerAction::new();
        for slot in current_script_data.units() {
            let key = ai_key(current_script_data, slot)
                .ok_or_else(|| Error::Invalid("Tiamat SSS: unit has no script".to_string()))?;
            let script_action = actions.get(key).ok_or_else(|| {
                Error::Invalid(format!("Tiamat SSS: no cached action for script {key}"))
            })?;
            let unit = gs.pgs().get_unit_by_slot(slot).ok_or_else(|| {
                Error::Invalid("Tiamat SSS: unit disappeared during search".to_string())
            })?;
            if let Some(action) = script_action.get_action(unit) {
                player_action.add_unit_action(unit.clone(), action.clone());
            }
        }
        if self.fixed {
            for unit in gs.get_units() {
                if unit.player != self.player_for_this_computation
                    || gs.get_action_assignment(unit).is_some()
                {
                    continue;
                }
                if player_action
                    .actions
                    .iter()
                    .any(|(u, _)| u.slot == unit.slot)
                {
                    continue;
                }
                player_action
                    .add_unit_action(unit.clone(), crate::action::UnitAction::none(10));
            }
        }
        Ok(player_action)
    }

    fn get_actions_us_script(
        &self,
        player: i32,
        unit_script_player: &UnitScriptData,
        gs: &GameState,
    ) -> PlayerAction {
        let mut temp = PlayerAction::new();
        for unit in gs.get_units() {
            if unit.player != player {
                continue;
            }
            let Some(key) = ai_key(unit_script_player, unit.slot) else {
                continue;
            };
            let Some(script_action) = self.cache.get(key) else {
                continue;
            };
            if let Some(action) = script_action.get_action(unit) {
                temp.add_unit_action(unit.clone(), action.clone());
            }
        }
        temp
    }

    fn clone_empty(&self) -> Self {
        // Java's clone drops the script list. The fixed variant keeps it so the
        // clone can actually play.
        let scripts = if self.fixed {
            self.scripts.clone()
        } else {
            Vec::new()
        };
        let mut cloned = Self::new_with_scripts(
            self.utt.clone(),
            scripts,
            &self.tupla_in_scripts,
            self.qtd_sum_playouts,
            self.lookahead,
            self.time_budget,
            self.seed,
        );
        cloned.iterations_budget = self.iterations_budget;
        cloned.i = self.i;
        cloned.r = self.r;
        cloned.evaluation = Arc::clone(&self.evaluation);
        cloned.pf = Rc::clone(&self.pf);
        cloned.fixed = self.fixed;
        if self.fixed {
            cloned.adaptable = Some(AdaptableStratState::with_safe_hp_buckets());
        }
        cloned
    }
}

impl AI for SssScriptChoiceRandom {
    fn reset(&mut self) {
        // Java SSS.reset() is empty.
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if !gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }
        self.start_new_computation(player, gs.clone());
        self.get_best_action_so_far()
    }

    fn clone_box(&self) -> Box<dyn AI> {
        // Java's clone drops the script list (it calls the constructor that
        // creates an empty ArrayList).  Kept as a quirk.
        Box::new(self.clone_empty())
    }

    fn name(&self) -> &'static str {
        "SSSmRTSScriptChoiceRandom"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new("TimeBudget", ParameterType::Int, ParameterValue::Int(100)),
            ParameterSpecification::new(
                "IterationsBudget",
                ParameterType::Int,
                ParameterValue::Int(-1),
            ),
            ParameterSpecification::new(
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(100),
            ),
            ParameterSpecification::new("I", ParameterType::Int, ParameterValue::Int(1)),
            ParameterSpecification::new("R", ParameterType::Int, ParameterValue::Int(1)),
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

    fn statistics_string(&self) -> Option<String> {
        Some(format!(
            "SSSmRTSScriptChoiceRandom_{}_{}_{}",
            self.tupla_in_scripts, self.qtd_sum_playouts, self.lookahead
        ))
    }
}

impl InterruptibleAI for SssScriptChoiceRandom {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        SssScriptChoiceRandom::start_new_computation(self, player, gs);
        Ok(())
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        Err(Error::Unsupported(
            "SSSmRTSScriptChoiceRandom.computeDuringOneGameFrame is not supported".to_string(),
        ))
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        SssScriptChoiceRandom::get_best_action_so_far(self)
    }

    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_empty())
    }
}

impl AIWithComputationBudget for SssScriptChoiceRandom {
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
        Box::new(self.clone_empty())
    }
}
