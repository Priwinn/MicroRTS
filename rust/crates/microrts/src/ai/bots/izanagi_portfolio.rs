//! Script-portfolio controllers used by Izanagi.
//!
//! Ported from `lib/bots/Izanagi.jar` (upstream commit
//! `f7f44cd07db0b928d0e35e3b934b582f98d5596f`):
//!
//! * `ai.asymmetric.SSS.SSSmRTSScriptChoiceRandom`
//! * `ai.asymmetric.SSS.LightSSSmRTSScriptChoice`
//! * `ai.asymmetric.PGS.LightPGSSCriptChoice`
//! * `ai.asymmetric.common.UnitScriptData`
//! * `ai.asymmetric.SSS.AdaptableStratType`
//!
//! The three controllers share most of their code. They pick a seed script by
//! playing the scripts against a `POLightRush` opponent, allocate scripts to
//! units, improve the allocation (stratified search for the SSS variants,
//! per-unit hill climbing for PGS), and finally compose one action per unit from
//! the selected scripts.
//!
//! # Java quirks preserved
//!
//! * `SSSmRTSScriptChoiceRandom.eval(player, gs, aiPlayer, aiEnemy)` never issues
//!   the two supplied AIs' actions: it only random-plays. As a result, its seed
//!   selection is a lottery and the supplied script argument is ignored. This is
//!   the controller Izanagi uses on 8x9 and (half the time) on 32x32 maps.
//! * The other two variants issue one action from each supplied AI before
//!   switching to `RandomBiasedAI`, and honor the time budget inside the
//!   playout.
//! * `getCache()` calls every script on the real game state before seed
//!   selection, and `getFinalAction()` calls every script again. Scripts are
//!   stateful, so the second call sees the first call's abstract actions.
//! * `AdaptableStratType` keeps static fields shared by every SSS controller in
//!   the JVM. The Rust port keeps one process-global mutex-protected state.
//! * `UnitScriptData` stores clones per unit and falls back to the seed script's
//!   clone for units that were never assigned.
//! * Hash-map iteration order for `UnitScriptData.getUnits()` is not defined in
//!   Java; the Rust port keeps insertion order.
//! * `getFinalAction()` does not set resource usage and does not fill nones.
//!
//! Safety deviations:
//! * if the seed search times out before any script is evaluated, Java returns
//!   `null` and later NPEs; the Rust port falls back to script 0;
//! * `AdaptableStratType` integer division by zero for very low-HP unit types at
//!   knob values above the max HP is mapped to HP level 0 instead of crashing;
//! * Java `SSSmRTSScriptChoiceRandom.clone()` and
//!   `LightSSSmRTSScriptChoice.clone()` construct a controller with an empty
//!   script list; the Rust clone keeps the portfolio so the cloned AI is usable.

use std::sync::Mutex;
use std::time::Instant;

use crate::action::PlayerAction;
use crate::ai::abstraction::POLightRush;
use crate::ai::bots::common::unit_script::UnitScriptData as SharedUnitScriptData;
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, RandomBiasedAI, AI};
use crate::error::{Error, Result};
use crate::state::GameState;
use crate::units::{Unit, UnitTypeTable};

/// The three Java controllers, which differ only in a few search details.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortfolioKind {
    /// `SSSmRTSScriptChoiceRandom`
    SssRandom,
    /// `LightSSSmRTSScriptChoice`
    LightSss,
    /// `LightPGSSCriptChoice`
    LightPgs,
}

impl PortfolioKind {
    fn name(self) -> &'static str {
        match self {
            PortfolioKind::SssRandom => "SSSmRTSScriptChoiceRandom",
            PortfolioKind::LightSss => "LightSSSmRTSScriptChoice",
            PortfolioKind::LightPgs => "LightPGSSCriptChoice",
        }
    }

    fn seed_uses_ai_actions(self) -> bool {
        !matches!(self, PortfolioKind::SssRandom)
    }

    fn playout_respects_time(self) -> bool {
        !matches!(self, PortfolioKind::SssRandom)
    }

    fn stratified_slack_ms(self) -> i32 {
        match self {
            PortfolioKind::SssRandom => 4,
            _ => 0,
        }
    }
}

/// `ai.asymmetric.SSS.AdaptableStratType` key plus its state.
///
/// The identity type and the state machine are shared with Tiamat and MixedBot;
/// Izanagi keeps its process-global mutex storage so the refinement survives
/// across controller instances, like the Java statics.
pub use crate::ai::bots::common::strat::AdaptableStratType;

use crate::ai::bots::common::strat::AdaptableStratState;

static STRAT_TYPE_STATE: Mutex<Option<AdaptableStratState>> = Mutex::new(None);

fn with_strat_state<T>(f: impl FnOnce(&mut AdaptableStratState) -> T) -> T {
    let mut guard = STRAT_TYPE_STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let state = guard.get_or_insert_with(AdaptableStratState::default);
    f(state)
}

/// Reset the process-global type state. Java has no equivalent; this is for
/// deterministic tests that run multiple Izanagi instances in one process.
pub fn reset_global_state() {
    let mut guard = STRAT_TYPE_STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = Some(AdaptableStratState::default());
}

fn classify_adaptable_strat_type(unit: &Unit, gs: &GameState) -> AdaptableStratType {
    with_strat_state(|state| state.classify(unit, gs))
}

fn increase_adaptable_strat_type(time_playout: f64, time_limit: i32, portfolio_size: usize) {
    with_strat_state(|state| state.increase(time_playout, time_limit, portfolio_size));
}

fn decrease_adaptable_strat_type(number_types: i32) {
    with_strat_state(|state| state.decrease(number_types.max(0) as usize));
}

/// One `ai.asymmetric.common.UnitScriptData` entry.
pub struct ScriptAssignment {
    pub ai: Box<dyn AI>,
    pub index: usize,
    /// `None` only for the seed script, which is not tied to a unit.
    pub unit: Option<Unit>,
}

/// `ai.asymmetric.common.UnitScriptData`.
pub type UnitScriptData = SharedUnitScriptData<ScriptAssignment>;

impl UnitScriptData {
    /// `setSeedUnits(AI, index)`.
    pub fn set_seed_script(&mut self, ai: &dyn AI, index: usize) {
        self.set_seed_units(ScriptAssignment {
            ai: ai.clone_box(),
            index,
            unit: None,
        });
    }

    /// `setUnitScript(Unit, AI, index)`.
    pub fn assign(&mut self, unit: &Unit, ai: &dyn AI, index: usize) {
        self.set_unit_script(
            unit.slot,
            ScriptAssignment {
                ai: ai.clone_box(),
                index,
                unit: Some(unit.clone()),
            },
        );
    }

    /// Assigned units in insertion order.
    pub fn unit_objects(&self) -> Vec<Unit> {
        self.assignments()
            .iter()
            .filter_map(|(_, entry)| entry.unit.clone())
            .collect()
    }

    /// `getAIUnit(Unit)` as the (AI, index) pair the controller needs.
    pub fn script_for(&self, unit: &Unit) -> Option<(&dyn AI, usize)> {
        self.get_ai_unit(unit.slot)
            .map(|entry| (entry.ai.as_ref(), entry.index))
    }

    pub fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let mut actions: Vec<PlayerAction> = Vec::with_capacity(self.assignments().len());
        for (_, entry) in self.assignments_mut().iter_mut() {
            actions.push(entry.ai.get_action(player, gs)?);
        }

        let mut result = PlayerAction::new();
        for unit in &gs.pgs().units {
            if unit.player != player {
                continue;
            }
            let position = self
                .assignments()
                .iter()
                .position(|(slot, _)| *slot == unit.slot);
            let action = if let Some(position) = position {
                actions[position].get_action(unit).cloned()
            } else if let Some(seed) = self.seed() {
                let mut seed_clone = seed.ai.clone_box();
                seed_clone.get_action(player, gs)?.get_action(unit).cloned()
            } else {
                None
            };
            if let Some(action) = action {
                result.add_unit_action(unit.clone(), action);
            }
        }
        Ok(result)
    }

    pub fn clone_data(&self) -> Self {
        let mut clone = Self::new(self.player());
        if let Some(seed) = self.seed() {
            clone.set_seed_script(seed.ai.as_ref(), seed.index);
        }
        for (slot, entry) in self.assignments() {
            clone.set_unit_script(
                *slot,
                ScriptAssignment {
                    ai: entry.ai.clone_box(),
                    index: entry.index,
                    unit: entry.unit.clone(),
                },
            );
        }
        clone
    }
}

fn units_player(gs: &GameState, player: i32) -> Vec<Unit> {
    gs.pgs()
        .units
        .iter()
        .filter(|unit| unit.player == player)
        .cloned()
        .collect()
}

pub fn find_action_by_id<'a>(
    player_action: &'a PlayerAction,
    unit: &Unit,
) -> Option<&'a crate::action::UnitAction> {
    player_action
        .actions
        .iter()
        .find(|(action_unit, _)| action_unit.id == unit.id)
        .map(|(_, action)| action)
}

/// Shared implementation of the three portfolio AIs.
pub struct ScriptPortfolioAI {
    kind: PortfolioKind,
    time_budget_ms: i32,
    iterations_budget: i32,
    lookahead: i32,
    i_param: i32,
    r_param: i32,
    evaluation: std::sync::Arc<dyn EvaluationFunction>,
    scripts: Vec<Box<dyn AI>>,
    utt: UnitTypeTable,
    default_script: Box<dyn AI>,
    rand_ai: Box<dyn AI>,
    qtd_sum_playout: i32,
    tuple_name: String,
    seed: i64,
    start_time: Instant,
    gs_to_start_from: Option<GameState>,
    player: i32,
    cache: Vec<(usize, PlayerAction)>,
    nplayouts: i32,
    /// Corrected `*Fixed` behavior: tolerate an empty portfolio and fill
    /// `TYPE_NONE` for units whose selected script proposed no action.
    fixed: bool,
}

impl ScriptPortfolioAI {
    #[allow(clippy::too_many_arguments)]
    fn new(
        kind: PortfolioKind,
        utt: UnitTypeTable,
        scripts: Vec<Box<dyn AI>>,
        tuple_name: &str,
        qtd_sum_playout: i32,
        lookahead: i32,
        time_budget: i32,
        seed: i64,
    ) -> Self {
        Self {
            kind,
            time_budget_ms: time_budget,
            iterations_budget: -1,
            lookahead,
            i_param: 4,
            r_param: 4,
            evaluation: std::sync::Arc::new(
                crate::ai::evaluation::SimpleSqrtEvaluationFunction::number3(),
            ),
            scripts,
            utt: utt.clone(),
            default_script: Box::new(POLightRush::new(utt.clone())),
            rand_ai: Box::new(RandomBiasedAI::new(seed)),
            qtd_sum_playout,
            tuple_name: tuple_name.to_string(),
            seed,
            start_time: Instant::now(),
            gs_to_start_from: None,
            player: 0,
            cache: Vec::new(),
            nplayouts: 0,
            fixed: false,
        }
    }

    fn with_fixed_mode(mut self) -> Self {
        self.fixed = true;
        self
    }

    /// Java `new SSSmRTSScriptChoiceRandom(utt, scripts, tuple, qtd, lookahead)`.
    #[allow(clippy::too_many_arguments)]
    pub fn sss_random(
        utt: UnitTypeTable,
        scripts: Vec<Box<dyn AI>>,
        tuple_name: &str,
        qtd_sum_playout: i32,
        lookahead: i32,
        seed: i64,
    ) -> Self {
        Self::new(
            PortfolioKind::SssRandom,
            utt,
            scripts,
            tuple_name,
            qtd_sum_playout,
            lookahead,
            100,
            seed,
        )
    }

    /// Java `new LightSSSmRTSScriptChoice(utt, scripts, max_playouts, tuple)`.
    pub fn light_sss(
        utt: UnitTypeTable,
        scripts: Vec<Box<dyn AI>>,
        lookahead: i32,
        tuple_name: &str,
        seed: i64,
    ) -> Self {
        Self::new(
            PortfolioKind::LightSss,
            utt,
            scripts,
            tuple_name,
            2,
            lookahead,
            100,
            seed,
        )
    }

    /// Java `new LightPGSSCriptChoice(utt, scripts, max_playouts, tuple)`.
    pub fn light_pgs(
        utt: UnitTypeTable,
        scripts: Vec<Box<dyn AI>>,
        lookahead: i32,
        tuple_name: &str,
        seed: i64,
    ) -> Self {
        Self::new(
            PortfolioKind::LightPgs,
            utt,
            scripts,
            tuple_name,
            2,
            lookahead,
            100,
            seed,
        )
    }

    pub fn sss_random_fixed(
        utt: UnitTypeTable,
        scripts: Vec<Box<dyn AI>>,
        tuple_name: &str,
        qtd_sum_playout: i32,
        lookahead: i32,
        seed: i64,
    ) -> Self {
        Self::sss_random(utt, scripts, tuple_name, qtd_sum_playout, lookahead, seed)
            .with_fixed_mode()
    }

    pub fn light_sss_fixed(
        utt: UnitTypeTable,
        scripts: Vec<Box<dyn AI>>,
        lookahead: i32,
        tuple_name: &str,
        seed: i64,
    ) -> Self {
        Self::light_sss(utt, scripts, lookahead, tuple_name, seed).with_fixed_mode()
    }

    pub fn light_pgs_fixed(
        utt: UnitTypeTable,
        scripts: Vec<Box<dyn AI>>,
        lookahead: i32,
        tuple_name: &str,
        seed: i64,
    ) -> Self {
        Self::light_pgs(utt, scripts, lookahead, tuple_name, seed).with_fixed_mode()
    }

    pub fn kind(&self) -> PortfolioKind {
        self.kind
    }

    pub fn scripts_len(&self) -> usize {
        self.scripts.len()
    }

    pub fn fixed_mode(&self) -> bool {
        self.fixed
    }

    fn elapsed_ms(&self) -> f64 {
        self.start_time.elapsed().as_micros() as f64 / 1000.0
    }

    fn has_more_time(&self) -> bool {
        self.elapsed_ms() <= self.time_budget_ms as f64
    }

    fn start_new_computation(&mut self, player: i32, gs: &GameState) {
        self.player = player;
        self.gs_to_start_from = Some(gs.clone());
        self.nplayouts = 0;
        self.start_time = Instant::now();
        self.cache.clear();
    }

    fn get_seed_player(&mut self, player: i32, gs: &GameState) -> Result<usize> {
        let mut seed: Option<usize> = None;
        let mut best_eval = -9999.0;
        let enemy = self.default_script.clone_box();
        for index in 0..self.scripts.len() {
            let script = self.scripts[index].clone_box();
            let t_eval = if self.kind == PortfolioKind::SssRandom {
                self.eval_ai(player, gs, script.as_ref(), enemy.as_ref())?
            } else {
                let mut sum = 0.0;
                let playouts = if self.fixed {
                    self.qtd_sum_playout.max(1)
                } else {
                    self.qtd_sum_playout
                };
                for _ in 0..playouts {
                    sum += self.eval_ai(player, gs, script.as_ref(), enemy.as_ref())?;
                }
                sum / playouts as f64
            };
            if t_eval > best_eval {
                best_eval = t_eval;
                seed = Some(index);
            }
            let limit = if self.kind == PortfolioKind::SssRandom {
                (self.time_budget_ms - 5) as f64
            } else {
                self.time_budget_ms as f64
            };
            if self.elapsed_ms() > limit {
                return Ok(seed.unwrap_or(0));
            }
        }
        Ok(seed.unwrap_or(0))
    }

    fn eval_ai(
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

        if self.kind.seed_uses_ai_actions() {
            let mut action = ai1.get_action(player, &gs2)?;
            gs2.issue(&mut action);
            let mut action = ai2.get_action(1 - player, &gs2)?;
            gs2.issue(&mut action);
        }

        let time_limit = gs2.get_time() + self.lookahead;
        let mut gameover = false;
        while !gameover
            && gs2.get_time() < time_limit
            && (!self.kind.playout_respects_time() || self.has_more_time())
        {
            if gs2.is_complete() {
                gameover = gs2.cycle().unwrap_or(true);
            } else {
                let mut action = self.rand_ai.get_action(player, &gs2)?;
                gs2.issue(&mut action);
                let mut action = self.rand_ai.get_action(1 - player, &gs2)?;
                gs2.issue(&mut action);
            }
        }
        Ok(self.evaluation.evaluate(player, 1 - player, &gs2) as f64)
    }

    fn eval_unit_script(
        &mut self,
        player: i32,
        gs: &GameState,
        data: &mut UnitScriptData,
        ai_enemy: &dyn AI,
    ) -> Result<f64> {
        let mut ai2 = ai_enemy.clone_box();
        ai2.reset();
        let mut gs2 = gs.clone();
        let mut initial = self.get_actions_u_script(player, data, &gs2);
        gs2.issue(&mut initial);
        let mut enemy_action = ai2.get_action(1 - player, &gs2)?;
        gs2.issue(&mut enemy_action);

        let time_limit = gs2.get_time() + self.lookahead;
        let mut gameover = false;
        while !gameover
            && gs2.get_time() < time_limit
            && (!self.kind.playout_respects_time() || self.has_more_time())
        {
            if gs2.is_complete() {
                gameover = gs2.cycle().unwrap_or(true);
            } else {
                let mut action = self.rand_ai.get_action(player, &gs2)?;
                gs2.issue(&mut action);
                let mut action = self.rand_ai.get_action(1 - player, &gs2)?;
                gs2.issue(&mut action);
            }
        }
        Ok(self.evaluation.evaluate(player, 1 - player, &gs2) as f64)
    }

    fn set_all_scripts(&self, player: i32, data: &mut UnitScriptData, seed: usize, gs: &GameState) {
        data.reset();
        for unit in &gs.pgs().units {
            if unit.player == player {
                data.assign(unit, self.scripts[seed].as_ref(), seed);
            }
        }
    }

    fn get_cache(&mut self, gs: &GameState) -> Result<()> {
        self.cache.clear();
        for index in 0..self.scripts.len() {
            let action = self.scripts[index].get_action(self.player, gs)?;
            self.cache.push((index, action));
        }
        Ok(())
    }

    fn get_actions_u_script(
        &self,
        player: i32,
        data: &UnitScriptData,
        gs: &GameState,
    ) -> PlayerAction {
        let mut result = PlayerAction::new();
        for unit in &gs.pgs().units {
            if unit.player != player {
                continue;
            }
            let Some(script_index) = data.get_ai_unit(unit.slot).map(|entry| entry.index) else {
                continue;
            };
            let Some((_, cached)) = self.cache.iter().find(|(index, _)| *index == script_index)
            else {
                continue;
            };
            if let Some(action) = find_action_by_id(cached, unit) {
                result.add_unit_action(unit.clone(), action.clone());
            }
        }
        result
    }

    fn group_units(&self, player: i32, gs: &GameState) -> Vec<(AdaptableStratType, Vec<Unit>)> {
        let mut groups: Vec<(AdaptableStratType, Vec<Unit>)> = Vec::new();
        for unit in &gs.pgs().units {
            if unit.player != player {
                continue;
            }
            let key = classify_adaptable_strat_type(unit, gs);
            if let Some(position) = groups.iter().position(|(existing, _)| *existing == key) {
                groups[position].1.push(unit.clone());
            } else {
                groups.push((key, vec![unit.clone()]));
            }
        }
        groups
    }

    fn do_stratified_search(
        &mut self,
        player: i32,
        data: &mut UnitScriptData,
        seed_enemy: usize,
        gs: &GameState,
    ) -> Result<(bool, i32, f64)> {
        let groups = self.group_units(player, gs);
        let number_types = groups.len() as i32;
        let mut number_evals = 0;
        let mut has_finished_iteration = false;
        let slack = self.kind.stratified_slack_ms();
        let loop_limit = (self.time_budget_ms - slack).max(0) as f64;

        while self.elapsed_ms() < loop_limit {
            let mut best_scripts: Vec<Option<usize>> = vec![None; groups.len()];
            let mut best_scores: Vec<f64> = vec![0.0; groups.len()];

            for type_index in 0..groups.len() {
                for script_index in 0..self.scripts.len() {
                    let script = self.scripts[script_index].clone_box();
                    for unit in &groups[type_index].1 {
                        data.assign(unit, script.as_ref(), script_index);
                    }
                    let enemy = self.scripts[seed_enemy].clone_box();
                    let mut sum = 0.0;
                    let playouts = if self.fixed {
                        self.qtd_sum_playout.max(1)
                    } else {
                        self.qtd_sum_playout
                    };
                    for _ in 0..playouts {
                        sum += self.eval_unit_script(player, gs, data, enemy.as_ref())?;
                    }
                    let score = sum / playouts as f64;
                    number_evals += 1;
                    if script_index == 0 || score > best_scores[type_index] {
                        best_scripts[type_index] = Some(script_index);
                        best_scores[type_index] = score;
                    }
                }
                if let Some(script_index) = best_scripts[type_index] {
                    let script = self.scripts[script_index].clone_box();
                    for unit in &groups[type_index].1 {
                        data.assign(unit, script.as_ref(), script_index);
                    }
                }
                if self.elapsed_ms() > self.time_budget_ms as f64 {
                    let time_playout = self.elapsed_ms() / number_evals.max(1) as f64;
                    return Ok((has_finished_iteration, number_types, time_playout));
                }
            }
            has_finished_iteration = true;
        }

        let time_playout = self.elapsed_ms() / number_evals.max(1) as f64;
        Ok((has_finished_iteration, number_types, time_playout))
    }

    fn do_portfolio_search(
        &mut self,
        player: i32,
        data: &UnitScriptData,
        seed_enemy: usize,
        gs: &GameState,
    ) -> Result<UnitScriptData> {
        let mut best_script_data = data.clone_data();
        let enemy = self.scripts[seed_enemy].clone_box();
        let mut best_score =
            self.eval_unit_script(player, gs, &mut best_script_data, enemy.as_ref())?;
        let units = units_player(gs, player);
        let mut current = data.clone_data();

        while self.elapsed_ms() < self.time_budget_ms as f64 {
            for unit in &units {
                if self.elapsed_ms() >= self.time_budget_ms as f64 {
                    return Ok(current);
                }
                for script_index in 0..self.scripts.len() {
                    let script = self.scripts[script_index].clone_box();
                    current.assign(unit, script.as_ref(), script_index);
                    let enemy = self.scripts[seed_enemy].clone_box();
                    let mut sum = 0.0;
                    let playouts = if self.fixed {
                        self.qtd_sum_playout.max(1)
                    } else {
                        self.qtd_sum_playout
                    };
                    for _ in 0..playouts {
                        sum += self.eval_unit_script(player, gs, &mut current, enemy.as_ref())?;
                    }
                    let score = sum / playouts as f64;
                    if score > best_score {
                        best_script_data = current.clone_data();
                        best_score = score;
                    }
                    if self.elapsed_ms() > self.time_budget_ms as f64 {
                        return Ok(best_script_data);
                    }
                }
                current = best_script_data.clone_data();
            }
        }
        Ok(current)
    }

    fn get_final_action(&mut self, data: &UnitScriptData, gs: &GameState) -> Result<PlayerAction> {
        let mut actions: Vec<(usize, PlayerAction)> = Vec::with_capacity(self.scripts.len());
        for index in 0..self.scripts.len() {
            let action = self.scripts[index].get_action(self.player, gs)?;
            actions.push((index, action));
        }
        let mut result = PlayerAction::new();
        for unit in data.unit_objects() {
            let Some((_, script_index)) = data.script_for(&unit) else {
                continue;
            };
            if let Some((_, action)) = actions.iter().find(|(index, _)| *index == script_index) {
                if let Some(unit_action) = find_action_by_id(action, &unit) {
                    result.add_unit_action(unit.clone(), unit_action.clone());
                }
            }
        }
        if self.fixed {
            // Java leaves units without an action unmentioned; the corrected
            // variant explicitly waits with `TYPE_NONE` so the caller always
            // sees every ready unit represented.
            for unit in &gs.pgs().units {
                if unit.player != self.player || gs.get_action_assignment(unit).is_some() {
                    continue;
                }
                if result.actions.iter().any(|(u, _)| u.slot == unit.slot) {
                    continue;
                }
                result.add_unit_action(unit.clone(), crate::action::UnitAction::none(10));
            }
        }
        Ok(result)
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        if self.scripts.is_empty() {
            if self.fixed {
                // A null/empty script portfolio must not abort the game.
                return Ok(PlayerAction::new());
            }
            return Err(Error::Invalid("script portfolio is empty".to_string()));
        }
        let gs = self
            .gs_to_start_from
            .clone()
            .ok_or_else(|| Error::Invalid("computation not started".to_string()))?;
        let player = self.player;
        self.get_cache(&gs)?;
        let seed_player = self.get_seed_player(player, &gs)?;
        let seed_enemy = self.get_seed_player(1 - player, &gs)?;
        self.default_script = self.scripts[seed_player].clone_box();

        let mut data = UnitScriptData::new(player);
        data.set_seed_script(self.scripts[seed_player].as_ref(), seed_player);
        self.set_all_scripts(player, &mut data, seed_player, &gs);

        if self.kind == PortfolioKind::LightPgs {
            if self.elapsed_ms() < self.time_budget_ms as f64 {
                data = self.do_portfolio_search(player, &data, seed_enemy, &gs)?;
            }
        } else {
            let (finished, number_types, time_playout) =
                self.do_stratified_search(player, &mut data, seed_enemy, &gs)?;
            if finished {
                increase_adaptable_strat_type(
                    time_playout,
                    self.time_budget_ms,
                    self.scripts.len(),
                );
            } else {
                decrease_adaptable_strat_type(number_types);
            }
        }

        self.get_final_action(&data, &gs)
    }

    fn fresh_clone(&self) -> Self {
        let mut clone = Self::new(
            self.kind,
            self.utt.clone(),
            self.scripts
                .iter()
                .map(|script| script.clone_box())
                .collect(),
            &self.tuple_name,
            self.qtd_sum_playout,
            self.lookahead,
            self.time_budget_ms,
            self.seed,
        );
        clone.i_param = self.i_param;
        clone.r_param = self.r_param;
        clone.evaluation = std::sync::Arc::clone(&self.evaluation);
        clone.fixed = self.fixed;
        clone
    }
}

impl AI for ScriptPortfolioAI {
    fn reset(&mut self) {
        // Java `reset()` is empty for all three classes.
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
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
        self.kind.name()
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

impl crate::ai::AIWithComputationBudget for ScriptPortfolioAI {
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

    fn clone_budgeted(&self) -> Box<dyn crate::ai::AIWithComputationBudget> {
        Box::new(self.fresh_clone())
    }
}
