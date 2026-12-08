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

/// `ai.asymmetric.SSS.AdaptableStratType` key plus its static state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdaptableStratType {
    pub unit_type: i32,
    pub hp_level: i32,
}

#[derive(Clone, Debug)]
struct StratTypeState {
    single_type: bool,
    attack_type: bool,
    knob: i32,
    number_types: Vec<i32>,
}

impl Default for StratTypeState {
    fn default() -> Self {
        Self {
            single_type: false,
            attack_type: false,
            knob: 0,
            number_types: Vec::new(),
        }
    }
}

static STRAT_TYPE_STATE: Mutex<Option<StratTypeState>> = Mutex::new(None);

fn with_strat_state<T>(f: impl FnOnce(&mut StratTypeState) -> T) -> T {
    let mut guard = STRAT_TYPE_STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let state = guard.get_or_insert_with(StratTypeState::default);
    f(state)
}

impl AdaptableStratType {
    pub fn new(unit: &Unit, gs: &GameState) -> Self {
        with_strat_state(|state| {
            if state.single_type {
                Self {
                    unit_type: -1,
                    hp_level: -1,
                }
            } else if state.attack_type {
                let name = &gs.utt().unit_types[unit.type_id].name;
                let unit_type = if name == "Ranged" {
                    0
                } else if name == "Heavy" || name == "Worker" || name == "Light" {
                    1
                } else {
                    2
                };
                Self {
                    unit_type,
                    hp_level: -1,
                }
            } else {
                let unit_type = gs.utt().unit_types[unit.type_id].id;
                let hp_level = if state.knob > 0 {
                    let max_hp = gs.utt().unit_types[unit.type_id].hp;
                    let denominator = max_hp / state.knob;
                    if denominator == 0 {
                        // Java would throw ArithmeticException.
                        0
                    } else {
                        unit.hitpoints / denominator
                    }
                } else {
                    -1
                };
                Self {
                    unit_type,
                    hp_level,
                }
            }
        })
    }

    /// `AdaptableStratType.increase`.
    pub fn increase(time_playout: f64, time_limit: i32, portfolio_size: usize) {
        with_strat_state(|state| {
            if state.number_types.is_empty() {
                return;
            }
            let last = *state.number_types.last().unwrap();
            if (last as f64 * time_playout * portfolio_size as f64) < time_limit as f64 {
                state.number_types.pop();
                if state.single_type {
                    state.single_type = false;
                } else if state.attack_type {
                    state.attack_type = false;
                } else if state.knob < 3 {
                    state.knob += 1;
                }
            }
        });
    }

    /// `AdaptableStratType.decrease`.
    pub fn decrease(number_types: i32) {
        with_strat_state(|state| {
            if !state.single_type {
                state.number_types.push(number_types);
            }
            if state.knob > 0 {
                state.knob -= 1;
            } else if !state.attack_type {
                state.attack_type = true;
            } else {
                state.single_type = true;
            }
        });
    }

    /// Reset the process-global type state. Java has no equivalent; this is for
    /// deterministic tests that run multiple Izanagi instances in one process.
    pub fn reset_global_state() {
        let mut guard = STRAT_TYPE_STATE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some(StratTypeState::default());
    }

    pub fn print_type() -> String {
        with_strat_state(|state| {
            if state.single_type {
                "Type = -1".to_string()
            } else if state.attack_type {
                "Type = 0".to_string()
            } else {
                format!("Type = {}", state.knob + 1)
            }
        })
    }
}

/// `ai.asymmetric.common.UnitScriptData`.
#[derive(Clone)]
pub struct UnitScriptData {
    player_for_this_computation: i32,
    entries: Vec<(Unit, Box<dyn AI>, usize)>,
    seed: Option<(Box<dyn AI>, usize)>,
}

impl UnitScriptData {
    pub fn new(player: i32) -> Self {
        Self {
            player_for_this_computation: player,
            entries: Vec::new(),
            seed: None,
        }
    }

    pub fn set_seed_units(&mut self, script: &dyn AI, script_index: usize) {
        self.seed = Some((script.clone_box(), script_index));
    }

    pub fn get_units(&self) -> Vec<Unit> {
        self.entries
            .iter()
            .map(|(unit, _, _)| unit.clone())
            .collect()
    }

    pub fn reset(&mut self) {
        self.entries.clear();
        if let Some((seed, index)) = &self.seed {
            self.seed = Some((seed.clone_box(), *index));
        }
    }

    pub fn set_unit_script(&mut self, unit: &Unit, script: &dyn AI, script_index: usize) {
        let replacement = (unit.clone(), script.clone_box(), script_index);
        if let Some(position) = self
            .entries
            .iter()
            .position(|(stored, _, _)| stored.slot == unit.slot)
        {
            self.entries[position] = replacement;
        } else {
            self.entries.push(replacement);
        }
    }

    pub fn get_ai_unit(&self, unit: &Unit) -> Option<(&dyn AI, usize)> {
        if let Some((_, ai, index)) = self
            .entries
            .iter()
            .find(|(stored, _, _)| stored.slot == unit.slot)
        {
            return Some((ai.as_ref(), *index));
        }
        self.seed.as_ref().map(|(ai, index)| (ai.as_ref(), *index))
    }

    pub fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let mut actions: Vec<PlayerAction> = Vec::with_capacity(self.entries.len());
        for (_, ai, _) in self.entries.iter_mut() {
            actions.push(ai.get_action(player, gs)?);
        }

        let mut result = PlayerAction::new();
        for unit in &gs.pgs().units {
            if unit.player != player {
                continue;
            }
            let position = self
                .entries
                .iter()
                .position(|(stored, _, _)| stored.slot == unit.slot);
            let action = if let Some(position) = position {
                actions[position].get_action(unit).cloned()
            } else if let Some((seed, _)) = &self.seed {
                let mut seed_clone = seed.clone_box();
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
        Self {
            player_for_this_computation: self.player_for_this_computation,
            entries: self
                .entries
                .iter()
                .map(|(unit, ai, index)| (unit.clone(), ai.clone_box(), *index))
                .collect(),
            seed: self
                .seed
                .as_ref()
                .map(|(ai, index)| (ai.clone_box(), *index)),
        }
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
        }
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

    pub fn kind(&self) -> PortfolioKind {
        self.kind
    }

    pub fn scripts_len(&self) -> usize {
        self.scripts.len()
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
                for _ in 0..self.qtd_sum_playout {
                    sum += self.eval_ai(player, gs, script.as_ref(), enemy.as_ref())?;
                }
                sum / self.qtd_sum_playout as f64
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
                data.set_unit_script(unit, self.scripts[seed].as_ref(), seed);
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
            let Some((_, script_index)) = data.get_ai_unit(unit) else {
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
            let key = AdaptableStratType::new(unit, gs);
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
                        data.set_unit_script(unit, script.as_ref(), script_index);
                    }
                    let enemy = self.scripts[seed_enemy].clone_box();
                    let mut sum = 0.0;
                    for _ in 0..self.qtd_sum_playout {
                        sum += self.eval_unit_script(player, gs, data, enemy.as_ref())?;
                    }
                    let score = sum / self.qtd_sum_playout as f64;
                    number_evals += 1;
                    if script_index == 0 || score > best_scores[type_index] {
                        best_scripts[type_index] = Some(script_index);
                        best_scores[type_index] = score;
                    }
                }
                if let Some(script_index) = best_scripts[type_index] {
                    let script = self.scripts[script_index].clone_box();
                    for unit in &groups[type_index].1 {
                        data.set_unit_script(unit, script.as_ref(), script_index);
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
                    current.set_unit_script(unit, script.as_ref(), script_index);
                    let enemy = self.scripts[seed_enemy].clone_box();
                    let mut sum = 0.0;
                    for _ in 0..self.qtd_sum_playout {
                        sum += self.eval_unit_script(player, gs, &mut current, enemy.as_ref())?;
                    }
                    let score = sum / self.qtd_sum_playout as f64;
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
        for unit in data.get_units() {
            let Some((_, script_index)) = data.get_ai_unit(&unit) else {
                continue;
            };
            if let Some((_, action)) = actions.iter().find(|(index, _)| *index == script_index) {
                if let Some(unit_action) = find_action_by_id(action, &unit) {
                    result.add_unit_action(unit, unit_action.clone());
                }
            }
        }
        Ok(result)
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        if self.scripts.is_empty() {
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
        data.set_seed_units(self.scripts[seed_player].as_ref(), seed_player);
        self.set_all_scripts(player, &mut data, seed_player, &gs);

        if self.kind == PortfolioKind::LightPgs {
            if self.elapsed_ms() < self.time_budget_ms as f64 {
                data = self.do_portfolio_search(player, &data, seed_enemy, &gs)?;
            }
        } else {
            let (finished, number_types, time_playout) =
                self.do_stratified_search(player, &mut data, seed_enemy, &gs)?;
            if finished {
                AdaptableStratType::increase(time_playout, self.time_budget_ms, self.scripts.len());
            } else {
                AdaptableStratType::decrease(number_types);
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
