//! Port of `ai.JZ.asymmetric` (`EditedSSSmRTS`, `EditedPGSmRTS`,
//! `UnitScriptData`, `AdaptableStratType`).
//!
//! Both search classes are unit-script portfolio searches. They cache one
//! `PlayerAction` per script at the start of a decision (`getCache`), evaluate
//! candidate script assignments by issuing the cached action for one frame and
//! then playing `RandomBiasedAI` for both players, and finally call every
//! script *again* to build the action (`getFinalAction`). The double call is
//! intentional: Java's scripts are stateful and this changes their abstract
//! actions between the cache and the final action.
//!
//! Quirks preserved:
//! * `AdaptableStratType` uses static fields in Java, so the type refinement
//!   state leaks across AI instances and games in one JVM. The Rust port keeps
//!   that state per search instance (documented deviation: it keeps seeded
//!   tests independent and avoids cross-game contamination).
//! * `getSeedPlayer` evaluates scripts against `defaultScript`, which after the
//!   first decision is the previous seed player rather than `POLightRush`.
//! * `EditedPGSmRTS.getSeedPlayer` gives up at `TIME_BUDGET - 20`, while the
//!   search loop stops at `TIME_BUDGET - 8`, and the inner loop at
//!   `TIME_BUDGET - 2` / `TIME_BUDGET - 5`.
//! * `EditedSSSmRTS.getSeedPlayer` gives up at `TIME_BUDGET - 5`; the
//!   stratified search loops until `TIME_BUDGET` exactly.
//! * `EditedSSSmRTS.clone()` in Java returns an unrelated
//!   `SSSmRTSScriptChoiceRandom`; the Rust clone is an equivalent
//!   `EditedSSSmRTS` (functional rather than reproducing the unusable clone).
//! * `AdaptableStratType`'s hit-point bucketing divides by `maxHP / knob`,
//!   which is zero for workers when `knob > 0`; Java throws
//!   `ArithmeticException`. The port returns level `-1` instead of panicking.
//! * `UnitScriptData` keys units by object identity in Java; Rust uses stable
//!   unit slots.

#![allow(clippy::too_many_arguments)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use crate::action::PlayerAction;
use crate::ai::abstraction::POLightRush;
use crate::ai::evaluation::{
    EvaluationFunction, LanchesterEvaluationFunction, SimpleSqrtEvaluationFunction,
};
use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, RandomBiasedAI,
    AI,
};
use crate::error::Result;
use crate::pathfinding::AStarPathFinder;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeTable};

/// `ai.asymmetric.common.UnitScriptData`.
#[derive(Clone, Debug)]
pub struct UnitScriptData {
    player: i32,
    seed: usize,
    assignments: Vec<(u64, usize)>,
}

impl UnitScriptData {
    pub fn new(player: i32) -> Self {
        Self {
            player,
            seed: 0,
            assignments: Vec::new(),
        }
    }

    pub fn player(&self) -> i32 {
        self.player
    }

    pub fn set_seed_units(&mut self, script: usize) {
        self.seed = script;
    }

    pub fn reset(&mut self) {
        self.assignments.clear();
    }

    pub fn set_unit_script(&mut self, unit_slot: u64, script: usize) {
        if let Some((_, value)) = self
            .assignments
            .iter_mut()
            .find(|(slot, _)| *slot == unit_slot)
        {
            *value = script;
        } else {
            self.assignments.push((unit_slot, script));
        }
    }

    pub fn get_ai_unit(&self, unit_slot: u64) -> usize {
        self.assignments
            .iter()
            .find(|(slot, _)| *slot == unit_slot)
            .map(|(_, script)| *script)
            .unwrap_or(self.seed)
    }

    pub fn units(&self) -> Vec<u64> {
        self.assignments.iter().map(|(slot, _)| *slot).collect()
    }
}

/// Java's `AdaptableStratType` identity (unit type id + hit-point bucket).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AdaptableStratType {
    pub unit_type: i32,
    pub hp_level: i32,
}

/// Per-instance copy of `AdaptableStratType`'s static configuration.
#[derive(Clone, Debug, Default)]
pub struct AdaptableStratState {
    knob: i32,
    single_type: bool,
    attack_type: bool,
    number_types: Vec<usize>,
}

impl AdaptableStratState {
    pub fn classify(&self, unit: &Unit, gs: &GameState) -> AdaptableStratType {
        if self.single_type {
            AdaptableStratType {
                unit_type: -1,
                hp_level: -1,
            }
        } else if self.attack_type {
            let name = gs
                .utt()
                .get_unit_type(unit.type_id)
                .map(|t| t.name.as_str())
                .unwrap_or("");
            let unit_type = if name == "Ranged" {
                0
            } else if name == "Heavy" || name == "Worker" || name == "Light" {
                1
            } else {
                2
            };
            AdaptableStratType {
                unit_type,
                hp_level: -1,
            }
        } else {
            let hp_level = if self.knob > 0 {
                let max_hp = gs
                    .utt()
                    .get_unit_type(unit.type_id)
                    .map(|t| t.hp)
                    .unwrap_or(1);
                let divisor = max_hp / self.knob;
                if divisor == 0 {
                    // Java throws ArithmeticException here (e.g. a Worker has
                    // max HP 1 and knob 3). Keep the game alive.
                    -1
                } else {
                    unit.hitpoints / divisor
                }
            } else {
                -1
            };
            AdaptableStratType {
                unit_type: unit.type_id as i32,
                hp_level,
            }
        }
    }

    pub fn increase(&mut self, time_playout: f64, time_limit: i32, portfolio_size: usize) {
        let Some(last) = self.number_types.last().copied() else {
            return;
        };
        if (last as f64) * time_playout * (portfolio_size as f64) < time_limit as f64 {
            self.number_types.pop();
            if self.single_type {
                self.single_type = false;
            } else if self.attack_type {
                self.attack_type = false;
            } else if self.knob < 3 {
                self.knob += 1;
            }
        }
    }

    pub fn decrease(&mut self, number_types: usize) {
        if !self.single_type {
            self.number_types.push(number_types);
        }
        if self.knob > 0 {
            self.knob -= 1;
        } else if !self.attack_type {
            self.attack_type = true;
        } else {
            self.single_type = true;
        }
    }
}

fn default_evaluation() -> Arc<dyn EvaluationFunction> {
    Arc::new(SimpleSqrtEvaluationFunction::number3())
}

/// `ai.asymmetric.SSS.EditedSSSmRTS`.
pub struct EditedSSSmRTS {
    lookahead: i32,
    i: i32,
    r: i32,
    evaluation: Arc<dyn EvaluationFunction>,
    pub scripts: Vec<Box<dyn AI>>,
    utt: UnitTypeTable,
    #[allow(dead_code)]
    pf: AStarPathFinder,
    start_time: Instant,
    time_budget: i32,
    iterations_budget: i32,
    gs_to_start_from: Option<GameState>,
    player_for_this_computation: i32,
    default_script: Option<usize>,
    rand_ai: Rc<RefCell<RandomBiasedAI>>,
    qtd_sum_playout: i32,
    tupla_in_scripts: String,
    cache: Vec<PlayerAction>,
    adaptable: AdaptableStratState,
    number_types: usize,
    time_playout: f64,
}

impl EditedSSSmRTS {
    pub fn new(
        utt: UnitTypeTable,
        scripts: Vec<Box<dyn AI>>,
        tupla: &str,
        qtd_playout: i32,
        lookahead: i32,
    ) -> Self {
        let seed = 0;
        Self {
            lookahead,
            i: 4,
            r: 4,
            evaluation: default_evaluation(),
            scripts,
            utt,
            pf: AStarPathFinder::default(),
            start_time: Instant::now(),
            time_budget: 100,
            iterations_budget: -1,
            gs_to_start_from: None,
            player_for_this_computation: 0,
            default_script: None,
            rand_ai: Rc::new(RefCell::new(RandomBiasedAI::new(seed))),
            qtd_sum_playout: qtd_playout,
            tupla_in_scripts: tupla.to_string(),
            cache: Vec::new(),
            adaptable: AdaptableStratState::default(),
            number_types: 0,
            time_playout: 0.0,
        }
    }

    pub fn with_seed(mut self, seed: i64) -> Self {
        self.rand_ai = Rc::new(RefCell::new(RandomBiasedAI::new(seed)));
        self
    }

    pub fn java_string(&self) -> String {
        format!(
            "EditedSSSmRTS_{}_{}_{}",
            self.tupla_in_scripts, self.qtd_sum_playout, self.lookahead
        )
    }

    fn elapsed_ms(&self) -> i64 {
        self.start_time.elapsed().as_millis() as i64
    }

    fn enemy_template(&self) -> Box<dyn AI> {
        match self.default_script {
            Some(idx) => self.scripts[idx].clone(),
            None => Box::new(POLightRush::new(self.utt.clone())),
        }
    }

    fn eval_ai(
        start_time: Instant,
        time_budget: i32,
        evaluation: &dyn EvaluationFunction,
        player: i32,
        gs: &GameState,
        lookahead: i32,
        ai1: &mut dyn AI,
        ai2: &mut dyn AI,
    ) -> Result<f32> {
        let mut gs2 = gs.clone();
        ai1.reset();
        ai2.reset();
        let time_limit = gs2.get_time() + lookahead;
        let mut gameover = false;
        while !gameover && gs2.get_time() < time_limit {
            let elapsed = start_time.elapsed().as_millis() as i64;
            if elapsed > time_budget as i64 {
                break;
            }
            if gs2.is_complete() {
                gameover = gs2.cycle()?;
            } else {
                let mut pa1 = ai1.get_action(player, &gs2)?;
                gs2.issue(&mut pa1);
                let mut pa2 = ai2.get_action(1 - player, &gs2)?;
                gs2.issue(&mut pa2);
            }
        }
        Ok(evaluation.evaluate(player, 1 - player, &gs2))
    }

    fn eval_unit_script(
        evaluation: &dyn EvaluationFunction,
        player: i32,
        gs: &GameState,
        lookahead: i32,
        data: &UnitScriptData,
        cache: &[PlayerAction],
        enemy: &mut dyn AI,
        random: &Rc<RefCell<RandomBiasedAI>>,
    ) -> Result<f32> {
        let mut gs2 = gs.clone();
        let mut first = Self::actions_u_script(player, data, &gs2, cache);
        gs2.issue(&mut first);
        enemy.reset();
        let mut enemy_action = enemy.get_action(1 - player, &gs2)?;
        gs2.issue(&mut enemy_action);
        let time_limit = gs2.get_time() + lookahead;
        let mut gameover = false;
        while !gameover && gs2.get_time() < time_limit {
            if gs2.is_complete() {
                gameover = gs2.cycle()?;
            } else {
                let mut pa1 = random.borrow_mut().get_action(player, &gs2)?;
                gs2.issue(&mut pa1);
                let mut pa2 = random.borrow_mut().get_action(1 - player, &gs2)?;
                gs2.issue(&mut pa2);
            }
        }
        Ok(evaluation.evaluate(player, 1 - player, &gs2))
    }

    fn actions_u_script(
        player: i32,
        data: &UnitScriptData,
        gs: &GameState,
        cache: &[PlayerAction],
    ) -> PlayerAction {
        let mut temp = PlayerAction::new();
        for unit in gs.get_units() {
            if unit.player != player {
                continue;
            }
            let script = data.get_ai_unit(unit.slot);
            if let Some(action) = cache.get(script).and_then(|pa| pa.get_action(unit)) {
                temp.add_unit_action(unit.clone(), action.clone());
            }
        }
        temp
    }

    fn get_cache(&mut self) -> Result<()> {
        let gs = self
            .gs_to_start_from
            .clone()
            .ok_or_else(|| crate::error::Error::invalid("EditedSSSmRTS: no game state"))?;
        self.cache = Vec::with_capacity(self.scripts.len());
        for script in &mut self.scripts {
            self.cache
                .push(script.get_action(self.player_for_this_computation, &gs)?);
        }
        Ok(())
    }

    fn get_seed_player(&mut self, player: i32) -> Result<Option<usize>> {
        let gs = self
            .gs_to_start_from
            .clone()
            .ok_or_else(|| crate::error::Error::invalid("EditedSSSmRTS: no game state"))?;
        let mut seed: Option<usize> = None;
        let mut best_eval = -9999.0f32;
        let enemy_template = self.enemy_template();
        for script_index in 0..self.scripts.len() {
            let mut enemy = enemy_template.clone();
            let score = Self::eval_ai(
                self.start_time,
                self.time_budget,
                self.evaluation.as_ref(),
                player,
                &gs,
                self.lookahead,
                self.scripts[script_index].as_mut(),
                enemy.as_mut(),
            )?;
            if score > best_eval {
                best_eval = score;
                seed = Some(script_index);
            }
            if self.elapsed_ms() > (self.time_budget as i64 - 5) {
                return Ok(seed);
            }
        }
        Ok(seed)
    }

    fn set_all_scripts(&mut self, data: &mut UnitScriptData, seed: usize, gs: &GameState) {
        data.reset();
        for unit in gs.get_units() {
            if unit.player == self.player_for_this_computation {
                data.set_unit_script(unit.slot, seed);
            }
        }
    }

    fn do_stratified_search(
        &mut self,
        data: &mut UnitScriptData,
        seed_enemy: usize,
        gs: &GameState,
    ) -> Result<(bool, usize, f64)> {
        let mut type_units: Vec<(AdaptableStratType, Vec<Unit>)> = Vec::new();
        let mut index: HashMap<AdaptableStratType, usize> = HashMap::new();
        for unit in gs.get_units() {
            if unit.player != self.player_for_this_computation {
                continue;
            }
            let key = self.adaptable.classify(unit, gs);
            let position = *index.entry(key).or_insert_with(|| {
                type_units.push((key, Vec::new()));
                type_units.len() - 1
            });
            type_units[position].1.push(unit.clone());
        }
        let number_types = type_units.len();
        self.number_types = number_types;

        let mut has_finished_iteration = false;
        let mut number_evals = 0usize;
        while self.elapsed_ms() < self.time_budget as i64 {
            let mut best_scripts = vec![0usize; number_types];
            let mut best_scores = vec![0.0f32; number_types];
            for type_index in 0..number_types {
                for script_index in 0..self.scripts.len() {
                    for unit in &type_units[type_index].1 {
                        data.set_unit_script(unit.slot, script_index);
                    }
                    let mut sum = 0.0f32;
                    for _ in 0..self.qtd_sum_playout {
                        let mut enemy = self.scripts[seed_enemy].clone();
                        sum += Self::eval_unit_script(
                            self.evaluation.as_ref(),
                            self.player_for_this_computation,
                            gs,
                            self.lookahead,
                            data,
                            &self.cache,
                            enemy.as_mut(),
                            &self.rand_ai,
                        )?;
                    }
                    let score = sum / self.qtd_sum_playout as f32;
                    number_evals += 1;
                    if script_index == 0 || score > best_scores[type_index] {
                        best_scripts[type_index] = script_index;
                        best_scores[type_index] = score;
                    }
                    if self.elapsed_ms() > self.time_budget as i64 {
                        let elapsed = self.elapsed_ms() as f64;
                        let time_playout = elapsed / number_evals.max(1) as f64;
                        self.time_playout = time_playout;
                        return Ok((has_finished_iteration, number_types, time_playout));
                    }
                }
                for unit in &type_units[type_index].1 {
                    data.set_unit_script(unit.slot, best_scripts[type_index]);
                }
                if self.elapsed_ms() > self.time_budget as i64 {
                    let elapsed = self.elapsed_ms() as f64;
                    let time_playout = elapsed / number_evals.max(1) as f64;
                    self.time_playout = time_playout;
                    return Ok((has_finished_iteration, number_types, time_playout));
                }
            }
            has_finished_iteration = true;
        }
        // Java divides two integral values here (the cast to double happens
        // after the division), unlike the early-return paths above.
        let elapsed = self.elapsed_ms();
        let time_playout = if number_evals == 0 {
            elapsed as f64
        } else {
            (elapsed / number_evals as i64) as f64
        };
        self.time_playout = time_playout;
        Ok((has_finished_iteration, number_types, time_playout))
    }

    fn get_final_action(&mut self, data: &UnitScriptData) -> Result<PlayerAction> {
        let gs = self
            .gs_to_start_from
            .clone()
            .ok_or_else(|| crate::error::Error::invalid("EditedSSSmRTS: no game state"))?;
        let mut actions: Vec<PlayerAction> = Vec::with_capacity(self.scripts.len());
        for script in &mut self.scripts {
            actions.push(script.get_action(self.player_for_this_computation, &gs)?);
        }
        let mut pa = PlayerAction::new();
        for slot in data.units() {
            let Some(unit) = gs.pgs().get_unit_by_slot(slot).cloned() else {
                continue;
            };
            let script = data.get_ai_unit(slot);
            if let Some(action) = actions.get(script).and_then(|pa| pa.get_action(&unit)) {
                pa.add_unit_action(unit.clone(), action.clone());
            }
        }
        Ok(pa)
    }
}

impl AI for EditedSSSmRTS {
    fn reset(&mut self) {}

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            self.start_new_computation(player, gs);
            self.get_best_action_so_far()
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            lookahead: self.lookahead,
            i: self.i,
            r: self.r,
            evaluation: Arc::clone(&self.evaluation),
            scripts: self.scripts.clone(),
            utt: self.utt.clone(),
            pf: AStarPathFinder::default(),
            start_time: Instant::now(),
            time_budget: self.time_budget,
            iterations_budget: self.iterations_budget,
            gs_to_start_from: None,
            player_for_this_computation: 0,
            default_script: None,
            rand_ai: Rc::new(RefCell::new(RandomBiasedAI::new(0))),
            qtd_sum_playout: self.qtd_sum_playout,
            tupla_in_scripts: self.tupla_in_scripts.clone(),
            cache: Vec::new(),
            adaptable: AdaptableStratState::default(),
            number_types: 0,
            time_playout: 0.0,
        })
    }

    fn name(&self) -> &'static str {
        "EditedSSSmRTS"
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
        ]
    }
}

impl EditedSSSmRTS {
    pub fn start_new_computation(&mut self, player: i32, gs: &GameState) {
        self.player_for_this_computation = player;
        self.gs_to_start_from = Some(gs.clone());
        self.start_time = Instant::now();
        self.cache = vec![PlayerAction::new(); self.scripts.len()];
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        self.get_cache()?;
        let seed_player = self.get_seed_player(self.player_for_this_computation)?;
        let seed_enemy = self.get_seed_player(1 - self.player_for_this_computation)?;
        let (Some(seed_player), Some(seed_enemy)) = (seed_player, seed_enemy) else {
            return Ok(PlayerAction::new());
        };
        self.default_script = Some(seed_player);
        let gs = self
            .gs_to_start_from
            .clone()
            .ok_or_else(|| crate::error::Error::invalid("EditedSSSmRTS: no game state"))?;
        let mut current = UnitScriptData::new(self.player_for_this_computation);
        current.set_seed_units(seed_player);
        self.set_all_scripts(&mut current, seed_player, &gs);

        let number_types = 0usize;
        let elapsed = self.elapsed_ms();
        if elapsed > self.time_budget as i64 {
            self.adaptable.decrease(number_types);
        }
        let (finished, types, playout) =
            self.do_stratified_search(&mut current, seed_enemy, &gs)?;
        let number_types = types;
        if finished {
            self.adaptable
                .increase(playout, self.time_budget, self.scripts.len());
        } else {
            self.adaptable.decrease(number_types);
        }
        self.get_final_action(&current)
    }
}

impl AIWithComputationBudget for EditedSSSmRTS {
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
        let cloned = Self {
            lookahead: self.lookahead,
            i: self.i,
            r: self.r,
            evaluation: Arc::clone(&self.evaluation),
            scripts: self.scripts.clone(),
            utt: self.utt.clone(),
            pf: AStarPathFinder::default(),
            start_time: Instant::now(),
            time_budget: self.time_budget,
            iterations_budget: self.iterations_budget,
            gs_to_start_from: None,
            player_for_this_computation: 0,
            default_script: None,
            rand_ai: Rc::new(RefCell::new(RandomBiasedAI::new(0))),
            qtd_sum_playout: self.qtd_sum_playout,
            tupla_in_scripts: self.tupla_in_scripts.clone(),
            cache: Vec::new(),
            adaptable: AdaptableStratState::default(),
            number_types: 0,
            time_playout: 0.0,
        };
        Box::new(cloned)
    }
}

/// `ai.asymmetric.PGS.EditedPGSmRTS`.
pub struct EditedPGSmRTS {
    lookahead: i32,
    i: i32,
    r: i32,
    evaluation: Arc<dyn EvaluationFunction>,
    pub scripts: Vec<Box<dyn AI>>,
    utt: UnitTypeTable,
    #[allow(dead_code)]
    pf: AStarPathFinder,
    start_time: Instant,
    time_budget: i32,
    iterations_budget: i32,
    gs_to_start_from: Option<GameState>,
    player_for_this_computation: i32,
    default_script: Option<usize>,
    qtd_sum_playout: i32,
    tupla_in_scripts: String,
    cache: Vec<PlayerAction>,
    rand_ai: Rc<RefCell<RandomBiasedAI>>,
}

impl EditedPGSmRTS {
    pub fn new(
        utt: UnitTypeTable,
        scripts: Vec<Box<dyn AI>>,
        tupla: &str,
        qtd_playout: i32,
        lookahead: i32,
    ) -> Self {
        Self {
            lookahead,
            i: 4,
            r: 4,
            evaluation: Arc::new(LanchesterEvaluationFunction),
            scripts,
            utt,
            pf: AStarPathFinder::default(),
            start_time: Instant::now(),
            time_budget: 100,
            iterations_budget: -1,
            gs_to_start_from: None,
            player_for_this_computation: 0,
            default_script: None,
            qtd_sum_playout: qtd_playout,
            tupla_in_scripts: tupla.to_string(),
            cache: Vec::new(),
            rand_ai: Rc::new(RefCell::new(RandomBiasedAI::new(0))),
        }
    }

    pub fn with_seed(mut self, seed: i64) -> Self {
        self.rand_ai = Rc::new(RefCell::new(RandomBiasedAI::new(seed)));
        self
    }

    pub fn java_string(&self) -> String {
        format!(
            "EditedPGSmRTS_{}_{}_{}",
            self.tupla_in_scripts, self.qtd_sum_playout, self.lookahead
        )
    }

    fn elapsed_ms(&self) -> i64 {
        self.start_time.elapsed().as_millis() as i64
    }

    fn enemy_template(&self) -> Box<dyn AI> {
        match self.default_script {
            Some(idx) => self.scripts[idx].clone(),
            None => Box::new(POLightRush::new(self.utt.clone())),
        }
    }

    fn eval_ai(
        start_time: Instant,
        time_budget: i32,
        evaluation: &dyn EvaluationFunction,
        player: i32,
        gs: &GameState,
        lookahead: i32,
        ai1: &mut dyn AI,
        ai2: &mut dyn AI,
    ) -> Result<f32> {
        let mut gs2 = gs.clone();
        ai1.reset();
        ai2.reset();
        let time_limit = gs2.get_time() + lookahead;
        let mut gameover = false;
        while !gameover && gs2.get_time() < time_limit {
            let elapsed = start_time.elapsed().as_millis() as i64;
            if elapsed > time_budget as i64 {
                break;
            }
            if gs2.is_complete() {
                gameover = gs2.cycle()?;
            } else {
                let mut pa1 = ai1.get_action(player, &gs2)?;
                gs2.issue(&mut pa1);
                let mut pa2 = ai2.get_action(1 - player, &gs2)?;
                gs2.issue(&mut pa2);
            }
        }
        Ok(evaluation.evaluate(player, 1 - player, &gs2))
    }

    fn actions_u_script(
        player: i32,
        data: &UnitScriptData,
        gs: &GameState,
        cache: &[PlayerAction],
    ) -> PlayerAction {
        let mut temp = PlayerAction::new();
        for unit in gs.get_units() {
            if unit.player != player {
                continue;
            }
            let script = data.get_ai_unit(unit.slot);
            if let Some(action) = cache.get(script).and_then(|pa| pa.get_action(unit)) {
                temp.add_unit_action(unit.clone(), action.clone());
            }
        }
        temp
    }

    fn eval_unit_script(
        evaluation: &dyn EvaluationFunction,
        player: i32,
        gs: &GameState,
        lookahead: i32,
        data: &UnitScriptData,
        cache: &[PlayerAction],
        enemy: &mut dyn AI,
        random: &Rc<RefCell<RandomBiasedAI>>,
    ) -> Result<f32> {
        let mut gs2 = gs.clone();
        let mut first = Self::actions_u_script(player, data, &gs2, cache);
        gs2.issue(&mut first);
        enemy.reset();
        let mut enemy_action = enemy.get_action(1 - player, &gs2)?;
        gs2.issue(&mut enemy_action);
        let time_limit = gs2.get_time() + lookahead;
        let mut gameover = false;
        while !gameover && gs2.get_time() < time_limit {
            if gs2.is_complete() {
                gameover = gs2.cycle()?;
            } else {
                let mut pa1 = random.borrow_mut().get_action(player, &gs2)?;
                gs2.issue(&mut pa1);
                let mut pa2 = random.borrow_mut().get_action(1 - player, &gs2)?;
                gs2.issue(&mut pa2);
            }
        }
        Ok(evaluation.evaluate(player, 1 - player, &gs2))
    }

    fn get_cache(&mut self) -> Result<()> {
        let gs = self
            .gs_to_start_from
            .clone()
            .ok_or_else(|| crate::error::Error::invalid("EditedPGSmRTS: no game state"))?;
        self.cache = Vec::with_capacity(self.scripts.len());
        for script in &mut self.scripts {
            self.cache
                .push(script.get_action(self.player_for_this_computation, &gs)?);
        }
        Ok(())
    }

    fn get_seed_player(&mut self, player: i32) -> Result<Option<usize>> {
        let gs = self
            .gs_to_start_from
            .clone()
            .ok_or_else(|| crate::error::Error::invalid("EditedPGSmRTS: no game state"))?;
        let mut seed: Option<usize> = None;
        let mut best_eval = -9999.0f32;
        let enemy_template = self.enemy_template();
        for script_index in 0..self.scripts.len() {
            let mut enemy = enemy_template.clone();
            let score = Self::eval_ai(
                self.start_time,
                self.time_budget,
                self.evaluation.as_ref(),
                player,
                &gs,
                self.lookahead,
                self.scripts[script_index].as_mut(),
                enemy.as_mut(),
            )?;
            if score > best_eval {
                best_eval = score;
                seed = Some(script_index);
            }
            if self.elapsed_ms() > (self.time_budget as i64 - 20) {
                return Ok(seed);
            }
        }
        Ok(seed)
    }

    fn set_all_scripts(&self, data: &mut UnitScriptData, seed: usize, gs: &GameState) {
        data.reset();
        for unit in gs.get_units() {
            if unit.player == self.player_for_this_computation {
                data.set_unit_script(unit.slot, seed);
            }
        }
    }

    fn do_portfolio_search(
        &mut self,
        mut current: UnitScriptData,
        seed_enemy: usize,
        gs: &GameState,
    ) -> Result<UnitScriptData> {
        let mut best_data = current.clone();
        let mut enemy = self.scripts[seed_enemy].clone();
        let mut best_score = Self::eval_unit_script(
            self.evaluation.as_ref(),
            self.player_for_this_computation,
            gs,
            self.lookahead,
            &best_data,
            &self.cache,
            enemy.as_mut(),
            &self.rand_ai,
        )?;
        let units: Vec<Unit> = gs
            .get_units()
            .iter()
            .filter(|unit| unit.player == self.player_for_this_computation)
            .cloned()
            .collect();
        while self.elapsed_ms() < self.time_budget as i64 - 8 {
            for unit in &units {
                if self.elapsed_ms() >= self.time_budget as i64 - 2 {
                    return Ok(current);
                }
                for script_index in 0..self.scripts.len() {
                    current.set_unit_script(unit.slot, script_index);
                    let mut sum = 0.0f32;
                    for _ in 0..self.qtd_sum_playout {
                        let mut enemy = self.scripts[seed_enemy].clone();
                        sum += Self::eval_unit_script(
                            self.evaluation.as_ref(),
                            self.player_for_this_computation,
                            gs,
                            self.lookahead,
                            &current,
                            &self.cache,
                            enemy.as_mut(),
                            &self.rand_ai,
                        )?;
                    }
                    let score = sum / self.qtd_sum_playout as f32;
                    if score > best_score {
                        best_data = current.clone();
                        best_score = score;
                    }
                    if self.elapsed_ms() > self.time_budget as i64 - 5 {
                        return Ok(best_data);
                    }
                }
                current = best_data.clone();
            }
        }
        Ok(current)
    }

    fn get_final_action(&mut self, data: &UnitScriptData) -> Result<PlayerAction> {
        let gs = self
            .gs_to_start_from
            .clone()
            .ok_or_else(|| crate::error::Error::invalid("EditedPGSmRTS: no game state"))?;
        let mut actions: Vec<PlayerAction> = Vec::with_capacity(self.scripts.len());
        for script in &mut self.scripts {
            actions.push(script.get_action(self.player_for_this_computation, &gs)?);
        }
        let mut pa = PlayerAction::new();
        for slot in data.units() {
            let Some(unit) = gs.pgs().get_unit_by_slot(slot).cloned() else {
                continue;
            };
            let script = data.get_ai_unit(slot);
            if let Some(action) = actions.get(script).and_then(|pa| pa.get_action(&unit)) {
                pa.add_unit_action(unit.clone(), action.clone());
            }
        }
        Ok(pa)
    }
}

impl AI for EditedPGSmRTS {
    fn reset(&mut self) {}

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            self.start_new_computation(player, gs);
            self.get_best_action_so_far()
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            lookahead: self.lookahead,
            i: self.i,
            r: self.r,
            evaluation: Arc::clone(&self.evaluation),
            scripts: self.scripts.clone(),
            utt: self.utt.clone(),
            pf: AStarPathFinder::default(),
            start_time: Instant::now(),
            time_budget: self.time_budget,
            iterations_budget: self.iterations_budget,
            gs_to_start_from: None,
            player_for_this_computation: 0,
            default_script: None,
            qtd_sum_playout: self.qtd_sum_playout,
            tupla_in_scripts: self.tupla_in_scripts.clone(),
            cache: Vec::new(),
            rand_ai: Rc::new(RefCell::new(RandomBiasedAI::new(0))),
        })
    }

    fn name(&self) -> &'static str {
        "EditedPGSmRTS"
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
                ParameterValue::Int(200),
            ),
            ParameterSpecification::new("I", ParameterType::Int, ParameterValue::Int(1)),
            ParameterSpecification::new("R", ParameterType::Int, ParameterValue::Int(1)),
        ]
    }
}

impl EditedPGSmRTS {
    pub fn start_new_computation(&mut self, player: i32, gs: &GameState) {
        self.player_for_this_computation = player;
        self.gs_to_start_from = Some(gs.clone());
        self.start_time = Instant::now();
        self.cache = vec![PlayerAction::new(); self.scripts.len()];
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        self.get_cache()?;
        let seed_player = self.get_seed_player(self.player_for_this_computation)?;
        let seed_enemy = self.get_seed_player(1 - self.player_for_this_computation)?;
        let (Some(seed_player), Some(seed_enemy)) = (seed_player, seed_enemy) else {
            return Ok(PlayerAction::new());
        };
        self.default_script = Some(seed_player);
        let gs = self
            .gs_to_start_from
            .clone()
            .ok_or_else(|| crate::error::Error::invalid("EditedPGSmRTS: no game state"))?;
        let mut current = UnitScriptData::new(self.player_for_this_computation);
        current.set_seed_units(seed_player);
        self.set_all_scripts(&mut current, seed_player, &gs);
        if self.elapsed_ms() < self.time_budget as i64 {
            current = self.do_portfolio_search(current, seed_enemy, &gs)?;
        }
        self.get_final_action(&current)
    }
}

impl AIWithComputationBudget for EditedPGSmRTS {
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
        let cloned = Self {
            lookahead: self.lookahead,
            i: self.i,
            r: self.r,
            evaluation: Arc::clone(&self.evaluation),
            scripts: self.scripts.clone(),
            utt: self.utt.clone(),
            pf: AStarPathFinder::default(),
            start_time: Instant::now(),
            time_budget: self.time_budget,
            iterations_budget: self.iterations_budget,
            gs_to_start_from: None,
            player_for_this_computation: 0,
            default_script: None,
            rand_ai: Rc::new(RefCell::new(RandomBiasedAI::new(0))),
            qtd_sum_playout: self.qtd_sum_playout,
            tupla_in_scripts: self.tupla_in_scripts.clone(),
            cache: Vec::new(),
        };
        Box::new(cloned)
    }
}
