//! `ai.CMAB.GuidedA3NW` and the competition entry
//! `ai.competition.GRojoA3N.GuidedRojoA3N`.
//!
//! `GuidedA3NW` is the A3N/CMAB search controller. `GuidedRojoA3N` is a thin
//! `AbstractionLayerAI` wrapper whose `getAction` simply delegates to a
//! `GuidedA3NW` constructed with the competition defaults:
//! time budget 100 ms, lookahead 100, max depth 2, epsilons 0.3/0.0/0.4,
//! discount 1.0, `RandomBiasedAI` playouts, `SimpleSqrtEvaluationFunction3`,
//! and a script portfolio containing one `Rojo`.
//!
//! Quirks preserved:
//! - `GuidedRojoA3N.reset` only clears `started`; it does not reset the base
//!   search, so a reset during a game leaves the previous tree/statistics.
//! - `GuidedRojoA3N(int,int)` does not initialize `utt` or `baseAI`; using it
//!   for a game is a Java NPE. The Rust port returns an error instead.
//! - `GuidedA3NW.reset` recreates the script list with a fresh `Rojo`.
//! - `GuidedA3NW.clone` calls the constructor that does not receive the UTT,
//!   behaviour, or scripts, so the Java clone is unusable for a real search.
//!   This is reproduced.
//! - `PlayoutLookahead` in `GuidedRojoA3N.getParameters` reads
//!   `ITERATIONS_BUDGET` (200), not the lookahead (100).
//! - Search interruptions (`moveGameStateNextDecision`) start a new tree on
//!   the first idle frame and then keep searching the same tree on later idle
//!   frames even though the game state advanced.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use crate::ai::bots::grojoa3n::node::{propagate_evaluation, select_leaf, GuidedA3NWithinMCTSNode};
use crate::ai::bots::grojoa3n::rojo::Rojo;
use crate::ai::core::{
    AIWithComputationBudget, InterruptibleAI, ParameterSpecification, ParameterType, ParameterValue,
};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::{default_evaluation, discount, simulate_lookahead};
use crate::ai::{RandomBiasedAI, AI};
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::UnitTypeTable;
use crate::PlayerAction;

use super::fixes::GrojoFixes;
use super::generator::SharedScripts;

fn make_scripts(utt: &UnitTypeTable, seed: i64, fixes: GrojoFixes) -> SharedScripts {
    Rc::new(RefCell::new(vec![
        Box::new(Rojo::with_seed_and_fixes(utt, seed, fixes)) as Box<dyn AI>
    ]))
}

pub struct GuidedA3NW {
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub max_simulation_time: i32,
    pub max_tree_depth: i32,

    pub evaluation: Arc<dyn EvaluationFunction>,
    pub playout_policy: Box<dyn AI>,
    pub rng: JavaRandom,
    pub seed: i64,

    pub gs_to_start_from: Option<GameState>,
    pub tree: Option<Vec<GuidedA3NWithinMCTSNode>>,
    pub current_iteration: i32,
    pub player: i32,

    pub epsilon_0: f32,
    pub epsilon_l: f32,
    pub epsilon_g: f32,
    pub initial_epsilon_0: f32,
    pub initial_epsilon_l: f32,
    pub initial_epsilon_g: f32,
    pub discount_0: f32,
    pub discount_l: f32,
    pub discount_g: f32,

    pub global_strategy: i32,
    pub force_exploration_of_non_sampled_actions: bool,
    pub max_actions_so_far: i64,

    pub total_runs: i64,
    pub total_cycles_executed: i64,
    pub total_actions_issued: i64,
    pub total_time: i64,

    pub utt: UnitTypeTable,
    pub class_generator_move: String,
    pub behavior: String,
    pub quantity_units: i32,
    pub name: String,
    pub scripts: SharedScripts,
    pub reset_search: bool,
    pub fixes: GrojoFixes,
}

impl GuidedA3NW {
    /// Faithful parameter constructor (13 arguments in Java).
    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        discount_l: f32,
        e_g: f32,
        discount_g: f32,
        e_0: f32,
        discount_0: f32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        fensa: bool,
        seed: i64,
    ) -> Self {
        Self {
            time_budget_ms: available_time,
            iterations: max_playouts,
            max_simulation_time: lookahead,
            max_tree_depth: max_depth,
            evaluation,
            playout_policy: policy,
            rng: JavaRandom::new(seed),
            seed,
            gs_to_start_from: None,
            tree: None,
            current_iteration: 0,
            player: 0,
            epsilon_0: e_0,
            epsilon_l: e_l,
            epsilon_g: e_g,
            initial_epsilon_0: e_0,
            initial_epsilon_l: e_l,
            initial_epsilon_g: e_g,
            discount_0,
            discount_l,
            discount_g,
            global_strategy: GuidedA3NWithinMCTSNode::E_GREEDY,
            force_exploration_of_non_sampled_actions: fensa,
            max_actions_so_far: 0,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_time: 0,
            utt: UnitTypeTable::empty(),
            class_generator_move: String::new(),
            behavior: String::new(),
            quantity_units: 0,
            name: String::new(),
            scripts: Rc::new(RefCell::new(Vec::new())),
            reset_search: true,
            fixes: GrojoFixes::NONE,
        }
    }

    /// `GuidedA3NW(UnitTypeTable)`: competition defaults plus one Rojo script.
    pub fn with_utt(utt: &UnitTypeTable) -> Self {
        Self::with_utt_seed(utt, 0)
    }

    pub fn with_utt_seed(utt: &UnitTypeTable, seed: i64) -> Self {
        Self::with_utt_seed_and_fixes(utt, seed, GrojoFixes::NONE)
    }

    pub fn with_utt_seed_and_fixes(
        utt: &UnitTypeTable,
        seed: i64,
        fixes: GrojoFixes,
    ) -> Self {
        let mut ai = Self::with_parameters(
            100,
            -1,
            100,
            2,
            0.3,
            1.0,
            0.0,
            1.0,
            0.4,
            1.0,
            Box::new(RandomBiasedAI::new(seed)),
            default_evaluation(),
            false,
            seed,
        );
        ai.utt = utt.clone();
        ai.class_generator_move = "CmabPlayerActionGenerator".to_string();
        ai.behavior = "ManagerClosestEnemy".to_string();
        ai.quantity_units = 1;
        ai.name = "GA3N-Rojo".to_string();
        ai.fixes = fixes;
        ai.scripts = make_scripts(utt, seed, fixes);
        ai
    }

    pub fn fixes(&self) -> GrojoFixes {
        self.fixes
    }

    pub fn display_name(&self) -> &str {
        &self.name
    }

    pub fn reset_search(&mut self) {
        self.tree = None;
        self.gs_to_start_from = None;
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.player = player;
        self.current_iteration = 0;
        let bound = self.evaluation.upper_bound(&gs) as f64;
        let root = GuidedA3NWithinMCTSNode::new(
            player,
            1 - player,
            gs,
            None,
            0,
            bound,
            self.current_iteration,
            self.force_exploration_of_non_sampled_actions,
            self.utt.clone(),
            self.behavior.clone(),
            self.quantity_units,
            self.scripts.clone(),
        )?;
        self.max_actions_so_far = match &root.move_generator {
            Some(generator) => generator.get_size().max(self.max_actions_so_far),
            None => 0,
        };
        self.current_iteration = 1;
        // The Java node constructor stores the provided object and advances it
        // in place. Since `getAction` only starts a search when the player can
        // already act, no advancement normally happens; storing the root's
        // state keeps the same aliasing semantics if it ever does.
        self.gs_to_start_from = Some(root.base.gs.clone());
        self.tree = Some(vec![root]);
        self.epsilon_l = self.initial_epsilon_l;
        self.epsilon_g = self.initial_epsilon_g;
        self.epsilon_0 = self.initial_epsilon_0;
        Ok(())
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        let start = Instant::now();
        let mut end = start;
        let mut count = 0i64;
        while self.iteration(self.player)? {
            end = Instant::now();
            let time_left =
                self.time_budget_ms < 0 || (end - start).as_millis() < self.time_budget_ms as u128;
            if time_left
                && (self.iterations < 0 || {
                    count += 1;
                    count < self.iterations as i64
                })
            {
                continue;
            }
            break;
        }
        self.total_time += (end - start).as_millis() as i64;
        self.total_cycles_executed += 1;
        Ok(())
    }

    pub fn iteration(&mut self, player: i32) -> Result<bool> {
        let creation_id = self.current_iteration;
        self.current_iteration += 1;
        let Some(nodes) = self.tree.as_mut() else {
            return Ok(false);
        };
        let leaf = select_leaf(
            nodes,
            0,
            player,
            1 - player,
            self.epsilon_l,
            self.epsilon_g,
            self.epsilon_0,
            self.global_strategy,
            self.max_tree_depth,
            creation_id,
            &mut self.rng,
        )?;
        let mut gs2 = nodes[leaf].base.gs.clone();
        simulate_lookahead(
            &mut gs2,
            self.max_simulation_time,
            self.playout_policy.as_mut(),
        );
        let start_time = self
            .gs_to_start_from
            .as_ref()
            .expect("search started")
            .get_time();
        let time = gs2.get_time() - start_time;
        let evaluation = discount(
            self.evaluation.evaluate(player, 1 - player, &gs2) as f64,
            time,
        );
        propagate_evaluation(nodes, leaf, evaluation);
        self.epsilon_0 *= self.discount_0;
        self.epsilon_l *= self.discount_l;
        self.epsilon_g *= self.discount_g;
        self.total_runs += 1;
        Ok(true)
    }

    pub fn get_most_visited_action_idx(&mut self) -> i32 {
        self.total_actions_issued += 1;
        let Some(nodes) = &self.tree else {
            return -1;
        };
        let Some(children) = &nodes[0].base.children else {
            return -1;
        };
        let mut best: Option<usize> = None;
        let mut best_idx = -1i32;
        for (index, child_index) in children.iter().enumerate() {
            let child = &nodes[*child_index];
            if best.is_none() || child.base.visit_count > nodes[best.unwrap()].base.visit_count {
                best = Some(*child_index);
                best_idx = index as i32;
            }
        }
        best_idx
    }

    pub fn get_highest_evaluation_action_idx(&mut self) -> i32 {
        self.total_actions_issued += 1;
        let Some(nodes) = &self.tree else {
            return -1;
        };
        let Some(children) = &nodes[0].base.children else {
            return -1;
        };
        let mut best: Option<usize> = None;
        let mut best_idx = -1i32;
        for (index, child_index) in children.iter().enumerate() {
            let child = &nodes[*child_index];
            let replace = match best {
                None => true,
                Some(best_index) => {
                    child.base.average_evaluation() > nodes[best_index].base.average_evaluation()
                }
            };
            if replace {
                best = Some(*child_index);
                best_idx = index as i32;
            }
        }
        best_idx
    }

    pub fn action_for_idx(&self, index: i32) -> PlayerAction {
        if index < 0 {
            return PlayerAction::new();
        }
        self.tree
            .as_ref()
            .and_then(|nodes| nodes[0].base.actions.as_ref())
            .and_then(|actions| actions.get(index as usize))
            .cloned()
            .unwrap_or_default()
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        let index = self.get_most_visited_action_idx();
        if index == -1 {
            return Ok(PlayerAction::new());
        }
        Ok(self.action_for_idx(index))
    }

    pub fn get_tree(&self) -> Option<&[GuidedA3NWithinMCTSNode]> {
        self.tree.as_deref()
    }

    pub fn get_game_state_to_start_from(&self) -> Option<&GameState> {
        self.gs_to_start_from.as_ref()
    }

    pub fn simulate(&mut self, gs: &mut GameState, time: i32) {
        crate::ai::mcts::simulate(gs, time, self.playout_policy.as_mut());
    }

    fn move_game_state_next_decision(&mut self, player: i32, gs: &GameState) -> Result<bool> {
        let time_next_action = gs.get_next_change_time();
        let mut gs2 = gs.clone();
        let mut gameover = false;
        while !gameover && gs2.get_time() < time_next_action {
            gameover = gs2.cycle()?;
        }
        if gs2.can_execute_any_action(player) {
            let stale_tree = self
                .gs_to_start_from
                .as_ref()
                .map_or(true, |start| start.get_time() != gs2.get_time());
            if self.fixes.search_interruption_new_tree {
                // The idle-frame simulation advanced to a new decision. Reusing
                // the old root would search a tree attached to an older state.
                if self.reset_search || stale_tree {
                    self.start_new_computation(player, gs2)?;
                }
            } else if self.reset_search {
                self.start_new_computation(player, gs2)?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    pub(crate) fn clone_internal(&self) -> Self {
        if self.fixes.clone_usable {
            let mut cloned = Self::with_parameters(
                self.time_budget_ms,
                self.iterations,
                self.max_simulation_time,
                self.max_tree_depth,
                self.epsilon_l,
                self.discount_l,
                self.epsilon_g,
                self.discount_g,
                self.epsilon_0,
                self.discount_0,
                self.playout_policy.clone_box(),
                Arc::clone(&self.evaluation),
                self.force_exploration_of_non_sampled_actions,
                self.seed,
            );
            cloned.utt = self.utt.clone();
            cloned.class_generator_move = self.class_generator_move.clone();
            cloned.behavior = self.behavior.clone();
            cloned.quantity_units = self.quantity_units;
            cloned.name = self.name.clone();
            cloned.global_strategy = self.global_strategy;
            cloned.initial_epsilon_l = self.epsilon_l;
            cloned.initial_epsilon_g = self.epsilon_g;
            cloned.initial_epsilon_0 = self.epsilon_0;
            cloned.fixes = self.fixes;
            let scripts: Vec<Box<dyn AI>> = self
                .scripts
                .borrow()
                .iter()
                .map(|script| script.clone_box())
                .collect();
            cloned.scripts = Rc::new(RefCell::new(scripts));
            return cloned;
        }
        // Java's `clone()` constructor does not receive `utt`, `behavior`,
        // `scripts` or `name`, so the clone is not usable for a real search.
        let mut cloned = Self::with_parameters(
            self.time_budget_ms,
            self.iterations,
            self.max_simulation_time,
            self.max_tree_depth,
            self.epsilon_l,
            self.discount_l,
            self.epsilon_g,
            self.discount_g,
            self.epsilon_0,
            self.discount_0,
            self.playout_policy.clone_box(),
            Arc::clone(&self.evaluation),
            self.force_exploration_of_non_sampled_actions,
            self.seed,
        );
        cloned.initial_epsilon_l = self.epsilon_l;
        cloned.initial_epsilon_g = self.epsilon_g;
        cloned.initial_epsilon_0 = self.epsilon_0;
        cloned
    }
}

impl AI for GuidedA3NW {
    fn reset(&mut self) {
        self.tree = None;
        self.gs_to_start_from = None;
        self.total_runs = 0;
        self.total_cycles_executed = 0;
        self.total_actions_issued = 0;
        self.total_time = 0;
        self.current_iteration = 0;
        self.reset_search = true;
        if self.fixes.reset_preserves_scripts {
            self.scripts = make_scripts(&self.utt, self.seed, self.fixes);
        } else {
            self.scripts = make_scripts(&self.utt, self.seed, GrojoFixes::NONE);
        }
        // Java keeps the same `Random` object across reset; reseeding keeps the
        // Rust controller reproducible, which every other port does as well.
        self.rng = JavaRandom::new(self.seed);
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            let stale_tree = self.fixes.search_interruption_new_tree
                && self
                    .gs_to_start_from
                    .as_ref()
                    .is_some_and(|start| start.get_time() != gs.get_time());
            if self.reset_search || stale_tree {
                self.start_new_computation(player, gs.clone())?;
            }
            self.compute_during_one_game_frame()?;
            self.reset_search = true;
            return self.get_best_action_so_far();
        }
        if self.move_game_state_next_decision(player, gs)? {
            self.compute_during_one_game_frame()?;
            self.reset_search = false;
        }
        Ok(PlayerAction::new())
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_internal())
    }

    fn name(&self) -> &'static str {
        "GuidedA3NW"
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
            ParameterSpecification::new(
                "MaxTreeDepth",
                ParameterType::Int,
                ParameterValue::Int(10),
            ),
            ParameterSpecification::new("E_l", ParameterType::Float, ParameterValue::Float(0.3)),
            ParameterSpecification::new(
                "Discount_l",
                ParameterType::Float,
                ParameterValue::Float(1.0),
            ),
            ParameterSpecification::new("E_g", ParameterType::Float, ParameterValue::Float(0.0)),
            ParameterSpecification::new(
                "Discount_g",
                ParameterType::Float,
                ParameterValue::Float(1.0),
            ),
            ParameterSpecification::new("E_0", ParameterType::Float, ParameterValue::Float(0.4)),
            ParameterSpecification::new(
                "Discount_0",
                ParameterType::Float,
                ParameterValue::Float(1.0),
            ),
            ParameterSpecification::new(
                "DefaultPolicy",
                ParameterType::Custom("AI"),
                ParameterValue::String(self.playout_policy.name().to_string()),
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::Custom("EvaluationFunction"),
                ParameterValue::String(self.evaluation.name().to_string()),
            ),
            ParameterSpecification::new(
                "ForceExplorationOfNonSampledActions",
                ParameterType::Boolean,
                ParameterValue::Bool(true),
            ),
        ]
    }

    fn statistics_string(&self) -> Option<String> {
        Some(format!(
            "Total runs: {}, runs per action: {}, runs per cycle: {}, average time per cycle: {}, max branching factor: {}",
            self.total_runs,
            self.total_runs as f64 / self.total_actions_issued as f64,
            self.total_runs as f64 / self.total_cycles_executed as f64,
            self.total_time as f64 / self.total_cycles_executed as f64,
            self.max_actions_so_far
        ))
    }
}

impl AIWithComputationBudget for GuidedA3NW {
    fn time_budget(&self) -> i32 {
        self.time_budget_ms
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget_ms = milliseconds;
    }

    fn iterations_budget(&self) -> i32 {
        self.iterations
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations = iterations;
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_internal())
    }
}

impl InterruptibleAI for GuidedA3NW {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        GuidedA3NW::start_new_computation(self, player, gs)
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        GuidedA3NW::compute_during_one_game_frame(self)
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        GuidedA3NW::get_best_action_so_far(self)
    }

    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}

/// `ai.competition.GRojoA3N.GuidedRojoA3N`: the competition entry.
pub struct GuidedRojoA3N {
    pub gs_to_start_from: Option<GameState>,
    pub player_for_this_computation: i32,
    pub start_time: i64,
    pub started: bool,
    pub base_ai: Option<GuidedA3NW>,
    pub utt: UnitTypeTable,
    pub time_budget: i32,
    pub iterations_budget: i32,
    pub seed: i64,
    pub fixes: GrojoFixes,
}

impl GuidedRojoA3N {
    pub fn new(utt: &UnitTypeTable) -> Self {
        Self::with_seed(utt, 0)
    }

    pub fn with_seed(utt: &UnitTypeTable, seed: i64) -> Self {
        Self::with_seed_and_fixes(utt, seed, GrojoFixes::NONE)
    }

    pub fn with_seed_and_fixes(utt: &UnitTypeTable, seed: i64, fixes: GrojoFixes) -> Self {
        Self {
            gs_to_start_from: None,
            player_for_this_computation: 0,
            start_time: 0,
            started: false,
            base_ai: Some(GuidedA3NW::with_utt_seed_and_fixes(utt, seed, fixes)),
            utt: utt.clone(),
            time_budget: 100,
            iterations_budget: 200,
            seed,
            fixes,
        }
    }

    /// `GuidedRojoA3N(int,int)`: Java leaves `utt` and `baseAI` null.
    pub fn with_budget(time: i32, max_playouts: i32) -> Self {
        Self {
            gs_to_start_from: None,
            player_for_this_computation: 0,
            start_time: 0,
            started: false,
            base_ai: None,
            utt: UnitTypeTable::empty(),
            time_budget: time,
            iterations_budget: max_playouts,
            seed: 0,
            fixes: GrojoFixes::NONE,
        }
    }

    pub fn fixes(&self) -> GrojoFixes {
        self.fixes
    }

    pub fn base_ai(&self) -> Option<&GuidedA3NW> {
        self.base_ai.as_ref()
    }

    pub fn base_ai_mut(&mut self) -> Option<&mut GuidedA3NW> {
        self.base_ai.as_mut()
    }
}

impl AI for GuidedRojoA3N {
    fn reset(&mut self) {
        self.started = false;
        if self.fixes.wrapper_reset_search {
            if let Some(base) = self.base_ai.as_mut() {
                base.reset();
            }
        }
        // Faithful Java only clears this flag; the base search and script are
        // untouched.
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let Some(base) = self.base_ai.as_mut() else {
            return Err(Error::Invalid(
                "GuidedRojoA3N: this constructor leaves baseAI null in Java".to_string(),
            ));
        };
        base.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        if self.fixes.clone_usable {
            let mut cloned = GuidedRojoA3N::with_seed_and_fixes(&self.utt, self.seed, self.fixes);
            cloned.time_budget = self.time_budget;
            cloned.iterations_budget = self.iterations_budget;
            if let (Some(target), Some(source)) = (cloned.base_ai.as_mut(), self.base_ai.as_ref())
            {
                *target = source.clone_internal();
            }
            return Box::new(cloned);
        }
        Box::new(GuidedRojoA3N::with_seed(&self.utt, self.seed))
    }

    fn name(&self) -> &'static str {
        "GuidedRojoA3N"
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
                if self.fixes.wrapper_playout_lookahead {
                    ParameterValue::Int(
                        self.base_ai
                            .as_ref()
                            .map(|base| base.max_simulation_time)
                            .unwrap_or(100) as i64,
                    )
                } else {
                    // Java reads ITERATIONS_BUDGET here, not the lookahead.
                    ParameterValue::Int(self.iterations_budget as i64)
                },
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::Custom("EvaluationFunction"),
                ParameterValue::String("SimpleSqrtEvaluationFunction3".to_string()),
            ),
            ParameterSpecification::new(
                "PathFinding",
                ParameterType::Custom("PathFinding"),
                ParameterValue::String("AStar".to_string()),
            ),
        ]
    }
}

impl GuidedRojoA3N {
    pub fn set_time_budget(&mut self, milliseconds: i32) {
        if let Some(base) = self.base_ai.as_mut() {
            base.set_time_budget(milliseconds);
        }
    }

    pub fn set_iterations_budget(&mut self, iterations: i32) {
        if let Some(base) = self.base_ai.as_mut() {
            base.set_iterations_budget(iterations);
        }
    }

    pub fn set_playout_lookahead(&mut self, lookahead: i32) {
        if let Some(base) = self.base_ai.as_mut() {
            base.max_simulation_time = lookahead;
        }
    }

    pub fn set_max_tree_depth(&mut self, depth: i32) {
        if let Some(base) = self.base_ai.as_mut() {
            base.max_tree_depth = depth;
        }
    }

    pub fn statistics_string(&self) -> Option<String> {
        self.base_ai
            .as_ref()
            .and_then(|base| base.statistics_string())
    }
}
