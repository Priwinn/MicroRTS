//! `ai.mcts.mlps.MLPSMCTS`.

use std::sync::Arc;
use std::time::Instant;

use crate::ai::core::{
    AIWithComputationBudget, InterruptibleAI, ParameterSpecification, ParameterType, ParameterValue,
};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::mlps::node::{propagate_evaluation, select_leaf_with_fixes, MLPSNode};
use crate::ai::mcts::{default_evaluation, discount, simulate_lookahead, tree_capacity, MctsFixes};
use crate::ai::{RandomBiasedAI, AI};
use crate::error::Result;
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::PlayerAction;

/// Java's `ai.mcts.mlps.MLPSMCTS`.
pub struct MLPSMCTS {
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub max_simulation_time: i32,
    pub max_tree_depth: i32,
    pub c: f64,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub playout_policy: Box<dyn AI>,
    pub rng: JavaRandom,
    pub seed: i64,
    pub gs_to_start_from: Option<GameState>,
    pub tree: Option<Vec<MLPSNode>>,
    pub current_iteration: i32,
    pub player_for_this_computation: i32,
    pub max_actions_so_far: i64,
    pub total_runs: i64,
    pub total_cycles_executed: i64,
    pub total_actions_issued: i64,
    pub total_time: i64,
    pub fixes: MctsFixes,
}

impl MLPSMCTS {
    pub fn new(iterations: i32) -> Self {
        Self::with_parameters(
            -1,
            iterations,
            100,
            10,
            0.05,
            Box::new(RandomBiasedAI::new(0)),
            default_evaluation(),
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        c: f64,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        seed: i64,
    ) -> Self {
        Self {
            time_budget_ms: available_time,
            iterations: max_playouts,
            max_simulation_time: lookahead,
            max_tree_depth: max_depth,
            c,
            evaluation,
            playout_policy: policy,
            rng: JavaRandom::new(seed),
            seed,
            gs_to_start_from: None,
            tree: None,
            current_iteration: 0,
            player_for_this_computation: 0,
            max_actions_so_far: 0,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_time: 0,
            fixes: MctsFixes::FAITHFUL,
        }
    }

    /// Enables the requested corrections on an existing controller.
    pub fn with_fixes(mut self, fixes: MctsFixes) -> Self {
        self.fixes = fixes;
        self
    }

    pub fn java_default_with_seed(seed: i64) -> Self {
        Self::with_parameters(
            100,
            -1,
            100,
            10,
            0.05,
            Box::new(RandomBiasedAI::new(seed)),
            default_evaluation(),
            seed,
        )
    }

    pub fn reset_search(&mut self) {
        self.tree = None;
        self.gs_to_start_from = None;
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.player_for_this_computation = player;
        self.current_iteration = 0;
        let bound = self.evaluation.upper_bound(&gs) as f64;
        let root = MLPSNode::new_with_fixes(
            player,
            1 - player,
            gs.clone(),
            None,
            0,
            bound,
            self.current_iteration,
            self.fixes,
        )?;
        self.current_iteration += 1;
        if let Some(generator) = &root.move_generator {
            self.max_actions_so_far = generator.get_size().max(self.max_actions_so_far);
        }
        self.tree = {
            let mut tree = Vec::with_capacity(tree_capacity(self.iterations));
            tree.push(root);
            Some(tree)
        };
        self.gs_to_start_from = Some(gs);
        Ok(())
    }

    pub fn iteration(&mut self) -> Result<bool> {
        let creation_id = self.current_iteration;
        self.current_iteration += 1;
        let Some(nodes) = self.tree.as_mut() else {
            return Ok(false);
        };
        let leaf = select_leaf_with_fixes(
            nodes,
            0,
            self.player_for_this_computation,
            1 - self.player_for_this_computation,
            self.c,
            self.max_tree_depth,
            creation_id,
            &mut self.rng,
            self.fixes,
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
            self.evaluation.evaluate(
                self.player_for_this_computation,
                1 - self.player_for_this_computation,
                &gs2,
            ) as f64,
            time,
        );
        // Java casts the double evaluation to float at the propagate call.
        propagate_evaluation(nodes, leaf, evaluation as f32);
        self.total_runs += 1;
        Ok(true)
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        let start = Instant::now();
        let mut end = start;
        let mut count = 0i64;
        loop {
            if !self.iteration()? {
                break;
            }
            count += 1;
            end = Instant::now();
            if self.time_budget_ms >= 0
                && (end - start).as_millis() as i64 >= self.time_budget_ms as i64
            {
                break;
            }
            if self.iterations >= 0 && count >= self.iterations as i64 {
                break;
            }
        }
        self.total_time += (end - start).as_millis() as i64;
        self.total_cycles_executed += 1;
        Ok(())
    }

    pub fn simulate(&mut self, gs: &mut GameState, time: i32) {
        crate::ai::mcts::simulate(gs, time, self.playout_policy.as_mut());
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
            let better = match best {
                None => true,
                Some(best_index) => {
                    let child_value = if self.fixes.zero_division {
                        child.base.average_evaluation_or_zero()
                    } else {
                        child.base.average_evaluation()
                    };
                    let best_value = if self.fixes.zero_division {
                        nodes[best_index].base.average_evaluation_or_zero()
                    } else {
                        nodes[best_index].base.average_evaluation()
                    };
                    child_value > best_value
                }
            };
            if better {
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

    pub fn get_tree(&self) -> Option<&[MLPSNode]> {
        self.tree.as_deref()
    }

    pub fn get_game_state_to_start_from(&self) -> Option<&GameState> {
        self.gs_to_start_from.as_ref()
    }

    fn clone_internal(&self) -> Self {
        Self {
            time_budget_ms: self.time_budget_ms,
            iterations: self.iterations,
            max_simulation_time: self.max_simulation_time,
            max_tree_depth: self.max_tree_depth,
            c: self.c,
            evaluation: Arc::clone(&self.evaluation),
            playout_policy: self.playout_policy.clone_box(),
            rng: self.rng.clone(),
            seed: self.seed,
            gs_to_start_from: None,
            tree: None,
            current_iteration: 0,
            player_for_this_computation: 0,
            max_actions_so_far: 0,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_time: 0,
            fixes: self.fixes,
        }
    }
}

impl AI for MLPSMCTS {
    fn reset(&mut self) {
        self.tree = None;
        self.gs_to_start_from = None;
        self.total_runs = 0;
        self.total_cycles_executed = 0;
        self.total_actions_issued = 0;
        self.total_time = 0;
        self.current_iteration = 0;
        self.rng = JavaRandom::new(self.seed);
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            self.start_new_computation(player, gs.clone())?;
            self.compute_during_one_game_frame()?;
            self.get_best_action_so_far()
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_internal())
    }

    fn name(&self) -> &'static str {
        if self.fixes.is_faithful() {
            "MLPSMCTS"
        } else {
            "MLPSMCTSFixed"
        }
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new(
                "TimeBudget",
                ParameterType::Int,
                ParameterValue::Int(self.time_budget_ms as i64),
            ),
            ParameterSpecification::new(
                "IterationsBudget",
                ParameterType::Int,
                ParameterValue::Int(self.iterations as i64),
            ),
            ParameterSpecification::new(
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(self.max_simulation_time as i64),
            ),
            ParameterSpecification::new(
                "MaxTreeDepth",
                ParameterType::Int,
                ParameterValue::Int(self.max_tree_depth as i64),
            ),
            ParameterSpecification::new("C", ParameterType::Double, ParameterValue::Float(self.c)),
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
        ]
    }

    fn statistics_string(&self) -> Option<String> {
        Some(format!(
            "Total runs: {}, runs per action: {}, runs per cycle: {}, averate time per cycle: {}, max branching factor: {}",
            self.total_runs,
            self.total_runs as f64 / self.total_actions_issued as f64,
            self.total_runs as f64 / self.total_cycles_executed as f64,
            self.total_time as f64 / self.total_cycles_executed as f64,
            self.max_actions_so_far
        ))
    }
}

impl AIWithComputationBudget for MLPSMCTS {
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

impl InterruptibleAI for MLPSMCTS {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        MLPSMCTS::start_new_computation(self, player, gs)
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        MLPSMCTS::compute_during_one_game_frame(self)
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        MLPSMCTS::get_best_action_so_far(self)
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}

/// Corrected [`MLPSMCTS`]: complete-sample selection and a deterministic
/// completion pass for the capped ten-attempt sampler.
pub struct MLPSMCTSFixed {
    pub inner: MLPSMCTS,
}

impl MLPSMCTSFixed {
    fn from_inner(inner: MLPSMCTS) -> Self {
        Self {
            inner: inner.with_fixes(MctsFixes::ALL),
        }
    }

    pub fn new(iterations: i32) -> Self {
        Self::from_inner(MLPSMCTS::new(iterations))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        c: f64,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        seed: i64,
    ) -> Self {
        Self::from_inner(MLPSMCTS::with_parameters(
            available_time,
            max_playouts,
            lookahead,
            max_depth,
            c,
            policy,
            evaluation,
            seed,
        ))
    }

    pub fn java_default_with_seed(seed: i64) -> Self {
        Self::from_inner(MLPSMCTS::java_default_with_seed(seed))
    }
}

impl std::ops::Deref for MLPSMCTSFixed {
    type Target = MLPSMCTS;
    fn deref(&self) -> &MLPSMCTS {
        &self.inner
    }
}

impl std::ops::DerefMut for MLPSMCTSFixed {
    fn deref_mut(&mut self) -> &mut MLPSMCTS {
        &mut self.inner
    }
}

impl AI for MLPSMCTSFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            inner: self.inner.clone_internal(),
        })
    }

    fn name(&self) -> &'static str {
        "MLPSMCTSFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }
}

impl AIWithComputationBudget for MLPSMCTSFixed {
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
            inner: self.inner.clone_internal(),
        })
    }
}

impl InterruptibleAI for MLPSMCTSFixed {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.inner.start_new_computation(player, gs)
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.inner.compute_during_one_game_frame()
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        self.inner.get_best_action_so_far()
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(Self {
            inner: self.inner.clone_internal(),
        })
    }
}
