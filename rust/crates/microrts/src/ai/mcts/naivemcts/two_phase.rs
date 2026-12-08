//! `ai.mcts.naivemcts.TwoPhaseNaiveMCTS` and
//! `ai.mcts.naivemcts.TwoPhaseNaiveMCTSPerNode`.
//!
//! Both use the shared [`NaiveMCTSNode`] layout (the Java per-node subclass only
//! overrides the leaf-selection methods). `Tree`-wide phase switching lives in
//! `TwoPhaseNaiveMCTS`; `TwoPhaseNaiveMCTSPerNode` switches per node from the
//! node's own `visit_count`.

use std::sync::Arc;
use std::time::Instant;

use crate::ai::core::{
    AIWithComputationBudget, InterruptibleAI, ParameterSpecification, ParameterType, ParameterValue,
};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::default_evaluation;
use crate::ai::mcts::naivemcts::naive::NaiveMCTS;
use crate::ai::mcts::naivemcts::node::{LeafSelection, NaiveMCTSNode};
use crate::ai::{RandomBiasedAI, AI};
use crate::error::Result;
use crate::state::GameState;
use crate::PlayerAction;

pub use crate::ai::mcts::naivemcts::node::TwoPhaseNaiveMCTSNode;

/// Java's `ai.mcts.naivemcts.TwoPhaseNaiveMCTS`.
pub struct TwoPhaseNaiveMCTS {
    pub inner: NaiveMCTS,
    pub phase1_epsilon_l: f32,
    pub phase1_epsilon_g: f32,
    pub phase1_epsilon_0: f32,
    pub phase2_epsilon_l: f32,
    pub phase2_epsilon_g: f32,
    pub phase2_epsilon_0: f32,
    pub phase1_ratio: f32,
    pub phase1_global_strategy: i32,
    pub phase2_global_strategy: i32,
    pub n_phase1_iterations_left: i32,
    pub n_phase1_milliseconds_left: i32,
}

impl TwoPhaseNaiveMCTS {
    pub fn new(iterations: i32) -> Self {
        Self::with_parameters(
            -1,
            iterations,
            100,
            10,
            0.3,
            0.0,
            1.0,
            0.3,
            0.0,
            0.0,
            0.5,
            Box::new(RandomBiasedAI::new(0)),
            default_evaluation(),
            true,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        el1: f32,
        eg1: f32,
        e01: f32,
        el2: f32,
        eg2: f32,
        e02: f32,
        p1_ratio: f32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        fensa: bool,
        seed: i64,
    ) -> Self {
        Self {
            inner: NaiveMCTS::with_parameters(
                available_time,
                max_playouts,
                lookahead,
                max_depth,
                el2,
                1.0,
                eg2,
                1.0,
                e02,
                1.0,
                policy,
                evaluation,
                fensa,
                seed,
            ),
            phase1_epsilon_l: el1,
            phase1_epsilon_g: eg1,
            phase1_epsilon_0: e01,
            phase2_epsilon_l: el2,
            phase2_epsilon_g: eg2,
            phase2_epsilon_0: e02,
            phase1_ratio: p1_ratio,
            phase1_global_strategy: NaiveMCTSNode::E_GREEDY,
            phase2_global_strategy: NaiveMCTSNode::E_GREEDY,
            n_phase1_iterations_left: -1,
            n_phase1_milliseconds_left: -1,
        }
    }

    pub fn java_default_with_seed(seed: i64) -> Self {
        Self::with_parameters(
            100,
            -1,
            100,
            10,
            0.3,
            0.0,
            1.0,
            0.3,
            0.0,
            0.0,
            0.5,
            Box::new(RandomBiasedAI::new(seed)),
            default_evaluation(),
            true,
            seed,
        )
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.inner.start_new_computation(player, gs)?;
        self.n_phase1_iterations_left = -1;
        self.n_phase1_milliseconds_left = -1;
        if self.inner.iterations > 0 {
            self.n_phase1_iterations_left =
                (self.phase1_ratio * self.inner.iterations as f32) as i32;
        }
        if self.inner.time_budget_ms > 0 {
            self.n_phase1_milliseconds_left =
                (self.phase1_ratio * self.inner.time_budget_ms as f32) as i32;
        }
        Ok(())
    }

    pub fn iteration(&mut self) -> Result<bool> {
        let selection = if self.n_phase1_iterations_left > 0 || self.n_phase1_milliseconds_left > 0
        {
            let selection = LeafSelection::Fixed {
                epsilon_l: self.phase1_epsilon_l,
                epsilon_g: self.phase1_epsilon_g,
                epsilon_0: self.phase1_epsilon_0,
                global_strategy: self.phase1_global_strategy,
            };
            self.n_phase1_iterations_left -= 1;
            selection
        } else {
            LeafSelection::Fixed {
                epsilon_l: self.phase2_epsilon_l,
                epsilon_g: self.phase2_epsilon_g,
                epsilon_0: self.phase2_epsilon_0,
                global_strategy: self.phase2_global_strategy,
            }
        };
        self.inner.iteration_with(selection)
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        let start = Instant::now();
        let mut end = start;
        let mut count = 0i64;
        let phase1_milliseconds_initial = self.n_phase1_milliseconds_left;
        loop {
            if self.n_phase1_milliseconds_left > 0 {
                self.n_phase1_milliseconds_left =
                    phase1_milliseconds_initial - (end - start).as_millis() as i32;
            }
            if !self.iteration()? {
                break;
            }
            count += 1;
            end = Instant::now();
            if self.inner.time_budget_ms >= 0
                && (end - start).as_millis() as i64 >= self.inner.time_budget_ms as i64
            {
                break;
            }
            if self.inner.iterations >= 0 && count >= self.inner.iterations as i64 {
                break;
            }
        }
        if self.n_phase1_milliseconds_left > 0 {
            self.n_phase1_milliseconds_left =
                phase1_milliseconds_initial - (end - start).as_millis() as i32;
        }
        self.inner.total_time += (end - start).as_millis() as i64;
        self.inner.total_cycles_executed += 1;
        Ok(())
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        let index = self.inner.get_most_visited_action_idx();
        if index == -1 {
            return Ok(PlayerAction::new());
        }
        Ok(self.inner.action_for_idx(index))
    }

    fn clone_internal(&self) -> Self {
        let mut inner = self.inner.clone_internal();
        // The Java clone constructor does not pass either global strategy.
        inner.global_strategy = NaiveMCTSNode::E_GREEDY;
        Self {
            inner,
            phase1_epsilon_l: self.phase1_epsilon_l,
            phase1_epsilon_g: self.phase1_epsilon_g,
            phase1_epsilon_0: self.phase1_epsilon_0,
            phase2_epsilon_l: self.phase2_epsilon_l,
            phase2_epsilon_g: self.phase2_epsilon_g,
            phase2_epsilon_0: self.phase2_epsilon_0,
            phase1_ratio: self.phase1_ratio,
            phase1_global_strategy: NaiveMCTSNode::E_GREEDY,
            phase2_global_strategy: NaiveMCTSNode::E_GREEDY,
            n_phase1_iterations_left: -1,
            n_phase1_milliseconds_left: -1,
        }
    }
}

impl AI for TwoPhaseNaiveMCTS {
    fn reset(&mut self) {
        self.inner.reset();
        self.n_phase1_iterations_left = -1;
        self.n_phase1_milliseconds_left = -1;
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
        "TwoPhaseNaiveMCTS"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        let mut parameters = self.inner.get_parameters_common();
        parameters.push(ParameterSpecification::new(
            "E1_l",
            ParameterType::Float,
            ParameterValue::Float(self.phase1_epsilon_l as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E1_g",
            ParameterType::Float,
            ParameterValue::Float(self.phase1_epsilon_g as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E1_0",
            ParameterType::Float,
            ParameterValue::Float(self.phase1_epsilon_0 as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E2_l",
            ParameterType::Float,
            ParameterValue::Float(self.phase2_epsilon_l as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E2_g",
            ParameterType::Float,
            ParameterValue::Float(self.phase2_epsilon_g as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E2_0",
            ParameterType::Float,
            ParameterValue::Float(self.phase2_epsilon_0 as f64),
        ));
        let mut ratio = ParameterSpecification::new(
            "Phase1_Ratio",
            ParameterType::Float,
            ParameterValue::Float(self.phase1_ratio as f64),
        );
        ratio.set_range(0.0, 1.0);
        parameters.push(ratio);
        parameters.push(ParameterSpecification::new(
            "DefaultPolicy",
            ParameterType::Custom("AI"),
            ParameterValue::String(self.inner.playout_policy.name().to_string()),
        ));
        parameters.push(ParameterSpecification::new(
            "EvaluationFunction",
            ParameterType::Custom("EvaluationFunction"),
            ParameterValue::String(self.inner.evaluation.name().to_string()),
        ));
        parameters.push(ParameterSpecification::new(
            "ForceExplorationOfNonSampledActions",
            ParameterType::Boolean,
            ParameterValue::Bool(self.inner.force_exploration_of_non_sampled_actions),
        ));
        parameters
    }

    fn statistics_string(&self) -> Option<String> {
        Some(self.inner.statistics_string_common())
    }
}

impl AIWithComputationBudget for TwoPhaseNaiveMCTS {
    fn time_budget(&self) -> i32 {
        self.inner.time_budget_ms
    }
    fn set_time_budget(&mut self, milliseconds: i32) {
        self.inner.time_budget_ms = milliseconds;
    }
    fn iterations_budget(&self) -> i32 {
        self.inner.iterations
    }
    fn set_iterations_budget(&mut self, iterations: i32) {
        self.inner.iterations = iterations;
    }
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_internal())
    }
}

impl InterruptibleAI for TwoPhaseNaiveMCTS {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        TwoPhaseNaiveMCTS::start_new_computation(self, player, gs)
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        TwoPhaseNaiveMCTS::compute_during_one_game_frame(self)
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        TwoPhaseNaiveMCTS::get_best_action_so_far(self)
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}

/// Java's `ai.mcts.naivemcts.TwoPhaseNaiveMCTSPerNode`.
pub struct TwoPhaseNaiveMCTSPerNode {
    pub inner: NaiveMCTS,
    pub phase1_epsilon_l: f32,
    pub phase1_epsilon_g: f32,
    pub phase1_epsilon_0: f32,
    pub phase2_epsilon_l: f32,
    pub phase2_epsilon_g: f32,
    pub phase2_epsilon_0: f32,
    pub phase1_budget: i32,
    pub phase1_global_strategy: i32,
    pub phase2_global_strategy: i32,
}

impl TwoPhaseNaiveMCTSPerNode {
    pub fn new(iterations: i32) -> Self {
        Self::with_parameters(
            -1,
            iterations,
            100,
            10,
            0.3,
            0.0,
            1.0,
            0.3,
            0.0,
            0.0,
            100,
            Box::new(RandomBiasedAI::new(0)),
            default_evaluation(),
            true,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        el1: f32,
        eg1: f32,
        e01: f32,
        el2: f32,
        eg2: f32,
        e02: f32,
        p1_budget: i32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        fensa: bool,
        seed: i64,
    ) -> Self {
        Self {
            inner: NaiveMCTS::with_parameters(
                available_time,
                max_playouts,
                lookahead,
                max_depth,
                el2,
                1.0,
                eg2,
                1.0,
                e02,
                1.0,
                policy,
                evaluation,
                fensa,
                seed,
            ),
            phase1_epsilon_l: el1,
            phase1_epsilon_g: eg1,
            phase1_epsilon_0: e01,
            phase2_epsilon_l: el2,
            phase2_epsilon_g: eg2,
            phase2_epsilon_0: e02,
            phase1_budget: p1_budget,
            phase1_global_strategy: NaiveMCTSNode::E_GREEDY,
            phase2_global_strategy: NaiveMCTSNode::E_GREEDY,
        }
    }

    pub fn java_default_with_seed(seed: i64) -> Self {
        Self::with_parameters(
            100,
            -1,
            100,
            10,
            0.3,
            0.0,
            1.0,
            0.3,
            0.0,
            0.0,
            100,
            Box::new(RandomBiasedAI::new(seed)),
            default_evaluation(),
            true,
            seed,
        )
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.inner.start_new_computation(player, gs)
    }

    pub fn iteration(&mut self) -> Result<bool> {
        let selection = LeafSelection::PerNode {
            epsilon_l1: self.phase1_epsilon_l,
            epsilon_g1: self.phase1_epsilon_g,
            epsilon_01: self.phase1_epsilon_0,
            global_strategy1: self.phase1_global_strategy,
            epsilon_l2: self.phase2_epsilon_l,
            epsilon_g2: self.phase2_epsilon_g,
            epsilon_02: self.phase2_epsilon_0,
            global_strategy2: self.phase2_global_strategy,
            phase1_budget: self.phase1_budget,
        };
        self.inner.iteration_with(selection)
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
            if self.inner.time_budget_ms >= 0
                && (end - start).as_millis() as i64 >= self.inner.time_budget_ms as i64
            {
                break;
            }
            if self.inner.iterations >= 0 && count >= self.inner.iterations as i64 {
                break;
            }
        }
        self.inner.total_time += (end - start).as_millis() as i64;
        self.inner.total_cycles_executed += 1;
        Ok(())
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        let index = self.inner.get_most_visited_action_idx();
        if index == -1 {
            return Ok(PlayerAction::new());
        }
        Ok(self.inner.action_for_idx(index))
    }

    fn clone_internal(&self) -> Self {
        let mut inner = self.inner.clone_internal();
        inner.global_strategy = NaiveMCTSNode::E_GREEDY;
        Self {
            inner,
            phase1_epsilon_l: self.phase1_epsilon_l,
            phase1_epsilon_g: self.phase1_epsilon_g,
            phase1_epsilon_0: self.phase1_epsilon_0,
            phase2_epsilon_l: self.phase2_epsilon_l,
            phase2_epsilon_g: self.phase2_epsilon_g,
            phase2_epsilon_0: self.phase2_epsilon_0,
            phase1_budget: self.phase1_budget,
            phase1_global_strategy: NaiveMCTSNode::E_GREEDY,
            phase2_global_strategy: NaiveMCTSNode::E_GREEDY,
        }
    }
}

impl AI for TwoPhaseNaiveMCTSPerNode {
    fn reset(&mut self) {
        self.inner.reset();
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
        "TwoPhaseNaiveMCTSPerNode"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        let mut parameters = self.inner.get_parameters_common();
        parameters.push(ParameterSpecification::new(
            "E1_l",
            ParameterType::Float,
            ParameterValue::Float(self.phase1_epsilon_l as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E1_g",
            ParameterType::Float,
            ParameterValue::Float(self.phase1_epsilon_g as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E1_0",
            ParameterType::Float,
            ParameterValue::Float(self.phase1_epsilon_0 as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E2_l",
            ParameterType::Float,
            ParameterValue::Float(self.phase2_epsilon_l as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E2_g",
            ParameterType::Float,
            ParameterValue::Float(self.phase2_epsilon_g as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E2_0",
            ParameterType::Float,
            ParameterValue::Float(self.phase2_epsilon_0 as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "Phase1_Budget",
            ParameterType::Int,
            ParameterValue::Int(self.phase1_budget as i64),
        ));
        parameters.push(ParameterSpecification::new(
            "DefaultPolicy",
            ParameterType::Custom("AI"),
            ParameterValue::String(self.inner.playout_policy.name().to_string()),
        ));
        parameters.push(ParameterSpecification::new(
            "EvaluationFunction",
            ParameterType::Custom("EvaluationFunction"),
            ParameterValue::String(self.inner.evaluation.name().to_string()),
        ));
        parameters.push(ParameterSpecification::new(
            "ForceExplorationOfNonSampledActions",
            ParameterType::Boolean,
            ParameterValue::Bool(self.inner.force_exploration_of_non_sampled_actions),
        ));
        parameters
    }

    fn statistics_string(&self) -> Option<String> {
        Some(self.inner.statistics_string_common())
    }
}

impl AIWithComputationBudget for TwoPhaseNaiveMCTSPerNode {
    fn time_budget(&self) -> i32 {
        self.inner.time_budget_ms
    }
    fn set_time_budget(&mut self, milliseconds: i32) {
        self.inner.time_budget_ms = milliseconds;
    }
    fn iterations_budget(&self) -> i32 {
        self.inner.iterations
    }
    fn set_iterations_budget(&mut self, iterations: i32) {
        self.inner.iterations = iterations;
    }
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_internal())
    }
}

impl InterruptibleAI for TwoPhaseNaiveMCTSPerNode {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        TwoPhaseNaiveMCTSPerNode::start_new_computation(self, player, gs)
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        TwoPhaseNaiveMCTSPerNode::compute_during_one_game_frame(self)
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        TwoPhaseNaiveMCTSPerNode::get_best_action_so_far(self)
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}
