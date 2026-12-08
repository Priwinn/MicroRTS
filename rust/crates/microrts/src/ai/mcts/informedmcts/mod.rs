//! `ai.mcts.informedmcts.InformedNaiveMCTS` and
//! `ai.mcts.informedmcts.InformedNaiveMCTSNode`.
//!
//! The Java default constructor loads Bayesian action-interdependence models
//! from `data/bayesianmodels/pretrained`. That is machine-learning code and is
//! out of scope for this port, so the Rust defaults use the uniform
//! `UnitActionUniformDistribution`. Any other
//! [`UnitActionProbabilityDistribution`] can be supplied explicitly.
//!
//! The informed node is the naive node with a prior on every unit-action table
//! entry; the Rust implementation shares [`NaiveMCTSNode`] and selects the
//! informed distribution branch whenever priors are present.

use std::sync::Arc;

use crate::ai::core::{
    AIWithComputationBudget, InterruptibleAI, ParameterSpecification, ParameterType, ParameterValue,
};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::default_evaluation;
use crate::ai::mcts::naivemcts::naive::NaiveMCTS;
use crate::ai::stochastic::{UnitActionProbabilityDistribution, UnitActionUniformDistribution};
use crate::ai::{RandomBiasedAI, AI};
use crate::error::Result;
use crate::state::GameState;
use crate::PlayerAction;

pub use crate::ai::mcts::naivemcts::node::{InformedNaiveMCTSNode, InformedUnitActionTableEntry};

/// Java's `ai.mcts.informedmcts.InformedNaiveMCTS`.
pub struct InformedNaiveMCTS {
    pub inner: NaiveMCTS,
}

impl InformedNaiveMCTS {
    /// Rust convenience constructor using the uniform tree-policy bias.
    pub fn new(iterations: i32) -> Self {
        Self::with_parameters(
            -1,
            iterations,
            100,
            10,
            0.3,
            1.0,
            0.0,
            1.0,
            0.4,
            1.0,
            Box::new(RandomBiasedAI::new(0)),
            Box::new(UnitActionUniformDistribution),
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
        e_l: f32,
        discount_l: f32,
        e_g: f32,
        discount_g: f32,
        e_0: f32,
        discount_0: f32,
        policy: Box<dyn AI>,
        bias: Box<dyn UnitActionProbabilityDistribution>,
        evaluation: Arc<dyn EvaluationFunction>,
        seed: i64,
    ) -> Self {
        let mut inner = NaiveMCTS::with_parameters(
            available_time,
            max_playouts,
            lookahead,
            max_depth,
            e_l,
            discount_l,
            e_g,
            discount_g,
            e_0,
            discount_0,
            policy,
            evaluation,
            true,
            seed,
        );
        inner.set_bias(bias);
        Self { inner }
    }

    pub fn java_default_with_seed(seed: i64) -> Self {
        Self::with_parameters(
            100,
            -1,
            100,
            10,
            0.3,
            1.0,
            0.0,
            1.0,
            0.4,
            1.0,
            Box::new(RandomBiasedAI::new(seed)),
            Box::new(UnitActionUniformDistribution),
            default_evaluation(),
            seed,
        )
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.inner.start_new_computation(player, gs)
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.inner.compute_during_one_game_frame()
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        let index = self.inner.get_most_visited_action_idx();
        if index == -1 {
            return Ok(PlayerAction::new());
        }
        Ok(self.inner.action_for_idx(index))
    }

    pub fn get_most_visited_action_idx(&mut self) -> i32 {
        self.inner.get_most_visited_action_idx()
    }

    pub fn get_highest_evaluation_action_idx(&mut self) -> i32 {
        self.inner.get_highest_evaluation_action_idx()
    }

    pub fn get_tree(&self) -> Option<&[crate::ai::mcts::NaiveMCTSNode]> {
        self.inner.get_tree()
    }

    pub fn get_game_state_to_start_from(&self) -> Option<&GameState> {
        self.inner.get_game_state_to_start_from()
    }

    pub fn get_tree_policy_bias(&self) -> Option<&dyn UnitActionProbabilityDistribution> {
        self.inner.bias.as_deref()
    }

    pub fn set_tree_policy_bias(&mut self, bias: Box<dyn UnitActionProbabilityDistribution>) {
        self.inner.set_bias(bias);
    }

    pub fn simulate(&mut self, gs: &mut GameState, time: i32) {
        self.inner.simulate(gs, time);
    }

    fn clone_internal(&self) -> Self {
        Self {
            inner: self.inner.clone_internal(),
        }
    }
}

impl AI for InformedNaiveMCTS {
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
        "InformedNaiveMCTS"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        let mut parameters = self.inner.get_parameters_common();
        parameters.push(ParameterSpecification::new(
            "E_l",
            ParameterType::Float,
            ParameterValue::Float(self.inner.epsilon_l as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "Discount_l",
            ParameterType::Float,
            ParameterValue::Float(self.inner.discount_l as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E_g",
            ParameterType::Float,
            ParameterValue::Float(self.inner.epsilon_g as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "Discount_g",
            ParameterType::Float,
            ParameterValue::Float(self.inner.discount_g as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E_0",
            ParameterType::Float,
            ParameterValue::Float(self.inner.epsilon_0 as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "Discount_0",
            ParameterType::Float,
            ParameterValue::Float(self.inner.discount_0 as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "DefaultPolicy",
            ParameterType::Custom("AI"),
            ParameterValue::String(self.inner.playout_policy.name().to_string()),
        ));
        let bias_name = self
            .inner
            .bias
            .as_ref()
            .map(|bias| bias.name().to_string())
            .unwrap_or_else(|| "none".to_string());
        let mut tree_policy_bias = ParameterSpecification::new(
            "TreePolicyBias",
            ParameterType::Custom("UnitActionProbabilityDistribution"),
            ParameterValue::String(bias_name),
        );
        tree_policy_bias.add_possible_value(ParameterValue::String(
            UnitActionUniformDistribution.name().to_string(),
        ));
        parameters.push(tree_policy_bias);
        parameters.push(ParameterSpecification::new(
            "EvaluationFunction",
            ParameterType::Custom("EvaluationFunction"),
            ParameterValue::String(self.inner.evaluation.name().to_string()),
        ));
        parameters
    }

    fn statistics_string(&self) -> Option<String> {
        Some(self.inner.statistics_string_common())
    }
}

impl AIWithComputationBudget for InformedNaiveMCTS {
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

impl InterruptibleAI for InformedNaiveMCTS {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        InformedNaiveMCTS::start_new_computation(self, player, gs)
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        InformedNaiveMCTS::compute_during_one_game_frame(self)
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        InformedNaiveMCTS::get_best_action_so_far(self)
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}
