//! `ai.mcts.naivemcts.NaiveMCTS`, including the shared search core used by the
//! informed and two-phase variants.

use std::sync::Arc;
use std::time::Instant;

use crate::ai::core::{
    AIWithComputationBudget, InterruptibleAI, ParameterSpecification, ParameterType, ParameterValue,
};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::naivemcts::node::{
    propagate_evaluation, select_leaf, LeafSelection, NaiveMCTSNode,
};
use crate::ai::mcts::{default_evaluation, discount, simulate_lookahead, tree_capacity};
use crate::ai::stochastic::UnitActionProbabilityDistribution;
use crate::ai::{RandomBiasedAI, AI};
use crate::error::Result;
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::PlayerAction;

/// Java's `ai.mcts.naivemcts.NaiveMCTS`.
pub struct NaiveMCTS {
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub max_simulation_time: i32,
    pub max_tree_depth: i32,

    pub evaluation: Arc<dyn EvaluationFunction>,
    pub playout_policy: Box<dyn AI>,
    /// Set only by the informed variant.
    pub bias: Option<Box<dyn UnitActionProbabilityDistribution>>,
    pub rng: JavaRandom,
    pub seed: i64,

    pub gs_to_start_from: Option<GameState>,
    pub tree: Option<Vec<NaiveMCTSNode>>,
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
}

impl NaiveMCTS {
    /// Rust convenience constructor for the name-only tests and quick use.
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
            default_evaluation(),
            true,
            0,
        )
    }

    /// Faithful Java parameter constructor (with discounts), plus a seed.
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
            bias: None,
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
            global_strategy: NaiveMCTSNode::E_GREEDY,
            force_exploration_of_non_sampled_actions: fensa,
            max_actions_so_far: 0,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_time: 0,
        }
    }

    /// Java's `NaiveMCTS(UnitTypeTable)` defaults.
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
            default_evaluation(),
            true,
            seed,
        )
    }

    /// The informed variant shares this core, adding a tree-policy bias.
    pub(crate) fn set_bias(&mut self, bias: Box<dyn UnitActionProbabilityDistribution>) {
        self.bias = Some(bias);
    }

    pub fn select_params(&self) -> LeafSelection {
        LeafSelection::Fixed {
            epsilon_l: self.epsilon_l,
            epsilon_g: self.epsilon_g,
            epsilon_0: self.epsilon_0,
            global_strategy: self.global_strategy,
        }
    }

    fn create_root(&self, player: i32, gs: &GameState) -> Result<NaiveMCTSNode> {
        let bound = self.evaluation.upper_bound(gs) as f64;
        match self.bias.as_deref() {
            Some(bias) => NaiveMCTSNode::new_informed(
                player,
                1 - player,
                gs.clone(),
                None,
                0,
                bound,
                self.current_iteration,
                bias,
            ),
            None => NaiveMCTSNode::new(
                player,
                1 - player,
                gs.clone(),
                None,
                0,
                bound,
                self.current_iteration,
                self.force_exploration_of_non_sampled_actions,
            ),
        }
    }

    pub fn reset_search(&mut self) {
        self.tree = None;
        self.gs_to_start_from = None;
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.player = player;
        self.current_iteration = 0;
        let root = self.create_root(player, &gs)?;
        match &root.move_generator {
            Some(generator) => {
                self.max_actions_so_far = generator.get_size().max(self.max_actions_so_far);
            }
            None => self.max_actions_so_far = 0,
        }
        self.tree = {
            let mut tree = Vec::with_capacity(tree_capacity(self.iterations));
            tree.push(root);
            Some(tree)
        };
        self.gs_to_start_from = Some(gs);
        self.current_iteration = 1;

        self.epsilon_l = self.initial_epsilon_l;
        self.epsilon_g = self.initial_epsilon_g;
        self.epsilon_0 = self.initial_epsilon_0;
        Ok(())
    }

    /// Shared iteration body (search, simulation, backpropagation). Epsilon
    /// discounting is done by [`NaiveMCTS::iteration`], because the two-phase
    /// variants do not discount.
    pub(crate) fn iteration_with(&mut self, selection: LeafSelection) -> Result<bool> {
        let creation_id = self.current_iteration;
        self.current_iteration += 1;

        let Some(nodes) = self.tree.as_mut() else {
            return Ok(false);
        };
        let leaf = select_leaf(
            nodes,
            0,
            self.player,
            1 - self.player,
            selection,
            self.max_tree_depth,
            creation_id,
            &mut self.rng,
            self.bias.as_deref(),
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
            self.evaluation.evaluate(self.player, 1 - self.player, &gs2) as f64,
            time,
        );
        propagate_evaluation(nodes, leaf, evaluation);
        self.total_runs += 1;
        Ok(true)
    }

    pub fn iteration(&mut self) -> Result<bool> {
        let selection = self.select_params();
        let performed = self.iteration_with(selection)?;
        if performed {
            self.epsilon_0 *= self.discount_0;
            self.epsilon_l *= self.discount_l;
            self.epsilon_g *= self.discount_g;
        }
        Ok(performed)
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
                    child.base.average_evaluation() > nodes[best_index].base.average_evaluation()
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

    pub fn get_tree(&self) -> Option<&[NaiveMCTSNode]> {
        self.tree.as_deref()
    }

    pub fn get_game_state_to_start_from(&self) -> Option<&GameState> {
        self.gs_to_start_from.as_ref()
    }

    pub(crate) fn clone_internal(&self) -> Self {
        Self {
            time_budget_ms: self.time_budget_ms,
            iterations: self.iterations,
            max_simulation_time: self.max_simulation_time,
            max_tree_depth: self.max_tree_depth,
            evaluation: Arc::clone(&self.evaluation),
            playout_policy: self.playout_policy.clone_box(),
            bias: self.bias.as_ref().map(|bias| bias.clone_box()),
            rng: self.rng.clone(),
            seed: self.seed,
            gs_to_start_from: None,
            tree: None,
            current_iteration: 0,
            player: 0,
            // Java's clone constructor receives the *current* epsilon values
            // and resets the initial values to them.
            epsilon_0: self.epsilon_0,
            epsilon_l: self.epsilon_l,
            epsilon_g: self.epsilon_g,
            initial_epsilon_0: self.epsilon_0,
            initial_epsilon_l: self.epsilon_l,
            initial_epsilon_g: self.epsilon_g,
            discount_0: self.discount_0,
            discount_l: self.discount_l,
            discount_g: self.discount_g,
            // The Java clone constructor used by `NaiveMCTS.clone()` does not
            // pass `global_strategy`, so a custom strategy is lost.
            global_strategy: NaiveMCTSNode::E_GREEDY,
            force_exploration_of_non_sampled_actions: self.force_exploration_of_non_sampled_actions,
            max_actions_so_far: 0,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_time: 0,
        }
    }

    pub fn get_parameters_common(&self) -> Vec<ParameterSpecification> {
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
        ]
    }

    pub fn statistics_string_common(&self) -> String {
        format!(
            "Total runs: {}, runs per action: {}, runs per cycle: {}, average time per cycle: {}, max branching factor: {}",
            self.total_runs,
            self.total_runs as f64 / self.total_actions_issued as f64,
            self.total_runs as f64 / self.total_cycles_executed as f64,
            self.total_time as f64 / self.total_cycles_executed as f64,
            self.max_actions_so_far
        )
    }
}

impl AI for NaiveMCTS {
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
        "NaiveMCTS"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        let mut parameters = self.get_parameters_common();
        parameters.push(ParameterSpecification::new(
            "E_l",
            ParameterType::Float,
            ParameterValue::Float(self.epsilon_l as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "Discount_l",
            ParameterType::Float,
            ParameterValue::Float(self.discount_l as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E_g",
            ParameterType::Float,
            ParameterValue::Float(self.epsilon_g as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "Discount_g",
            ParameterType::Float,
            ParameterValue::Float(self.discount_g as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "E_0",
            ParameterType::Float,
            ParameterValue::Float(self.epsilon_0 as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "Discount_0",
            ParameterType::Float,
            ParameterValue::Float(self.discount_0 as f64),
        ));
        parameters.push(ParameterSpecification::new(
            "DefaultPolicy",
            ParameterType::Custom("AI"),
            ParameterValue::String(self.playout_policy.name().to_string()),
        ));
        parameters.push(ParameterSpecification::new(
            "EvaluationFunction",
            ParameterType::Custom("EvaluationFunction"),
            ParameterValue::String(self.evaluation.name().to_string()),
        ));
        parameters.push(ParameterSpecification::new(
            "ForceExplorationOfNonSampledActions",
            ParameterType::Boolean,
            ParameterValue::Bool(self.force_exploration_of_non_sampled_actions),
        ));
        parameters
    }

    fn statistics_string(&self) -> Option<String> {
        Some(self.statistics_string_common())
    }
}

impl AIWithComputationBudget for NaiveMCTS {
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

impl InterruptibleAI for NaiveMCTS {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        NaiveMCTS::start_new_computation(self, player, gs)
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        NaiveMCTS::compute_during_one_game_frame(self)
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        NaiveMCTS::get_best_action_so_far(self)
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}
