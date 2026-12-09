//! `ai.mcts.uct.UCTFirstPlayUrgency` and
//! `ai.mcts.uct.UCTNodeFirstPlayUrgency`.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::action::PlayerActionGenerator;
use crate::ai::core::{
    AIWithComputationBudget, InterruptibleAI, ParameterSpecification, ParameterType, ParameterValue,
};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::{
    advance_to_playable, default_evaluation, discount, is_game_over, simulate_lookahead,
    tree_capacity, MCTSNode,
};
use crate::ai::{RandomBiasedAI, AI};
use crate::error::Result;
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::PlayerAction;

/// Java's `UCTNodeFirstPlayUrgency`.
pub struct UCTNodeFirstPlayUrgency {
    pub base: MCTSNode,
    pub has_more_actions: bool,
    pub move_generator: Option<PlayerActionGenerator>,
    pub children_map: HashMap<i64, usize>,
    pub evaluation_bound: f32,
    pub fpu_value: f64,
}

impl UCTNodeFirstPlayUrgency {
    pub const C: f32 = 0.05;

    pub fn new(
        maxplayer: i32,
        minplayer: i32,
        gs: GameState,
        parent: Option<usize>,
        depth: i32,
        evaluation_bound: f32,
        fpu_value: f64,
    ) -> Result<Self> {
        let mut base = MCTSNode::new(gs, -1, parent, depth);
        advance_to_playable(&mut base.gs);
        let mut move_generator = None;

        if is_game_over(&base.gs) {
            base.node_type = -1;
        } else if base.gs.can_execute_any_action(maxplayer) {
            base.node_type = 0;
            let mut generator = PlayerActionGenerator::new(&base.gs, maxplayer, 10)?;
            generator.randomize_order();
            move_generator = Some(generator);
            base.actions = Some(Vec::new());
            base.children = Some(Vec::new());
        } else if base.gs.can_execute_any_action(minplayer) {
            base.node_type = 1;
            let mut generator = PlayerActionGenerator::new(&base.gs, minplayer, 10)?;
            generator.randomize_order();
            move_generator = Some(generator);
            base.actions = Some(Vec::new());
            base.children = Some(Vec::new());
        } else {
            base.node_type = -1;
            eprintln!("RTMCTSNode: This should not have happened...");
        }

        Ok(Self {
            base,
            has_more_actions: true,
            move_generator,
            children_map: HashMap::new(),
            evaluation_bound,
            fpu_value,
        })
    }

    /// Java's `childValue`; note this node mixes the constant as
    /// `exploitation + C * exploration`, unlike `UCTNode`'s
    /// `C * exploitation + exploration`.
    pub fn child_value(&self, child: &UCTNodeFirstPlayUrgency, parent_type: i32) -> f64 {
        let mut exploitation = child.base.accum_evaluation / child.base.visit_count as f64;
        let exploration =
            ((self.base.visit_count as f64).ln() / child.base.visit_count as f64).sqrt();
        if parent_type == 0 {
            exploitation = (exploitation + self.evaluation_bound as f64)
                / (2.0 * self.evaluation_bound as f64);
        } else {
            exploitation = -(exploitation - self.evaluation_bound as f64)
                / (2.0 * self.evaluation_bound as f64);
        }
        exploitation + Self::C as f64 * exploration
    }
}

/// `UCTNodeFirstPlayUrgency.childValue` with the parent-derived values hoisted
/// out of the child loop. Arithmetic order matches
/// [`UCTNodeFirstPlayUrgency::child_value`] exactly.
#[inline]
fn fpu_child_score(
    child_accum_evaluation: f64,
    child_visit_count: i32,
    parent_type: i32,
    evaluation_bound: f64,
    two_evaluation_bound: f64,
    c: f64,
    ln_parent_visits: f64,
) -> f64 {
    let mut exploitation = child_accum_evaluation / child_visit_count as f64;
    let exploration = (ln_parent_visits / child_visit_count as f64).sqrt();
    if parent_type == 0 {
        exploitation = (exploitation + evaluation_bound) / two_evaluation_bound;
    } else {
        exploitation = -(exploitation - evaluation_bound) / two_evaluation_bound;
    }
    exploitation + c * exploration
}

fn fpu_select_leaf(
    nodes: &mut Vec<UCTNodeFirstPlayUrgency>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    max_depth: i32,
) -> Result<Option<usize>> {
    if nodes[node_index].base.depth >= max_depth {
        return Ok(Some(node_index));
    }
    if nodes[node_index].base.children.is_none() {
        return Ok(None);
    }

    let parent_type = nodes[node_index].base.node_type;
    let parent_visits = nodes[node_index].base.visit_count as f64;
    let evaluation_bound = nodes[node_index].evaluation_bound as f64;
    let two_evaluation_bound = 2.0 * evaluation_bound;
    let c = UCTNodeFirstPlayUrgency::C as f64;
    let ln_parent_visits = parent_visits.ln();
    let fpu_value = nodes[node_index].fpu_value;
    let mut best = None;
    let mut best_score = None;
    {
        // Borrow the child list directly instead of cloning it every visit.
        let children = nodes[node_index]
            .base
            .children
            .as_ref()
            .expect("non-terminal node has children");
        if let Some((&first, rest)) = children.split_first() {
            let mut best_index = first;
            let mut score = fpu_child_score(
                nodes[first].base.accum_evaluation,
                nodes[first].base.visit_count,
                parent_type,
                evaluation_bound,
                two_evaluation_bound,
                c,
                ln_parent_visits,
            );
            for &child_index in rest {
                let tmp = fpu_child_score(
                    nodes[child_index].base.accum_evaluation,
                    nodes[child_index].base.visit_count,
                    parent_type,
                    evaluation_bound,
                    two_evaluation_bound,
                    c,
                    ln_parent_visits,
                );
                if tmp > score {
                    best_index = child_index;
                    score = tmp;
                }
            }
            best = Some(best_index);
            best_score = Some(score);
        }
    }

    if let (Some(best_index), Some(score)) = (best, best_score) {
        if score > fpu_value {
            return fpu_select_leaf(nodes, best_index, maxplayer, minplayer, max_depth);
        }
    }

    if nodes[node_index].move_generator.is_some() {
        let mut index: i64;
        let mut action;
        let mut attempts_left = 50;
        {
            let node = &nodes[node_index];
            let generator = node.move_generator.as_ref().expect("checked above");
            action = generator.get_random();
            index = generator.get_action_index(&action);
            while node.children_map.contains_key(&index) && attempts_left > 0 {
                action = generator.get_random();
                index = generator.get_action_index(&action);
                attempts_left -= 1;
            }
        }

        if attempts_left > 0 {
            let depth = nodes[node_index].base.depth + 1;
            let bound = nodes[node_index].evaluation_bound;
            let fpu = nodes[node_index].fpu_value;
            let gs2 = nodes[node_index].base.gs.clone_issue(&mut action);
            let child = UCTNodeFirstPlayUrgency::new(
                maxplayer,
                minplayer,
                gs2,
                Some(node_index),
                depth,
                bound,
                fpu,
            )?;
            let child_index = nodes.len();
            nodes.push(child);
            nodes[node_index]
                .base
                .actions
                .as_mut()
                .expect("expanded node has actions")
                .push(action);
            nodes[node_index]
                .base
                .children
                .as_mut()
                .expect("expanded node has children")
                .push(child_index);
            nodes[node_index].children_map.insert(index, child_index);
            return Ok(Some(child_index));
        }
    }

    match best {
        None => Ok(Some(node_index)),
        Some(best_index) => fpu_select_leaf(nodes, best_index, maxplayer, minplayer, max_depth),
    }
}

/// Java's `ai.mcts.uct.UCTFirstPlayUrgency`.
pub struct UCTFirstPlayUrgency {
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub max_simulation_time: i32,
    pub max_tree_depth: i32,
    pub fpu_value: f64,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub playout_policy: Box<dyn AI>,
    pub rng: JavaRandom,
    pub seed: i64,
    pub gs_to_start_from: Option<GameState>,
    pub tree: Option<Vec<UCTNodeFirstPlayUrgency>>,
    pub total_runs: i64,
    pub total_cycles_executed: i64,
    pub total_actions_issued: i64,
    pub total_runs_this_move: i64,
    pub player_for_this_computation: i32,
}

impl UCTFirstPlayUrgency {
    pub fn new(iterations: i32) -> Self {
        Self::with_parameters(
            -1,
            iterations,
            100,
            10,
            0.0,
            Box::new(RandomBiasedAI::new(0)),
            default_evaluation(),
            0,
        )
    }

    pub fn with_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        fpu_value: f64,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        seed: i64,
    ) -> Self {
        Self {
            time_budget_ms: available_time,
            iterations: max_playouts,
            max_simulation_time: lookahead,
            max_tree_depth: max_depth,
            fpu_value,
            evaluation,
            playout_policy: policy,
            rng: JavaRandom::new(seed),
            seed,
            gs_to_start_from: None,
            tree: None,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_runs_this_move: 0,
            player_for_this_computation: 0,
        }
    }

    pub fn java_default_with_seed(seed: i64) -> Self {
        Self::with_parameters(
            100,
            -1,
            100,
            10,
            0.0,
            Box::new(RandomBiasedAI::new(seed)),
            default_evaluation(),
            seed,
        )
    }

    pub fn reset_search(&mut self) {
        self.tree = None;
        self.gs_to_start_from = None;
        self.total_runs_this_move = 0;
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        let evaluation_bound = self.evaluation.upper_bound(&gs);
        self.player_for_this_computation = player;
        let root = UCTNodeFirstPlayUrgency::new(
            player,
            1 - player,
            gs.clone(),
            None,
            0,
            evaluation_bound,
            self.fpu_value,
        )?;
        let mut tree = Vec::with_capacity(tree_capacity(self.iterations));
        tree.push(root);
        self.tree = Some(tree);
        self.gs_to_start_from = Some(gs);
        self.total_runs_this_move = 0;
        Ok(())
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        let start = Instant::now();
        let cut_off_time = if self.time_budget_ms > 0 {
            Some(start + Duration::from_millis(self.time_budget_ms as u64))
        } else {
            None
        };
        let mut playouts = 0;
        loop {
            if let Some(cutoff) = cut_off_time {
                if Instant::now() >= cutoff {
                    break;
                }
            }
            if self.iterations > 0 && playouts >= self.iterations {
                break;
            }
            self.monte_carlo_run(self.player_for_this_computation, cut_off_time)?;
            playouts += 1;
        }
        self.total_cycles_executed += 1;
        Ok(())
    }

    pub fn monte_carlo_run(&mut self, player: i32, _cut_off_time: Option<Instant>) -> Result<f64> {
        let leaf = {
            let nodes = self.tree.as_mut().expect("search started");
            fpu_select_leaf(nodes, 0, player, 1 - player, self.max_tree_depth)?
        };

        let Some(leaf) = leaf else {
            // Java returns the raw evaluation of the start state (no backprop).
            let gs = self.gs_to_start_from.as_ref().expect("search started");
            return Ok(self.evaluation.evaluate(player, 1 - player, gs) as f64);
        };

        let nodes = self.tree.as_mut().expect("search started");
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

        let mut current = Some(leaf);
        while let Some(index) = current {
            nodes[index].base.accum_evaluation += evaluation;
            nodes[index].base.visit_count += 1;
            current = nodes[index].base.parent;
        }
        self.total_runs += 1;
        self.total_runs_this_move += 1;
        Ok(evaluation)
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        self.total_actions_issued += 1;
        let Some(nodes) = &self.tree else {
            return Ok(PlayerAction::new());
        };
        let root = &nodes[0];
        let Some(children) = &root.base.children else {
            return Ok(PlayerAction::new());
        };

        let mut most_visited_index: Option<usize> = None;
        let mut best_visits = 0;
        for (index, child_index) in children.iter().enumerate() {
            let visits = nodes[*child_index].base.visit_count;
            if most_visited_index.is_none() || visits > best_visits {
                most_visited_index = Some(index);
                best_visits = visits;
            }
        }

        let Some(index) = most_visited_index else {
            return Ok(PlayerAction::new());
        };
        Ok(root
            .base
            .actions
            .as_ref()
            .and_then(|actions| actions.get(index))
            .cloned()
            .unwrap_or_default())
    }

    pub fn get_best_action_evaluation(
        &mut self,
        gs: &GameState,
        player: i32,
        n: i32,
    ) -> Result<f32> {
        let pa = self.get_best_action_so_far()?;
        let mut accum = 0.0f32;
        for _ in 0..n {
            let mut pa_clone = pa.clone();
            let gs2 = gs.clone_issue(&mut pa_clone);
            let mut gs3 = gs2.clone();
            simulate_lookahead(
                &mut gs3,
                self.max_simulation_time,
                self.playout_policy.as_mut(),
            );
            let time = gs3.get_time() - gs2.get_time();
            accum += discount(
                self.evaluation.evaluate(player, 1 - player, &gs3) as f64,
                time,
            ) as f32;
        }
        Ok(accum / n as f32)
    }

    fn clone_internal(&self) -> Self {
        Self {
            time_budget_ms: self.time_budget_ms,
            iterations: self.iterations,
            max_simulation_time: self.max_simulation_time,
            max_tree_depth: self.max_tree_depth,
            fpu_value: self.fpu_value,
            evaluation: Arc::clone(&self.evaluation),
            playout_policy: self.playout_policy.clone_box(),
            rng: self.rng.clone(),
            seed: self.seed,
            gs_to_start_from: None,
            tree: None,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_runs_this_move: 0,
            player_for_this_computation: 0,
        }
    }
}

impl AI for UCTFirstPlayUrgency {
    fn reset(&mut self) {
        self.reset_search();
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
        "UCTFirstPlayUrgency"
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
                "FPU",
                ParameterType::Double,
                ParameterValue::Float(self.fpu_value),
            ),
        ]
    }
}

impl AIWithComputationBudget for UCTFirstPlayUrgency {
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

impl InterruptibleAI for UCTFirstPlayUrgency {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        UCTFirstPlayUrgency::start_new_computation(self, player, gs)
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        UCTFirstPlayUrgency::compute_during_one_game_frame(self)
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        UCTFirstPlayUrgency::get_best_action_so_far(self)
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}
