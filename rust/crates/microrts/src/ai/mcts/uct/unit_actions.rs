//! `ai.mcts.uct.UCTUnitActions` and `ai.mcts.uct.UCTUnitActionsNode`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::ai::core::{
    AIWithComputationBudget, InterruptibleAI, ParameterSpecification, ParameterType, ParameterValue,
};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::{
    advance_to_playable, default_evaluation, discount, is_game_over, simulate_lookahead,
    tree_capacity, MctsFixes, MCTSNode,
};
use crate::ai::{RandomBiasedAI, AI};
use crate::error::Result;
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::PlayerAction;

/// Java's `UCTUnitActionsNode`. Each expansion assigns an action to exactly one
/// ready unit; `actions` therefore holds single-unit `PlayerAction`s.
pub struct UCTUnitActionsNode {
    pub base: MCTSNode,
    pub evaluation_bound: f32,
    pub fixes: MctsFixes,
}

impl UCTUnitActionsNode {
    pub const C: f32 = 0.05;

    pub fn new(
        maxplayer: i32,
        minplayer: i32,
        gs: GameState,
        parent: Option<usize>,
        depth: i32,
        evaluation_bound: f32,
    ) -> Self {
        Self::new_with_fixes(
            maxplayer,
            minplayer,
            gs,
            parent,
            depth,
            evaluation_bound,
            MctsFixes::FAITHFUL,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_fixes(
        maxplayer: i32,
        minplayer: i32,
        gs: GameState,
        parent: Option<usize>,
        depth: i32,
        evaluation_bound: f32,
        fixes: MctsFixes,
    ) -> Self {
        let mut base = MCTSNode::new(gs, -1, parent, depth);
        advance_to_playable(&mut base.gs);

        if is_game_over(&base.gs) {
            base.node_type = -1;
        } else if base.gs.can_execute_any_action(maxplayer) {
            base.node_type = 0;
            base.actions = None;
            for unit in base.gs.get_units() {
                if unit.player == maxplayer && base.gs.get_action_assignment(unit).is_none() {
                    base.actions = Some(base.gs.get_player_actions_single_unit(unit));
                    break;
                }
            }
            if base.actions.is_none() {
                eprintln!("UCTUnitActionNode: error when generating maxplayer node!");
            }
            base.children = Some(Vec::new());
        } else if base.gs.can_execute_any_action(minplayer) {
            base.node_type = 1;
            base.actions = None;
            for unit in base.gs.get_units() {
                if unit.player == minplayer && base.gs.get_action_assignment(unit).is_none() {
                    base.actions = Some(base.gs.get_player_actions_single_unit(unit));
                    break;
                }
            }
            if base.actions.is_none() {
                eprintln!("UCTUnitActionNode: error when generating minplayer node!");
            }
            base.children = Some(Vec::new());
        } else {
            base.node_type = -1;
            eprintln!("RTMCTSNode: This should not have happened...");
        }

        Self {
            base,
            evaluation_bound,
            fixes,
        }
    }

    /// Java's inline UCT score with `sqrt(log(parent / child))`.
    pub fn child_value(&self, child: &UCTUnitActionsNode, parent_type: i32) -> f64 {
        let mut exploitation = child.base.accum_evaluation / child.base.visit_count as f64;
        let exploration = ((self.base.visit_count as f64) / child.base.visit_count as f64)
            .ln()
            .sqrt();
        if parent_type == 0 {
            exploitation = (exploitation + self.evaluation_bound as f64)
                / (2.0 * self.evaluation_bound as f64);
        } else {
            exploitation = -(exploitation - self.evaluation_bound as f64)
                / (2.0 * self.evaluation_bound as f64);
        }
        UCTUnitActionsNode::C as f64 * exploitation + exploration
    }

    /// Corrected score: `sqrt(log(parent_visits) / child_visits)` and a
    /// zero-visit guard. The corrected controller uses this in selection.
    pub fn child_value_fixed(&self, child: &UCTUnitActionsNode, parent_type: i32) -> f64 {
        unit_actions_child_score(
            child.base.accum_evaluation,
            child.base.visit_count,
            parent_type,
            self.evaluation_bound as f64,
            2.0 * self.evaluation_bound as f64,
            UCTUnitActionsNode::C as f64,
            self.base.visit_count as f64,
            MctsFixes {
                uct_unit_actions_formula: true,
                zero_division: true,
                ..MctsFixes::FAITHFUL
            },
        )
    }
}

/// `UCTUnitActionsNode.childValue` with parent-derived values hoisted out of the
/// child loop. The faithful path keeps Java's `sqrt(log(parent/child))`; the
/// `*Fixed` path uses `sqrt(log(parent)/child)`.
#[inline]
fn unit_actions_child_score(
    child_accum_evaluation: f64,
    child_visit_count: i32,
    parent_type: i32,
    evaluation_bound: f64,
    two_evaluation_bound: f64,
    c: f64,
    parent_visits: f64,
    fixes: MctsFixes,
) -> f64 {
    let (mut exploitation, exploration) = if fixes.zero_division && child_visit_count <= 0 {
        (0.0, f64::INFINITY)
    } else {
        let exploitation = child_accum_evaluation / child_visit_count as f64;
        let exploration = if fixes.uct_unit_actions_formula {
            if parent_visits > 0.0 {
                (parent_visits.ln() / child_visit_count as f64).sqrt()
            } else {
                0.0
            }
        } else {
            (parent_visits / child_visit_count as f64).ln().sqrt()
        };
        (exploitation, exploration)
    };
    if parent_type == 0 {
        exploitation = (exploitation + evaluation_bound) / two_evaluation_bound;
    } else {
        exploitation = -(exploitation - evaluation_bound) / two_evaluation_bound;
    }
    c * exploitation + exploration
}

fn unit_actions_select_leaf(
    nodes: &mut Vec<UCTUnitActionsNode>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    max_depth: i32,
    fixes: MctsFixes,
) -> Result<usize> {
    if nodes[node_index].base.depth >= max_depth {
        return Ok(node_index);
    }
    if nodes[node_index].base.children.is_none() || nodes[node_index].base.actions.is_none() {
        return Ok(node_index);
    }

    let child_count = nodes[node_index]
        .base
        .children
        .as_ref()
        .expect("children checked above")
        .len();
    let action_count = nodes[node_index]
        .base
        .actions
        .as_ref()
        .expect("actions checked above")
        .len();
    if child_count < action_count {
        let action = nodes[node_index]
            .base
            .actions
            .as_ref()
            .expect("actions checked above")[child_count]
            .clone();
        let depth = nodes[node_index].base.depth + 1;
        let bound = nodes[node_index].evaluation_bound;
        let mut action_owned = action;
        let gs2 = nodes[node_index].base.gs.clone_issue(&mut action_owned);
        let child = UCTUnitActionsNode::new_with_fixes(
            maxplayer,
            minplayer,
            gs2,
            Some(node_index),
            depth,
            bound,
            fixes,
        );
        let child_index = nodes.len();
        nodes.push(child);
        nodes[node_index]
            .base
            .children
            .as_mut()
            .expect("children checked above")
            .push(child_index);
        return Ok(child_index);
    }

    let parent_type = nodes[node_index].base.node_type;
    let parent_visits = nodes[node_index].base.visit_count as f64;
    let evaluation_bound = nodes[node_index].evaluation_bound as f64;
    let two_evaluation_bound = 2.0 * evaluation_bound;
    let c = UCTUnitActionsNode::C as f64;
    let mut best = None;
    {
        // Borrow the child list directly instead of cloning it every visit.
        let children = nodes[node_index]
            .base
            .children
            .as_ref()
            .expect("children checked above");
        if let Some((&first, rest)) = children.split_first() {
            let mut best_index = first;
            let mut best_score = unit_actions_child_score(
                nodes[first].base.accum_evaluation,
                nodes[first].base.visit_count,
                parent_type,
                evaluation_bound,
                two_evaluation_bound,
                c,
                parent_visits,
                fixes,
            );
            for &child_index in rest {
                let tmp = unit_actions_child_score(
                    nodes[child_index].base.accum_evaluation,
                    nodes[child_index].base.visit_count,
                    parent_type,
                    evaluation_bound,
                    two_evaluation_bound,
                    c,
                    parent_visits,
                    fixes,
                );
                if tmp > best_score {
                    best_index = child_index;
                    best_score = tmp;
                }
            }
            best = Some(best_index);
        }
    }

    match best {
        None => Ok(node_index),
        Some(child) => unit_actions_select_leaf(
            nodes,
            child,
            maxplayer,
            minplayer,
            max_depth,
            fixes,
        ),
    }
}

pub fn get_most_visited(
    nodes: &[UCTUnitActionsNode],
    current: usize,
    time: i32,
) -> Option<PlayerAction> {
    let node = &nodes[current];
    if node.base.node_type != 0 || node.base.gs.get_time() != time {
        return None;
    }
    let children = node.base.children.as_ref()?;
    let mut most_visited_index: Option<usize> = None;
    let mut best_visits = 0;
    for (index, child_index) in children.iter().enumerate() {
        let visits = nodes[*child_index].base.visit_count;
        if most_visited_index.is_none() || visits > best_visits {
            most_visited_index = Some(index);
            best_visits = visits;
        }
    }
    let index = most_visited_index?;
    let mut most_visited_action = node.base.actions.as_ref()?.get(index)?.clone();
    let rest = get_most_visited(nodes, children[index], time);
    if let Some(rest) = rest {
        most_visited_action = most_visited_action.merge(&rest);
    }
    Some(most_visited_action)
}

/// Java's `ai.mcts.uct.UCTUnitActions`.
pub struct UCTUnitActions {
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub max_simulation_time: i32,
    pub max_tree_depth: i32,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub playout_policy: Box<dyn AI>,
    pub rng: JavaRandom,
    pub seed: i64,
    pub gs_to_start_from: Option<GameState>,
    pub tree: Option<Vec<UCTUnitActionsNode>>,
    pub total_runs: i64,
    pub total_cycles_executed: i64,
    pub total_actions_issued: i64,
    pub player_for_this_computation: i32,
    pub fixes: MctsFixes,
}

impl UCTUnitActions {
    pub fn new(iterations: i32) -> Self {
        Self::with_parameters(
            -1,
            iterations,
            100,
            10,
            Box::new(RandomBiasedAI::new(0)),
            default_evaluation(),
            0,
        )
    }

    pub fn with_parameters(
        available_time: i32,
        available_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        seed: i64,
    ) -> Self {
        Self {
            time_budget_ms: available_time,
            iterations: available_playouts,
            max_simulation_time: lookahead,
            max_tree_depth: max_depth,
            evaluation,
            playout_policy: policy,
            rng: JavaRandom::new(seed),
            seed,
            gs_to_start_from: None,
            tree: None,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            player_for_this_computation: 0,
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
            Box::new(RandomBiasedAI::new(seed)),
            default_evaluation(),
            seed,
        )
    }

    pub fn reset_search(&mut self) {
        self.tree = None;
        self.gs_to_start_from = None;
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) {
        let evaluation_bound = self.evaluation.upper_bound(&gs);
        self.player_for_this_computation = player;
        let root = UCTUnitActionsNode::new_with_fixes(
            player,
            1 - player,
            gs.clone(),
            None,
            0,
            evaluation_bound,
            self.fixes,
        );
        let mut tree = Vec::with_capacity(tree_capacity(self.iterations));
        tree.push(root);
        self.tree = Some(tree);
        self.gs_to_start_from = Some(gs);
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        let start = Instant::now();
        let mut count = 0i64;
        loop {
            let leaf = {
                let nodes = self.tree.as_mut().expect("search started");
                unit_actions_select_leaf(
                    nodes,
                    0,
                    self.player_for_this_computation,
                    1 - self.player_for_this_computation,
                    self.max_tree_depth,
                    self.fixes,
                )?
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
                self.evaluation.evaluate(
                    self.player_for_this_computation,
                    1 - self.player_for_this_computation,
                    &gs2,
                ) as f64,
                time,
            );
            let mut current = Some(leaf);
            while let Some(index) = current {
                nodes[index].base.accum_evaluation += evaluation;
                nodes[index].base.visit_count += 1;
                current = nodes[index].base.parent;
            }
            self.total_runs += 1;

            count += 1;
            if self.time_budget_ms >= 0
                && start.elapsed() >= Duration::from_millis(self.time_budget_ms as u64)
            {
                break;
            }
            if self.iterations >= 0 && count >= self.iterations as i64 {
                break;
            }
        }
        self.total_cycles_executed += 1;
        Ok(())
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        self.total_actions_issued += 1;
        let Some(nodes) = &self.tree else {
            return Ok(PlayerAction::new());
        };
        if nodes[0].base.children.is_none() {
            return Ok(PlayerAction::new());
        }
        let time = self
            .gs_to_start_from
            .as_ref()
            .map(GameState::get_time)
            .unwrap_or(0);
        Ok(get_most_visited(nodes, 0, time).unwrap_or_default())
    }

    /// Java's public `getMostVisited(UCTUnitActionsNode, int)`.
    pub fn get_most_visited(&self, current: usize, time: i32) -> Option<PlayerAction> {
        self.tree
            .as_ref()
            .and_then(|nodes| get_most_visited(nodes, current, time))
    }

    fn clone_internal(&self) -> Self {
        Self {
            time_budget_ms: self.time_budget_ms,
            iterations: self.iterations,
            max_simulation_time: self.max_simulation_time,
            max_tree_depth: self.max_tree_depth,
            evaluation: Arc::clone(&self.evaluation),
            playout_policy: self.playout_policy.clone_box(),
            rng: self.rng.clone(),
            seed: self.seed,
            gs_to_start_from: None,
            tree: None,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            player_for_this_computation: 0,
            fixes: self.fixes,
        }
    }
}

impl AI for UCTUnitActions {
    fn reset(&mut self) {
        self.reset_search();
        self.rng = JavaRandom::new(self.seed);
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            self.start_new_computation(player, gs.clone());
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
            "UCTUnitActions"
        } else {
            "UCTUnitActionsFixed"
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
}

impl AIWithComputationBudget for UCTUnitActions {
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

impl InterruptibleAI for UCTUnitActions {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        UCTUnitActions::start_new_computation(self, player, gs);
        Ok(())
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        UCTUnitActions::compute_during_one_game_frame(self)
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        UCTUnitActions::get_best_action_so_far(self)
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}

/// Corrected [`UCTUnitActions`]: standard UCT exploration term and
/// zero-visit/NaN-safe selection.
pub struct UCTUnitActionsFixed {
    pub inner: UCTUnitActions,
}

impl UCTUnitActionsFixed {
    fn from_inner(inner: UCTUnitActions) -> Self {
        Self {
            inner: inner.with_fixes(MctsFixes::ALL),
        }
    }

    pub fn new(iterations: i32) -> Self {
        Self::from_inner(UCTUnitActions::new(iterations))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        available_time: i32,
        available_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        seed: i64,
    ) -> Self {
        Self::from_inner(UCTUnitActions::with_parameters(
            available_time,
            available_playouts,
            lookahead,
            max_depth,
            policy,
            evaluation,
            seed,
        ))
    }

    pub fn java_default_with_seed(seed: i64) -> Self {
        Self::from_inner(UCTUnitActions::java_default_with_seed(seed))
    }
}

impl std::ops::Deref for UCTUnitActionsFixed {
    type Target = UCTUnitActions;
    fn deref(&self) -> &UCTUnitActions {
        &self.inner
    }
}

impl std::ops::DerefMut for UCTUnitActionsFixed {
    fn deref_mut(&mut self) -> &mut UCTUnitActions {
        &mut self.inner
    }
}

impl AI for UCTUnitActionsFixed {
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
        "UCTUnitActionsFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }
}

impl AIWithComputationBudget for UCTUnitActionsFixed {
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

impl InterruptibleAI for UCTUnitActionsFixed {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.inner.start_new_computation(player, gs);
        Ok(())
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
