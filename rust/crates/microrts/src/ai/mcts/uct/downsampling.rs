//! `ai.mcts.uct.DownsamplingUCT` and `ai.mcts.uct.DownsamplingUCTNode`.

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

/// Java's `DownsamplingUCTNode`.
pub struct DownsamplingUCTNode {
    pub base: MCTSNode,
    pub has_more_actions: bool,
    pub move_generator: Option<PlayerActionGenerator>,
    pub evaluation_bound: f32,
}

impl DownsamplingUCTNode {
    pub const C: f32 = 0.05;

    pub fn new(
        maxplayer: i32,
        minplayer: i32,
        gs: GameState,
        parent: Option<usize>,
        depth: i32,
        max_actions: i64,
        evaluation_bound: f32,
    ) -> Result<Self> {
        let _ = max_actions; // only used during selection, like the Java constructor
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
        } else if base.gs.can_execute_any_action(minplayer) {
            base.node_type = 1;
            let mut generator = PlayerActionGenerator::new(&base.gs, minplayer, 10)?;
            generator.randomize_order();
            move_generator = Some(generator);
        } else {
            base.node_type = -1;
            eprintln!("RTMCTSNode: This should not have happened...");
        }

        Ok(Self {
            base,
            has_more_actions: true,
            move_generator,
            evaluation_bound,
        })
    }
}

/// `DownsamplingUCTNode`'s inline bandit score with the parent-derived values
/// hoisted out of the child loop. Arithmetic order is unchanged.
#[inline]
fn downsampling_child_score(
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
    exploitation = if parent_type == 0 {
        (exploitation + evaluation_bound) / two_evaluation_bound
    } else {
        -(exploitation - evaluation_bound) / two_evaluation_bound
    };
    c * exploitation + exploration
}

fn downsampling_select_leaf(
    nodes: &mut Vec<DownsamplingUCTNode>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    max_actions: i64,
    cutoff_time: Option<Instant>,
    max_depth: i32,
    rng: &mut JavaRandom,
) -> Result<Option<usize>> {
    if nodes[node_index].base.depth >= max_depth {
        return Ok(Some(node_index));
    }

    // Downsample the number of actions on first expansion.
    if nodes[node_index].move_generator.is_some() && nodes[node_index].base.actions.is_none() {
        let mut actions: Vec<PlayerAction> = Vec::new();
        let max_actions_usize = max_actions.max(0) as usize;
        {
            let generator = nodes[node_index]
                .move_generator
                .as_mut()
                .expect("move generator checked above");
            let double_max = (max_actions as i128) * 2;
            if generator.get_size() as i128 > double_max {
                for _ in 0..max_actions_usize {
                    actions.push(generator.get_random());
                }
            } else {
                let mut count: i64 = 0;
                loop {
                    let pa = generator.get_next_action(cutoff_time);
                    let Some(pa) = pa else { break };
                    actions.push(pa);
                    count += 1;
                    if count as i128 >= double_max {
                        break;
                    }
                }
                while actions.len() > max_actions_usize {
                    let index = rng.next_int(actions.len() as i32) as usize;
                    actions.remove(index);
                }
            }
        }
        nodes[node_index].base.actions = Some(actions);
        nodes[node_index].base.children = Some(Vec::new());
    }

    if nodes[node_index].has_more_actions {
        if nodes[node_index].move_generator.is_none() {
            return Ok(Some(node_index));
        }
        let action_count = nodes[node_index]
            .base
            .actions
            .as_ref()
            .map(Vec::len)
            .unwrap_or(0);
        let child_count = nodes[node_index]
            .base
            .children
            .as_ref()
            .map(Vec::len)
            .unwrap_or(0);
        if child_count >= action_count {
            nodes[node_index].has_more_actions = false;
        } else {
            let mut action = nodes[node_index]
                .base
                .actions
                .as_ref()
                .expect("actions initialized")[child_count]
                .clone();
            let depth = nodes[node_index].base.depth + 1;
            let bound = nodes[node_index].evaluation_bound;
            let gs2 = nodes[node_index].base.gs.clone_issue(&mut action);
            let child = DownsamplingUCTNode::new(
                maxplayer,
                minplayer,
                gs2,
                Some(node_index),
                depth,
                max_actions,
                bound,
            )?;
            let child_index = nodes.len();
            nodes.push(child);
            nodes[node_index]
                .base
                .children
                .as_mut()
                .expect("children initialized")
                .push(child_index);
            return Ok(Some(child_index));
        }
    }

    // Bandit policy.
    let node_type = nodes[node_index].base.node_type;
    let bound = nodes[node_index].evaluation_bound as f64;
    let two_bound = 2.0 * bound;
    let parent_visits = nodes[node_index].base.visit_count as f64;
    let ln_parent_visits = parent_visits.ln();
    let c = DownsamplingUCTNode::C as f64;
    let mut best = None;
    {
        // Borrow the child list directly instead of cloning it every visit.
        let children = nodes[node_index]
            .base
            .children
            .as_ref()
            .expect("non-terminal node has children");
        if let Some((&first, rest)) = children.split_first() {
            let mut best_index = first;
            let mut best_score = downsampling_child_score(
                nodes[first].base.accum_evaluation,
                nodes[first].base.visit_count,
                node_type,
                bound,
                two_bound,
                c,
                ln_parent_visits,
            );
            for &child_index in rest {
                let tmp = downsampling_child_score(
                    nodes[child_index].base.accum_evaluation,
                    nodes[child_index].base.visit_count,
                    node_type,
                    bound,
                    two_bound,
                    c,
                    ln_parent_visits,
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
        None => Ok(Some(node_index)),
        Some(child) => downsampling_select_leaf(
            nodes,
            child,
            maxplayer,
            minplayer,
            max_actions,
            cutoff_time,
            max_depth,
            rng,
        ),
    }
}

/// Java's `ai.mcts.uct.DownsamplingUCT`.
pub struct DownsamplingUCT {
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub max_actions: i64,
    pub max_simulation_time: i32,
    pub max_tree_depth: i32,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub playout_policy: Box<dyn AI>,
    pub rng: JavaRandom,
    pub seed: i64,
    pub gs_to_start_from: Option<GameState>,
    pub tree: Option<Vec<DownsamplingUCTNode>>,
    pub total_runs: i64,
    pub total_cycles_executed: i64,
    pub total_actions_issued: i64,
    pub player_for_this_computation: i32,
}

impl DownsamplingUCT {
    /// Rust convenience constructor for the name-only tests; registry users get
    /// the Java `DownsamplingUCT(UnitTypeTable)` defaults via
    /// [`Self::java_default_with_seed`].
    pub fn new(iterations: i32) -> Self {
        Self::with_parameters(
            -1,
            iterations,
            100,
            100,
            10,
            Box::new(RandomBiasedAI::new(0)),
            default_evaluation(),
            0,
        )
    }

    pub fn with_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_actions: i64,
        max_depth: i32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        seed: i64,
    ) -> Self {
        Self {
            time_budget_ms: available_time,
            iterations: max_playouts,
            max_actions,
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
        }
    }

    pub fn java_default_with_seed(seed: i64) -> Self {
        Self::with_parameters(
            100,
            -1,
            100,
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

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        let evaluation_bound = self.evaluation.upper_bound(&gs);
        self.player_for_this_computation = player;
        let root = DownsamplingUCTNode::new(
            player,
            1 - player,
            gs.clone(),
            None,
            0,
            self.max_actions,
            evaluation_bound,
        )?;
        let mut tree = Vec::with_capacity(tree_capacity(self.iterations));
        tree.push(root);
        self.tree = Some(tree);
        self.gs_to_start_from = Some(gs);
        Ok(())
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        let start = Instant::now();
        let cut_off_time = if self.time_budget_ms > 0 {
            Some(start + Duration::from_millis(self.time_budget_ms as u64))
        } else {
            None
        };
        let mut count = 0i64;
        loop {
            let leaf = {
                let nodes = self.tree.as_mut().expect("search started");
                downsampling_select_leaf(
                    nodes,
                    0,
                    self.player_for_this_computation,
                    1 - self.player_for_this_computation,
                    self.max_actions,
                    cut_off_time,
                    self.max_tree_depth,
                    &mut self.rng,
                )?
            };

            match leaf {
                Some(leaf) => {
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
                }
                None => {
                    eprintln!("DownsamplingUCT: claims there are no more leafs to explore...");
                    break;
                }
            }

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
        let root = &nodes[0];
        let Some(children) = &root.base.children else {
            // Java throws a NullPointerException for a terminal root; return an
            // empty action instead and document the divergence.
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

        match most_visited_index {
            Some(index) => Ok(root
                .base
                .actions
                .as_ref()
                .and_then(|actions| actions.get(index))
                .cloned()
                .unwrap_or_default()),
            None => {
                eprintln!(
                    "DownsamplingUCT.getBestActionSoFar: mostVisitedIdx == -1!!! tree.children.size() = {}",
                    children.len()
                );
                match &self.tree.as_ref().expect("search started")[0].move_generator {
                    Some(generator) => Ok(generator.get_random()),
                    None => Ok(PlayerAction::new()),
                }
            }
        }
    }

    fn clone_internal(&self) -> Self {
        Self {
            time_budget_ms: self.time_budget_ms,
            iterations: self.iterations,
            max_actions: self.max_actions,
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
        }
    }
}

impl AI for DownsamplingUCT {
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
        "DownsamplingUCT"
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
                "MaxActions",
                ParameterType::Long,
                ParameterValue::Int(self.max_actions),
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

impl AIWithComputationBudget for DownsamplingUCT {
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

impl InterruptibleAI for DownsamplingUCT {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        DownsamplingUCT::start_new_computation(self, player, gs)
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        DownsamplingUCT::compute_during_one_game_frame(self)
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        DownsamplingUCT::get_best_action_so_far(self)
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}
