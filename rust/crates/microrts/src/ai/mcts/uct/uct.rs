//! `ai.mcts.uct.UCT` and `ai.mcts.uct.UCTNode`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::action::PlayerActionGenerator;
use crate::ai::core::{
    AIWithComputationBudget, InterruptibleAI, ParameterSpecification, ParameterType, ParameterValue,
};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::{
    advance_to_playable, default_evaluation, discount, is_game_over, simulate_lookahead,
    tree_capacity, MCTSNode, MctsFixes,
};
use crate::ai::{RandomBiasedAI, AI};
use crate::error::Result;
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::PlayerAction;

/// Java's `UCTNode`.
pub struct UCTNode {
    pub base: MCTSNode,
    pub has_more_actions: bool,
    pub move_generator: Option<PlayerActionGenerator>,
    pub evaluation_bound: f32,
}

impl UCTNode {
    /// Java's exploration constant (`UCTNode.C`).
    pub const C: f32 = 0.05;

    pub fn new(
        maxplayer: i32,
        minplayer: i32,
        gs: GameState,
        parent: Option<usize>,
        depth: i32,
        evaluation_bound: f32,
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
            evaluation_bound,
        })
    }

    /// Java's `childValue` for `UCTNode`.
    pub fn child_value(&self, child: &UCTNode, parent_visit_count: i32, parent_type: i32) -> f64 {
        let mut exploitation = child.base.accum_evaluation / child.base.visit_count as f64;
        let exploration = ((parent_visit_count as f64).ln() / child.base.visit_count as f64).sqrt();
        if parent_type == 0 {
            exploitation = (self.evaluation_bound as f64 + exploitation)
                / (2.0 * self.evaluation_bound as f64);
        } else {
            exploitation = (self.evaluation_bound as f64 - exploitation)
                / (2.0 * self.evaluation_bound as f64);
        }
        Self::C as f64 * exploitation + exploration
    }

    /// Corrected `childValue`: zero-visit children get infinite priority and
    /// unvisited parents cannot produce `sqrt(log(0)) == NaN`.
    pub fn child_value_fixed(
        &self,
        child: &UCTNode,
        parent_visit_count: i32,
        parent_type: i32,
    ) -> f64 {
        uct_child_score(
            child.base.accum_evaluation,
            child.base.visit_count,
            parent_type,
            self.evaluation_bound as f64,
            2.0 * self.evaluation_bound as f64,
            UCTNode::C as f64,
            if parent_visit_count > 0 {
                (parent_visit_count as f64).ln()
            } else {
                0.0
            },
            true,
        )
    }
}

/// `UCTNode.childValue` with the parent-derived values hoisted out of the child
/// loop. The arithmetic is evaluated in exactly the same order as
/// [`UCTNode::child_value`], so scores are bit-identical.
#[inline]
fn uct_child_score(
    child_accum_evaluation: f64,
    child_visit_count: i32,
    parent_type: i32,
    evaluation_bound: f64,
    two_evaluation_bound: f64,
    c: f64,
    ln_parent_visits: f64,
    fixed: bool,
) -> f64 {
    let (mut exploitation, exploration) = if fixed && child_visit_count <= 0 {
        // An unvisited child has unknown value; standard UCT explores it
        // first. Returning infinity also prevents 0/0 from becoming NaN.
        (0.0, f64::INFINITY)
    } else {
        (
            child_accum_evaluation / child_visit_count as f64,
            (ln_parent_visits / child_visit_count as f64).sqrt(),
        )
    };
    if parent_type == 0 {
        exploitation = (evaluation_bound + exploitation) / two_evaluation_bound;
    } else {
        exploitation = (evaluation_bound - exploitation) / two_evaluation_bound;
    }
    c * exploitation + exploration
}

fn uct_select_leaf(
    nodes: &mut Vec<UCTNode>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    cutoff_time: Option<Instant>,
    max_depth: i32,
    fixes: MctsFixes,
) -> Result<Option<usize>> {
    if nodes[node_index].base.depth >= max_depth {
        return Ok(Some(node_index));
    }

    if nodes[node_index].has_more_actions {
        if nodes[node_index].move_generator.is_none() {
            return Ok(Some(node_index));
        }
        let action = nodes[node_index]
            .move_generator
            .as_mut()
            .expect("move generator checked above")
            .get_next_action(cutoff_time);
        if let Some(mut action) = action {
            let depth = nodes[node_index].base.depth + 1;
            let bound = nodes[node_index].evaluation_bound;
            let gs2 = nodes[node_index].base.gs.clone_issue(&mut action);
            let child = UCTNode::new(maxplayer, minplayer, gs2, Some(node_index), depth, bound)?;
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
            return Ok(Some(child_index));
        }
        nodes[node_index].has_more_actions = false;
    }

    let parent_type = nodes[node_index].base.node_type;
    let parent_visits = nodes[node_index].base.visit_count;
    let evaluation_bound = nodes[node_index].evaluation_bound as f64;
    let two_evaluation_bound = 2.0 * evaluation_bound;
    let c = UCTNode::C as f64;
    let ln_parent_visits = if fixes.zero_division && parent_visits <= 0 {
        0.0
    } else {
        (parent_visits as f64).ln()
    };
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
            let mut best_score = uct_child_score(
                nodes[first].base.accum_evaluation,
                nodes[first].base.visit_count,
                parent_type,
                evaluation_bound,
                two_evaluation_bound,
                c,
                ln_parent_visits,
                fixes.zero_division,
            );
            for &child_index in rest {
                let tmp = uct_child_score(
                    nodes[child_index].base.accum_evaluation,
                    nodes[child_index].base.visit_count,
                    parent_type,
                    evaluation_bound,
                    two_evaluation_bound,
                    c,
                    ln_parent_visits,
                    fixes.zero_division,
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
        Some(child) => uct_select_leaf(
            nodes,
            child,
            maxplayer,
            minplayer,
            cutoff_time,
            max_depth,
            fixes,
        ),
    }
}

/// Java's `ai.mcts.uct.UCT`.
pub struct UCT {
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub max_simulation_time: i32,
    pub max_tree_depth: i32,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub playout_policy: Box<dyn AI>,
    pub rng: JavaRandom,
    pub seed: i64,
    pub gs_to_start_from: Option<GameState>,
    pub tree: Option<Vec<UCTNode>>,
    pub total_runs: i64,
    pub total_cycles_executed: i64,
    pub total_actions_issued: i64,
    pub total_runs_this_move: i64,
    pub player_for_this_computation: i32,
    pub fixes: MctsFixes,
}

impl UCT {
    /// Rust convenience constructor used by the pre-existing tests. Maps to the
    /// Java parameter set `(-1, iterations, lookahead, 10, RandomBiasedAI,
    /// SimpleSqrtEvaluationFunction3)`.
    pub fn new(iterations: i32, lookahead: i32) -> Self {
        Self::with_parameters(
            -1,
            iterations,
            lookahead,
            10,
            Box::new(RandomBiasedAI::new(0)),
            default_evaluation(),
            0,
        )
    }

    /// Faithful Java parameter constructor, plus an explicit seed for the
    /// unseedable `Random` fields.
    pub fn with_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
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
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_runs_this_move: 0,
            player_for_this_computation: 0,
            fixes: MctsFixes::FAITHFUL,
        }
    }

    /// Enables the requested corrections on an existing controller.
    pub fn with_fixes(mut self, fixes: MctsFixes) -> Self {
        self.fixes = fixes;
        self
    }

    /// Java's `UCT(UnitTypeTable)` defaults, with a controllable seed.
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
        self.total_runs_this_move = 0;
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        let evaluation_bound = self.evaluation.upper_bound(&gs);
        self.player_for_this_computation = player;
        let root = UCTNode::new(player, 1 - player, gs.clone(), None, 0, evaluation_bound)?;
        let mut tree = Vec::with_capacity(tree_capacity(self.iterations));
        tree.push(root);
        self.tree = Some(tree);
        self.gs_to_start_from = Some(gs);
        self.total_runs_this_move = 0;
        Ok(())
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        let start = Instant::now();
        let fixed = self.fixes.uct_iteration_budget;
        // Java treats a non-positive time budget as "unlimited"; the corrected
        // path follows the other MCTS controllers and treats 0 as an immediate
        // (one-playout) stop, so a zero budget cannot hang.
        let cut_off_time = if fixed {
            if self.time_budget_ms >= 0 {
                Some(start + Duration::from_millis(self.time_budget_ms as u64))
            } else {
                None
            }
        } else if self.time_budget_ms > 0 {
            Some(start + Duration::from_millis(self.time_budget_ms as u64))
        } else {
            None
        };
        let mut playouts = 0;
        loop {
            if let Some(cutoff) = cut_off_time {
                if (!fixed || playouts > 0) && Instant::now() > cutoff {
                    break;
                }
            }
            if fixed {
                // Exactly `ITERATIONS_BUDGET` runs for a positive budget; a
                // zero budget still performs one playout like the other MCTS
                // controllers, and -1 means unlimited.
                if self.iterations >= 0 && playouts > 0 && playouts >= self.iterations {
                    break;
                }
            } else if self.iterations > 0 && playouts > self.iterations {
                // Java uses `>` here, so a positive budget allows budget + 1 runs.
                break;
            }
            self.monte_carlo_run(self.player_for_this_computation, cut_off_time)?;
            playouts += 1;
        }
        self.total_cycles_executed += 1;
        Ok(())
    }

    pub fn monte_carlo_run(&mut self, player: i32, cut_off_time: Option<Instant>) -> Result<f64> {
        let leaf = {
            let nodes = self.tree.as_mut().expect("search started");
            uct_select_leaf(
                nodes,
                0,
                player,
                1 - player,
                cut_off_time,
                self.max_tree_depth,
                self.fixes,
            )?
        };
        let Some(leaf) = leaf else {
            eprintln!("UCT: claims there are no more leafs to explore...");
            return Ok(0.0);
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
        let mut most_visited: Option<usize> = None;
        for (index, child_index) in children.iter().enumerate() {
            let child = &nodes[*child_index];
            let better = match most_visited {
                None => true,
                Some(best_index) => {
                    let best = &nodes[best_index];
                    child.base.visit_count > best.base.visit_count
                        || (child.base.visit_count == best.base.visit_count
                            && child.base.accum_evaluation > best.base.accum_evaluation)
                }
            };
            if better {
                most_visited = Some(*child_index);
                most_visited_index = Some(index);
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

    /// Java's public `getBestActionEvaluation`.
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
            fixes: self.fixes,
        }
    }
}

impl AI for UCT {
    fn reset(&mut self) {
        self.reset_search();
        // Java does not reseed its Random; a fixed seed is reset here so seeded
        // Rust runs remain reproducible after `reset`.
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
            "UCT"
        } else {
            "UCTFixed"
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

    fn statistics_string(&self) -> Option<String> {
        Some(format!(
            "Average runs per cycle: {}, Average runs per action: {}",
            self.total_runs as f64 / self.total_cycles_executed as f64,
            self.total_runs as f64 / self.total_actions_issued as f64
        ))
    }
}

impl AIWithComputationBudget for UCT {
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

impl InterruptibleAI for UCT {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        UCT::start_new_computation(self, player, gs)
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        UCT::compute_during_one_game_frame(self)
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        UCT::get_best_action_so_far(self)
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}

impl std::fmt::Display for UCT {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "UCT({}, {}, {}, {}, {}, {})",
            self.time_budget_ms,
            self.iterations,
            self.max_simulation_time,
            self.max_tree_depth,
            self.playout_policy.name(),
            self.evaluation.name()
        )
    }
}

/// Accessors matching Java's public fields/getters.
impl UCT {
    pub fn get_playout_lookahead(&self) -> i32 {
        self.max_simulation_time
    }
    pub fn set_playout_lookahead(&mut self, value: i32) {
        self.max_simulation_time = value;
    }
    pub fn get_max_tree_depth(&self) -> i32 {
        self.max_tree_depth
    }
    pub fn set_max_tree_depth(&mut self, value: i32) {
        self.max_tree_depth = value;
    }
    pub fn get_default_policy(&self) -> &dyn AI {
        self.playout_policy.as_ref()
    }
    pub fn set_default_policy(&mut self, policy: Box<dyn AI>) {
        self.playout_policy = policy;
    }
    pub fn get_evaluation_function(&self) -> &Arc<dyn EvaluationFunction> {
        &self.evaluation
    }
    pub fn set_evaluation_function(&mut self, evaluation: Arc<dyn EvaluationFunction>) {
        self.evaluation = evaluation;
    }
}

/// Corrected [`UCT`]: exact iteration budget, zero-budget safety, and
/// zero-visit/NaN-safe selection.
pub struct UCTFixed {
    pub inner: UCT,
}

impl UCTFixed {
    fn from_inner(inner: UCT) -> Self {
        Self {
            inner: inner.with_fixes(MctsFixes::ALL),
        }
    }

    pub fn new(iterations: i32, lookahead: i32) -> Self {
        Self::from_inner(UCT::new(iterations, lookahead))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        seed: i64,
    ) -> Self {
        Self::from_inner(UCT::with_parameters(
            available_time,
            max_playouts,
            lookahead,
            max_depth,
            policy,
            evaluation,
            seed,
        ))
    }

    pub fn java_default_with_seed(seed: i64) -> Self {
        Self::from_inner(UCT::java_default_with_seed(seed))
    }
}

impl std::ops::Deref for UCTFixed {
    type Target = UCT;
    fn deref(&self) -> &UCT {
        &self.inner
    }
}

impl std::ops::DerefMut for UCTFixed {
    fn deref_mut(&mut self) -> &mut UCT {
        &mut self.inner
    }
}

impl AI for UCTFixed {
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
        "UCTFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }

    fn pre_game_analysis(&mut self, gs: &GameState, milliseconds: i64) -> Result<()> {
        self.inner.pre_game_analysis(gs, milliseconds)
    }
}

impl AIWithComputationBudget for UCTFixed {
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

impl InterruptibleAI for UCTFixed {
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

impl std::fmt::Display for UCTFixed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "UCTFixed({})", self.inner)
    }
}
