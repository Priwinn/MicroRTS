//! `ai.minimax.ABCD`: alpha-beta considering durations, plus its
//! iterative-deepening variant.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::action::{PlayerAction, PlayerActionGenerator};
use crate::ai::evaluation::{EvaluationFunction, VICTORY};
use crate::ai::minimax::java_evaluation::SimpleSqrtEvaluationFunction3;
use crate::ai::minimax::rt_minimax::{clone_issue_keeping_action, shallow_clone};
use crate::ai::minimax::worker_rush_playout::WorkerRushPlayout;
use crate::ai::minimax::MiniMaxResult;
use crate::ai::{
    AIWithComputationBudget, InterruptibleAI, ParameterSpecification, ParameterType,
    ParameterValue, AI,
};
use crate::error::Result;
use crate::state::GameState;
use crate::units::UnitTypeTable;

/// `ABCDNode`: explicit-stack node for `IDABCD`.
pub struct ABCDNode {
    /// -1: unknown, 0: max, 1: min, 2: simulation.
    pub node_type: i32,
    pub depth: i32,
    pub gs: GameState,
    pub actions: Option<PlayerActionGenerator>,
    pub alpha: f32,
    pub beta: f32,
    pub best: Option<(Option<PlayerAction>, f32)>,
    /// The unmutated action that produced the child currently on top of the
    /// stack (max/min nodes only). Kept on the node instead of cloning every
    /// candidate into the generator's `last_action`.
    pub pending_action: Option<PlayerAction>,
    pub next_player_in_simultaneous_node: i32,
}

impl ABCDNode {
    pub fn new(
        node_type: i32,
        depth: i32,
        gs: GameState,
        alpha: f32,
        beta: f32,
        next_player_in_simultaneous_node: i32,
    ) -> Self {
        Self {
            node_type,
            depth,
            gs,
            actions: None,
            alpha,
            beta,
            best: None,
            pending_action: None,
            next_player_in_simultaneous_node,
        }
    }
}

fn deadline(start: Instant, milliseconds: i32) -> Instant {
    if milliseconds >= 0 {
        start + Duration::from_millis(milliseconds as u64)
    } else {
        start - Duration::from_millis((-milliseconds) as u64)
    }
}

/// Advance the simultaneous-node player after a move.
///
/// Java only flips the flag when both players can execute in the same node.
/// When only the player who is due can move (the other is still in a
/// multi-cycle action), the flag must also advance; otherwise that player gets
/// another move at the next simultaneous node. `next_player` is an absolute
/// player id for [`ABCD`] and a relative 0=max/1=min tag for [`IDABCD`]; the
/// rule is identical in both domains.
#[inline]
pub(crate) fn update_next_player_in_simultaneous_node(
    next_player: i32,
    to_move: i32,
    both_can_execute: bool,
    fixed: bool,
) -> i32 {
    if both_can_execute || (fixed && to_move == next_player) {
        1 - next_player
    } else {
        next_player
    }
}

/// `ABCD`: alpha-beta with durations and a WorkerRush playout at the leaves.
pub struct ABCD {
    pub max_depth: i32,
    pub playout_ai: Box<dyn AI>,
    pub max_playout_time: i32,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub default_none_duration: i32,
    /// `true` when `playout_ai` is the built-in `WorkerRushPlayout`, whose
    /// `get_action` always fills an action for every free unit of its player.
    /// The playout loop can then issue and cycle in one step instead of
    /// re-testing `is_complete` on the next iteration. Custom playout AIs keep
    /// the literal Java loop shape.
    playout_fills_actions: bool,
    /// Reused destination for the leaf playout state: `Clone::clone_from`
    /// keeps the unit/player/assignment allocations instead of rebuilding them
    /// for every playout.
    playout_state: Option<GameState>,
    /// Concrete template for the built-in playout, used by the allocation-free
    /// playout loop (`get_action_into`). `None` for custom playout AIs.
    builtin_playout: Option<WorkerRushPlayout>,
    /// Opt into the `ABCDFixed` simultaneous-player bookkeeping.
    fixed: bool,
    // Statistics, reset per search in the same order as Java.
    pub n_leaves: i32,
    pub n_nodes: i32,
    pub max_depth_so_far: i32,
    pub max_branching_so_far: u64,
    pub max_leaves_so_far: u64,
    pub max_nodes_so_far: u64,
}

impl ABCD {
    /// Java's `ABCD(UnitTypeTable)`: depth 4, WorkerRush playout, 100-cycle
    /// playout horizon, `SimpleSqrtEvaluationFunction3`.
    pub fn new() -> Self {
        let utt = UnitTypeTable::new(
            crate::units::VERSION_ORIGINAL,
            crate::units::MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH,
        );
        Self::with_utt(&utt)
    }

    /// Constructor matching the Java `UnitTypeTable` signature.
    pub fn with_utt(utt: &UnitTypeTable) -> Self {
        let playout = WorkerRushPlayout::new(utt.clone());
        let mut ai = Self::with_playout(
            4,
            Box::new(playout.clone_playout()),
            100,
            Arc::new(SimpleSqrtEvaluationFunction3::new()),
        );
        ai.playout_fills_actions = true;
        ai.builtin_playout = Some(playout);
        ai
    }

    /// Java defaults with an explicit depth/playout horizon, used by the
    /// equivalence harness to keep per-cycle cost bounded.
    pub fn with_limits(utt: &UnitTypeTable, max_depth: i32, max_playout_time: i32) -> Self {
        let playout = WorkerRushPlayout::new(utt.clone());
        let mut ai = Self::with_playout(
            max_depth,
            Box::new(playout.clone_playout()),
            max_playout_time,
            Arc::new(SimpleSqrtEvaluationFunction3::new()),
        );
        ai.playout_fills_actions = true;
        ai.builtin_playout = Some(playout);
        ai
    }

    pub fn with_playout(
        max_depth: i32,
        playout_ai: Box<dyn AI>,
        max_playout_time: i32,
        evaluation: Arc<dyn EvaluationFunction>,
    ) -> Self {
        Self {
            max_depth,
            playout_ai,
            max_playout_time,
            evaluation,
            default_none_duration: 8,
            playout_fills_actions: false,
            playout_state: None,
            builtin_playout: None,
            fixed: false,
            n_leaves: 0,
            n_nodes: 0,
            max_depth_so_far: 0,
            max_branching_so_far: 0,
            max_leaves_so_far: 0,
            max_nodes_so_far: 0,
        }
    }

    fn playout(&mut self, gs: &GameState, maxplayer: i32, minplayer: i32) -> Result<MiniMaxResult> {
        let mut gs2 = match self.playout_state.take() {
            Some(mut scratch) => {
                scratch.clone_from(gs);
                scratch
            }
            None => gs.clone(),
        };
        let time_out = gs2.get_time() + self.max_playout_time;
        let builtin_pair = if self.playout_fills_actions {
            self.builtin_playout
                .as_ref()
                .map(|template| (template.clone_playout(), template.clone_playout()))
        } else {
            None
        };
        if let Some((mut playout_ai1, mut playout_ai2)) = builtin_pair {
            // Built-in WorkerRush fills an action for every free unit, so after
            // issuing both players every unit is assigned and `cycle` is the
            // next step. The shared action buffer keeps this loop
            // allocation-free.
            let mut action = PlayerAction::new();
            let mut gameover = false;
            while !gameover && gs2.get_time() < time_out {
                if !gs2.is_complete() {
                    playout_ai1.get_action_into(0, &gs2, &mut action)?;
                    gs2.issue(&mut action);
                    playout_ai2.get_action_into(1, &gs2, &mut action)?;
                    gs2.issue(&mut action);
                }
                gameover = gs2.cycle()?;
            }
        } else {
            // Literal Java loop shape for custom playout AIs.
            let mut playout_ai1 = self.playout_ai.clone();
            let mut playout_ai2 = self.playout_ai.clone();
            let mut gameover = false;
            while !gameover && gs2.get_time() < time_out {
                if gs2.is_complete() {
                    gameover = gs2.cycle()?;
                } else {
                    let mut pa1 = playout_ai1.get_action(0, &gs2)?;
                    gs2.issue(&mut pa1);
                    let mut pa2 = playout_ai2.get_action(1, &gs2)?;
                    gs2.issue(&mut pa2);
                }
            }
        }
        let evaluation = self.evaluation.evaluate(maxplayer, minplayer, &gs2);
        self.playout_state = Some(gs2);
        // Java keeps `gs2` in the result, but ABCD never reads it back. The
        // scratch state above owns it now, so no state is carried through the
        // recursion in `best`.
        Ok(MiniMaxResult::new(None, evaluation, None))
    }

    /// Java's `ABCD(player, gs, depthLeft)` wrapper.
    pub fn abcd_search(
        &mut self,
        player: i32,
        gs: &GameState,
        depth_left: i32,
    ) -> Result<PlayerAction> {
        if self.n_leaves as u64 > self.max_leaves_so_far {
            self.max_leaves_so_far = self.n_leaves as u64;
        }
        if self.n_nodes as u64 > self.max_nodes_so_far {
            self.max_nodes_so_far = self.n_nodes as u64;
        }
        self.n_leaves = 0;
        self.n_nodes = 0;
        let result = self.abcd(
            gs,
            player,
            1 - player,
            -VICTORY,
            VICTORY,
            depth_left,
            player,
        )?;
        Ok(result.action.unwrap_or_default())
    }

    #[allow(clippy::too_many_arguments)]
    fn abcd(
        &mut self,
        gs: &GameState,
        maxplayer: i32,
        minplayer: i32,
        alpha: f32,
        beta: f32,
        depth_left: i32,
        mut next_player_in_simultaneous_node: i32,
    ) -> Result<MiniMaxResult> {
        self.n_nodes += 1;

        if depth_left <= 0 || gs.winner() != -1 {
            self.n_leaves += 1;
            return self.playout(gs, maxplayer, minplayer);
        }

        let can_max = gs.can_execute_any_action(maxplayer);
        let can_min = gs.can_execute_any_action(minplayer);
        let both_can_execute = can_max && can_min;
        let mut to_move = -1;
        if both_can_execute {
            to_move = next_player_in_simultaneous_node;
        } else if can_max {
            to_move = maxplayer;
        } else if can_min {
            to_move = minplayer;
        }
        next_player_in_simultaneous_node = update_next_player_in_simultaneous_node(
            next_player_in_simultaneous_node,
            to_move,
            both_can_execute,
            self.fixed,
        );

        if to_move == maxplayer {
            let mut actions = PlayerActionGenerator::new(gs, maxplayer, 10)
                .expect("max node requires executable actions");
            let l = actions.get_size() as u64;
            if l > self.max_branching_so_far {
                self.max_branching_so_far = l;
            }
            let mut best: Option<MiniMaxResult> = None;
            let mut alpha = alpha;
            loop {
                let next = actions.get_next_action_owned(None);
                let Some(mut next) = next else {
                    break;
                };
                let gs2 = gs.clone_issue(&mut next);
                let mut tmp = self.abcd(
                    &gs2,
                    maxplayer,
                    minplayer,
                    alpha,
                    beta,
                    depth_left - 1,
                    next_player_in_simultaneous_node,
                )?;
                alpha = alpha.max(tmp.evaluation);
                if best
                    .as_ref()
                    .is_none_or(|current| tmp.evaluation > current.evaluation)
                {
                    tmp.action = Some(next);
                    best = Some(tmp);
                }
                if beta <= alpha {
                    return Ok(best.unwrap());
                }
            }
            Ok(best.expect("max node without actions"))
        } else if to_move == minplayer {
            let mut actions = PlayerActionGenerator::new(gs, minplayer, 10)
                .expect("min node requires executable actions");
            let l = actions.get_size() as u64;
            if l > self.max_branching_so_far {
                self.max_branching_so_far = l;
            }
            let mut best: Option<MiniMaxResult> = None;
            let mut beta = beta;
            loop {
                let next = actions.get_next_action_owned(None);
                let Some(mut next) = next else {
                    break;
                };
                let gs2 = gs.clone_issue(&mut next);
                let mut tmp = self.abcd(
                    &gs2,
                    maxplayer,
                    minplayer,
                    alpha,
                    beta,
                    depth_left - 1,
                    next_player_in_simultaneous_node,
                )?;
                beta = beta.min(tmp.evaluation);
                if best
                    .as_ref()
                    .is_none_or(|current| tmp.evaluation < current.evaluation)
                {
                    tmp.action = Some(next);
                    best = Some(tmp);
                }
                if beta <= alpha {
                    return Ok(best.unwrap());
                }
            }
            Ok(best.expect("min node without actions"))
        } else {
            let mut gs2 = gs.clone();
            while gs2.winner() == -1
                && !gs2.gameover()
                && !gs2.can_execute_any_action(maxplayer)
                && !gs2.can_execute_any_action(minplayer)
            {
                if gs2.cycle().is_err() {
                    break;
                }
            }
            // Java would recurse forever when the state is gameover without a
            // winner (both players eliminated). Treat that as a leaf instead.
            if gs2.gameover() && gs2.winner() == -1 {
                self.n_leaves += 1;
                return self.playout(&gs2, maxplayer, minplayer);
            }
            self.abcd(
                &gs2,
                maxplayer,
                minplayer,
                alpha,
                beta,
                depth_left,
                next_player_in_simultaneous_node,
            )
        }
    }
}

impl Default for ABCD {
    fn default() -> Self {
        Self::new()
    }
}

impl AI for ABCD {
    fn reset(&mut self) {
        self.max_depth_so_far = 0;
        self.max_branching_so_far = 0;
        self.max_leaves_so_far = 0;
        self.max_nodes_so_far = 0;
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) && gs.winner() == -1 {
            let mut pa = self.abcd_search(player, gs, self.max_depth)?;
            pa.fill_with_nones(gs, player, self.default_none_duration);
            Ok(pa)
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        let mut ai = Self::with_playout(
            self.max_depth,
            self.playout_ai.clone(),
            self.max_playout_time,
            Arc::clone(&self.evaluation),
        );
        ai.playout_fills_actions = self.playout_fills_actions;
        ai.builtin_playout = self
            .builtin_playout
            .as_ref()
            .map(|playout| playout.clone_playout());
        Box::new(ai)
    }

    fn name(&self) -> &'static str {
        "ABCD"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new(
                "MaxDepth",
                ParameterType::Int,
                ParameterValue::Int(self.max_depth as i64),
            ),
            ParameterSpecification::new(
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(self.max_playout_time as i64),
            ),
            ParameterSpecification::new(
                "PlayoutAI",
                ParameterType::String,
                ParameterValue::String(self.playout_ai.name().to_string()),
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::String,
                ParameterValue::String(self.evaluation.name().to_string()),
            ),
        ]
    }
}

/// `IDABCD`: iterative-deepening ABCD with random action ordering.
pub struct IDABCD {
    pub max_depth: i32,
    pub avg_depth_so_far: i32,
    pub count_depth_so_far: i32,
    pub avg_branching_so_far: i64,
    pub count_branching_so_far: i32,
    pub avg_leaves_so_far: i64,
    pub count_leaves_so_far: i32,
    pub avg_nodes_so_far: i64,
    pub count_nodes_so_far: i32,
    pub max_potential_branching_so_far: u64,
    pub avg_potential_branching_so_far: i64,
    pub count_potential_branching_so_far: i32,
    pub n_playouts: i32,
    pub n_leaves: i32,
    pub n_nodes: i32,
    pub max_depth_stat_so_far: i32,
    pub max_branching_so_far: u64,
    pub max_leaves_so_far: u64,
    pub max_nodes_so_far: u64,
    pub playout_ai: Box<dyn AI>,
    pub max_playout_time: i32,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub perform_greedy_action_scan: bool,
    /// See `ABCD::playout_fills_actions`.
    playout_fills_actions: bool,
    /// See `ABCD::playout_state`.
    playout_state: Option<GameState>,
    /// See `ABCD::builtin_playout`.
    builtin_playout: Option<WorkerRushPlayout>,
    pub max_consecutive_frames_searching_so_far: i32,
    pub gs_to_start_from: Option<GameState>,
    pub consecutive_frames_searching: i32,
    pub last_depth: i32,
    pub last_nleaves: i32,
    pub last_nnodes: i32,
    pub last_time_depth: i32,
    pub time_depth: i32,
    pub max_time_depth_so_far: i32,
    pub avg_time_depth_so_far: i64,
    pub count_time_depth_so_far: f64,
    pub tree_is_complete: bool,
    pub stack: Option<VecDeque<ABCDNode>>,
    pub last_result: Option<(Option<PlayerAction>, f32)>,
    pub best_move: Option<PlayerAction>,
    pub player_for_this_computation: i32,
    pub time_budget: i32,
    pub iterations_budget: i32,
    /// Opt into the `IDABCDFixed` simultaneous-player bookkeeping.
    fixed: bool,
}

impl IDABCD {
    /// Java's `IDABCD(UnitTypeTable)` defaults.
    pub fn new() -> Self {
        let utt = UnitTypeTable::new(
            crate::units::VERSION_ORIGINAL,
            crate::units::MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH,
        );
        Self::with_utt(&utt)
    }

    pub fn with_utt(utt: &UnitTypeTable) -> Self {
        let playout = WorkerRushPlayout::new(utt.clone());
        let mut ai = Self::with_playout(
            100,
            -1,
            Box::new(playout.clone_playout()),
            100,
            Arc::new(SimpleSqrtEvaluationFunction3::new()),
            true,
        );
        ai.playout_fills_actions = true;
        ai.builtin_playout = Some(playout);
        ai
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_playout(
        time_budget: i32,
        iterations_budget: i32,
        playout_ai: Box<dyn AI>,
        max_playout_time: i32,
        evaluation: Arc<dyn EvaluationFunction>,
        perform_greedy_action_scan: bool,
    ) -> Self {
        Self {
            max_depth: 50,
            avg_depth_so_far: 0,
            count_depth_so_far: 0,
            avg_branching_so_far: 0,
            count_branching_so_far: 0,
            avg_leaves_so_far: 0,
            count_leaves_so_far: 0,
            avg_nodes_so_far: 0,
            count_nodes_so_far: 0,
            max_potential_branching_so_far: 0,
            avg_potential_branching_so_far: 0,
            count_potential_branching_so_far: 0,
            n_playouts: 0,
            n_leaves: 0,
            n_nodes: 0,
            max_depth_stat_so_far: 0,
            max_branching_so_far: 0,
            max_leaves_so_far: 0,
            max_nodes_so_far: 0,
            playout_ai,
            max_playout_time,
            evaluation,
            perform_greedy_action_scan,
            playout_fills_actions: false,
            playout_state: None,
            builtin_playout: None,
            max_consecutive_frames_searching_so_far: 0,
            gs_to_start_from: None,
            consecutive_frames_searching: 0,
            last_depth: 1,
            last_nleaves: 0,
            last_nnodes: 0,
            last_time_depth: 0,
            time_depth: 0,
            max_time_depth_so_far: 0,
            avg_time_depth_so_far: 0,
            count_time_depth_so_far: 0.0,
            tree_is_complete: true,
            stack: None,
            last_result: None,
            best_move: None,
            player_for_this_computation: 0,
            time_budget,
            iterations_budget,
            fixed: false,
        }
    }

    fn start_new_computation_inner(&mut self, player: i32, gs: GameState) {
        self.consecutive_frames_searching = 0;
        self.stack = None;
        self.last_depth = 1;
        self.last_nleaves = 0;
        self.last_nnodes = 0;
        self.last_time_depth = 0;
        self.gs_to_start_from = Some(gs);
        self.player_for_this_computation = player;
        self.best_move = None;
    }

    fn compute_during_one_game_frame_inner(&mut self) -> Result<()> {
        // Search directly on the stored snapshot instead of deep-cloning it
        // again, as Java does. Restore it even when the playout propagates an
        // error so later `get_best_action_so_far` calls keep working.
        let gs_to_start_from = self
            .gs_to_start_from
            .take()
            .expect("startNewComputation must be called first");
        let result = self.compute_during_one_game_frame_with_state(&gs_to_start_from);
        self.gs_to_start_from = Some(gs_to_start_from);
        result
    }

    fn compute_during_one_game_frame_with_state(
        &mut self,
        gs_to_start_from: &GameState,
    ) -> Result<()> {
        let maxplayer = self.player_for_this_computation;
        let minplayer = 1 - self.player_for_this_computation;
        let mut depth = 1;
        let start_time = Instant::now();
        let cut_off_time = deadline(start_time, self.time_budget);

        self.n_playouts = 0;

        if self.best_move.is_none() && self.perform_greedy_action_scan {
            self.best_move = self.greedy_action_scan(
                gs_to_start_from,
                self.player_for_this_computation,
                if self.time_budget > 0 {
                    Some(cut_off_time)
                } else {
                    None
                },
                self.iterations_budget,
            )?;
        }

        if self.time_budget > 0 && Instant::now() >= cut_off_time {
            return Ok(());
        }

        self.consecutive_frames_searching += 1;

        loop {
            if self.stack.is_some() {
                depth = self.last_depth;
            }

            let tmp = self.search_outside_stack(
                gs_to_start_from,
                maxplayer,
                minplayer,
                depth,
                if self.time_budget > 0 {
                    Some(cut_off_time)
                } else {
                    None
                },
                self.iterations_budget,
                false,
            )?;
            if let Some(tmp) = tmp {
                self.best_move = Some(tmp);
                if depth > self.max_depth_stat_so_far {
                    self.max_depth_stat_so_far = depth;
                }
            }
            if self.stack.as_ref().is_some_and(VecDeque::is_empty) {
                if self.n_leaves as u64 > self.max_leaves_so_far {
                    self.max_leaves_so_far = self.n_leaves as u64;
                }
                if self.n_nodes as u64 > self.max_nodes_so_far {
                    self.max_nodes_so_far = self.n_nodes as u64;
                }
                self.last_nleaves = self.n_leaves;
                self.last_nnodes = self.n_nodes;
                self.last_time_depth = self.time_depth;
                self.stack = None;
                depth += 1;
                if self.tree_is_complete || depth > self.max_depth {
                    break;
                }
            }
            self.n_leaves = 0;
            self.n_nodes = 0;
            self.time_depth = 0;
            if self.iterations_budget > 0 && self.n_playouts >= self.iterations_budget {
                break;
            }
            if self.time_budget > 0 && Instant::now() >= cut_off_time {
                break;
            }
        }
        self.last_depth = depth;
        Ok(())
    }

    fn get_best_action_so_far_inner(&mut self) -> Result<PlayerAction> {
        self.avg_depth_so_far += self.last_depth;
        self.count_depth_so_far += 1;
        self.avg_leaves_so_far += self.last_nleaves as i64;
        self.count_leaves_so_far += 1;
        self.avg_nodes_so_far += self.last_nnodes as i64;
        self.count_nodes_so_far += 1;
        self.avg_time_depth_so_far += self.last_time_depth as i64;
        self.count_time_depth_so_far += 1.0;
        if self.last_time_depth > self.max_time_depth_so_far {
            self.max_time_depth_so_far = self.last_time_depth;
        }

        if self.best_move.is_none() {
            let generator = PlayerActionGenerator::new(
                self.gs_to_start_from
                    .as_ref()
                    .expect("startNewComputation must be called first"),
                self.player_for_this_computation,
                10,
            )?;
            return Ok(generator.get_random());
        }
        Ok(self.best_move.clone().unwrap())
    }

    fn greedy_action_scan(
        &self,
        gs: &GameState,
        player: i32,
        cutoff: Option<Instant>,
        _max_playouts: i32,
    ) -> Result<Option<PlayerAction>> {
        let mut best: Option<PlayerAction> = None;
        let mut best_score = 0.0f32;
        let mut generator = PlayerActionGenerator::new(gs, player, 10)?;
        loop {
            let next = generator.get_next_action_owned(cutoff);
            let no_more = next.is_none();
            // `clone_issue` mutates the action on move conflicts; the previous
            // code cloned the candidate first and stored that same mutated
            // action, so issuing the owned action directly is equivalent and
            // avoids one joint-action allocation per root candidate.
            if let Some(mut pa) = next {
                let gs2 = gs.clone_issue(&mut pa);
                let score = self.evaluation.evaluate(player, 1 - player, &gs2);
                if best.is_none() || score > best_score {
                    best = Some(pa);
                    best_score = score;
                }
            }
            if cutoff.is_some_and(|cutoff| Instant::now() > cutoff) {
                return Ok(best);
            }
            if no_more {
                return Ok(best);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::unnecessary_unwrap)]
    fn search_outside_stack(
        &mut self,
        initial_gs: &GameState,
        maxplayer: i32,
        minplayer: i32,
        depth: i32,
        cut_off_time: Option<Instant>,
        max_playouts: i32,
        need_a_result: bool,
    ) -> Result<Option<PlayerAction>> {
        if self.stack.is_none() {
            let mut stack = VecDeque::new();
            self.n_leaves = 0;
            self.time_depth = 0;
            stack.push_front(ABCDNode::new(
                -1,
                0,
                shallow_clone(initial_gs),
                -VICTORY,
                VICTORY,
                0,
            ));
            self.stack = Some(stack);
            self.tree_is_complete = true;
        } else if self.stack.as_ref().is_some_and(VecDeque::is_empty) {
            return Ok(self.last_result.clone().and_then(|(action, _)| action));
        }

        while let Some(stack) = self.stack.as_mut() {
            if cut_off_time.is_some_and(|cutoff| Instant::now() >= cutoff) {
                break;
            }
            if max_playouts > 0 && self.n_playouts >= max_playouts {
                break;
            }
            let Some(current) = stack.front() else {
                break;
            };

            match current.node_type {
                -1 => {
                    // Avoid both terminal-state scans at depth-limited leaves
                    // (the common case): they cannot change the leaf decision.
                    let at_depth_limit = current.depth >= depth;
                    let winner = if at_depth_limit {
                        -1
                    } else {
                        current.gs.winner()
                    };
                    let gameover = if at_depth_limit {
                        current.gs.gameover()
                    } else if winner != -1 {
                        true
                    } else {
                        current.gs.gameover()
                    };
                    if at_depth_limit || winner != -1 || gameover {
                        if current.gs.get_time() - initial_gs.get_time() > self.time_depth {
                            self.time_depth = current.gs.get_time() - initial_gs.get_time();
                        }
                        self.n_leaves += 1;
                        self.n_nodes += 1;
                        self.n_playouts += 1;

                        let mut gs2 = match self.playout_state.take() {
                            Some(mut scratch) => {
                                scratch.clone_from(&current.gs);
                                scratch
                            }
                            None => current.gs.clone(),
                        };
                        if !gameover {
                            self.tree_is_complete = false;
                        }
                        let builtin_pair = if self.playout_fills_actions {
                            self.builtin_playout.as_ref().map(|template| {
                                (template.clone_playout(), template.clone_playout())
                            })
                        } else {
                            None
                        };
                        let time_out = gs2.get_time() + self.max_playout_time;
                        if let Some((mut playout_ai1, mut playout_ai2)) = builtin_pair {
                            let mut action = PlayerAction::new();
                            let mut playout_gameover = false;
                            while !playout_gameover && gs2.get_time() < time_out {
                                if !gs2.is_complete() {
                                    playout_ai1.get_action_into(0, &gs2, &mut action)?;
                                    gs2.issue(&mut action);
                                    playout_ai2.get_action_into(1, &gs2, &mut action)?;
                                    gs2.issue(&mut action);
                                }
                                playout_gameover = gs2.cycle()?;
                            }
                        } else {
                            // Literal Java loop shape for custom playout AIs.
                            let mut playout_ai1 = self.playout_ai.clone();
                            let mut playout_ai2 = self.playout_ai.clone();
                            let mut playout_gameover = false;
                            while !playout_gameover && gs2.get_time() < time_out {
                                if gs2.is_complete() {
                                    playout_gameover = gs2.cycle()?;
                                } else {
                                    let mut pa1 = playout_ai1.get_action(0, &gs2)?;
                                    gs2.issue(&mut pa1);
                                    let mut pa2 = playout_ai2.get_action(1, &gs2)?;
                                    gs2.issue(&mut pa2);
                                }
                            }
                        }
                        let value = self.evaluation.evaluate(maxplayer, minplayer, &gs2);
                        self.playout_state = Some(gs2);
                        self.last_result = Some((None, value));
                        stack.pop_front();
                    } else {
                        let node = stack.front_mut().unwrap();
                        let can_max = node.gs.can_execute_any_action(maxplayer);
                        let can_min = node.gs.can_execute_any_action(minplayer);
                        let both_can_execute = can_max && can_min;
                        node.node_type = if both_can_execute {
                            node.next_player_in_simultaneous_node
                        } else if can_max {
                            0
                        } else if can_min {
                            1
                        } else {
                            2
                        };
                        node.next_player_in_simultaneous_node =
                            update_next_player_in_simultaneous_node(
                                node.next_player_in_simultaneous_node,
                                node.node_type,
                                both_can_execute,
                                self.fixed,
                            );
                    }
                }
                0 | 1 => {
                    let is_max = current.node_type == 0;
                    self.n_nodes += 1;
                    if current.actions.is_none() {
                        let node = stack.front_mut().unwrap();
                        let mut generator = PlayerActionGenerator::new(
                            &node.gs,
                            if is_max { maxplayer } else { minplayer },
                            10,
                        )?;
                        generator.randomize_order();
                        let l = generator.get_size() as u64;
                        if l > self.max_potential_branching_so_far {
                            self.max_potential_branching_so_far = l;
                        }
                        self.avg_potential_branching_so_far += l as i64;
                        self.count_potential_branching_so_far += 1;
                        node.best = None;
                        let next = generator.get_next_action_owned(cut_off_time);
                        node.actions = Some(generator);
                        if let Some(next) = next {
                            let (gs2, pending) = clone_issue_keeping_action(&node.gs, next);
                            let child_depth = node.depth + 1;
                            let child_alpha = node.alpha;
                            let child_beta = node.beta;
                            let child_npsn = node.next_player_in_simultaneous_node;
                            node.pending_action = Some(pending);
                            stack.push_front(ABCDNode::new(
                                -1,
                                child_depth,
                                gs2,
                                child_alpha,
                                child_beta,
                                child_npsn,
                            ));
                        }
                    } else {
                        let last_value = self.last_result.as_ref().map_or(0.0, |(_, value)| *value);
                        let node = stack.front_mut().unwrap();
                        let improved = if is_max {
                            node.alpha = node.alpha.max(last_value);
                            node.best
                                .as_ref()
                                .is_none_or(|(_, best)| last_value > *best)
                        } else {
                            node.beta = node.beta.min(last_value);
                            node.best
                                .as_ref()
                                .is_none_or(|(_, best)| last_value < *best)
                        };
                        if improved {
                            // Java labels the best child with the pre-`issue`
                            // action from `getLastAction`; the node now owns it.
                            let mut action = node.pending_action.take();
                            if action.is_none() {
                                action = self
                                    .last_result
                                    .as_ref()
                                    .and_then(|(action, _)| action.clone());
                            }
                            node.best = Some((action, last_value));
                        } else {
                            node.pending_action = None;
                        }
                        let pruned = node.beta <= node.alpha;
                        let next = node
                            .actions
                            .as_mut()
                            .expect("action node generator")
                            .get_next_action_owned(cut_off_time);
                        let child = if pruned {
                            None
                        } else {
                            next.map(|next_action| {
                                let (gs2, pending) =
                                    clone_issue_keeping_action(&node.gs, next_action);
                                (
                                    gs2,
                                    pending,
                                    node.depth + 1,
                                    node.alpha,
                                    node.beta,
                                    node.next_player_in_simultaneous_node,
                                )
                            })
                        };
                        if pruned || child.is_none() {
                            self.last_result = node.best.take();
                            let generated = node
                                .actions
                                .as_ref()
                                .map(PlayerActionGenerator::get_generated)
                                .unwrap_or(0) as u64;
                            if generated > self.max_branching_so_far {
                                self.max_branching_so_far = generated;
                            }
                            self.avg_branching_so_far += generated as i64;
                            self.count_branching_so_far += 1;
                            stack.pop_front();
                        } else {
                            let (gs2, pending, child_depth, child_alpha, child_beta, child_npsn) =
                                child.unwrap();
                            node.pending_action = Some(pending);
                            stack.push_front(ABCDNode::new(
                                -1,
                                child_depth,
                                gs2,
                                child_alpha,
                                child_beta,
                                child_npsn,
                            ));
                        }
                    }
                }
                2 => {
                    self.n_nodes += 1;
                    let node = stack.front_mut().unwrap();
                    while node.gs.winner() == -1
                        && !node.gs.gameover()
                        && !node.gs.can_execute_any_action(maxplayer)
                        && !node.gs.can_execute_any_action(minplayer)
                    {
                        if node.gs.cycle().is_err() {
                            break;
                        }
                    }
                    node.node_type = -1;
                }
                _ => panic!("unknown ABCD node type"),
            }
        }

        if self.stack.as_ref().is_some_and(VecDeque::is_empty) {
            return Ok(self.last_result.clone().and_then(|(action, _)| action));
        }
        if need_a_result {
            let Some(head) = self.stack.as_ref().and_then(|s| s.back()) else {
                return Ok(None);
            };
            if let Some((action, _)) = &head.best {
                return Ok(action.clone());
            }
            return Ok(Some(
                head.actions
                    .as_ref()
                    .map(PlayerActionGenerator::get_random)
                    .unwrap_or_default(),
            ));
        }
        Ok(None)
    }
}

impl Default for IDABCD {
    fn default() -> Self {
        Self::new()
    }
}

impl AI for IDABCD {
    fn reset(&mut self) {
        self.gs_to_start_from = None;
        self.consecutive_frames_searching = 0;
        self.stack = None;
        self.last_result = None;
        self.best_move = None;
        self.tree_is_complete = true;

        self.max_depth_stat_so_far = 0;
        self.max_branching_so_far = 0;
        self.max_leaves_so_far = 0;
        self.max_nodes_so_far = 0;

        self.avg_depth_so_far = 0;
        self.count_depth_so_far = 0;
        self.avg_branching_so_far = 0;
        self.count_branching_so_far = 0;
        self.avg_leaves_so_far = 0;
        self.count_leaves_so_far = 0;
        self.avg_nodes_so_far = 0;
        self.count_nodes_so_far = 0;

        self.avg_time_depth_so_far = 0;
        self.count_time_depth_so_far = 0.0;
        self.max_time_depth_so_far = 0;

        self.max_potential_branching_so_far = 0;
        self.avg_potential_branching_so_far = 0;
        self.count_potential_branching_so_far = 0;
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            self.start_new_computation_inner(player, shallow_clone(gs));
            self.compute_during_one_game_frame_inner()?;
            self.get_best_action_so_far_inner()
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        let mut ai = Self::with_playout(
            self.time_budget,
            self.iterations_budget,
            self.playout_ai.clone(),
            self.max_playout_time,
            Arc::clone(&self.evaluation),
            self.perform_greedy_action_scan,
        );
        ai.playout_fills_actions = self.playout_fills_actions;
        ai.builtin_playout = self
            .builtin_playout
            .as_ref()
            .map(|playout| playout.clone_playout());
        Box::new(ai)
    }

    fn name(&self) -> &'static str {
        "IDABCD"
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
                ParameterValue::Int(self.iterations_budget as i64),
            ),
            ParameterSpecification::new(
                "PlayoutAI",
                ParameterType::String,
                ParameterValue::String(self.playout_ai.name().to_string()),
            ),
            ParameterSpecification::new(
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(self.max_playout_time as i64),
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::String,
                ParameterValue::String(self.evaluation.name().to_string()),
            ),
            ParameterSpecification::new(
                "PerformGreedyActionScan",
                ParameterType::Boolean,
                ParameterValue::Bool(self.perform_greedy_action_scan),
            ),
        ]
    }

    fn statistics_string(&self) -> Option<String> {
        let avg_depth = self.avg_depth_so_far as f64 / self.count_depth_so_far as f64;
        let avg_branching = self.avg_branching_so_far as f64 / self.count_branching_so_far as f64;
        let avg_potential = self.avg_potential_branching_so_far as f64
            / self.count_potential_branching_so_far as f64;
        let avg_leaves = self.avg_leaves_so_far as f64 / self.count_leaves_so_far as f64;
        let avg_nodes = self.avg_nodes_so_far as f64 / self.count_nodes_so_far as f64;
        let avg_time_depth = self.avg_time_depth_so_far as f64 / self.count_time_depth_so_far;
        Some(format!(
            "avg depth: {avg_depth:?} , max depth: {} , avg branching factor: {avg_branching:?} , max branching factor: {} , avg potential branching factor: {avg_potential:?} , max potential branching factor: {} , avg leaves: {avg_leaves:?} , max leaves: {} , avg nodes: {avg_nodes:?} , max nodes: {} , avg time depth: {avg_time_depth:?} , max time depth: {}",
            self.max_depth_stat_so_far,
            self.max_branching_so_far,
            self.max_potential_branching_so_far,
            self.max_leaves_so_far,
            self.max_nodes_so_far,
            self.max_time_depth_so_far
        ))
    }
}

impl AIWithComputationBudget for IDABCD {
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
        let mut ai = Self::with_playout(
            self.time_budget,
            self.iterations_budget,
            self.playout_ai.clone(),
            self.max_playout_time,
            Arc::clone(&self.evaluation),
            self.perform_greedy_action_scan,
        );
        ai.playout_fills_actions = self.playout_fills_actions;
        ai.builtin_playout = self
            .builtin_playout
            .as_ref()
            .map(|playout| playout.clone_playout());
        Box::new(ai)
    }
}

impl InterruptibleAI for IDABCD {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.start_new_computation_inner(player, gs);
        Ok(())
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.compute_during_one_game_frame_inner()
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        self.get_best_action_so_far_inner()
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        let mut ai = Self::with_playout(
            self.time_budget,
            self.iterations_budget,
            self.playout_ai.clone(),
            self.max_playout_time,
            Arc::clone(&self.evaluation),
            self.perform_greedy_action_scan,
        );
        ai.playout_fills_actions = self.playout_fills_actions;
        ai.builtin_playout = self
            .builtin_playout
            .as_ref()
            .map(|playout| playout.clone_playout());
        Box::new(ai)
    }
}

// ---------------------------------------------------------------------------
// Corrected minimax controllers
// ---------------------------------------------------------------------------

/// Corrected [`ABCD`]. The only behavioral correction is the
/// simultaneous-node player bookkeeping: when only the player who is due can
/// execute, that move also advances the next-player flag. Every other Java
/// quirk (including the leaf playout and alpha/beta update order) is preserved.
pub struct ABCDFixed {
    inner: ABCD,
}

impl ABCDFixed {
    pub fn new() -> Self {
        let mut inner = ABCD::new();
        inner.fixed = true;
        Self { inner }
    }

    pub fn with_utt(utt: &UnitTypeTable) -> Self {
        let mut inner = ABCD::with_utt(utt);
        inner.fixed = true;
        Self { inner }
    }

    pub fn with_limits(utt: &UnitTypeTable, max_depth: i32, max_playout_time: i32) -> Self {
        let mut inner = ABCD::with_limits(utt, max_depth, max_playout_time);
        inner.fixed = true;
        Self { inner }
    }

    pub fn with_playout(
        max_depth: i32,
        playout_ai: Box<dyn AI>,
        max_playout_time: i32,
        evaluation: Arc<dyn EvaluationFunction>,
    ) -> Self {
        let mut inner = ABCD::with_playout(max_depth, playout_ai, max_playout_time, evaluation);
        inner.fixed = true;
        Self { inner }
    }

    pub fn inner(&self) -> &ABCD {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut ABCD {
        &mut self.inner
    }

    pub fn abcd_search(
        &mut self,
        player: i32,
        gs: &GameState,
        depth_left: i32,
    ) -> Result<PlayerAction> {
        self.inner.abcd_search(player, gs, depth_left)
    }

    pub fn clone_fixed(&self) -> Self {
        let mut inner = ABCD::with_playout(
            self.inner.max_depth,
            self.inner.playout_ai.clone(),
            self.inner.max_playout_time,
            Arc::clone(&self.inner.evaluation),
        );
        inner.default_none_duration = self.inner.default_none_duration;
        inner.playout_fills_actions = self.inner.playout_fills_actions;
        inner.builtin_playout = self
            .inner
            .builtin_playout
            .as_ref()
            .map(|playout| playout.clone_playout());
        inner.fixed = true;
        Self { inner }
    }
}

impl Default for ABCDFixed {
    fn default() -> Self {
        Self::new()
    }
}

impl AI for ABCDFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_fixed())
    }

    fn name(&self) -> &'static str {
        "ABCDFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }
}

/// Corrected [`IDABCD`]. Besides the same simultaneous-node bookkeeping fix as
/// [`ABCDFixed`], the clone preserves the configured maximum depth.
pub struct IDABCDFixed {
    inner: IDABCD,
}

impl IDABCDFixed {
    pub fn new() -> Self {
        let mut inner = IDABCD::new();
        inner.fixed = true;
        Self { inner }
    }

    pub fn with_utt(utt: &UnitTypeTable) -> Self {
        let mut inner = IDABCD::with_utt(utt);
        inner.fixed = true;
        Self { inner }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_playout(
        time_budget: i32,
        iterations_budget: i32,
        playout_ai: Box<dyn AI>,
        max_playout_time: i32,
        evaluation: Arc<dyn EvaluationFunction>,
        perform_greedy_action_scan: bool,
    ) -> Self {
        let mut inner = IDABCD::with_playout(
            time_budget,
            iterations_budget,
            playout_ai,
            max_playout_time,
            evaluation,
            perform_greedy_action_scan,
        );
        inner.fixed = true;
        Self { inner }
    }

    pub fn inner(&self) -> &IDABCD {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut IDABCD {
        &mut self.inner
    }

    pub fn clone_fixed(&self) -> Self {
        let mut inner = IDABCD::with_playout(
            self.inner.time_budget,
            self.inner.iterations_budget,
            self.inner.playout_ai.clone(),
            self.inner.max_playout_time,
            Arc::clone(&self.inner.evaluation),
            self.inner.perform_greedy_action_scan,
        );
        inner.max_depth = self.inner.max_depth;
        inner.playout_fills_actions = self.inner.playout_fills_actions;
        inner.builtin_playout = self
            .inner
            .builtin_playout
            .as_ref()
            .map(|playout| playout.clone_playout());
        inner.fixed = true;
        Self { inner }
    }
}

impl Default for IDABCDFixed {
    fn default() -> Self {
        Self::new()
    }
}

impl AI for IDABCDFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_fixed())
    }

    fn name(&self) -> &'static str {
        "IDABCDFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }
}

impl AIWithComputationBudget for IDABCDFixed {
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
        Box::new(self.clone_fixed())
    }
}

impl InterruptibleAI for IDABCDFixed {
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
        Box::new(self.clone_fixed())
    }
}

#[cfg(test)]
mod tests {
    use super::update_next_player_in_simultaneous_node;

    #[test]
    fn simultaneous_player_advances_when_the_due_player_moves_alone() {
        // Faithful behavior: only a both-players node advances the flag.
        assert_eq!(
            update_next_player_in_simultaneous_node(0, 1, false, false),
            0
        );
        assert_eq!(
            update_next_player_in_simultaneous_node(0, 0, false, false),
            0
        );
        assert_eq!(
            update_next_player_in_simultaneous_node(0, 0, true, false),
            1
        );
        // Fixed behavior: the player who is due also advances after a one-sided
        // move; the non-due player does not take the designation.
        assert_eq!(
            update_next_player_in_simultaneous_node(0, 1, false, true),
            0
        );
        assert_eq!(
            update_next_player_in_simultaneous_node(0, 0, false, true),
            1
        );
        assert_eq!(
            update_next_player_in_simultaneous_node(1, 1, false, true),
            0
        );
        assert_eq!(
            update_next_player_in_simultaneous_node(1, 0, false, true),
            1
        );
    }
}
