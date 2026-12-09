//! `ai.minimax.RTMiniMax`: recursive and iterative-deepening real-time
//! alpha-beta search.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::action::{PlayerAction, PlayerActionGenerator, TYPE_MOVE, TYPE_PRODUCE};
use crate::ai::evaluation::{EvaluationFunction, VICTORY};
use crate::ai::minimax::java_evaluation::SimpleSqrtEvaluationFunction3;
use crate::ai::minimax::MiniMaxResult;
use crate::ai::{
    AIWithComputationBudget, InterruptibleAI, ParameterSpecification, ParameterType,
    ParameterValue, AI,
};
use crate::error::Result;
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::UnitTypeTable;

/// `RTMiniMaxNode`: an explicit-stack search node.
pub struct RTMiniMaxNode {
    /// -1: unknown, 0: max, 1: min, 2: simulation, 3: randomized root.
    pub node_type: i32,
    pub gs: GameState,
    pub actions: Option<PlayerActionGenerator>,
    pub alpha: f32,
    pub beta: f32,
    /// Java's `Pair<PlayerAction, Float> best`.
    pub best: Option<(Option<PlayerAction>, f32)>,
    /// The unmutated action that produced the child currently on top of the
    /// stack (max/min nodes only). Java kept this in the generator's
    /// `lastAction`; keeping it on the node avoids cloning every candidate.
    pub pending_action: Option<PlayerAction>,
    /// Only used by the randomized root (type 3).
    pub iterations_run: i32,
    pub scores: Option<Vec<f32>>,
}

impl RTMiniMaxNode {
    pub fn new(node_type: i32, gs: GameState, alpha: f32, beta: f32) -> Self {
        Self {
            node_type,
            gs,
            actions: None,
            alpha,
            beta,
            best: None,
            pending_action: None,
            iterations_run: 0,
            scores: None,
        }
    }
}

/// `RTMiniMaxRandomizedRootNode`: a type-3 root with per-action score samples.
pub struct RTMiniMaxRandomizedRootNode;

impl RTMiniMaxRandomizedRootNode {
    #[allow(clippy::new_ret_no_self)]
    pub fn new(gs: GameState) -> RTMiniMaxNode {
        RTMiniMaxNode::new(3, gs, -VICTORY, VICTORY)
    }
}

fn deadline(start: Instant, milliseconds: i32) -> Instant {
    if milliseconds >= 0 {
        start + Duration::from_millis(milliseconds as u64)
    } else {
        start - Duration::from_millis((-milliseconds) as u64)
    }
}

/// Snapshot a game state without copying the physical game state.
///
/// Every mutation of `GameState::pgs` goes through `Arc::make_mut`, so a
/// shared map becomes private again on the first write. The result is
/// value-equivalent to `GameState::clone()` for all observers, but search
/// roots and snapshots that are only read never pay for the deep copy.
#[inline]
pub(crate) fn shallow_clone(gs: &GameState) -> GameState {
    let mut out = GameState::from_arcs(gs.pgs_arc(), gs.utt_arc());
    out.time = gs.time;
    out.unit_actions = gs.unit_actions.clone();
    out.unit_cancellation_counter = gs.unit_cancellation_counter;
    out.observer = gs.observer;
    out
}

/// Whether `GameState::issue` can rewrite one of `action`'s unit actions.
///
/// This is the conflict test `issue` performs for move/produce actions. It is
/// deliberately conservative: any reservation conflict returns `true`, even
/// when the conflict policy would only cancel the existing assignment. That is
/// enough for minimax, which only uses the answer to decide whether an
/// unmutated copy of the action must be kept for Java's `getLastAction`
/// semantics. It consumes no RNG and mutates no state.
pub(crate) fn issue_would_rewrite_action(gs: &GameState, action: &PlayerAction) -> bool {
    let pgs = gs.pgs();
    for (stored_unit, unit_action) in &action.actions {
        if unit_action.action_type != TYPE_MOVE && unit_action.action_type != TYPE_PRODUCE {
            continue;
        }
        let unit = pgs
            .get_unit_by_slot(stored_unit.slot)
            .unwrap_or(stored_unit);
        let new_reservation = unit_action.reservation(unit, pgs, gs.utt());
        let skip_empty_old = unit_action.action_type == TYPE_MOVE;
        for assignment in &gs.unit_actions {
            if skip_empty_old
                && assignment.action.action_type != TYPE_MOVE
                && assignment.action.action_type != TYPE_PRODUCE
            {
                continue;
            }
            let Some(old_unit) = pgs.get_unit_by_slot(assignment.slot) else {
                continue;
            };
            let old_reservation = assignment.action.reservation(old_unit, pgs, gs.utt());
            if !old_reservation.consistent_with(&new_reservation, pgs) {
                return true;
            }
        }
    }
    false
}

/// `GameState::clone_issue` plus the pre-`issue` action that Java's
/// `getLastAction` would report.
///
/// When `issue` cannot rewrite the action, the owned action is issued directly
/// and returned unchanged. Only a real (or conservatively possible) move
/// conflict pays for a clone, so the per-candidate `PlayerAction` clone that
/// `get_last_action` used to require is gone from the common path.
pub(crate) fn clone_issue_keeping_action(
    gs: &GameState,
    mut action: PlayerAction,
) -> (GameState, PlayerAction) {
    let child = if issue_would_rewrite_action(gs, &action) {
        let mut issued = action.clone();
        gs.clone_issue(&mut issued)
    } else {
        gs.clone_issue(&mut action)
    };
    (child, action)
}

/// `RTMinimax`: recursive real-time alpha-beta with a game-time horizon.
pub struct RTMinimax {
    /// Java's `LOOKAHEAD`, in game cycles ahead of the current time.
    pub lookahead: i32,
    pub default_none_duration: i32,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub max_branching_so_far: u64,
    pub max_leaves_so_far: u64,
    n_leaves: u64,
}

impl RTMinimax {
    /// Java's `RTMinimax(UnitTypeTable)` default uses a 50-cycle horizon.
    pub fn new(lookahead: i32) -> Self {
        Self {
            lookahead,
            default_none_duration: 8,
            evaluation: Arc::new(SimpleSqrtEvaluationFunction3::new()),
            max_branching_so_far: 0,
            max_leaves_so_far: 0,
            n_leaves: 0,
        }
    }

    pub fn with_evaluation(lookahead: i32, evaluation: Arc<dyn EvaluationFunction>) -> Self {
        Self {
            lookahead,
            default_none_duration: 8,
            evaluation,
            max_branching_so_far: 0,
            max_leaves_so_far: 0,
            n_leaves: 0,
        }
    }

    /// Java's `greedyActionScan`: evaluate generated actions until the cutoff,
    /// keeping the best one seen. `cutoff` may already be in the past.
    pub fn greedy_action_scan(
        &self,
        gs: &GameState,
        player: i32,
        cutoff: Instant,
    ) -> Option<PlayerAction> {
        let mut best: Option<PlayerAction> = None;
        let mut best_score = 0.0f32;
        let mut generator = PlayerActionGenerator::new(gs, player, 10)
            .expect("greedyActionScan requires a player with executable actions");
        loop {
            let next = generator.get_next_action_owned(Some(cutoff));
            let no_more = next.is_none();
            // The previous code cloned the candidate and stored that same
            // clone after `clone_issue` mutated it; issuing the owned action
            // directly is equivalent and saves one joint-action allocation.
            if let Some(mut pa) = next {
                let gs2 = gs.clone_issue(&mut pa);
                let score = self.evaluation.evaluate(player, 1 - player, &gs2);
                if best.is_none() || score > best_score {
                    best = Some(pa);
                    best_score = score;
                }
            }
            if Instant::now() > cutoff {
                return best;
            }
            if no_more {
                return best;
            }
        }
    }

    #[allow(clippy::needless_return)]
    fn real_time_minimax_ab(
        &mut self,
        gs: &GameState,
        maxplayer: i32,
        minplayer: i32,
        alpha: f32,
        beta: f32,
        lookahead: i32,
    ) -> MiniMaxResult {
        if gs.get_time() >= lookahead || gs.winner() != -1 {
            self.n_leaves += 1;
            return MiniMaxResult::new(
                None,
                self.evaluation.evaluate(maxplayer, minplayer, gs),
                // Java keeps a reference to the leaf state here. Rust has no
                // borrowing equivalent, and RTMinimax never reads the field, so
                // avoid a deep clone on the hot path.
                None,
            );
        }

        if gs.can_execute_any_action(maxplayer) {
            let actions_max = gs.get_player_actions(maxplayer);
            let l = actions_max.len() as u64;
            if l > self.max_branching_so_far {
                self.max_branching_so_far = l;
            }
            let mut best: Option<MiniMaxResult> = None;
            let mut alpha = alpha;
            for action_max in actions_max {
                let mut action_max = action_max;
                let gs2 = gs.clone_issue(&mut action_max);
                let mut tmp =
                    self.real_time_minimax_ab(&gs2, maxplayer, minplayer, alpha, beta, lookahead);
                alpha = alpha.max(tmp.evaluation);
                if best
                    .as_ref()
                    .is_none_or(|current| tmp.evaluation > current.evaluation)
                {
                    tmp.action = Some(action_max);
                    best = Some(tmp);
                }
                if beta <= alpha {
                    return best.unwrap();
                }
            }
            // `canExecuteAnyAction` guarantees at least one generated action.
            return best.expect("max node without actions");
        } else if gs.can_execute_any_action(minplayer) {
            let actions_min = gs.get_player_actions(minplayer);
            let l = actions_min.len() as u64;
            if l > self.max_branching_so_far {
                self.max_branching_so_far = l;
            }
            let mut best: Option<MiniMaxResult> = None;
            let mut beta = beta;
            for action_min in actions_min {
                let mut action_min = action_min;
                let gs2 = gs.clone_issue(&mut action_min);
                let mut tmp =
                    self.real_time_minimax_ab(&gs2, maxplayer, minplayer, alpha, beta, lookahead);
                beta = beta.min(tmp.evaluation);
                if best
                    .as_ref()
                    .is_none_or(|current| tmp.evaluation < current.evaluation)
                {
                    tmp.action = Some(action_min);
                    best = Some(tmp);
                }
                if beta <= alpha {
                    return best.unwrap();
                }
            }
            return best.expect("min node without actions");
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
            self.real_time_minimax_ab(&gs2, maxplayer, minplayer, alpha, beta, lookahead)
        }
    }

    fn root_search(&mut self, gs: &GameState, player: i32) -> MiniMaxResult {
        if self.n_leaves > self.max_leaves_so_far {
            self.max_leaves_so_far = self.n_leaves;
        }
        self.n_leaves = 0;
        let lookahead = gs.get_time() + self.lookahead;
        self.real_time_minimax_ab(gs, player, 1 - player, -VICTORY, VICTORY, lookahead)
    }
}

impl AI for RTMinimax {
    fn reset(&mut self) {}

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) && gs.winner() == -1 {
            let result = self.root_search(gs, player);
            let mut pa = result.action.unwrap_or_default();
            pa.fill_with_nones(gs, player, self.default_none_duration);
            Ok(pa)
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self::with_evaluation(
            self.lookahead,
            Arc::clone(&self.evaluation),
        ))
    }

    fn name(&self) -> &'static str {
        "RTMinimax"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new(
                "LookAhead",
                ParameterType::Int,
                ParameterValue::Int(self.lookahead as i64),
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::String,
                ParameterValue::String(self.evaluation.name().to_string()),
            ),
        ]
    }
}

/// `IDRTMinimax`: iterative-deepening real-time alpha-beta.
///
/// Java quirk reproduced: `consecutive_frames_searching` is only cleared by
/// `reset()`, never by `startNewComputation`, and
/// `max_consecutive_frames_searching_so_far` is never updated at all. The
/// statistic therefore always reports the initial zero.
pub struct IDRTMinimax {
    pub time_budget: i32,
    pub iterations_budget: i32,
    pub lookahead: i32,
    pub default_none_duration: i32,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub max_branching_so_far: u64,
    pub max_leaves_so_far: u64,
    pub max_depth_so_far: i32,
    pub max_potential_branching_so_far: u64,
    pub max_consecutive_frames_searching_so_far: i32,
    pub gs_to_start_from: Option<GameState>,
    pub consecutive_frames_searching: i32,
    pub last_lookahead: i32,
    pub stack: Option<VecDeque<RTMiniMaxNode>>,
    pub last_result: Option<(Option<PlayerAction>, f32)>,
    pub best_move: Option<PlayerAction>,
    pub rng: JavaRandom,
    pub player_for_this_computation: i32,
    pub(crate) min_ct: i32,
    pub(crate) max_ct: i32,
    pub(crate) n_leaves: u64,
    /// Number of randomized-root searches actually started. Diagnostic used by
    /// the corrected randomized controller's tests; the faithful
    /// `IDRTMinimaxRandomized` never increments it during normal play.
    randomized_search_runs: u64,
    /// When true, label the randomized root's best result with the root action
    /// rather than the action propagated out of the child subtree. Java sets
    /// `best.m_a = root.actions.getLastAction()`, but the Rust port kept the
    /// child action when it was present. The fixed variant enables this; the
    /// faithful controllers leave it off.
    fixed_randomized_root_action: bool,
}

impl IDRTMinimax {
    /// Java's `IDRTMinimax(UnitTypeTable)`: 100 ms, `SimpleSqrtEvaluationFunction3`.
    pub fn new() -> Self {
        Self::with_time_budget(100)
    }

    /// Constructor matching the Java `UnitTypeTable` signature.
    pub fn with_utt(_utt: &UnitTypeTable) -> Self {
        Self::new()
    }

    pub fn with_time_budget(time_budget: i32) -> Self {
        Self {
            time_budget,
            iterations_budget: -1,
            lookahead: 1,
            default_none_duration: 8,
            evaluation: Arc::new(SimpleSqrtEvaluationFunction3::new()),
            max_branching_so_far: 0,
            max_leaves_so_far: 0,
            max_depth_so_far: 0,
            max_potential_branching_so_far: 0,
            max_consecutive_frames_searching_so_far: 0,
            gs_to_start_from: None,
            consecutive_frames_searching: 0,
            last_lookahead: 1,
            stack: None,
            last_result: None,
            best_move: None,
            rng: JavaRandom::new(0),
            player_for_this_computation: 0,
            min_ct: -1,
            max_ct: -1,
            n_leaves: 0,
            randomized_search_runs: 0,
            fixed_randomized_root_action: false,
        }
    }

    pub fn with_evaluation(time_budget: i32, evaluation: Arc<dyn EvaluationFunction>) -> Self {
        let mut ai = Self::with_time_budget(time_budget);
        ai.evaluation = evaluation;
        ai
    }

    /// Number of randomized-root searches started on this controller.
    pub fn randomized_search_runs(&self) -> u64 {
        self.randomized_search_runs
    }

    /// Java's public `timeBoundedRealTimeMinimaxABOutsideStack`, exposed for
    /// direct fixed-lookahead use and tests.
    #[allow(clippy::too_many_arguments)]
    pub fn time_bounded_real_time_minimax_ab_outside_stack(
        &mut self,
        initial_gs: &GameState,
        maxplayer: i32,
        minplayer: i32,
        lookahead: i32,
        cutoff: Instant,
        need_a_result: bool,
    ) -> Option<PlayerAction> {
        self.stack_search(
            initial_gs,
            maxplayer,
            minplayer,
            lookahead,
            Some(cutoff),
            need_a_result,
            false,
            0,
            true,
        )
    }

    /// Deterministic test hook for the Java/Rust equivalence harness: one
    /// complete search up to a fixed game-time horizon (cycles ahead of the
    /// current time), with no wall-clock cutoff. Normal play still uses
    /// [`Self::compute_during_one_game_frame`](InterruptibleAI::compute_during_one_game_frame)
    /// and its time budget; this method is only called when the harness
    /// explicitly requests it.
    pub fn get_action_fixed_horizon(
        &mut self,
        player: i32,
        gs: &GameState,
        horizon: i32,
    ) -> Result<PlayerAction> {
        if !gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }
        self.start_new_computation_inner(player, shallow_clone(gs));
        let action = self.stack_search(
            gs,
            player,
            1 - player,
            gs.get_time() + horizon,
            None,
            true,
            false,
            0,
            false,
        );
        self.stack = None;
        Ok(action.unwrap_or_default())
    }

    fn start_new_computation_inner(&mut self, player: i32, gs: GameState) {
        self.player_for_this_computation = player;
        self.stack = None;
        self.last_lookahead = 1;
        self.gs_to_start_from = Some(gs);
        self.best_move = None;
    }

    fn compute_during_one_game_frame_inner(&mut self) -> Result<()> {
        // Take the stored snapshot instead of deep-cloning it a second time
        // (Java searches `gs_to_start_from` directly). It is restored even if
        // the search propagates an error.
        let gs_to_start_from = self
            .gs_to_start_from
            .take()
            .expect("start_new_computation must be called first");
        let result = self.compute_during_one_game_frame_with_state(&gs_to_start_from);
        self.gs_to_start_from = Some(gs_to_start_from);
        result
    }

    fn compute_during_one_game_frame_with_state(
        &mut self,
        gs_to_start_from: &GameState,
    ) -> Result<()> {
        self.compute_during_one_game_frame_with_mode(gs_to_start_from, false, 0)
    }

    /// Shared iterative-deepening loop. `randomized` selects the
    /// `IDRTMinimaxRandomized` root search instead of the faithful
    /// alpha-beta search.
    fn compute_during_one_game_frame_with_mode(
        &mut self,
        gs_to_start_from: &GameState,
        randomized: bool,
        repeats: i32,
    ) -> Result<()> {
        let maxplayer = self.player_for_this_computation;
        let minplayer = 1 - self.player_for_this_computation;
        let mut lookahead = 1;
        let start_time = Instant::now();
        let cutoff = deadline(start_time, self.time_budget);

        if self.best_move.is_none() {
            self.best_move = self.greedy_action_scan(gs_to_start_from, maxplayer, cutoff);
        }

        if Instant::now() >= cutoff {
            return Ok(());
        }

        self.consecutive_frames_searching += 1;

        loop {
            if self.stack.is_none() {
                if self.n_leaves > self.max_leaves_so_far {
                    self.max_leaves_so_far = self.n_leaves;
                }
                self.min_ct = -1;
                self.max_ct = -1;
                self.n_leaves = 0;
            } else {
                lookahead = self.last_lookahead;
            }

            let tmp = self.stack_search(
                gs_to_start_from,
                maxplayer,
                minplayer,
                gs_to_start_from.get_time() + lookahead,
                Some(cutoff),
                false,
                randomized,
                repeats,
                true,
            );
            if let Some(tmp) = tmp {
                self.best_move = Some(tmp);
                if lookahead > self.max_depth_so_far {
                    self.max_depth_so_far = lookahead;
                }
            }
            if self.stack.as_ref().is_some_and(VecDeque::is_empty) {
                // Search was completed.
                self.stack = None;
                let next_lookahead =
                    ((self.min_ct + 1) - gs_to_start_from.get_time()).max(lookahead + 4);
                if (self.min_ct == -1 && self.max_ct == -1) || next_lookahead <= lookahead {
                    return Ok(());
                } else {
                    lookahead = next_lookahead;
                }
            }

            if start_time.elapsed() >= Duration::from_millis(self.time_budget.max(0) as u64) {
                break;
            }
        }
        self.last_lookahead = lookahead;
        Ok(())
    }

    fn get_best_action_so_far_inner(&self) -> PlayerAction {
        match &self.best_move {
            Some(action) => action.clone(),
            // Java returns null here; callers (and AiDump) treat that as an
            // error. Returning an empty action keeps the controller usable.
            None => PlayerAction::new(),
        }
    }

    /// Java's `greedyActionScan` for the iterative-deepening variants.
    fn greedy_action_scan(
        &self,
        gs: &GameState,
        player: i32,
        cutoff: Instant,
    ) -> Option<PlayerAction> {
        let mut best: Option<PlayerAction> = None;
        let mut best_score = 0.0f32;
        let mut generator = PlayerActionGenerator::new(gs, player, 10)
            .expect("greedyActionScan requires a player with executable actions");
        loop {
            let next = generator.get_next_action_owned(Some(cutoff));
            let no_more = next.is_none();
            // The previous code cloned the candidate and stored that same
            // clone after `clone_issue` mutated it; issuing the owned action
            // directly is equivalent and saves one joint-action allocation.
            if let Some(mut pa) = next {
                let gs2 = gs.clone_issue(&mut pa);
                let score = self.evaluation.evaluate(player, 1 - player, &gs2);
                if best.is_none() || score > best_score {
                    best = Some(pa);
                    best_score = score;
                }
            }
            if Instant::now() > cutoff {
                return best;
            }
            if no_more {
                return best;
            }
        }
    }

    /// The explicit-stack search. `randomized` and `repeats` select the
    /// randomized-root behavior of `IDRTMinimaxRandomized`. A `None` cutoff
    /// disables wall-clock checking entirely, which is what the deterministic
    /// fixed-horizon test hook uses.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::unnecessary_unwrap)]
    fn stack_search(
        &mut self,
        initial_gs: &GameState,
        maxplayer: i32,
        minplayer: i32,
        lookahead: i32,
        cutoff: Option<Instant>,
        need_a_result: bool,
        randomized: bool,
        repeats: i32,
        track_change_time: bool,
    ) -> Option<PlayerAction> {
        let fixed_root_action = self.fixed_randomized_root_action;
        if self.stack.is_none() {
            let mut stack = VecDeque::new();
            let root = if randomized {
                self.randomized_search_runs += 1;
                RTMiniMaxRandomizedRootNode::new(shallow_clone(initial_gs))
            } else {
                RTMiniMaxNode::new(0, shallow_clone(initial_gs), -VICTORY, VICTORY)
            };
            stack.push_front(root);
            self.stack = Some(stack);
        } else if self.stack.as_ref().is_some_and(VecDeque::is_empty) {
            return self.last_result.clone().and_then(|(action, _)| action);
        }

        while let Some(stack) = self.stack.as_mut() {
            if cutoff.is_some_and(|limit| Instant::now() >= limit) {
                break;
            }
            let Some(current) = stack.front() else {
                break;
            };

            match current.node_type {
                -1 => {
                    // `min_ct`/`max_ct` only feed the iterative-deepening
                    // lookahead choice. Fixed-horizon searches never read
                    // them, so a time-out leaf there can skip `winner()` and
                    // its per-call allocation.
                    let timed_out = current.gs.get_time() >= lookahead;
                    let winner = if track_change_time || !timed_out {
                        current.gs.winner()
                    } else {
                        -1
                    };
                    if timed_out || winner != -1 {
                        if track_change_time && winner == -1 {
                            let ct = current.gs.get_next_change_time();
                            if self.min_ct == -1 || ct < self.min_ct {
                                self.min_ct = ct;
                            }
                            if self.max_ct == -1 || ct > self.max_ct {
                                self.max_ct = ct;
                            }
                        }
                        self.n_leaves += 1;
                        let value = self.evaluation.evaluate(maxplayer, minplayer, &current.gs);
                        self.last_result = Some((None, value));
                        stack.pop_front();
                    } else if current.gs.can_execute_any_action(maxplayer) {
                        if randomized
                            && stack.len() > 1
                            && current.gs.can_execute_any_action(minplayer)
                        {
                            // Randomize which player is considered next. This is
                            // the only search difference in the randomized variant.
                            let node_type = self.rng.next_int(2) + 1;
                            stack.front_mut().unwrap().node_type = node_type;
                        } else {
                            stack.front_mut().unwrap().node_type = 0;
                        }
                    } else if current.gs.can_execute_any_action(minplayer) {
                        stack.front_mut().unwrap().node_type = 1;
                    } else {
                        stack.front_mut().unwrap().node_type = 2;
                    }
                }
                3 => {
                    // Randomized root.
                    let actions_none = stack.front().unwrap().actions.is_none();
                    if actions_none {
                        let node = stack.front_mut().unwrap();
                        let mut generator = PlayerActionGenerator::new(&node.gs, maxplayer, 10)
                            .expect("randomized root requires a player with executable actions");
                        let l = generator.get_size() as u64;
                        if l > self.max_potential_branching_so_far {
                            self.max_potential_branching_so_far = l;
                        }
                        node.scores = Some(vec![0.0; repeats.max(1) as usize]);
                        node.iterations_run = 0;
                        node.best = None;
                        let next = generator.get_next_action(cutoff);
                        node.actions = Some(generator);
                        if let Some(next) = next {
                            let mut next = next;
                            let gs2 = node.gs.clone_issue(&mut next);
                            stack.push_front(RTMiniMaxNode::new(-1, gs2, -VICTORY, VICTORY));
                        }
                        // On timeout Java breaks the switch and retries the
                        // current node on the next loop iteration.
                    } else {
                        let (last_action, last_value) =
                            self.last_result.clone().unwrap_or((None, 0.0));
                        {
                            let node = stack.front_mut().unwrap();
                            let scores = node.scores.get_or_insert_with(Vec::new);
                            if (node.iterations_run as usize) < scores.len() {
                                scores[node.iterations_run as usize] = last_value;
                            }
                            node.iterations_run += 1;
                        }
                        let iterations_run = stack.front().unwrap().iterations_run;
                        let repeat_count =
                            stack.front().unwrap().scores.as_ref().map_or(0, Vec::len) as i32;
                        if iterations_run < repeat_count {
                            let node = stack.front_mut().unwrap();
                            let next = node
                                .actions
                                .as_ref()
                                .expect("randomized root actions")
                                .get_last_action()
                                .cloned()
                                .expect("getLastAction returned null");
                            let gs2 = node.gs.clone_issue(&mut next.clone());
                            stack.push_front(RTMiniMaxNode::new(-1, gs2, -VICTORY, VICTORY));
                        } else {
                            let node = stack.front_mut().unwrap();
                            let scores = node.scores.as_ref().unwrap();
                            let n = scores.len().max(1) as f32;
                            let mut mean = 0.0f32;
                            for score in scores {
                                mean += score;
                            }
                            mean /= n;
                            let mut std_dev = 0.0f32;
                            for score in scores {
                                std_dev += (mean - score) * (mean - score);
                            }
                            std_dev /= n;
                            std_dev = std_dev.sqrt();
                            let score = mean - std_dev;
                            let root_action = node
                                .actions
                                .as_ref()
                                .and_then(|a| a.get_last_action().cloned());
                            let last_action = if fixed_root_action {
                                root_action
                            } else {
                                last_action.or(root_action)
                            };
                            if node.best.is_none()
                                || node.best.as_ref().is_some_and(|(_, best)| score > *best)
                            {
                                node.best = Some((last_action, score));
                            }
                            node.iterations_run = 0;
                            let next = node
                                .actions
                                .as_mut()
                                .expect("randomized root actions")
                                .get_next_action(cutoff);
                            if next.is_none() {
                                self.last_result = node.best.take();
                                let generated =
                                    node.actions
                                        .as_ref()
                                        .map(PlayerActionGenerator::get_generated)
                                        .unwrap_or(0) as u64;
                                if generated > self.max_branching_so_far {
                                    self.max_branching_so_far = generated;
                                }
                                stack.pop_front();
                            } else {
                                let mut next = next.unwrap();
                                let gs2 = node.gs.clone_issue(&mut next);
                                stack.push_front(RTMiniMaxNode::new(-1, gs2, -VICTORY, VICTORY));
                            }
                        }
                    }
                }
                0 | 1 => {
                    let is_max = current.node_type == 0;
                    if current.actions.is_none() {
                        let node = stack.front_mut().unwrap();
                        let mut generator = PlayerActionGenerator::new(
                            &node.gs,
                            if is_max { maxplayer } else { minplayer },
                            10,
                        )
                        .expect("action node requires executable actions");
                        let l = generator.get_size() as u64;
                        if l > self.max_potential_branching_so_far {
                            self.max_potential_branching_so_far = l;
                        }
                        node.best = None;
                        let next = generator.get_next_action_owned(cutoff);
                        node.actions = Some(generator);
                        if let Some(next) = next {
                            let (gs2, pending) = clone_issue_keeping_action(&node.gs, next);
                            let child_alpha = node.alpha;
                            let child_beta = node.beta;
                            node.pending_action = Some(pending);
                            stack.push_front(RTMiniMaxNode::new(-1, gs2, child_alpha, child_beta));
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
                            // Java labels the best child with the action returned
                            // by `getLastAction` (the pre-`issue` action); our node
                            // holds it, so no generator-side clone is needed.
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
                            .get_next_action_owned(cutoff);
                        let child = if pruned {
                            None
                        } else {
                            next.map(|next_action| {
                                clone_issue_keeping_action(&node.gs, next_action)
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
                            stack.pop_front();
                        } else {
                            let (gs2, pending) = child.unwrap();
                            let child_alpha = node.alpha;
                            let child_beta = node.beta;
                            node.pending_action = Some(pending);
                            stack.push_front(RTMiniMaxNode::new(-1, gs2, child_alpha, child_beta));
                        }
                    }
                }
                2 => {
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
                _ => panic!("unknown minimax node type"),
            }
        }

        if self.stack.as_ref().is_some_and(VecDeque::is_empty) {
            return self.last_result.clone().and_then(|(action, _)| action);
        }
        if need_a_result {
            let head = self.stack.as_ref().and_then(|s| s.back())?;
            if let Some((action, _)) = &head.best {
                return action.clone();
            }
            return Some(
                head.actions
                    .as_ref()
                    .map(PlayerActionGenerator::get_random)
                    .unwrap_or_default(),
            );
        }
        None
    }
}

impl Default for IDRTMinimax {
    fn default() -> Self {
        Self::new()
    }
}

impl AI for IDRTMinimax {
    fn reset(&mut self) {
        self.gs_to_start_from = None;
        self.consecutive_frames_searching = 0;
        self.stack = None;
        self.last_result = None;
        self.best_move = None;
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            self.start_new_computation_inner(player, shallow_clone(gs));
            self.compute_during_one_game_frame_inner()?;
            Ok(self.get_best_action_so_far_inner())
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self::with_evaluation(
            self.time_budget,
            Arc::clone(&self.evaluation),
        ))
    }

    fn name(&self) -> &'static str {
        "IDRTMinimax"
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
                "EvaluationFunction",
                ParameterType::String,
                ParameterValue::String(self.evaluation.name().to_string()),
            ),
        ]
    }

    fn statistics_string(&self) -> Option<String> {
        Some(format!(
            "max depth: {} , max branching factor (potential): {}({}) , max leaves: {} , max consecutive frames: {}",
            self.max_depth_so_far,
            self.max_branching_so_far,
            self.max_potential_branching_so_far,
            self.max_leaves_so_far,
            self.max_consecutive_frames_searching_so_far
        ))
    }
}

impl AIWithComputationBudget for IDRTMinimax {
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
        Box::new(Self::with_evaluation(
            self.time_budget,
            Arc::clone(&self.evaluation),
        ))
    }
}

impl InterruptibleAI for IDRTMinimax {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.start_new_computation_inner(player, gs);
        Ok(())
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.compute_during_one_game_frame_inner()
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        Ok(self.get_best_action_so_far_inner())
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(Self::with_evaluation(
            self.time_budget,
            Arc::clone(&self.evaluation),
        ))
    }
}

/// `IDRTMinimaxRandomized`.
///
/// Java bug reproduced: `computeDuringOneGameFrame` is inherited unchanged and
/// calls `timeBoundedRealTimeMinimaxABOutsideStack`, never
/// `timeBoundedRealTimeMinimaxRandomizedABOutsideStack`. Consequently this class
/// behaves exactly like `IDRTMinimax` during normal play. The randomized search
/// is still ported and exposed as a method for direct use and tests.
pub struct IDRTMinimaxRandomized {
    pub base: IDRTMinimax,
    pub repeats: i32,
}

impl IDRTMinimaxRandomized {
    /// Java default: 100 ms, 10 repeats.
    pub fn new() -> Self {
        Self::with_time_budget_and_repeats(100, 10)
    }

    pub fn with_utt(_utt: &UnitTypeTable) -> Self {
        Self::new()
    }

    pub fn with_time_budget_and_repeats(time_budget: i32, repeats: i32) -> Self {
        Self {
            base: IDRTMinimax::with_time_budget(time_budget),
            repeats,
        }
    }

    /// The never-called Java method, ported for completeness.
    #[allow(clippy::too_many_arguments)]
    pub fn time_bounded_real_time_minimax_randomized_ab_outside_stack(
        &mut self,
        initial_gs: &GameState,
        maxplayer: i32,
        minplayer: i32,
        lookahead: i32,
        cutoff: Instant,
        need_a_result: bool,
    ) -> Option<PlayerAction> {
        self.base.stack_search(
            initial_gs,
            maxplayer,
            minplayer,
            lookahead,
            Some(cutoff),
            need_a_result,
            true,
            self.repeats,
            true,
        )
    }
}

impl Default for IDRTMinimaxRandomized {
    fn default() -> Self {
        Self::new()
    }
}

impl AI for IDRTMinimaxRandomized {
    fn reset(&mut self) {
        self.base.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.base.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            base: IDRTMinimax::with_evaluation(
                self.base.time_budget,
                Arc::clone(&self.base.evaluation),
            ),
            repeats: self.repeats,
        })
    }

    fn name(&self) -> &'static str {
        "IDRTMinimaxRandomized"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        let mut parameters = self.base.get_parameters();
        parameters.push(ParameterSpecification::new(
            "Repeats",
            ParameterType::Int,
            ParameterValue::Int(self.repeats as i64),
        ));
        parameters
    }

    fn statistics_string(&self) -> Option<String> {
        self.base.statistics_string()
    }
}

impl AIWithComputationBudget for IDRTMinimaxRandomized {
    fn time_budget(&self) -> i32 {
        self.base.time_budget
    }
    fn set_time_budget(&mut self, milliseconds: i32) {
        self.base.time_budget = milliseconds;
    }
    fn iterations_budget(&self) -> i32 {
        self.base.iterations_budget
    }
    fn set_iterations_budget(&mut self, iterations: i32) {
        self.base.iterations_budget = iterations;
    }
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(Self {
            base: IDRTMinimax::with_evaluation(
                self.base.time_budget,
                Arc::clone(&self.base.evaluation),
            ),
            repeats: self.repeats,
        })
    }
}

impl InterruptibleAI for IDRTMinimaxRandomized {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.base.start_new_computation_inner(player, gs);
        Ok(())
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.base.compute_during_one_game_frame_inner()
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        Ok(self.base.get_best_action_so_far_inner())
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(Self {
            base: IDRTMinimax::with_evaluation(
                self.base.time_budget,
                Arc::clone(&self.base.evaluation),
            ),
            repeats: self.repeats,
        })
    }
}

/// Corrected [`IDRTMinimaxRandomized`].
///
/// Java's `computeDuringOneGameFrame` is inherited from `IDRTMinimax` and calls
/// the non-randomized stack search, so the stock randomized controller behaves
/// exactly like `IDRTMinimax`. This variant runs the randomized-root search
/// (`timeBoundedRealTimeMinimaxRandomizedABOutsideStack`) during normal play,
/// and returns the root action that was sampled rather than the action
/// propagated out of the child subtree.
pub struct IDRTMinimaxRandomizedFixed {
    pub base: IDRTMinimax,
    pub repeats: i32,
}

impl IDRTMinimaxRandomizedFixed {
    pub fn new() -> Self {
        Self::with_time_budget_and_repeats(100, 10)
    }

    pub fn with_utt(_utt: &UnitTypeTable) -> Self {
        Self::new()
    }

    pub fn with_time_budget_and_repeats(time_budget: i32, repeats: i32) -> Self {
        let mut base = IDRTMinimax::with_time_budget(time_budget);
        base.fixed_randomized_root_action = true;
        Self { base, repeats }
    }

    fn fixed_base(time_budget: i32, evaluation: Arc<dyn EvaluationFunction>) -> IDRTMinimax {
        let mut base = IDRTMinimax::with_evaluation(time_budget, evaluation);
        base.fixed_randomized_root_action = true;
        base
    }

    /// Deterministic-horizon hook mirroring
    /// [`IDRTMinimax::get_action_fixed_horizon`], but using the randomized
    /// root search. Used by the focused tests.
    pub fn get_action_fixed_horizon(
        &mut self,
        player: i32,
        gs: &GameState,
        horizon: i32,
    ) -> Result<PlayerAction> {
        if !gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }
        self.base
            .start_new_computation_inner(player, shallow_clone(gs));
        let action = self.base.stack_search(
            gs,
            player,
            1 - player,
            gs.get_time() + horizon,
            None,
            true,
            true,
            self.repeats,
            false,
        );
        self.base.stack = None;
        Ok(action.unwrap_or_default())
    }

    /// One randomized iterative-deepening frame on the state saved by
    /// `start_new_computation`. Mirrors `IDRTMinimax`'s take/restore so a
    /// later `get_best_action_so_far` call still has its fallback state.
    fn compute_randomized_inner(&mut self) -> Result<()> {
        let gs_to_start_from = self
            .base
            .gs_to_start_from
            .take()
            .expect("start_new_computation must be called first");
        let result = self.base.compute_during_one_game_frame_with_mode(
            &gs_to_start_from,
            true,
            self.repeats,
        );
        self.base.gs_to_start_from = Some(gs_to_start_from);
        result
    }
}

impl Default for IDRTMinimaxRandomizedFixed {
    fn default() -> Self {
        Self::new()
    }
}

impl AI for IDRTMinimaxRandomizedFixed {
    fn reset(&mut self) {
        self.base.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if !gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }
        self.base
            .start_new_computation_inner(player, shallow_clone(gs));
        self.compute_randomized_inner()?;
        Ok(self.base.get_best_action_so_far_inner())
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            base: Self::fixed_base(self.base.time_budget, Arc::clone(&self.base.evaluation)),
            repeats: self.repeats,
        })
    }

    fn name(&self) -> &'static str {
        "IDRTMinimaxRandomizedFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        let mut parameters = self.base.get_parameters();
        parameters.push(ParameterSpecification::new(
            "Repeats",
            ParameterType::Int,
            ParameterValue::Int(self.repeats as i64),
        ));
        parameters
    }

    fn statistics_string(&self) -> Option<String> {
        self.base.statistics_string()
    }
}

impl AIWithComputationBudget for IDRTMinimaxRandomizedFixed {
    fn time_budget(&self) -> i32 {
        self.base.time_budget
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.base.time_budget = milliseconds;
    }

    fn iterations_budget(&self) -> i32 {
        self.base.iterations_budget
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.base.iterations_budget = iterations;
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(Self {
            base: Self::fixed_base(self.base.time_budget, Arc::clone(&self.base.evaluation)),
            repeats: self.repeats,
        })
    }
}

impl InterruptibleAI for IDRTMinimaxRandomizedFixed {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.base.start_new_computation_inner(player, gs);
        Ok(())
    }

    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.compute_randomized_inner()
    }

    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        Ok(self.base.get_best_action_so_far_inner())
    }

    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(Self {
            base: Self::fixed_base(self.base.time_budget, Arc::clone(&self.base.evaluation)),
            repeats: self.repeats,
        })
    }
}

/// Backwards-compatible Rust name for the randomized iterative-deepening
/// minimax controller. Java calls this class `IDRTMinimaxRandomized`.
pub struct RTMinimaxRandomized {
    pub inner: IDRTMinimaxRandomized,
}

impl RTMinimaxRandomized {
    pub fn new() -> Self {
        Self {
            inner: IDRTMinimaxRandomized::new(),
        }
    }

    pub fn with_utt(utt: &UnitTypeTable) -> Self {
        Self {
            inner: IDRTMinimaxRandomized::with_utt(utt),
        }
    }
}

impl Default for RTMinimaxRandomized {
    fn default() -> Self {
        Self::new()
    }
}

impl AI for RTMinimaxRandomized {
    fn reset(&mut self) {
        self.inner.reset();
    }
    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }
    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            inner: self.inner.clone_box_as_randomized(),
        })
    }
    fn name(&self) -> &'static str {
        "RTMinimaxRandomized"
    }
    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }
    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }
}

impl AIWithComputationBudget for RTMinimaxRandomized {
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
            inner: self.inner.clone_box_as_randomized(),
        })
    }
}

impl IDRTMinimaxRandomized {
    fn clone_box_as_randomized(&self) -> IDRTMinimaxRandomized {
        IDRTMinimaxRandomized {
            base: IDRTMinimax::with_evaluation(
                self.base.time_budget,
                Arc::clone(&self.base.evaluation),
            ),
            repeats: self.repeats,
        }
    }
}
