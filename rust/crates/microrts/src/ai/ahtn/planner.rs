//! Adversarial bounded-depth planner (`ai.ahtn.planner`).
//!
//! This is a faithful port of `AdversarialBoundedDepthPlannerAlphaBeta`,
//! `AdversarialChoicePoint` and `MethodDecompositionState`, including the
//! alpha-beta pruning, iterative deepening, playout evaluation, state
//! capture/restore, and Java's binding-list/trail bookkeeping.
//!
//! Java stores the planner statistics in static fields. Rust stores them in a
//! process-wide mutex; the arithmetic and the fact that they accumulate across
//! instances match Java.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use crate::ai::evaluation::{EvaluationFunction, VICTORY};
use crate::ai::AI;
use crate::error::{Error, Result};
use crate::state::GameState;

use super::domain::{
    clone_decomposition_tracking_descendants, convert_to_operator_list_unsorted, Domain, MdRef,
    EXECUTION_ACTION_ISSUE, EXECUTION_CHOICE_POINT, EXECUTION_FAILURE, EXECUTION_SUCCESS,
    EXECUTION_WAITING_FOR_ACTION, METHOD_CONDITION, METHOD_METHOD, METHOD_NON_BRANCHING_CONDITION,
    METHOD_OPERATOR, METHOD_PARALLEL, METHOD_SEQUENCE,
};
use super::predefined::PredefinedOperators;
use super::term::{Binding, Term};

/// Java `AdversarialBoundedDepthPlannerAlphaBeta.ALPHA_BETA_CUT`.
pub static ALPHA_BETA_CUT: AtomicBool = AtomicBool::new(true);
/// Java `AdversarialBoundedDepthPlannerAlphaBeta.SIMULATE_UNTIL_NEXT_CHOICEPOINT`.
pub static SIMULATE_UNTIL_NEXT_CHOICEPOINT: AtomicBool = AtomicBool::new(true);
/// Java `AdversarialBoundedDepthPlannerAlphaBeta.MAX_TREE_DEPTH`.
pub const MAX_TREE_DEPTH: i32 = 25;

static N_PLAYOUTS: AtomicI32 = AtomicI32::new(0);

/// Identity hash for the planner's `u64` decomposition IDs. The map is tiny
/// (a handful of saved nodes), so skipping SipHash is a measurable win on the
/// hottest capture/restore path.
#[derive(Default)]
struct IdHasher(u64);

impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = self.0.wrapping_mul(31).wrapping_add(u64::from(*byte));
        }
    }

    fn write_u64(&mut self, value: u64) {
        // SplitMix64 finalizer keeps sequential IDs spread across the whole
        // word (hashbrown uses the top bits for its control bytes too).
        let mut z = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }
}

type ExecutionStateMap =
    HashMap<u64, (MdRef, MethodDecompositionState), BuildHasherDefault<IdHasher>>;

#[derive(Clone, Debug)]
struct PlannerStatistics {
    n_iterative_deepening_runs: i64,
    max_iterative_deepening_depth: f64,
    average_iterative_deepening_depth: f64,
    n_trees: i64,
    max_tree_leaves: f64,
    average_tree_leaves: f64,
    max_tree_nodes: f64,
    average_tree_nodes: f64,
    max_tree_depth: f64,
    average_tree_depth: f64,
    max_time_depth: f64,
    average_time_depth: f64,
}

impl PlannerStatistics {
    const fn new() -> Self {
        PlannerStatistics {
            n_iterative_deepening_runs: 0,
            max_iterative_deepening_depth: 0.0,
            average_iterative_deepening_depth: 0.0,
            n_trees: 0,
            max_tree_leaves: 0.0,
            average_tree_leaves: 0.0,
            max_tree_nodes: 0.0,
            average_tree_nodes: 0.0,
            max_tree_depth: 0.0,
            average_tree_depth: 0.0,
            max_time_depth: 0.0,
            average_time_depth: 0.0,
        }
    }
}

static STATISTICS: Mutex<PlannerStatistics> = Mutex::new(PlannerStatistics::new());

/// Java `AdversarialBoundedDepthPlannerAlphaBeta.clearStatistics`.
pub fn clear_statistics() {
    let mut statistics = STATISTICS
        .lock()
        .expect("planner statistics mutex poisoned");
    *statistics = PlannerStatistics::new();
}

/// Java `AHTNAI.statisticsString`.
pub fn statistics_string() -> String {
    let statistics = STATISTICS
        .lock()
        .expect("planner statistics mutex poisoned");
    format!(
        "Max depth: {}, Average depth: {}, Max tree leaves: {}, Average tree leaves: {}, Max tree nodes: {}, Average tree nodes: {}, Max tree depth: {}, Average tree depth: {}, Max time depth: {}, Average time depth: {}",
        statistics.max_iterative_deepening_depth,
        statistics.average_iterative_deepening_depth
            / statistics.n_iterative_deepening_runs as f64,
        statistics.max_tree_leaves,
        statistics.average_tree_leaves / statistics.n_trees as f64,
        statistics.max_tree_nodes,
        statistics.average_tree_nodes / statistics.n_trees as f64,
        statistics.max_tree_depth,
        statistics.average_tree_depth / statistics.n_trees as f64,
        statistics.max_time_depth,
        statistics.average_time_depth / statistics.n_trees as f64,
    )
}

fn n_playouts() -> i32 {
    N_PLAYOUTS.load(Ordering::Relaxed)
}

/// Reborrow an optional trait-object reference for one call. This keeps the
/// borrow short enough to use the playout AI again on the next search iteration.
fn reborrow_playout_ai<'b>(playout_ai: &'b mut Option<&mut dyn AI>) -> Option<&'b mut dyn AI> {
    playout_ai.as_mut().map(|ai| &mut **ai as &mut dyn AI)
}

/// `ai.ahtn.planner.MethodDecompositionState`.
#[derive(Clone, Debug)]
pub struct MethodDecompositionState {
    execution_state: i32,
    operator_executing_state: i32,
    operators_being_executed: Option<Vec<MdRef>>,
}

impl MethodDecompositionState {
    pub fn new(decomposition: &MdRef) -> Self {
        let node = decomposition.borrow();
        MethodDecompositionState {
            execution_state: node.execution_state,
            operator_executing_state: node.operator_executing_state,
            operators_being_executed: node
                .operators_being_executed
                .as_ref()
                .map(|operators| operators.to_vec()),
        }
    }

    pub fn restore_state(&self, decomposition: &MdRef) {
        let mut node = decomposition.borrow_mut();
        node.execution_state = self.execution_state;
        node.operator_executing_state = self.operator_executing_state;
        match &self.operators_being_executed {
            None => node.operators_being_executed = None,
            Some(operators) => {
                if node.operators_being_executed.is_none() {
                    node.operators_being_executed = Some(Vec::new());
                }
                let destination = node
                    .operators_being_executed
                    .as_mut()
                    .expect("operators list was just created");
                destination.clear();
                destination.extend_from_slice(operators);
            }
        }
    }
}

/// A frozen plan captured at a leaf evaluation.
///
/// Java snapshots a leaf plan with `MethodDecomposition.clone()`, which deep
/// copies every node (including unexecuted methods and conditions). The only
/// consumer of a best plan is `convertToOperatorList` (at the root, and in
/// callers of `get_best_plan`), so a snapshot can store exactly that list and
/// rebuild an equivalent operator tree once at the end. This is observationally
/// identical for AHTN's plan output while avoiding thousands of deep node
/// clones per decision.
#[derive(Clone, Debug)]
pub struct PlanSnapshot {
    operators: Rc<Vec<(i32, Vec<Term>)>>,
}

/// A plan argument to `processEvaluation`: either an already frozen snapshot
/// (propagated from a child) or the live plan root (a leaf), which is only
/// captured when the evaluation is actually stored. Java clones at the leaf
/// before calling `processEvaluation`; deferring the copy to the store branch
/// is observationally identical and avoids cloning plans that lose alpha-beta.
#[derive(Clone, Copy)]
enum PlanArg<'a> {
    Frozen(&'a PlanSnapshot),
    Root(&'a MdRef),
}

impl PlanArg<'_> {
    fn into_snapshot(self) -> PlanSnapshot {
        match self {
            PlanArg::Frozen(snapshot) => snapshot.clone(),
            PlanArg::Root(root) => PlanSnapshot::capture(root),
        }
    }
}

impl PlanSnapshot {
    fn capture(decomposition: &MdRef) -> Self {
        PlanSnapshot {
            operators: Rc::new(convert_to_operator_list_unsorted(decomposition)),
        }
    }

    /// Rebuilds a `(:sequence <operator> ...)` decomposition whose
    /// `convert_to_operator_list` output is exactly the captured list.
    fn to_decomposition(&self) -> MdRef {
        let mut sequence = super::domain::MethodDecomposition::new_empty();
        sequence.md_type = METHOD_SEQUENCE;
        let mut children = Vec::new();
        for (cycle, terms) in self.operators.iter() {
            for term in terms {
                let mut operator = super::domain::MethodDecomposition::new_operator(term.clone());
                operator.updated_term = Some(term.clone());
                operator.updated_term_cycle = *cycle;
                children.push(Rc::new(RefCell::new(operator)));
            }
        }
        sequence.subelements = Some(children);
        Rc::new(RefCell::new(sequence))
    }
}

/// `ai.ahtn.planner.AdversarialChoicePoint`.
pub struct AdversarialChoicePoint {
    pub max_plan_root: MdRef,
    pub min_plan_root: MdRef,
    pub choice_point_player_max: Option<MdRef>,
    pub choice_point_player_min: Option<MdRef>,
    pub gs: GameState,
    last_time_operators_issued: i32,
    operator_depth: i32,

    possible_methods: Option<Vec<usize>>,
    updated_clause: Option<super::domain::Clause>,
    updated_clause_had_any_matches: bool,
    last_bindings: Option<Vec<Binding>>,

    execution_state: ExecutionStateMap,
    /// Small MRU cache of IDs already present in `execution_state`. Entries are
    /// never removed from the map, so a hit guarantees the saved state exists.
    /// Pending operators and the active choice point are captured repeatedly
    /// on every simulated game cycle.
    recent_capture_ids: [u64; 8],
    recent_capture_next: usize,
    choice_point_state_captured: bool,

    pub minimax_type: i32,
    pub best_evaluation: f32,
    pub best_max_plan: Option<PlanSnapshot>,
    pub best_min_plan: Option<PlanSnapshot>,
    alpha: f32,
    beta: f32,
}

impl AdversarialChoicePoint {
    pub fn new(
        choice_point_player_max: Option<MdRef>,
        choice_point_player_min: Option<MdRef>,
        max_plan_root: &MdRef,
        min_plan_root: &MdRef,
        gs: GameState,
        operator_depth: i32,
        last_time_operators_issued: i32,
    ) -> Self {
        let mut choice_point = AdversarialChoicePoint {
            max_plan_root: max_plan_root.clone(),
            min_plan_root: min_plan_root.clone(),
            choice_point_player_max,
            choice_point_player_min,
            gs,
            last_time_operators_issued,
            operator_depth,
            possible_methods: None,
            updated_clause: None,
            updated_clause_had_any_matches: false,
            last_bindings: None,
            execution_state: ExecutionStateMap::default(),
            recent_capture_ids: [0; 8],
            recent_capture_next: 0,
            choice_point_state_captured: false,
            minimax_type: -1,
            best_evaluation: 0.0,
            best_max_plan: None,
            best_min_plan: None,
            alpha: 0.0,
            beta: 0.0,
        };
        choice_point.capture_execution_state(max_plan_root);
        choice_point.capture_execution_state(min_plan_root);
        choice_point
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_alpha_beta(
        choice_point_player_max: Option<MdRef>,
        choice_point_player_min: Option<MdRef>,
        max_plan_root: &MdRef,
        min_plan_root: &MdRef,
        gs: GameState,
        operator_depth: i32,
        last_time_operators_issued: i32,
        alpha: f32,
        beta: f32,
        save_execution_state: bool,
    ) -> Self {
        let mut choice_point = AdversarialChoicePoint {
            max_plan_root: max_plan_root.clone(),
            min_plan_root: min_plan_root.clone(),
            choice_point_player_max,
            choice_point_player_min,
            gs,
            last_time_operators_issued,
            operator_depth,
            possible_methods: None,
            updated_clause: None,
            updated_clause_had_any_matches: false,
            last_bindings: None,
            execution_state: ExecutionStateMap::default(),
            recent_capture_ids: [0; 8],
            recent_capture_next: 0,
            choice_point_state_captured: false,
            minimax_type: -1,
            best_evaluation: 0.0,
            best_max_plan: None,
            best_min_plan: None,
            alpha,
            beta,
        };
        if save_execution_state {
            choice_point.capture_execution_state(max_plan_root);
            choice_point.capture_execution_state(min_plan_root);
        } else {
            choice_point.capture_execution_state_non_recursive(max_plan_root);
            choice_point.capture_execution_state_non_recursive(min_plan_root);
        }
        choice_point
    }

    /// Java `AdversarialChoicePoint.cloneForMCTS`.
    ///
    /// Java deliberately does not copy the expansion bookkeeping
    /// (`possibleMethods`, `updatedClause`, `lastBindings`) or minimax state.
    pub fn clone_for_mcts(&self) -> Self {
        let max_tracked: Vec<MdRef> = self.choice_point_player_max.iter().cloned().collect();
        let mut max_new = vec![None; max_tracked.len()];
        let max_plan_root = clone_decomposition_tracking_descendants(
            &self.max_plan_root,
            &max_tracked,
            &mut max_new,
        );
        let choice_point_player_max = max_new.into_iter().next().flatten();

        let min_tracked: Vec<MdRef> = self.choice_point_player_min.iter().cloned().collect();
        let mut min_new = vec![None; min_tracked.len()];
        let min_plan_root = clone_decomposition_tracking_descendants(
            &self.min_plan_root,
            &min_tracked,
            &mut min_new,
        );
        let choice_point_player_min = min_new.into_iter().next().flatten();

        AdversarialChoicePoint {
            max_plan_root,
            min_plan_root,
            choice_point_player_max,
            choice_point_player_min,
            gs: self.gs.clone(),
            last_time_operators_issued: self.last_time_operators_issued,
            operator_depth: self.operator_depth,
            possible_methods: None,
            updated_clause: None,
            updated_clause_had_any_matches: false,
            last_bindings: None,
            execution_state: ExecutionStateMap::default(),
            recent_capture_ids: [0; 8],
            recent_capture_next: 0,
            choice_point_state_captured: false,
            minimax_type: -1,
            best_evaluation: 0.0,
            best_max_plan: None,
            best_min_plan: None,
            alpha: 0.0,
            beta: 0.0,
        }
    }

    pub fn get_alpha(&self) -> f32 {
        self.alpha
    }

    pub fn get_beta(&self) -> f32 {
        self.beta
    }

    pub fn set_alpha(&mut self, alpha: f32) {
        self.alpha = alpha;
    }

    pub fn set_beta(&mut self, beta: f32) {
        self.beta = beta;
    }

    pub fn get_operator_depth(&self) -> i32 {
        self.operator_depth
    }

    pub fn get_last_time_operators_issued(&self) -> i32 {
        self.last_time_operators_issued
    }

    pub fn set_last_time_operators_issued(&mut self, value: i32) {
        self.last_time_operators_issued = value;
    }

    pub fn capture_execution_state(&mut self, decomposition: &MdRef) {
        let id = decomposition.borrow().id;
        self.execution_state.insert(
            id,
            (
                decomposition.clone(),
                MethodDecompositionState::new(decomposition),
            ),
        );
        let (subelement_count, method) = {
            let node = decomposition.borrow();
            (
                node.subelements.as_ref().map(Vec::len),
                node.method
                    .as_ref()
                    .map(|method| method.decomposition.clone()),
            )
        };
        if let Some(count) = subelement_count {
            for index in 0..count {
                let subelement = decomposition
                    .borrow()
                    .subelements
                    .as_ref()
                    .expect("subelements")[index]
                    .clone();
                self.capture_execution_state(&subelement);
            }
        }
        if let Some(method) = method {
            self.capture_execution_state(&method);
        }
    }

    pub fn capture_execution_state_non_recursive(&mut self, decomposition: &MdRef) {
        // Drop the `Ref` before hashing/inserting; `MethodDecompositionState`
        // takes its own borrow only if the entry is vacant.
        let id = decomposition.borrow().id;
        if self.recent_capture_ids.contains(&id) {
            return;
        }
        self.recent_capture_ids[self.recent_capture_next] = id;
        self.recent_capture_next = (self.recent_capture_next + 1) % self.recent_capture_ids.len();
        self.execution_state.entry(id).or_insert_with(|| {
            (
                decomposition.clone(),
                MethodDecompositionState::new(decomposition),
            )
        });
    }

    pub fn restore_execution_state(&mut self) {
        for (decomposition, state) in self.execution_state.values() {
            state.restore_state(decomposition);
        }
    }

    pub fn restore_after_pop(&mut self) {
        if let Some(choice_point) = &self.choice_point_player_max {
            let mut node = choice_point.borrow_mut();
            if node.md_type == METHOD_METHOD {
                node.set_method(None);
            }
        }
        if let Some(choice_point) = &self.choice_point_player_min {
            let mut node = choice_point.borrow_mut();
            if node.md_type == METHOD_METHOD {
                node.set_method(None);
            }
        }
    }

    /// Java `nextExpansion`. Java receives `previous_cp` as an argument, but
    /// every caller passes `this`; the port captures into `self`.
    pub fn next_expansion(
        &mut self,
        dd: &Domain,
        bindings: &mut Vec<Binding>,
        renaming_index: i32,
    ) -> Result<bool> {
        if let Some(choice_point) = self.choice_point_player_max.clone() {
            if !self.choice_point_state_captured {
                self.capture_execution_state_non_recursive(&choice_point);
                self.choice_point_state_captured = true;
            }
            let md_type = choice_point.borrow().md_type;
            if md_type == METHOD_METHOD {
                return self.next_method_expansion(&choice_point, dd, bindings, renaming_index);
            } else if md_type == METHOD_CONDITION || md_type == METHOD_NON_BRANCHING_CONDITION {
                return self.next_condition_expansion(&choice_point, bindings);
            }
            return Err(Error::Invalid(
                "Wrong MethodDecomposition in choicePoint!".to_string(),
            ));
        }

        let Some(choice_point) = self.choice_point_player_min.clone() else {
            return Err(Error::Invalid(
                "choice point has neither a max nor a min decomposition".to_string(),
            ));
        };
        if !self.choice_point_state_captured {
            self.capture_execution_state_non_recursive(&choice_point);
            self.choice_point_state_captured = true;
        }
        let md_type = choice_point.borrow().md_type;
        if md_type == METHOD_METHOD {
            self.next_method_expansion(&choice_point, dd, bindings, renaming_index)
        } else if md_type == METHOD_CONDITION || md_type == METHOD_NON_BRANCHING_CONDITION {
            self.next_condition_expansion(&choice_point, bindings)
        } else {
            Err(Error::Invalid(
                "Wrong MethodDecomposition in choicePoint!".to_string(),
            ))
        }
    }

    fn next_condition_expansion(
        &mut self,
        choice_point: &MdRef,
        bindings: &mut Vec<Binding>,
    ) -> Result<bool> {
        if self.updated_clause.is_none() {
            let clause = choice_point
                .borrow()
                .clause
                .clone()
                .ok_or_else(|| Error::Invalid("condition without a clause".to_string()))?;
            let mut clause = clause;
            clause.apply_bindings(bindings);
            self.updated_clause = Some(clause);
            self.updated_clause_had_any_matches = false;
            self.last_bindings = None;
        }

        loop {
            let next = self
                .updated_clause
                .as_mut()
                .expect("updated clause is set")
                .next_match(&self.gs);
            match next {
                None => {
                    if self.updated_clause_had_any_matches {
                        self.updated_clause = None;
                        return Ok(false);
                    }
                    choice_point.borrow_mut().set_execution_state(2);
                    self.updated_clause_had_any_matches = true;
                    return Ok(true);
                }
                Some(matches) => {
                    if self.last_bindings.as_ref() == Some(&matches) {
                        continue;
                    }
                    self.last_bindings = Some(matches.clone());
                    self.updated_clause_had_any_matches = true;
                    choice_point.borrow_mut().set_execution_state(1);
                    // Java prepends each binding in order, reversing the match
                    // list into the front. Two reverses plus an append produce
                    // the same list with linear work instead of one `insert(0)`
                    // shift per binding.
                    bindings.reverse();
                    bindings.extend(matches);
                    bindings.reverse();
                    return Ok(true);
                }
            }
        }
    }

    fn next_method_expansion(
        &mut self,
        choice_point: &MdRef,
        dd: &Domain,
        bindings: &[Binding],
        renaming_index: i32,
    ) -> Result<bool> {
        if self.possible_methods.is_none() {
            let functor = choice_point
                .borrow()
                .term
                .as_ref()
                .ok_or_else(|| Error::Invalid("method choice point has no term".to_string()))?
                .functor
                .clone();
            let indices = dd
                .get_method_indices_for_goal(&functor)
                .ok_or_else(|| Error::Invalid(format!("No methods for: {functor}")))?;
            self.possible_methods = Some(indices.to_vec());
        }

        if self.possible_methods.as_ref().is_some_and(Vec::is_empty) {
            self.possible_methods = None;
            choice_point.borrow_mut().set_method(None);
            return Ok(false);
        }

        let index = self
            .possible_methods
            .as_mut()
            .expect("possible methods is set")
            .remove(0);
        let original = &dd.methods[index];
        self.set_method(choice_point, original, bindings, renaming_index)?;
        Ok(true)
    }

    fn set_method(
        &self,
        choice_point: &MdRef,
        original: &super::domain::HtnMethod,
        bindings: &[Binding],
        renaming_index: i32,
    ) -> Result<()> {
        let mut method = original.clone();
        {
            let node = choice_point.borrow();
            let goal_term = node
                .term
                .as_ref()
                .ok_or_else(|| Error::Invalid("method choice point has no term".to_string()))?;
            // Java would throw a NullPointerException if unification returned
            // null; shipped domains only contain unifiable methods, so
            // treating it as an empty binding list keeps behavior identical.
            let mut method_bindings = method
                .head
                .simple_unification_destructive_no_shared_variables(goal_term, &self.gs)
                .unwrap_or_default();
            // Applying the two lists back-to-back (method unification first,
            // then the planner's bindings) is exactly one ordered scan, so
            // concatenate them and walk the decomposition once.
            method_bindings.extend_from_slice(bindings);
            method.apply_bindings_and_rename(&method_bindings, renaming_index);
        }
        choice_point.borrow_mut().set_method(Some(method));
        Ok(())
    }

    /// Java `processEvaluation`.
    ///
    /// Plans are compact `PlanSnapshot`s; cloning one only bumps an `Rc`.
    pub fn process_evaluation(
        &mut self,
        evaluation: f32,
        max_plan: Option<&PlanSnapshot>,
        min_plan: Option<&PlanSnapshot>,
    ) -> bool {
        self.process_evaluation_args(
            evaluation,
            max_plan.map(PlanArg::Frozen),
            min_plan.map(PlanArg::Frozen),
        )
    }

    /// `processEvaluation` with lazy plan capture for leaf callers.
    #[allow(clippy::collapsible_match)]
    fn process_evaluation_args(
        &mut self,
        evaluation: f32,
        max_plan: Option<PlanArg<'_>>,
        min_plan: Option<PlanArg<'_>>,
    ) -> bool {
        match self.minimax_type {
            -1 => {
                self.best_evaluation = evaluation;
                self.best_max_plan = max_plan.map(PlanArg::into_snapshot);
                self.best_min_plan = min_plan.map(PlanArg::into_snapshot);
                self.minimax_type = if self.choice_point_player_max.is_some() {
                    0
                } else {
                    1
                };
            }
            0 => {
                if (self.best_max_plan.is_none()
                    && (max_plan.is_some() || evaluation > self.best_evaluation))
                    || (self.best_max_plan.is_some()
                        && min_plan.is_some()
                        && evaluation > self.best_evaluation)
                {
                    self.best_evaluation = evaluation;
                    self.best_max_plan = max_plan.map(PlanArg::into_snapshot);
                    self.best_min_plan = min_plan.map(PlanArg::into_snapshot);
                }
            }
            1 => {
                if (self.best_min_plan.is_none()
                    && (min_plan.is_some() || evaluation < self.best_evaluation))
                    || (self.best_min_plan.is_some()
                        && min_plan.is_some()
                        && evaluation < self.best_evaluation)
                {
                    self.best_evaluation = evaluation;
                    self.best_max_plan = max_plan.map(PlanArg::into_snapshot);
                    self.best_min_plan = min_plan.map(PlanArg::into_snapshot);
                }
            }
            _ => {}
        }

        if self.minimax_type == 0 {
            self.alpha = self.alpha.max(evaluation);
        } else if self.minimax_type == 1 {
            self.beta = self.beta.min(evaluation);
        }
        self.beta <= self.alpha
    }

    fn child_choice_point(
        &self,
        choice_point_player_max: Option<MdRef>,
        choice_point_player_min: Option<MdRef>,
        gs: GameState,
        operator_depth: i32,
        last_time_operators_issued: i32,
    ) -> Self {
        AdversarialChoicePoint::with_alpha_beta(
            choice_point_player_max,
            choice_point_player_min,
            &self.max_plan_root,
            &self.min_plan_root,
            gs,
            operator_depth,
            last_time_operators_issued,
            self.alpha,
            self.beta,
            false,
        )
    }
}

impl std::fmt::Display for AdversarialChoicePoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let describe = |choice_point: &Option<MdRef>| -> String {
            match choice_point {
                None => "null".to_string(),
                Some(node) => {
                    let node_ref = node.borrow();
                    if node_ref.md_type == METHOD_METHOD {
                        format!(
                            "choicePoint({})",
                            node_ref
                                .term
                                .as_ref()
                                .map(ToString::to_string)
                                .unwrap_or_default()
                        )
                    } else if node_ref.md_type == METHOD_CONDITION {
                        format!(
                            "choicePoint({})",
                            node_ref
                                .clause
                                .as_ref()
                                .map(ToString::to_string)
                                .unwrap_or_default()
                        )
                    } else {
                        "choicePoint(???)".to_string()
                    }
                }
            }
        };
        write!(
            f,
            "( {}, {} )",
            describe(&self.choice_point_player_max),
            describe(&self.choice_point_player_min)
        )
    }
}

/// Java `MethodDecomposition.executionCycle(gs, actions, choicePoints)`.
pub fn execution_cycle(
    decomposition: &MdRef,
    gs: &mut GameState,
    actions: &mut Vec<MdRef>,
    choice_points: &mut Vec<MdRef>,
) -> i32 {
    execution_cycle_inner(decomposition, gs, actions, choice_points, None)
}

/// Java `MethodDecomposition.executionCycle(gs, actions, choicePoints,
/// previous_cp)`.
pub fn execution_cycle_with_previous(
    decomposition: &MdRef,
    gs: &mut GameState,
    actions: &mut Vec<MdRef>,
    choice_points: &mut Vec<MdRef>,
    previous_cp: &mut AdversarialChoicePoint,
) -> i32 {
    execution_cycle_inner(decomposition, gs, actions, choice_points, Some(previous_cp))
}

impl super::domain::HtnMethod {
    /// Java `HTNMethod.executionCycle`.
    pub fn execution_cycle(
        &self,
        gs: &mut GameState,
        actions: &mut Vec<MdRef>,
        choice_points: &mut Vec<MdRef>,
    ) -> i32 {
        execution_cycle(&self.decomposition, gs, actions, choice_points)
    }

    /// Java `HTNMethod.executionCycle(..., previous_cp)`.
    pub fn execution_cycle_with_previous(
        &self,
        gs: &mut GameState,
        actions: &mut Vec<MdRef>,
        choice_points: &mut Vec<MdRef>,
        previous_cp: &mut AdversarialChoicePoint,
    ) -> i32 {
        execution_cycle_with_previous(&self.decomposition, gs, actions, choice_points, previous_cp)
    }
}

fn execution_cycle_inner(
    decomposition: &MdRef,
    _gs: &mut GameState,
    actions: &mut Vec<MdRef>,
    choice_points: &mut Vec<MdRef>,
    mut previous_cp: Option<&mut AdversarialChoicePoint>,
) -> i32 {
    let md_type = decomposition.borrow().md_type;
    match md_type {
        METHOD_CONDITION | METHOD_NON_BRANCHING_CONDITION => {
            let execution_state = decomposition.borrow().execution_state;
            if execution_state == 0 {
                choice_points.push(decomposition.clone());
                EXECUTION_CHOICE_POINT
            } else if execution_state == 1 {
                EXECUTION_SUCCESS
            } else {
                EXECUTION_FAILURE
            }
        }
        METHOD_OPERATOR => {
            let execution_state = decomposition.borrow().execution_state;
            if execution_state == 0 {
                if let Some(previous_cp) = previous_cp.as_deref_mut() {
                    previous_cp.capture_execution_state_non_recursive(decomposition);
                }
                actions.push(decomposition.clone());
                EXECUTION_ACTION_ISSUE
            } else if execution_state == 1 {
                EXECUTION_WAITING_FOR_ACTION
            } else {
                EXECUTION_SUCCESS
            }
        }
        METHOD_METHOD => {
            let method = decomposition
                .borrow()
                .method
                .as_ref()
                .map(|method| method.decomposition.clone());
            if let Some(method) = method {
                execution_cycle_inner(&method, _gs, actions, choice_points, previous_cp)
            } else {
                choice_points.push(decomposition.clone());
                EXECUTION_CHOICE_POINT
            }
        }
        METHOD_SEQUENCE => loop {
            // Java indexes the live `subelements` array. Clone only the one
            // child we descend into instead of copying the whole list on every
            // execution step (this is one of the hottest simulation paths).
            let next = {
                let node = decomposition.borrow();
                let Some(subelements) = node.subelements.as_ref() else {
                    return EXECUTION_SUCCESS;
                };
                if node.execution_state as usize >= subelements.len() {
                    return EXECUTION_SUCCESS;
                }
                (
                    node.execution_state,
                    subelements[node.execution_state as usize].clone(),
                )
            };
            let result = execution_cycle_inner(
                &next.1,
                _gs,
                actions,
                choice_points,
                previous_cp.as_deref_mut(),
            );
            if result == EXECUTION_SUCCESS {
                if let Some(previous_cp) = previous_cp.as_deref_mut() {
                    previous_cp.capture_execution_state_non_recursive(decomposition);
                }
                decomposition.borrow_mut().execution_state += 1;
            } else {
                return result;
            }
        },
        METHOD_PARALLEL => {
            let Some(count) = decomposition.borrow().subelements.as_ref().map(Vec::len) else {
                return EXECUTION_SUCCESS;
            };
            let mut all_success = true;
            let mut any_action_issue = false;
            for index in 0..count {
                let subelement = decomposition
                    .borrow()
                    .subelements
                    .as_ref()
                    .expect("subelements")[index]
                    .clone();
                let result = execution_cycle_inner(
                    &subelement,
                    _gs,
                    actions,
                    choice_points,
                    previous_cp.as_deref_mut(),
                );
                if result == EXECUTION_ACTION_ISSUE {
                    any_action_issue = true;
                }
                if result == EXECUTION_CHOICE_POINT || result == EXECUTION_FAILURE {
                    return result;
                }
                if result != EXECUTION_SUCCESS {
                    all_success = false;
                }
            }
            if all_success {
                EXECUTION_SUCCESS
            } else if any_action_issue {
                EXECUTION_ACTION_ISSUE
            } else {
                EXECUTION_WAITING_FOR_ACTION
            }
        }
        _ => EXECUTION_SUCCESS,
    }
}

/// Java `AdversarialBoundedDepthPlannerAlphaBeta`.
pub struct AdversarialBoundedDepthPlannerAlphaBeta<'a> {
    max_plan_root: MdRef,
    min_plan_root: MdRef,
    max_player: i32,
    gs: GameState,
    dd: &'a Domain,
    evaluation_function: &'a dyn EvaluationFunction,
    playout_lookahead: i32,
    max_depth: i32,
    operator_execution_timeout: i32,

    stack: Option<VecDeque<AdversarialChoicePoint>>,
    trail: VecDeque<usize>,
    bindings: Vec<Binding>,
    renaming_index: i32,

    last_run_solved_the_problem: bool,
    last_tree_leaves: f64,
    last_tree_nodes: f64,
    last_tree_depth: f64,
    last_time_depth: f64,
}

impl<'a> AdversarialBoundedDepthPlannerAlphaBeta<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        goal_player_max: Term,
        goal_player_min: Term,
        max_player: i32,
        depth: i32,
        playout_lookahead: i32,
        gs: &GameState,
        dd: &'a Domain,
        evaluation_function: &'a dyn EvaluationFunction,
    ) -> Self {
        let max_plan_root = Rc::new(RefCell::new(
            super::domain::MethodDecomposition::new_method(goal_player_max, None),
        ));
        let min_plan_root = Rc::new(RefCell::new(
            super::domain::MethodDecomposition::new_method(goal_player_min, None),
        ));
        super::domain::rename_decomposition_variables(&min_plan_root, 1);

        AdversarialBoundedDepthPlannerAlphaBeta {
            max_plan_root,
            min_plan_root,
            max_player,
            gs: gs.clone(),
            dd,
            evaluation_function,
            playout_lookahead,
            max_depth: depth,
            operator_execution_timeout: 1000,
            stack: None,
            trail: VecDeque::new(),
            bindings: Vec::new(),
            renaming_index: 2,
            last_run_solved_the_problem: false,
            last_tree_leaves: 0.0,
            last_tree_nodes: 0.0,
            last_tree_depth: 0.0,
            last_time_depth: 0.0,
        }
    }

    pub fn last_run_solved_the_problem(&self) -> bool {
        self.last_run_solved_the_problem
    }

    pub fn last_tree_leaves(&self) -> f64 {
        self.last_tree_leaves
    }

    pub fn last_tree_nodes(&self) -> f64 {
        self.last_tree_nodes
    }

    pub fn last_tree_depth(&self) -> f64 {
        self.last_tree_depth
    }

    pub fn last_time_depth(&self) -> f64 {
        self.last_time_depth
    }

    pub fn get_best_plan(&mut self) -> Result<Option<(Option<MdRef>, Option<MdRef>)>> {
        self.get_best_plan_with_limits(None, -1, false, None)
    }

    /// Java `getBestPlan(timeLimit, maxPlayouts, forceAnswer)`.
    pub fn get_best_plan_with_limits(
        &mut self,
        time_limit: Option<Instant>,
        max_playouts: i32,
        force_answer: bool,
        mut playout_ai: Option<&mut dyn AI>,
    ) -> Result<Option<(Option<MdRef>, Option<MdRef>)>> {
        if self.stack.is_none() {
            let mut stack = VecDeque::new();
            let root = AdversarialChoicePoint::with_alpha_beta(
                Some(self.max_plan_root.clone()),
                Some(self.min_plan_root.clone()),
                &self.max_plan_root,
                &self.min_plan_root,
                self.gs.clone(),
                0,
                -1,
                -VICTORY,
                VICTORY,
                false,
            );
            stack.push_back(root);
            self.stack = Some(stack);
            self.trail = VecDeque::from([0usize]);
            self.bindings = Vec::new();
        }

        self.last_tree_leaves = 0.0;
        self.last_tree_nodes = 0.0;
        self.last_tree_depth = 0.0;
        self.last_time_depth = 0.0;

        let root_time = self
            .stack
            .as_ref()
            .and_then(|stack| stack.back())
            .map(|root| root.gs.get_time())
            .unwrap_or(0);

        let mut timeout = false;
        let mut final_root: Option<AdversarialChoicePoint> = None;

        while self.stack.as_ref().is_some_and(|stack| !stack.is_empty()) {
            if (time_limit.is_some_and(|limit| Instant::now() >= limit))
                || (max_playouts > 0 && n_playouts() >= max_playouts)
            {
                if force_answer {
                    timeout = true;
                } else {
                    return Ok(None);
                }
            }

            let tree_depth = self.stack.as_ref().map_or(0, VecDeque::len) as f64;
            if tree_depth >= self.last_tree_depth {
                self.last_tree_depth = tree_depth;
            }

            let bindings_before = self.bindings.len();
            let mut pop = true;
            let mut pushed_choice_point: Option<AdversarialChoicePoint> = None;

            {
                let choice_point = self
                    .stack
                    .as_mut()
                    .and_then(|stack| stack.front_mut())
                    .expect("stack is non-empty");
                choice_point.restore_execution_state();

                loop {
                    if timeout {
                        break;
                    }
                    if !choice_point.next_expansion(
                        self.dd,
                        &mut self.bindings,
                        self.renaming_index,
                    )? {
                        break;
                    }
                    self.renaming_index += 1;

                    let tmp = simulate_until_next_choice_point(
                        self.dd,
                        self.max_depth,
                        self.operator_execution_timeout,
                        &mut self.bindings,
                        &mut self.renaming_index,
                        choice_point,
                    )?;

                    match tmp {
                        None => {
                            choice_point.restore_execution_state();
                        }
                        Some(tmp)
                            if tmp.choice_point_player_max.is_none()
                                && tmp.choice_point_player_min.is_none() =>
                        {
                            self.last_tree_nodes += 1.0;
                            let evaluation = playout(
                                self.evaluation_function,
                                reborrow_playout_ai(&mut playout_ai),
                                self.playout_lookahead,
                                self.max_player,
                                &tmp.gs,
                            )?;
                            self.last_tree_leaves += 1.0;
                            let max_plan_root = choice_point.max_plan_root.clone();
                            let min_plan_root = choice_point.min_plan_root.clone();
                            let alpha_beta_test = choice_point.process_evaluation_args(
                                evaluation,
                                Some(PlanArg::Root(&max_plan_root)),
                                Some(PlanArg::Root(&min_plan_root)),
                            );
                            let alpha_beta_test =
                                alpha_beta_test && ALPHA_BETA_CUT.load(Ordering::Relaxed);

                            let time_depth = (tmp.gs.get_time() - root_time) as f64;
                            if time_depth > self.last_time_depth {
                                self.last_time_depth = time_depth;
                            }

                            choice_point.restore_execution_state();
                            let to_remove = self.bindings.len() - bindings_before;
                            self.bindings.drain(0..to_remove);
                            if alpha_beta_test {
                                break;
                            }
                        }
                        Some(tmp) => {
                            self.last_tree_nodes += 1.0;
                            pushed_choice_point = Some(tmp);
                            pop = false;
                            break;
                        }
                    }
                }
            }

            if let Some(tmp) = pushed_choice_point {
                let stack = self.stack.as_mut().expect("stack exists");
                stack.push_front(tmp);
                self.trail
                    .push_front(self.bindings.len().saturating_sub(bindings_before));
            }

            if pop {
                if !timeout && n_playouts() == 0 {
                    let choice_point = self
                        .stack
                        .as_ref()
                        .and_then(|stack| stack.front())
                        .expect("stack is non-empty");
                    let is_method_choice_point = match &choice_point.choice_point_player_max {
                        Some(max) => max.borrow().md_type == METHOD_METHOD,
                        None => choice_point
                            .choice_point_player_min
                            .as_ref()
                            .is_some_and(|min| min.borrow().md_type == METHOD_METHOD),
                    };
                    if is_method_choice_point {
                        eprintln!("Popping without finding any decomposition:");
                        eprintln!("{choice_point}");
                        eprintln!("{:?}", self.bindings);
                        panic!("Popping without finding any decomposition");
                    }
                }

                let mut child = self.stack_pop().expect("stack is non-empty when popping");
                loop {
                    if self.stack.as_ref().is_none_or(VecDeque::is_empty) {
                        final_root = Some(child);
                        break;
                    }
                    let mut should_pop = false;
                    if child.minimax_type != -1 {
                        let parent = self
                            .stack
                            .as_mut()
                            .and_then(|stack| stack.front_mut())
                            .expect("stack is non-empty");
                        should_pop = parent.process_evaluation_args(
                            child.best_evaluation,
                            child.best_max_plan.as_ref().map(PlanArg::Frozen),
                            child.best_min_plan.as_ref().map(PlanArg::Frozen),
                        );
                        if !ALPHA_BETA_CUT.load(Ordering::Relaxed) {
                            should_pop = false;
                        }
                    }
                    if !should_pop {
                        break;
                    }
                    child = self
                        .stack_pop()
                        .expect("propagation only pops a non-empty stack");
                }
            }
        }

        self.stack = None;
        let root = final_root.ok_or_else(|| {
            Error::Invalid("AHTN planner finished without a root choice point".to_string())
        })?;
        if root.best_evaluation == VICTORY || root.best_evaluation == -VICTORY {
            self.last_run_solved_the_problem = true;
        }
        if root.best_max_plan.is_none() && root.best_min_plan.is_none() {
            self.last_run_solved_the_problem = true;
            println!("No AHTN can be found for situation:");
            println!("{}", self.gs);
        }
        let best_max_plan = root
            .best_max_plan
            .as_ref()
            .map(PlanSnapshot::to_decomposition);
        let best_min_plan = root
            .best_min_plan
            .as_ref()
            .map(PlanSnapshot::to_decomposition);
        Ok(Some((best_max_plan, best_min_plan)))
    }

    fn stack_pop(&mut self) -> Option<AdversarialChoicePoint> {
        let mut choice_point = self.stack.as_mut()?.pop_front()?;
        choice_point.restore_after_pop();
        let bindings_to_remove = self.trail.pop_front()?;
        drop(self.bindings.drain(0..bindings_to_remove));
        if let Some(top) = self.stack.as_mut().and_then(|stack| stack.front_mut()) {
            top.restore_execution_state();
        }
        Some(choice_point)
    }
}

/// Java `playout(int player, GameState gs)`.
fn playout(
    evaluation_function: &dyn EvaluationFunction,
    playout_ai: Option<&mut dyn AI>,
    playout_lookahead: i32,
    player: i32,
    gs: &GameState,
) -> Result<f32> {
    N_PLAYOUTS.fetch_add(1, Ordering::Relaxed);

    if playout_lookahead > 0 {
        if let Some(playout_ai) = playout_ai {
            let mut ai1 = playout_ai.clone_box();
            let mut ai2 = playout_ai.clone_box();
            let mut gs2 = gs.clone();
            ai1.reset();
            ai2.reset();
            let time_limit = gs2.get_time() + playout_lookahead;
            let mut gameover = false;
            while !gameover && gs2.get_time() < time_limit {
                if gs2.is_complete() {
                    gameover = gs2.cycle()?;
                } else {
                    let mut player_action1 = ai1.get_action(player, &gs2)?;
                    let mut player_action2 = ai2.get_action(1 - player, &gs2)?;
                    gs2.issue(&mut player_action1);
                    gs2.issue(&mut player_action2);
                }
            }
            return Ok(evaluation_function.evaluate(player, 1 - player, &gs2));
        }
    }

    Ok(evaluation_function.evaluate(player, 1 - player, gs))
}

/// Java `simulateUntilNextChoicePoint`.
#[allow(clippy::too_many_arguments)]
fn simulate_until_next_choice_point(
    dd: &Domain,
    max_depth: i32,
    operator_execution_timeout: i32,
    bindings: &mut Vec<Binding>,
    renaming_index: &mut i32,
    previous_cp: &mut AdversarialChoicePoint,
) -> Result<Option<AdversarialChoicePoint>> {
    let mut gs2 = previous_cp.gs.clone();
    let mut last_time_operators_issued = previous_cp.get_last_time_operators_issued();
    let mut operator_depth = previous_cp.get_operator_depth();

    // Reused across simulation steps; Java allocates fresh ArrayLists inside
    // the loop, but clearing is observationally identical and removes four
    // allocations per simulated game cycle.
    let mut actions1 = Vec::new();
    let mut actions2 = Vec::new();
    let mut choice_points1 = Vec::new();
    let mut choice_points2 = Vec::new();
    // The plan roots never change during one simulation, so keep independent
    // handles instead of bumping two refcounts on every game cycle.
    let max_plan_root = previous_cp.max_plan_root.clone();
    let min_plan_root = previous_cp.min_plan_root.clone();

    loop {
        let simulate_until = SIMULATE_UNTIL_NEXT_CHOICEPOINT.load(Ordering::Relaxed);
        if !simulate_until
            && operator_depth >= max_depth
            && gs2.get_time() > last_time_operators_issued
        {
            return Ok(Some(previous_cp.child_choice_point(
                None,
                None,
                gs2,
                operator_depth,
                last_time_operators_issued,
            )));
        }

        actions1.clear();
        actions2.clear();
        choice_points1.clear();
        choice_points2.clear();
        let result1 = execution_cycle_with_previous(
            &max_plan_root,
            &mut gs2,
            &mut actions1,
            &mut choice_points1,
            previous_cp,
        );
        let result2 = execution_cycle_with_previous(
            &min_plan_root,
            &mut gs2,
            &mut actions2,
            &mut choice_points2,
            previous_cp,
        );

        if simulate_until
            && operator_depth >= max_depth
            && gs2.get_time() > last_time_operators_issued
            && (result1 == EXECUTION_CHOICE_POINT || result2 == EXECUTION_CHOICE_POINT)
        {
            return Ok(Some(previous_cp.child_choice_point(
                None,
                None,
                gs2,
                operator_depth,
                last_time_operators_issued,
            )));
        }

        if result1 == EXECUTION_SUCCESS && result2 == EXECUTION_SUCCESS {
            return Ok(Some(previous_cp.child_choice_point(
                None,
                None,
                gs2,
                operator_depth,
                last_time_operators_issued,
            )));
        } else if result1 == EXECUTION_FAILURE || result2 == EXECUTION_FAILURE {
            return Ok(None);
        } else if result1 == EXECUTION_CHOICE_POINT || result2 == EXECUTION_CHOICE_POINT {
            let choice_point_max = choice_points1.first().cloned();
            let choice_point_min = choice_points2.first().cloned();
            let choice_point_md = choice_point_max
                .clone()
                .or_else(|| choice_point_min.clone())
                .ok_or_else(|| {
                    Error::Invalid(
                        "execution reported a choice point but none was collected".to_string(),
                    )
                })?;
            let mut acp = previous_cp.child_choice_point(
                choice_point_max,
                choice_point_min,
                gs2,
                operator_depth,
                last_time_operators_issued,
            );
            if choice_point_md.borrow().md_type == METHOD_NON_BRANCHING_CONDITION {
                if !acp.next_expansion(dd, bindings, *renaming_index)? {
                    return Ok(None);
                }
                *renaming_index += 1;
                gs2 = acp.gs;
                // The non-branching condition was resolved; continue executing
                // the same simulation with the updated state.
                continue;
            }
            return Ok(Some(acp));
        } else if (result1 == EXECUTION_WAITING_FOR_ACTION
            || result2 == EXECUTION_WAITING_FOR_ACTION)
            && result1 != EXECUTION_ACTION_ISSUE
            && result2 != EXECUTION_ACTION_ISSUE
        {
            let gameover = gs2.cycle()?;
            if gameover {
                return Ok(Some(previous_cp.child_choice_point(
                    None,
                    None,
                    gs2,
                    operator_depth,
                    last_time_operators_issued,
                )));
            }

            execute_pending_operators(
                &max_plan_root,
                previous_cp,
                &mut gs2,
                operator_execution_timeout,
            )?;
            execute_pending_operators(
                &min_plan_root,
                previous_cp,
                &mut gs2,
                operator_execution_timeout,
            )?;
        }

        if (result1 == EXECUTION_ACTION_ISSUE || result2 == EXECUTION_ACTION_ISSUE)
            && gs2.get_time() > last_time_operators_issued
        {
            last_time_operators_issued = gs2.get_time();
            operator_depth += 1;
        }

        if result1 == EXECUTION_ACTION_ISSUE {
            for action in actions1.drain(..) {
                issue_simulated_operator(previous_cp, &max_plan_root, action, &mut gs2, bindings)?;
            }
        }
        if result2 == EXECUTION_ACTION_ISSUE {
            for action in actions2.drain(..) {
                issue_simulated_operator(previous_cp, &min_plan_root, action, &mut gs2, bindings)?;
            }
        }
    }
}

/// Java's `operatorsBeingExecuted` loop inside `simulateUntilNextChoicePoint`.
fn execute_pending_operators(
    root: &MdRef,
    previous_cp: &mut AdversarialChoicePoint,
    gs: &mut GameState,
    operator_execution_timeout: i32,
) -> Result<()> {
    let count = root
        .borrow()
        .operators_being_executed
        .as_ref()
        .map_or(0, Vec::len);
    let mut to_delete = Vec::new();
    for index in 0..count {
        let operator = root
            .borrow()
            .operators_being_executed
            .as_ref()
            .expect("operators")[index]
            .clone();
        previous_cp.capture_execution_state_non_recursive(&operator);
        let mut complete = PredefinedOperators::execute(&operator, gs)?;
        let updated_term_cycle = operator.borrow().updated_term_cycle;
        if !complete && gs.get_time() > updated_term_cycle + operator_execution_timeout {
            complete = true;
        }
        if complete {
            operator.borrow_mut().set_execution_state(2);
            to_delete.push(operator);
        } else {
            operator.borrow_mut().set_execution_state(1);
        }
    }
    let mut node = root.borrow_mut();
    if let Some(operators) = node.operators_being_executed.as_mut() {
        operators.retain(|operator| {
            !to_delete
                .iter()
                .any(|deleted| Rc::ptr_eq(deleted, operator))
        });
    }
    Ok(())
}

/// The `actions` loop of `simulateUntilNextChoicePoint`.
fn issue_simulated_operator(
    previous_cp: &mut AdversarialChoicePoint,
    plan_root: &MdRef,
    operator: MdRef,
    gs: &mut GameState,
    bindings: &[Binding],
) -> Result<()> {
    previous_cp.capture_execution_state_non_recursive(&operator);
    let term = operator
        .borrow()
        .term
        .clone()
        .ok_or_else(|| Error::Invalid("operator without a term".to_string()))?;
    let mut updated_term = term;
    updated_term.apply_bindings(bindings);
    {
        let mut node = operator.borrow_mut();
        node.updated_term = Some(updated_term);
        node.updated_term_cycle = gs.get_time();
        node.operator_executing_state = 0;
    }

    if PredefinedOperators::execute(&operator, gs)? {
        operator.borrow_mut().set_execution_state(2);
    } else {
        operator.borrow_mut().set_execution_state(1);
        let mut root = plan_root.borrow_mut();
        if root.operators_being_executed.is_none() {
            root.operators_being_executed = Some(Vec::new());
        }
        root.operators_being_executed
            .as_mut()
            .expect("operators list was just created")
            .push(operator);
    }
    Ok(())
}

/// Java `AdversarialBoundedDepthPlannerAlphaBeta.getBestPlanIterativeDeepening`.
#[allow(clippy::too_many_arguments)]
pub fn get_best_plan_iterative_deepening<'a>(
    goal_player_max: &Term,
    goal_player_min: &Term,
    max_player: i32,
    timeout: i32,
    max_playouts: i32,
    playout_lookahead: i32,
    gs: &GameState,
    dd: &'a Domain,
    evaluation_function: &'a dyn EvaluationFunction,
    mut playout_ai: Option<&mut dyn AI>,
) -> Result<Option<(Option<MdRef>, Option<MdRef>)>> {
    let start = Instant::now();
    let time_limit = if timeout <= 0 {
        None
    } else {
        Some(start + std::time::Duration::from_millis(timeout as u64))
    };
    let mut best_last_depth: Option<(Option<MdRef>, Option<MdRef>)> = None;
    let mut tmp_leaves = 0.0;
    let mut tmp_nodes = 0.0;
    let mut tmp_depth = 0.0;
    let mut tmp_time = 0.0;
    let mut n_playouts_used_last_time = 0;
    N_PLAYOUTS.store(0, Ordering::Relaxed);

    let mut depth = 1;
    loop {
        let mut best = None;
        let n_playouts_before = n_playouts();
        let mut planner = AdversarialBoundedDepthPlannerAlphaBeta::new(
            goal_player_max.clone(),
            goal_player_min.clone(),
            max_player,
            depth,
            playout_lookahead,
            gs,
            dd,
            evaluation_function,
        );

        if depth <= MAX_TREE_DEPTH {
            let playouts_left = max_playouts - n_playouts();
            if max_playouts < 0 || playouts_left > n_playouts_used_last_time {
                best = planner.get_best_plan_with_limits(
                    time_limit,
                    max_playouts,
                    best_last_depth.is_none(),
                    reborrow_playout_ai(&mut playout_ai),
                )?;
            }
        }
        n_playouts_used_last_time = n_playouts() - n_playouts_before;

        if let Some(best_plan) = best {
            best_last_depth = Some(best_plan);
            tmp_leaves = planner.last_tree_leaves();
            tmp_nodes = planner.last_tree_nodes();
            tmp_depth = planner.last_tree_depth();
            tmp_time = planner.last_time_depth();
            if planner.last_run_solved_the_problem() {
                record_statistics(tmp_leaves, tmp_nodes, tmp_depth, tmp_time, depth as f64);
                return Ok(best_last_depth);
            }
        } else {
            record_statistics(
                tmp_leaves,
                tmp_nodes,
                tmp_depth,
                tmp_time,
                (depth - 1) as f64,
            );
            return Ok(best_last_depth);
        }

        depth += 1;
    }
}

fn record_statistics(
    leaves: f64,
    nodes: f64,
    depth: f64,
    time_depth: f64,
    iterative_deepening_depth: f64,
) {
    let mut statistics = STATISTICS
        .lock()
        .expect("planner statistics mutex poisoned");
    statistics.n_trees += 1;
    statistics.max_tree_leaves = statistics.max_tree_leaves.max(leaves);
    statistics.average_tree_leaves += leaves;
    statistics.max_tree_nodes = statistics.max_tree_nodes.max(nodes);
    statistics.average_tree_nodes += nodes;
    statistics.average_tree_depth += depth;
    statistics.max_tree_depth = statistics.max_tree_depth.max(depth);
    statistics.average_time_depth += time_depth;
    statistics.max_time_depth = statistics.max_time_depth.max(time_depth);

    statistics.n_iterative_deepening_runs += 1;
    statistics.average_iterative_deepening_depth += iterative_deepening_depth;
    statistics.max_iterative_deepening_depth = statistics
        .max_iterative_deepening_depth
        .max(iterative_deepening_depth);
}
