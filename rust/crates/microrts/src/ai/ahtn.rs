//! AHTN domain language and adversarial planner (`ai.ahtn`).
//!
//! Faithful Rust port of the Java AHTN subsystem:
//!
//! * `LispTokenizer`, `LispParser`, `LispElement`
//! * `Symbol`, `Parameter`, `Variable`, `IntegerConstant`, `SymbolConstant`,
//!   `Function`, `Binding`, `Term`, `Clause`
//! * `HTNOperator`, `HTNMethod`, `MethodDecomposition`, `DomainDefinition`
//! * `PredefinedFunctions`, `PredefinedPredicates`, `PredefinedOperators`
//! * `AdversarialBoundedDepthPlannerAlphaBeta`, `AdversarialChoicePoint`,
//!   `MethodDecompositionState`
//! * `AHTNAI`
//!
//! Exceptions:
//!
//! * The Swing/Graphics visualization classes
//!   (`ai.ahtn.visualization.HTNDomainVisualizer*`) are not ported. They are
//!   exclusively for GUI domain visualization and are not used by the planner.
//! * Java `System.err`-only debug messages are mostly omitted; statistics and
//!   behavior are preserved.
//! * `MethodDecomposition.cloneTrackingDescendants` is only used by
//!   `AdversarialChoicePoint.cloneForMCTS`, which the AHTN AI does not use. It
//!   is intentionally not ported.
//!
//! Java quirks reproduced (and documented at the relevant definitions):
//!
//! * `can-produce` looks up its first parameter where it should look up the
//!   second (both in `firstMatch` and `allMatches`).
//! * `direction`'s `firstMatch` builds an unused binding list and returns null
//!   for variables; `allMatches` is the usable enumeration.
//! * `!wait` falls back to `updatedTermCycle == -1` for operator-only
//!   `MethodDecomposition`s, making it complete almost immediately during
//!   execution (but not during simulation).
//! * sequence bindings are prepended to the global binding list and failed
//!   expansions are not rolled back inside a choice point's expansion loop.
//! * `no-more-available-units` / `next-available-unit` use public unit IDs,
//!   while Rust action assignments use stable unit slots internally.
//! * `SimpleSqrtEvaluationFunction3` divides `hitPoints/maxHitPoints` as
//!   integers before `sqrt`; the crate's shared evaluation uses a floating
//!   ratio, so AHTN supplies `JavaSimpleSqrtEvaluationFunction3` for its default
//!   leaf evaluation. Without this, damaged-unit playouts score differently and
//!   the selected plan diverges from Java.

mod domain;
mod lisp;
mod planner;
mod predefined;
mod symbol;
mod term;

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use crate::action::PlayerAction;
use crate::ai::abstraction::WorkerRush;
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, AI};
use crate::error::Result;
use crate::state::GameState;
use crate::units::UnitTypeTable;

pub use domain::{
    clone_decomposition, clone_decomposition_tracking_descendants, convert_to_operator_list,
    count_decomposition_variable_appearances, decomposition_leaves, execution_reset,
    rename_decomposition_variables, replace_decomposition_singletons, Clause, Domain,
    DomainDefinition, HtnMethod, HtnOperator, MdRef, MethodDecomposition, CLAUSE_AND, CLAUSE_FALSE,
    CLAUSE_NOT, CLAUSE_OR, CLAUSE_TERM, CLAUSE_TRUE, EXECUTION_ACTION_ISSUE,
    EXECUTION_CHOICE_POINT, EXECUTION_FAILURE, EXECUTION_SUCCESS, EXECUTION_WAITING_FOR_ACTION,
    METHOD_CONDITION, METHOD_METHOD, METHOD_NON_BRANCHING_CONDITION, METHOD_OPERATOR,
    METHOD_PARALLEL, METHOD_SEQUENCE,
};
pub use lisp::{LispElement, LispParser, LispTokenizer};
pub use planner::{
    clear_statistics, execution_cycle, execution_cycle_with_previous,
    get_best_plan_iterative_deepening, statistics_string, AdversarialBoundedDepthPlannerAlphaBeta,
    AdversarialChoicePoint, MethodDecompositionState, ALPHA_BETA_CUT, MAX_TREE_DEPTH,
    SIMULATE_UNTIL_NEXT_CHOICEPOINT,
};
pub use predefined::{PredefinedFunctions, PredefinedOperators, PredefinedPredicates};
pub use symbol::Symbol;
pub use term::{Binding, Function, Parameter, Term, Variable};

const DEFAULT_DOMAIN_FILE: &str =
    "data/ahtn/microrts-ahtn-definition-flexible-single-target-portfolio.lisp";

/// Java `ai.evaluation.SimpleSqrtEvaluationFunction3`.
///
/// The shared Rust `SimpleSqrtEvaluationFunction` computes
/// `hitpoints / max_hitpoints` in floating point before `sqrt`. Java performs
/// that division on two `int`s (`u.getHitPoints()/u.getMaxHitPoints()`), so
/// damaged units contribute `sqrt(0) == 0` rather than a fractional HP bonus.
/// AHTN uses this faithful copy for its default evaluation; otherwise the
/// playout evaluations differ from Java as soon as any unit is damaged, which
/// changes the selected plan.
pub struct JavaSimpleSqrtEvaluationFunction3;

impl JavaSimpleSqrtEvaluationFunction3 {
    const RESOURCE: f32 = 20.0;
    const RESOURCE_IN_WORKER: f32 = 10.0;
    const UNIT_BONUS_MULTIPLIER: f32 = 40.0;

    fn base_score(&self, player: i32, gs: &GameState) -> f32 {
        let mut score = gs
            .get_player(player)
            .map(|player| player.resources)
            .unwrap_or(0) as f32
            * Self::RESOURCE;
        let mut any_unit = false;
        for unit in gs.get_units() {
            if unit.player != player {
                continue;
            }
            any_unit = true;
            let Some(unit_type) = gs.utt().get_unit_type(unit.type_id) else {
                continue;
            };
            score += unit.resources as f32 * Self::RESOURCE_IN_WORKER;
            // Java integer division: only a full-health unit contributes.
            let hitpoint_ratio = (unit.hitpoints / unit_type.hp) as f32;
            score += Self::UNIT_BONUS_MULTIPLIER * unit_type.cost as f32 * hitpoint_ratio.sqrt();
        }
        if any_unit {
            score
        } else {
            0.0
        }
    }
}

impl EvaluationFunction for JavaSimpleSqrtEvaluationFunction3 {
    fn evaluate(&self, maxplayer: i32, minplayer: i32, gs: &GameState) -> f32 {
        let s1 = self.base_score(maxplayer, gs);
        let s2 = self.base_score(minplayer, gs);
        if s1 + s2 == 0.0 {
            return 0.5;
        }
        (2.0 * s1 / (s1 + s2)) - 1.0
    }

    fn upper_bound(&self, _gs: &GameState) -> f32 {
        1.0
    }

    fn name(&self) -> &'static str {
        "SimpleSqrtEvaluationFunction3"
    }
}

/// AHTN AI (`ai.ahtn.AHTNAI`).
///
/// Java's `AHTNAI` constructs a `SimpleSqrtEvaluationFunction3` and a
/// `WorkerRush` playout AI. That playout AI is part of the faithful search (leaf
/// evaluation), not a fallback controller: it is only cloned and used inside
/// `playout`.
pub struct AHTNAI {
    domain_file_name: PathBuf,
    domain: Domain,
    utt: UnitTypeTable,
    evaluation_function: Arc<dyn EvaluationFunction>,
    playout_ai: Box<dyn AI>,
    time_budget: i32,
    iterations_budget: i32,
    playout_lookahead: i32,
    actions_being_executed: Vec<MdRef>,
    last_plan_operators: usize,
}

impl AHTNAI {
    pub fn new(utt: UnitTypeTable) -> Result<Self> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .join(DEFAULT_DOMAIN_FILE);
        Self::with_domain(utt, &path)
    }

    pub fn with_domain(utt: UnitTypeTable, path: &Path) -> Result<Self> {
        let domain = Domain::from_file(path)?;
        Ok(AHTNAI {
            domain_file_name: path.to_path_buf(),
            domain,
            utt: utt.clone(),
            evaluation_function: Arc::new(JavaSimpleSqrtEvaluationFunction3),
            playout_ai: Box::new(WorkerRush::new(utt)),
            time_budget: 100,
            iterations_budget: -1,
            playout_lookahead: 100,
            actions_being_executed: Vec::new(),
            last_plan_operators: 0,
        })
    }

    pub fn domain(&self) -> &Domain {
        &self.domain
    }

    pub fn domain_file_name(&self) -> &Path {
        &self.domain_file_name
    }

    pub fn set_domain_file_name(&mut self, path: &Path) -> Result<()> {
        self.domain = Domain::from_file(path)?;
        self.domain_file_name = path.to_path_buf();
        Ok(())
    }

    pub fn time_budget(&self) -> i32 {
        self.time_budget
    }

    pub fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget = milliseconds;
    }

    pub fn iterations_budget(&self) -> i32 {
        self.iterations_budget
    }

    pub fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations_budget = iterations;
    }

    pub fn get_playout_lookahead(&self) -> i32 {
        self.playout_lookahead
    }

    pub fn set_playout_lookahead(&mut self, lookahead: i32) {
        self.playout_lookahead = lookahead;
    }

    pub fn get_evaluation_function(&self) -> &dyn EvaluationFunction {
        self.evaluation_function.as_ref()
    }

    pub fn set_evaluation_function(&mut self, evaluation_function: Arc<dyn EvaluationFunction>) {
        self.evaluation_function = evaluation_function;
    }

    pub fn get_playout_ai(&self) -> &dyn AI {
        self.playout_ai.as_ref()
    }

    pub fn set_playout_ai(&mut self, playout_ai: Box<dyn AI>) {
        self.playout_ai = playout_ai;
    }

    /// Number of operators in the plan selected by the most recent
    /// `get_action` call. This is used by the integration test to verify that a
    /// real plan (not a fallback) was produced.
    pub fn planned_operators(&self) -> usize {
        self.last_plan_operators
    }

    pub fn actions_being_executed(&self) -> &[MdRef] {
        &self.actions_being_executed
    }
}

impl AI for AHTNAI {
    fn reset(&mut self) {
        self.actions_being_executed = Vec::new();
        self.last_plan_operators = 0;
        planner::clear_statistics();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.utt = utt.clone();
        self.playout_ai = Box::new(WorkerRush::new(utt.clone()));
        self.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let goal1 = Term::from_string(&format!("(destroy-player {player} {})", 1 - player))?;
        let goal2 = Term::from_string(&format!("(destroy-player {} {player})", 1 - player))?;

        if !gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }

        let plan = planner::get_best_plan_iterative_deepening(
            &goal1,
            &goal2,
            player,
            self.time_budget,
            self.iterations_budget,
            self.playout_lookahead,
            gs,
            &self.domain,
            self.evaluation_function.as_ref(),
            Some(self.playout_ai.as_mut() as &mut dyn AI),
        )?;

        if let Some((max_plan, _min_plan)) = plan {
            let mut operator_list = max_plan
                .as_ref()
                .map(convert_to_operator_list)
                .unwrap_or_default();
            self.last_plan_operators = operator_list
                .iter()
                .map(|(_, operators)| operators.len())
                .sum();

            self.actions_being_executed.clear();
            while !operator_list.is_empty() {
                let (time, operators) = operator_list.remove(0);
                if time != gs.get_time() {
                    break;
                }
                for operator in operators {
                    self.actions_being_executed.push(Rc::new(RefCell::new(
                        MethodDecomposition::new_operator(operator),
                    )));
                }
            }
        }

        let mut player_action = PlayerAction::new();
        let mut to_delete: Vec<MdRef> = Vec::new();
        // With a non-null `pa`, `PredefinedOperators.execute` only reads the
        // game state. Use a scratch clone so the immutable AI entry point can
        // call the faithful mutable-state operator implementation.
        let mut execution_gs = gs.clone();

        for decomposition in self.actions_being_executed.clone() {
            if PredefinedOperators::execute_with_player_action(
                &decomposition,
                &mut execution_gs,
                Some(&mut player_action),
            )? {
                to_delete.push(decomposition);
            }

            // Java removes actions whose unit died, after every operator.
            let actions = player_action.actions.clone();
            for (unit, action) in actions {
                if gs.get_unit(unit.id).is_none() {
                    if let Some(position) =
                        player_action
                            .actions
                            .iter()
                            .position(|(candidate, candidate_action)| {
                                candidate.slot == unit.slot && *candidate_action == action
                            })
                    {
                        player_action.actions.remove(position);
                    }
                }
            }
        }

        self.actions_being_executed.retain(|decomposition| {
            !to_delete
                .iter()
                .any(|deleted| Rc::ptr_eq(deleted, decomposition))
        });

        player_action.fill_with_nones(gs, player, 10);
        Ok(player_action)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(AHTNAI {
            domain_file_name: self.domain_file_name.clone(),
            domain: self.domain.clone(),
            utt: self.utt.clone(),
            evaluation_function: Arc::clone(&self.evaluation_function),
            playout_ai: self.playout_ai.clone_box(),
            time_budget: self.time_budget,
            iterations_budget: self.iterations_budget,
            playout_lookahead: self.playout_lookahead,
            actions_being_executed: Vec::new(),
            last_plan_operators: 0,
        })
    }

    fn name(&self) -> &'static str {
        "AHTNAI"
    }

    fn statistics_string(&self) -> Option<String> {
        Some(planner::statistics_string())
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new(
                "DomainFileName",
                ParameterType::String,
                ParameterValue::String(self.domain_file_name.display().to_string()),
            ),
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
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(self.playout_lookahead as i64),
            ),
        ]
    }
}
