//! `ai.competition.capivara` asymmetric CMAB-MCTS used by Izanagi.
//!
//! Ported from `lib/bots/Izanagi.jar` (upstream commit
//! `f7f44cd07db0b928d0e35e3b934b582f98d5596f`):
//!
//! * `ai.competition.capivara.CmabAssymetricMCTS`
//! * `ai.competition.capivara.CmabAssymetricMCTSNode`
//! * `ai.competition.capivara.CmabAssymetricGenerator`
//! * `ai.competition.capivara.CmabAssymetricUnitActionTableEntry`
//! * `ai.asymmetric.ManagerUnits.ManagerClosestEnemy` (the only manager Izanagi
//!   instantiates; the Java code chooses it reflectively by name)
//!
//! The search structure mirrors the Java `NaiveMCTS` family, but the action
//! generator is asymmetric: a small manager-selected group gets the full unit
//! action list, while the remaining units only get the actions proposed by the
//! configurable-script portfolio.
//!
//! The node, generator, table entry and manager are shared with MixedBot; see
//! [`crate::ai::bots::common::cmab`]. `CmabQuirks::default()` selects Izanagi's
//! port choices (null script actions kept, post-`cloneIssue` actions stored,
//! `f64` epsilon math).
//!
//! # Java quirks preserved
//!
//! * The manager's `HashSet<Unit>` and the script action `HashSet<UnitAction>`
//!   have no defined iteration order in Java. This port uses insertion order
//!   (controlled units first, then the script units in state order) so runs are
//!   reproducible.
//! * Scripts are shared by all tree nodes and are mutated by every expansion
//!   (`script.getAction` runs on the node's game state).
//! * `CmabAssymetricGenerator.base_ru` is computed and never used.
//! * A script that has no action for a unit contributes a `null` action to the
//!   choice set. Selecting it throws inside the local-MAB `try` and the unit is
//!   silently skipped.
//! * The root call `leaf.propagateEvaluation(eval, null)` does not update the
//!   root's own unit-action table.
//! * `getBestActionSoFar` returns the child with the strictly largest visit
//!   count, first one on ties, and an empty action when there are no children.
//! * `clone()` in Java loses the script portfolio and the unit type table. The
//!   Rust clone is intentionally valid.
//!
//! Randomized: Java uses one static `MCTSNode.r`, one static `util.Sampler.r`,
//! and another `Random` per AI. This port uses a single seeded
//! [`JavaRandom`] per search object, so seeded runs are reproducible but not
//! action-stream identical to Java.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use crate::action::PlayerAction;
use crate::ai::bots::common::cmab::{
    get_most_visited_action_idx as shared_most_visited, propagate_evaluation, select_leaf,
    CmabQuirks, CmabTreeParams,
};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::simulate_lookahead;
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, AI};
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;

pub use crate::ai::bots::common::cmab::unit_action_eq;
pub use crate::ai::bots::common::cmab::{
    CmabAssymetricGenerator, CmabAssymetricMCTSNode as CmabAssymetricMctsNode,
    CmabUnitActionTableEntry,
};
pub use crate::ai::bots::common::manager::control_units_for_ab;

pub const E_GREEDY: i32 = 0;
pub const UCB1: i32 = 1;
pub const HC: i32 = 2;
pub const HC_ST: i32 = 3;
pub const CLUSTER: i32 = 4;
pub const GA: i32 = 5;

pub type SharedScripts = Rc<RefCell<Vec<Box<dyn AI>>>>;

/// The only asymmetric manager Izanagi uses:
/// `ai.asymmetric.ManagerUnits.ManagerClosestEnemy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManagerKind {
    ClosestEnemy,
}

impl ManagerKind {
    pub fn from_java_name(name: &str) -> Option<Self> {
        match name {
            "ManagerClosestEnemy" => Some(ManagerKind::ClosestEnemy),
            _ => None,
        }
    }

    fn java_name(self) -> &'static str {
        match self {
            ManagerKind::ClosestEnemy => "ManagerClosestEnemy",
        }
    }
}

/// The `ai.competition.capivara.CmabAssymetricMCTS` controller.
pub struct CmabAssymetricMCTS {
    pub time_budget_ms: i32,
    pub iterations_budget: i32,
    pub max_simulation_time: i32,
    pub max_tree_depth: i32,
    pub epsilon_l: f32,
    pub epsilon_g: f32,
    pub epsilon_0: f32,
    pub initial_epsilon_l: f32,
    pub initial_epsilon_g: f32,
    pub initial_epsilon_0: f32,
    pub discount_l: f32,
    pub discount_g: f32,
    pub discount_0: f32,
    pub global_strategy: i32,
    pub force_exploration_of_non_sampled_actions: bool,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub playout_policy: Box<dyn AI>,
    pub manager: ManagerKind,
    pub qtd_units: i32,
    pub scripts: SharedScripts,
    pub display_name: String,
    pub tree: Option<Vec<CmabAssymetricMctsNode>>,
    pub gs_to_start_from: Option<GameState>,
    pub player: i32,
    pub current_iteration: i32,
    pub max_actions_so_far: i64,
    pub rng: JavaRandom,
    pub seed: i64,
    pub total_runs: i64,
    pub total_cycles_executed: i64,
    pub total_actions_issued: i64,
    pub total_time: i64,
    params: CmabTreeParams,
}

impl CmabAssymetricMCTS {
    /// Java's asymmetric constructor used by Izanagi, plus an explicit seed for
    /// the unseedable `Random` fields.
    #[allow(clippy::too_many_arguments)]
    pub fn java_asymmetric(
        time_budget: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        e_g: f32,
        e_0: f32,
        global_strategy: i32,
        playout_policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        force_exploration: bool,
        manager_name: &str,
        qtd_units: i32,
        scripts: Vec<Box<dyn AI>>,
        name: &str,
        seed: i64,
    ) -> Result<Self> {
        let manager = ManagerKind::from_java_name(manager_name)
            .ok_or_else(|| Error::Unsupported(format!("unknown manager '{manager_name}'")))?;
        Ok(Self::with_parameters(
            time_budget,
            max_playouts,
            lookahead,
            max_depth,
            e_l,
            1.0,
            e_g,
            1.0,
            e_0,
            1.0,
            global_strategy,
            playout_policy,
            evaluation,
            force_exploration,
            manager,
            qtd_units,
            scripts,
            name,
            seed,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        time_budget: i32,
        iterations_budget: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        discount_l: f32,
        e_g: f32,
        discount_g: f32,
        e_0: f32,
        discount_0: f32,
        global_strategy: i32,
        playout_policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        force_exploration: bool,
        manager: ManagerKind,
        qtd_units: i32,
        scripts: Vec<Box<dyn AI>>,
        name: &str,
        seed: i64,
    ) -> Self {
        Self {
            time_budget_ms: time_budget,
            iterations_budget,
            max_simulation_time: lookahead,
            max_tree_depth: max_depth,
            epsilon_l: e_l,
            epsilon_g: e_g,
            epsilon_0: e_0,
            initial_epsilon_l: e_l,
            initial_epsilon_g: e_g,
            initial_epsilon_0: e_0,
            discount_l,
            discount_g,
            discount_0,
            global_strategy,
            force_exploration_of_non_sampled_actions: force_exploration,
            evaluation,
            playout_policy,
            manager,
            qtd_units,
            scripts: Rc::new(RefCell::new(scripts)),
            display_name: name.to_string(),
            tree: None,
            gs_to_start_from: None,
            player: 0,
            current_iteration: 0,
            max_actions_so_far: 0,
            rng: JavaRandom::new(seed),
            seed,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_time: 0,
            params: CmabTreeParams {
                utt: None,
                behavior: manager.java_name().to_string(),
                qtd_units,
                quirks: CmabQuirks::default(),
            },
        }
    }

    /// Enable the corrected CMAB edge-case handling (`*Fixed` variants):
    /// guarded UCB1/statistics divisions and no unvisited root branch.
    pub fn enable_fixed_edge_cases(&mut self) {
        self.params.quirks = self.params.quirks.with_safe_edge_cases();
    }

    pub fn reset_search(&mut self) {
        self.tree = None;
        self.gs_to_start_from = None;
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.player = player;
        self.current_iteration = 0;
        let bound = self.evaluation.upper_bound(&gs) as f64;
        let root = {
            let mut scripts = self.scripts.borrow_mut();
            CmabAssymetricMctsNode::new(
                &self.params,
                player,
                1 - player,
                gs.clone(),
                None,
                0,
                bound,
                self.current_iteration,
                self.force_exploration_of_non_sampled_actions,
                &mut scripts,
            )?
        };
        self.current_iteration += 1;
        if let Some(generator) = &root.move_generator {
            self.max_actions_so_far = self.max_actions_so_far.max(generator.size());
        } else {
            self.max_actions_so_far = 0;
        }
        // Java passes the same `GameState` object to the root node and stores it
        // as `gs_to_start_from`; the node constructor may have advanced it past
        // idle cycles, so keep the advanced state.
        self.gs_to_start_from = Some(root.gs.clone());
        self.tree = Some(vec![root]);

        self.epsilon_l = self.initial_epsilon_l;
        self.epsilon_g = self.initial_epsilon_g;
        self.epsilon_0 = self.initial_epsilon_0;
        Ok(())
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        let start = Instant::now();
        let mut count = 0;
        loop {
            if !self.iteration()? {
                break;
            }
            count += 1;
            let elapsed = start.elapsed().as_millis() as i64;
            if self.time_budget_ms >= 0 && elapsed >= self.time_budget_ms as i64 {
                break;
            }
            if self.iterations_budget >= 0 && count >= self.iterations_budget {
                break;
            }
        }
        self.total_time += start.elapsed().as_millis() as i64;
        self.total_cycles_executed += 1;
        Ok(())
    }

    pub fn iteration(&mut self) -> Result<bool> {
        let player = self.player;
        let max_depth = self.max_tree_depth;
        let epsilon_l = self.epsilon_l;
        let epsilon_g = self.epsilon_g;
        let epsilon_0 = self.epsilon_0;
        let global_strategy = self.global_strategy;
        let creation_id = self.current_iteration;
        self.current_iteration += 1;

        let leaf = {
            let nodes = self
                .tree
                .as_mut()
                .ok_or_else(|| Error::Invalid("search not started".to_string()))?;
            let mut scripts = self.scripts.borrow_mut();
            select_leaf(
                nodes,
                0,
                player,
                1 - player,
                epsilon_l,
                epsilon_g,
                epsilon_0,
                global_strategy,
                max_depth,
                creation_id,
                &mut self.rng,
                &self.params,
                &mut scripts,
            )?
        };

        let nodes = self
            .tree
            .as_mut()
            .ok_or_else(|| Error::Invalid("search not started".to_string()))?;
        let Some(leaf) = leaf else {
            return Ok(false);
        };
        let mut gs2 = nodes[leaf].gs.clone();
        simulate_lookahead(
            &mut gs2,
            self.max_simulation_time,
            self.playout_policy.as_mut(),
        );
        let start_time = self
            .gs_to_start_from
            .as_ref()
            .ok_or_else(|| Error::Invalid("search not started".to_string()))?
            .get_time();
        let time = gs2.get_time() - start_time;
        let evaluation = self.evaluation.evaluate(player, 1 - player, &gs2) as f64
            * 0.99f64.powf(time as f64 / 10.0);
        propagate_evaluation(nodes, leaf, evaluation, None);

        self.epsilon_0 *= self.discount_0;
        self.epsilon_l *= self.discount_l;
        self.epsilon_g *= self.discount_g;
        self.total_runs += 1;
        Ok(true)
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        let index = self.get_most_visited_action_idx();
        if index == -1 {
            return Ok(PlayerAction::new());
        }
        let nodes = self
            .tree
            .as_ref()
            .ok_or_else(|| Error::Invalid("search not started".to_string()))?;
        Ok(nodes[0].actions[index as usize].clone())
    }

    pub fn get_most_visited_action_idx(&mut self) -> i32 {
        self.total_actions_issued += 1;
        self.tree
            .as_ref()
            .map(|nodes| shared_most_visited(nodes))
            .unwrap_or(-1)
    }

    pub fn statistics_string(&self) -> String {
        let safe = self.params.quirks.safe_edge_cases;
        let (actions, cycles) = if safe {
            (
                self.total_actions_issued.max(1),
                self.total_cycles_executed.max(1),
            )
        } else {
            (self.total_actions_issued, self.total_cycles_executed)
        };
        let runs_per_action = self.total_runs as f64 / actions as f64;
        let runs_per_cycle = self.total_runs as f64 / cycles as f64;
        let average_time = self.total_time as f64 / cycles as f64;
        format!(
            "Total runs: {}, runs per action: {}, runs per cycle: {}, average time per cycle: {}, max branching factor: {}",
            self.total_runs,
            runs_per_action,
            runs_per_cycle,
            average_time,
            self.max_actions_so_far
        )
    }

    fn fresh_clone(&self) -> Self {
        let scripts = self
            .scripts
            .borrow()
            .iter()
            .map(|script| script.clone_box())
            .collect();
        let mut clone = Self::with_parameters(
            self.time_budget_ms,
            self.iterations_budget,
            self.max_simulation_time,
            self.max_tree_depth,
            self.initial_epsilon_l,
            self.discount_l,
            self.initial_epsilon_g,
            self.discount_g,
            self.initial_epsilon_0,
            self.discount_0,
            self.global_strategy,
            self.playout_policy.clone_box(),
            Arc::clone(&self.evaluation),
            self.force_exploration_of_non_sampled_actions,
            self.manager,
            self.qtd_units,
            scripts,
            &self.display_name,
            self.seed,
        );
        if self.params.quirks.safe_edge_cases {
            clone.enable_fixed_edge_cases();
        }
        clone
    }
}

impl AI for CmabAssymetricMCTS {
    fn reset(&mut self) {
        self.tree = None;
        self.gs_to_start_from = None;
        self.total_runs = 0;
        self.total_cycles_executed = 0;
        self.total_actions_issued = 0;
        self.total_time = 0;
        self.current_iteration = 0;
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
        Box::new(self.fresh_clone())
    }

    fn name(&self) -> &'static str {
        "CmabAssymetricMCTS"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new("TimeBudget", ParameterType::Int, ParameterValue::Int(100)),
            ParameterSpecification::new(
                "IterationsBudget",
                ParameterType::Int,
                ParameterValue::Int(-1),
            ),
            ParameterSpecification::new(
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(100),
            ),
            ParameterSpecification::new(
                "MaxTreeDepth",
                ParameterType::Int,
                ParameterValue::Int(10),
            ),
            ParameterSpecification::new("E_l", ParameterType::Float, ParameterValue::Float(0.3)),
            ParameterSpecification::new(
                "Discount_l",
                ParameterType::Float,
                ParameterValue::Float(1.0),
            ),
            ParameterSpecification::new("E_g", ParameterType::Float, ParameterValue::Float(0.0)),
            ParameterSpecification::new(
                "Discount_g",
                ParameterType::Float,
                ParameterValue::Float(1.0),
            ),
            ParameterSpecification::new("E_0", ParameterType::Float, ParameterValue::Float(0.4)),
            ParameterSpecification::new(
                "Discount_0",
                ParameterType::Float,
                ParameterValue::Float(1.0),
            ),
            ParameterSpecification::new(
                "DefaultPolicy",
                ParameterType::String,
                ParameterValue::String("RandomBiasedAI".to_string()),
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::String,
                ParameterValue::String("SimpleSqrtEvaluationFunction3".to_string()),
            ),
            ParameterSpecification::new(
                "ForceExplorationOfNonSampledActions",
                ParameterType::Boolean,
                ParameterValue::Bool(true),
            ),
        ]
    }

    fn statistics_string(&self) -> Option<String> {
        Some(self.statistics_string())
    }
}

impl crate::ai::AIWithComputationBudget for CmabAssymetricMCTS {
    fn time_budget(&self) -> i32 {
        self.time_budget_ms
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget_ms = milliseconds;
    }

    fn iterations_budget(&self) -> i32 {
        self.iterations_budget
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations_budget = iterations;
    }

    fn clone_budgeted(&self) -> Box<dyn crate::ai::AIWithComputationBudget> {
        Box::new(self.fresh_clone())
    }
}
