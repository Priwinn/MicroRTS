//! Port of `ai.JZ.competition.capivara` (Capivara's `CmabAssymetricMCTS`)
//! plus its `ManagerClosestEnemy` unit manager.
//!
//! The search is the asymmetric CMAB MCTS used as MixedBot's tactical layer:
//! one manager-selected unit is expanded with all of its legal actions, and
//! every other free unit uses the union of the actions proposed by the
//! portfolio scripts. The node, generator and table entry are shared with
//! Izanagi; see [`crate::ai::bots::common::cmab`]. MixedBot's port choices are
//! captured by [`CmabQuirks::mixedbot`].
//!
//! Quirks preserved:
//! * `CmabAssymetricGenerator` calls every script once per generated node, so
//!   the portfolio scripts' internal abstract actions change many times during
//!   a single decision.
//! * `CmabAssymetricMCTSNode.selectLeafUsingLocalMABs` gives the first
//!   unsampled action of each unit absolute priority and, with
//!   `forceExplorationOfNonSampledActions`, zeroes the weights of all visited
//!   actions.
//! * If no consistent action can be sampled for a unit (the Java `catch` in the
//!   sampling loop), the unit is omitted from the joint action and contributes
//!   code 0 to the action key, exactly like Java.
//! * `getBestActionSoFar` picks the most visited child (first on ties) rather
//!   than the highest evaluation.
//! * The root's own action table is never updated by propagation
//!   (`propagateEvaluation(evaluation, null)` at the leaf).
//! * `ManagerClosestEnemy` dereferences the closest enemy without a null check;
//!   if there is no enemy unit at all, Java throws. The shared port falls back
//!   to the first owned unit instead of panicking.
//!
//! Java's `BigInteger` action code is replaced by a `BigUint`. This has
//! identical deduplication semantics (including the 0 contribution of skipped
//! units) without an arbitrary-precision dependency.
//!
//! Randomness: Java uses a `Random` field on the search plus the process-wide
//! `MCTSNode.r`. This port has one explicit seeded `JavaRandom` per search, so
//! seeded runs are reproducible.

use std::sync::Arc;
use std::time::Instant;

use crate::action::PlayerAction;
use crate::ai::bots::common::cmab::{
    get_most_visited_action_idx as shared_most_visited, propagate_evaluation, select_leaf,
    CmabAssymetricMCTSNode, CmabQuirks, CmabTreeParams,
};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, AI,
};
use crate::error::Result;
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::UnitTypeTable;

pub use crate::ai::bots::common::cmab::{
    unit_action_eq, CmabAssymetricGenerator, CmabUnitActionTableEntry as UnitActionTableEntry,
};
pub use crate::ai::bots::common::manager::{control_units_for_ab, ManagerClosestEnemy};

/// `ai.competition.capivara.CmabAssymetricMCTS`.
pub struct CmabAssymetricMCTS {
    evaluation: Arc<dyn EvaluationFunction>,
    playout_policy: Box<dyn AI>,
    max_simulation_time: i32,
    max_tree_depth: i32,
    epsilon_l: f32,
    epsilon_g: f32,
    epsilon_0: f32,
    initial_epsilon_l: f32,
    initial_epsilon_g: f32,
    initial_epsilon_0: f32,
    discount_l: f32,
    discount_g: f32,
    discount_0: f32,
    global_strategy: i32,
    force_exploration_of_non_sampled_actions: bool,
    params: CmabTreeParams,
    scripts: Vec<Box<dyn AI>>,
    name: String,
    time_budget: i32,
    iterations_budget: i32,
    start_time: Instant,
    gs_to_start_from: Option<GameState>,
    tree: Vec<CmabAssymetricMCTSNode>,
    tree_root: Option<usize>,
    player: i32,
    current_iteration: i32,
    rng: JavaRandom,
    max_actions_so_far: i64,
    total_runs: u64,
    total_cycles_executed: u64,
    total_actions_issued: u64,
    total_time: u64,
}

impl CmabAssymetricMCTS {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        utt: UnitTypeTable,
        time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        e_g: f32,
        e_0: f32,
        global_strategy: i32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        force_exploration_of_non_sampled_actions: bool,
        behavior: &str,
        qtd_units: i32,
        scripts: Vec<Box<dyn AI>>,
        name: &str,
        seed: i64,
    ) -> Self {
        Self {
            evaluation,
            playout_policy: policy,
            max_simulation_time: lookahead,
            max_tree_depth: max_depth,
            epsilon_l: e_l,
            epsilon_g: e_g,
            epsilon_0: e_0,
            initial_epsilon_l: e_l,
            initial_epsilon_g: e_g,
            initial_epsilon_0: e_0,
            discount_l: 1.0,
            discount_g: 1.0,
            discount_0: 1.0,
            global_strategy,
            force_exploration_of_non_sampled_actions,
            params: CmabTreeParams {
                utt: Some(utt),
                behavior: behavior.to_string(),
                qtd_units,
                quirks: CmabQuirks::mixedbot(),
            },
            scripts,
            name: name.to_string(),
            time_budget: time,
            iterations_budget: max_playouts,
            start_time: Instant::now(),
            gs_to_start_from: None,
            tree: Vec::new(),
            tree_root: None,
            player: 0,
            current_iteration: 0,
            rng: JavaRandom::new(seed),
            max_actions_so_far: 0,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_time: 0,
        }
    }

    /// Enable the corrected CMAB edge-case handling (`*Fixed` variants).
    pub fn enable_fixed_edge_cases(&mut self) {
        self.params.quirks = self.params.quirks.with_safe_edge_cases();
    }

    fn elapsed_ms(&self) -> i64 {
        self.start_time.elapsed().as_millis() as i64
    }

    pub fn start_new_computation(&mut self, player: i32, gs: &GameState) -> Result<()> {
        self.player = player;
        self.current_iteration = 0;
        self.tree.clear();
        self.tree_root = None;
        let fixed = self.params.quirks.safe_edge_cases;
        // Java's `getAction` passes `gs.clone()` and the controller keeps that
        // same (possibly advanced) object; the MixedBot port historically kept
        // the pre-advance state here, which also feeds the discount delta.
        // The fixed variant keeps the advanced root state like Java, so the
        // discount and returned action refer to the same cycle.
        self.gs_to_start_from = Some(gs.clone());
        let root = CmabAssymetricMCTSNode::new(
            &self.params,
            player,
            1 - player,
            gs.clone(),
            None,
            0,
            self.evaluation.upper_bound(gs) as f64,
            0,
            self.force_exploration_of_non_sampled_actions,
            &mut self.scripts,
        )?;
        self.max_actions_so_far = self.max_actions_so_far.max(
            root.move_generator
                .as_ref()
                .map_or(0, |generator| generator.size()),
        );
        if fixed {
            self.gs_to_start_from = Some(root.gs.clone());
        }
        self.tree.push(root);
        self.tree_root = Some(0);
        self.current_iteration = 1;
        self.epsilon_l = self.initial_epsilon_l;
        self.epsilon_g = self.initial_epsilon_g;
        self.epsilon_0 = self.initial_epsilon_0;
        Ok(())
    }

    fn simulate(&mut self, gs: &mut GameState, time: i32) -> Result<()> {
        let mut gameover = false;
        loop {
            if self.elapsed_ms() > self.time_budget as i64 {
                return Ok(());
            }
            if gs.is_complete() {
                gameover = gs.cycle()?;
            } else {
                let mut pa0 = self.playout_policy.get_action(0, gs)?;
                gs.issue(&mut pa0);
                let mut pa1 = self.playout_policy.get_action(1, gs)?;
                gs.issue(&mut pa1);
            }
            if gameover || gs.get_time() >= time {
                break;
            }
        }
        Ok(())
    }

    fn iteration(&mut self) -> Result<bool> {
        let Some(root) = self.tree_root else {
            return Ok(false);
        };
        let leaf = select_leaf(
            &mut self.tree,
            root,
            self.player,
            1 - self.player,
            self.epsilon_l,
            self.epsilon_g,
            self.epsilon_0,
            self.global_strategy,
            self.max_tree_depth,
            self.current_iteration,
            &mut self.rng,
            &self.params,
            &mut self.scripts,
        )?;
        self.current_iteration += 1;
        let Some(leaf) = leaf else {
            return Ok(false);
        };
        let mut gs2 = self.tree[leaf].gs.clone();
        let target = gs2.get_time() + self.max_simulation_time;
        self.simulate(&mut gs2, target)?;
        let start_time = self
            .gs_to_start_from
            .as_ref()
            .map(|gs| gs.get_time())
            .unwrap_or(0);
        let delta = gs2.get_time() - start_time;
        let evaluation = self.evaluation.evaluate(self.player, 1 - self.player, &gs2) as f64
            * 0.99f64.powf(delta as f64 / 10.0);
        propagate_evaluation(&mut self.tree, leaf, evaluation, None);
        self.epsilon_0 *= self.discount_0;
        self.epsilon_l *= self.discount_l;
        self.epsilon_g *= self.discount_g;
        self.total_runs += 1;
        Ok(self.elapsed_ms() <= self.time_budget as i64)
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        let start = Instant::now();
        self.start_time = start;
        let mut count = 0i32;
        loop {
            if !self.iteration()? {
                break;
            }
            count += 1;
            let elapsed = self.elapsed_ms();
            if self.time_budget >= 0 && elapsed >= self.time_budget as i64 {
                break;
            }
            if self.iterations_budget >= 0 && count >= self.iterations_budget {
                break;
            }
        }
        self.total_time += self.elapsed_ms().max(0) as u64;
        self.total_cycles_executed += 1;
        Ok(())
    }

    pub fn get_best_action_so_far(&mut self) -> PlayerAction {
        self.total_actions_issued += 1;
        let Some(root) = self.tree_root else {
            return PlayerAction::new();
        };
        let index = shared_most_visited(&self.tree);
        if index < 0 {
            return PlayerAction::new();
        }
        self.tree[root].actions[index as usize].clone()
    }

    pub fn get_most_visited_action_idx(&mut self) -> i32 {
        self.total_actions_issued += 1;
        shared_most_visited(&self.tree)
    }

    pub fn tree(&self) -> &[CmabAssymetricMCTSNode] {
        &self.tree
    }

    pub fn statistics_string(&self) -> String {
        format!(
            "Total runs: {}, runs per action: {}, runs per cycle: {}, average time per cycle: {}, max branching factor: {}",
            self.total_runs,
            self.total_runs as f64 / self.total_actions_issued.max(1) as f64,
            self.total_runs as f64 / self.total_cycles_executed.max(1) as f64,
            self.total_time as f64 / self.total_cycles_executed.max(1) as f64,
            self.max_actions_so_far
        )
    }

    pub fn set_playout_policy(&mut self, policy: Box<dyn AI>) {
        self.playout_policy = policy;
    }
}

impl AI for CmabAssymetricMCTS {
    fn reset(&mut self) {
        self.tree.clear();
        self.tree_root = None;
        self.gs_to_start_from = None;
        self.total_runs = 0;
        self.total_cycles_executed = 0;
        self.total_actions_issued = 0;
        self.total_time = 0;
        self.current_iteration = 0;
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            let clone = gs.clone();
            self.start_new_computation(player, &clone)?;
            self.compute_during_one_game_frame()?;
            Ok(self.get_best_action_so_far())
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        // Java's clone uses the constructor that forgets utt/behavior/scripts
        // and is unusable. Keep this one functional instead.
        let mut clone = Self::new(
            self.params
                .utt
                .clone()
                .expect("MixedBot CMAB has a unit type table"),
            self.time_budget,
            self.iterations_budget,
            self.max_simulation_time,
            self.max_tree_depth,
            self.epsilon_l,
            self.epsilon_g,
            self.epsilon_0,
            self.global_strategy,
            self.playout_policy.clone_box(),
            Arc::clone(&self.evaluation),
            self.force_exploration_of_non_sampled_actions,
            &self.params.behavior,
            self.params.qtd_units,
            self.scripts.clone(),
            &self.name,
            0,
        );
        if self.params.quirks.safe_edge_cases {
            clone.enable_fixed_edge_cases();
        }
        Box::new(clone)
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
        ]
    }

    fn statistics_string(&self) -> Option<String> {
        Some(self.statistics_string())
    }
}

impl AIWithComputationBudget for CmabAssymetricMCTS {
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
        let mut clone = Self::new(
            self.params
                .utt
                .clone()
                .expect("MixedBot CMAB has a unit type table"),
            self.time_budget,
            self.iterations_budget,
            self.max_simulation_time,
            self.max_tree_depth,
            self.epsilon_l,
            self.epsilon_g,
            self.epsilon_0,
            self.global_strategy,
            self.playout_policy.clone_box(),
            Arc::clone(&self.evaluation),
            self.force_exploration_of_non_sampled_actions,
            &self.params.behavior,
            self.params.qtd_units,
            self.scripts.clone(),
            &self.name,
            0,
        );
        if self.params.quirks.safe_edge_cases {
            clone.enable_fixed_edge_cases();
        }
        Box::new(clone)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::UnitAction;

    #[test]
    fn unit_action_equality_matches_java() {
        let none_a = UnitAction::none(10);
        let mut none_b = UnitAction::none(10);
        assert!(unit_action_eq(&none_a, &none_b));
        none_b.parameter = 3;
        assert!(!unit_action_eq(&none_a, &none_b));
        let attack_a = UnitAction::attack_location(1, 2);
        let attack_b = UnitAction::attack_location(1, 2);
        assert!(unit_action_eq(&attack_a, &attack_b));
        assert!(!unit_action_eq(
            &attack_a,
            &UnitAction::attack_location(2, 1)
        ));
        assert_eq!(UnitAction::none(1).action_type, crate::action::TYPE_NONE);
    }
}
