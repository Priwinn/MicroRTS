//! `ai.mcts.believestatemcts.BS1_NaiveMCTS`.
//!
//! Java's BS1 stores only enemy buildings seen (or rather *not* seen) at frame
//! 0, and never adds new observations afterwards. Buildings are removed from
//! the belief state only when their position becomes visible again and the
//! expected unit is absent/different.
//!
//! [`BS1_NaiveMCTSFixed`] additionally clears the tree/statistics/beliefs on
//! `reset`, makes the equal-visit tie branch reachable, and drops duplicate
//! believed positions instead of aborting the sample.

use std::sync::Arc;

use crate::ai::core::{AIWithComputationBudget, InterruptibleAI, ParameterSpecification};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::believestatemcts::{remove_unit_by_id, AIWithBelieveState};
use crate::ai::mcts::naivemcts::NaiveMCTS;
use crate::ai::mcts::MctsFixes;
use crate::ai::{RandomBiasedAI, AI};
use crate::error::Result;
use crate::observation::PartiallyObservableGameState;
use crate::state::GameState;
use crate::units::Unit;
use crate::PlayerAction;

/// Java's `BS1_NaiveMCTS`.
pub struct BS1_NaiveMCTS {
    pub inner: NaiveMCTS,
    pub initial_game_state: Option<GameState>,
    /// "last known position" (the Java field name).
    pub last_known_position: Vec<Unit>,
    pub fixes: MctsFixes,
}

impl BS1_NaiveMCTS {
    pub fn new(iterations: i32) -> Self {
        Self::with_parameters_no_discount(
            -1,
            iterations,
            100,
            10,
            0.3,
            0.0,
            0.4,
            Box::new(RandomBiasedAI::new(0)),
            crate::ai::mcts::default_evaluation(),
            true,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        discount_l: f32,
        e_g: f32,
        discount_g: f32,
        e_0: f32,
        discount_0: f32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        fensa: bool,
        seed: i64,
    ) -> Self {
        Self {
            inner: NaiveMCTS::with_parameters(
                available_time,
                max_playouts,
                lookahead,
                max_depth,
                e_l,
                discount_l,
                e_g,
                discount_g,
                e_0,
                discount_0,
                policy,
                evaluation,
                fensa,
                seed,
            ),
            initial_game_state: None,
            last_known_position: Vec::new(),
            fixes: MctsFixes::FAITHFUL,
        }
    }

    /// Enables the requested corrections on an existing controller.
    pub fn with_fixes(mut self, fixes: MctsFixes) -> Self {
        self.fixes = fixes;
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters_no_discount(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        e_g: f32,
        e_0: f32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        fensa: bool,
        seed: i64,
    ) -> Self {
        Self::with_parameters(
            available_time,
            max_playouts,
            lookahead,
            max_depth,
            e_l,
            1.0,
            e_g,
            1.0,
            e_0,
            1.0,
            policy,
            evaluation,
            fensa,
            seed,
        )
    }

    pub fn java_default_with_seed(seed: i64) -> Self {
        Self::with_parameters_no_discount(
            100,
            -1,
            100,
            10,
            0.3,
            0.0,
            0.4,
            Box::new(RandomBiasedAI::new(seed)),
            crate::ai::mcts::default_evaluation(),
            true,
            seed,
        )
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        if self.initial_game_state.is_some() && gs.get_time() == 0 {
            let initial = self
                .initial_game_state
                .as_ref()
                .expect("checked above")
                .clone();
            let pogs = PartiallyObservableGameState::new(&initial, player);
            self.set_initial_believe_state(player, &initial, &pogs);
        }

        let mut world = gs;
        if world.is_partially_observable() {
            world = self.sample_world(player, &world)?;
        }
        self.inner.start_new_computation(player, world)
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.inner.compute_during_one_game_frame()
    }

    /// Java's BS1 override: ties are never collected because the `else if`
    /// repeats the strict comparison, and the multi-best branch returns an index
    /// into `best_idxs` rather than the action index. The corrected path
    /// collects equal-visit children and returns the selected action index.
    #[allow(clippy::ifs_same_cond)]
    pub fn get_most_visited_action_idx(&mut self) -> i32 {
        self.inner.total_actions_issued += 1;
        let Some(nodes) = &self.inner.tree else {
            return -1;
        };
        let Some(children) = &nodes[0].base.children else {
            return -1;
        };

        let mut best_idxs: Vec<usize> = Vec::new();
        let mut best_score: i32 = -1;
        for (index, child_index) in children.iter().enumerate() {
            let visits = nodes[*child_index].base.visit_count;
            if visits > best_score {
                best_idxs.clear();
                best_idxs.push(index);
                best_score = visits;
            } else if visits > best_score {
                // Java's unreachable tie branch: repeats the strict
                // comparison, so equal-visit children are never collected.
                best_idxs.push(index);
            } else if self.fixes.belief_state && visits == best_score {
                best_idxs.push(index);
            }
        }

        if best_idxs.is_empty() {
            return -1;
        }
        if best_idxs.len() == 1 {
            return best_idxs[0] as i32;
        }
        let pick = self.inner.rng.next_int(best_idxs.len() as i32) as usize;
        if self.fixes.belief_state {
            best_idxs[pick] as i32
        } else {
            // Faithful Java bug: an index into `best_idxs`, not the action
            // index itself.
            pick as i32
        }
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        let index = self.get_most_visited_action_idx();
        if index == -1 {
            return Ok(PlayerAction::new());
        }
        Ok(self.inner.action_for_idx(index))
    }

    /// Java's BS1 `sampleWorld`.
    pub fn sample_world(&mut self, _player: i32, gs: &GameState) -> Result<GameState> {
        let mut new_world = gs.clone();
        let mut to_delete: Vec<u64> = Vec::new();
        for unit in &self.last_known_position {
            if !gs.observable(unit.x, unit.y) {
                if let Err(error) = new_world.pgs_mut().add_unit(unit.clone()) {
                    if self.fixes.belief_state {
                        // Two believed units can converge on one cell; drop the
                        // duplicate instead of aborting the whole search.
                        to_delete.push(unit.id);
                    } else {
                        return Err(error);
                    }
                }
            } else {
                let observed = new_world.pgs().get_unit_at(unit.x, unit.y).cloned();
                match observed {
                    None => to_delete.push(unit.id),
                    Some(observed_unit) if observed_unit.type_id != unit.type_id => {
                        to_delete.push(unit.id);
                    }
                    Some(_) => {}
                }
            }
        }
        for id in to_delete {
            remove_unit_by_id(&mut self.last_known_position, id);
        }
        Ok(new_world)
    }

    /// Java's BS1 `preGameAnalysis`.
    pub fn pre_game_analysis(&mut self, gs: &GameState, _milliseconds: i64) -> Result<()> {
        self.initial_game_state = Some(gs.clone());
        Ok(())
    }

    fn clone_internal(&self) -> Self {
        Self {
            inner: self.inner.clone_internal(),
            initial_game_state: None,
            last_known_position: Vec::new(),
            fixes: self.fixes,
        }
    }
}

impl AI for BS1_NaiveMCTS {
    fn reset(&mut self) {
        if self.fixes.belief_state {
            self.inner.reset();
            self.initial_game_state = None;
            self.last_known_position.clear();
        } else {
            // Java's BS1 reset only clears the pre-game state; the tree,
            // statistics and current belief state are deliberately untouched.
            self.initial_game_state = None;
        }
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
            "BS1_NaiveMCTS"
        } else {
            "BS1_NaiveMCTSFixed"
        }
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }

    fn pre_game_analysis(&mut self, gs: &GameState, milliseconds: i64) -> Result<()> {
        BS1_NaiveMCTS::pre_game_analysis(self, gs, milliseconds)
    }
}

impl AIWithBelieveState for BS1_NaiveMCTS {
    fn set_initial_believe_state(
        &mut self,
        player: i32,
        gs: &GameState,
        pogs: &PartiallyObservableGameState,
    ) {
        if self.fixes.belief_state {
            self.last_known_position.clear();
        }
        let opponent = 1 - player;
        for unit in gs.get_units() {
            let can_move = gs.utt().unit_types[unit.type_id].can_move;
            if unit.player == opponent && !can_move && !pogs.observable(unit.x, unit.y) {
                self.last_known_position.push(unit.clone());
            }
        }
    }

    fn get_believe_units(&self) -> Vec<Unit> {
        self.last_known_position.clone()
    }
}

impl AIWithComputationBudget for BS1_NaiveMCTS {
    fn time_budget(&self) -> i32 {
        self.inner.time_budget_ms
    }
    fn set_time_budget(&mut self, milliseconds: i32) {
        self.inner.time_budget_ms = milliseconds;
    }
    fn iterations_budget(&self) -> i32 {
        self.inner.iterations
    }
    fn set_iterations_budget(&mut self, iterations: i32) {
        self.inner.iterations = iterations;
    }
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_internal())
    }
}

impl InterruptibleAI for BS1_NaiveMCTS {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        BS1_NaiveMCTS::start_new_computation(self, player, gs)
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        BS1_NaiveMCTS::compute_during_one_game_frame(self)
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        BS1_NaiveMCTS::get_best_action_so_far(self)
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}

/// Corrected [`BS1_NaiveMCTS`]: full reset, reachable tie handling, and
/// duplicate-belief safety.
pub struct BS1_NaiveMCTSFixed {
    pub inner: BS1_NaiveMCTS,
}

impl BS1_NaiveMCTSFixed {
    fn from_inner(inner: BS1_NaiveMCTS) -> Self {
        Self {
            inner: inner.with_fixes(MctsFixes::ALL),
        }
    }

    pub fn new(iterations: i32) -> Self {
        Self::from_inner(BS1_NaiveMCTS::new(iterations))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        discount_l: f32,
        e_g: f32,
        discount_g: f32,
        e_0: f32,
        discount_0: f32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        fensa: bool,
        seed: i64,
    ) -> Self {
        Self::from_inner(BS1_NaiveMCTS::with_parameters(
            available_time,
            max_playouts,
            lookahead,
            max_depth,
            e_l,
            discount_l,
            e_g,
            discount_g,
            e_0,
            discount_0,
            policy,
            evaluation,
            fensa,
            seed,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters_no_discount(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        e_g: f32,
        e_0: f32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        fensa: bool,
        seed: i64,
    ) -> Self {
        Self::from_inner(BS1_NaiveMCTS::with_parameters_no_discount(
            available_time,
            max_playouts,
            lookahead,
            max_depth,
            e_l,
            e_g,
            e_0,
            policy,
            evaluation,
            fensa,
            seed,
        ))
    }

    pub fn java_default_with_seed(seed: i64) -> Self {
        Self::from_inner(BS1_NaiveMCTS::java_default_with_seed(seed))
    }
}

impl std::ops::Deref for BS1_NaiveMCTSFixed {
    type Target = BS1_NaiveMCTS;
    fn deref(&self) -> &BS1_NaiveMCTS {
        &self.inner
    }
}

impl std::ops::DerefMut for BS1_NaiveMCTSFixed {
    fn deref_mut(&mut self) -> &mut BS1_NaiveMCTS {
        &mut self.inner
    }
}

impl AI for BS1_NaiveMCTSFixed {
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
        "BS1_NaiveMCTSFixed"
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

impl AIWithBelieveState for BS1_NaiveMCTSFixed {
    fn set_initial_believe_state(
        &mut self,
        player: i32,
        gs: &GameState,
        pogs: &PartiallyObservableGameState,
    ) {
        self.inner.set_initial_believe_state(player, gs, pogs);
    }

    fn get_believe_units(&self) -> Vec<Unit> {
        self.inner.get_believe_units()
    }
}

impl AIWithComputationBudget for BS1_NaiveMCTSFixed {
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

impl InterruptibleAI for BS1_NaiveMCTSFixed {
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
