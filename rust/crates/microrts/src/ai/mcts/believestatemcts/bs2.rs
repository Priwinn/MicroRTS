//! `ai.mcts.believestatemcts.BS2_NaiveMCTS`.
//!
//! BS2 tracks the last observed position of every opponent unit. Believed units
//! are added to the sampled world while their position is not observable and
//! removed as soon as the position becomes visible again.
//!
//! [`BS2_NaiveMCTSFixed`] clears the full belief/search state on `reset`,
//! establishes a baseline when `updateBelieveState` has no previous
//! observation, and drops duplicate believed positions instead of aborting.

use std::sync::Arc;

use crate::ai::core::{AIWithComputationBudget, InterruptibleAI, ParameterSpecification};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::believestatemcts::{
    direction_offset, is_move_or_produce, move_into_fog, remove_unit_by_id, was_under_attack,
    AIWithBelieveState,
};
use crate::ai::mcts::naivemcts::NaiveMCTS;
use crate::ai::mcts::MctsFixes;
use crate::ai::{RandomBiasedAI, AI};
use crate::error::Result;
use crate::observation::PartiallyObservableGameState;
use crate::state::GameState;
use crate::units::Unit;
use crate::PlayerAction;

/// Java's `BS2_NaiveMCTS`.
pub struct BS2_NaiveMCTS {
    pub inner: NaiveMCTS,
    pub initial_game_state: Option<GameState>,
    pub last_known_position: Vec<Unit>,
    pub last_observed_game: Option<GameState>,
    pub fixes: MctsFixes,
}

impl BS2_NaiveMCTS {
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
            last_observed_game: None,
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
            self.update_believe_state(player, &world)?;
            world = self.sample_world(player, &world)?;
        }
        self.inner.start_new_computation(player, world)
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        self.inner.compute_during_one_game_frame()
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        let index = self.inner.get_most_visited_action_idx();
        if index == -1 {
            return Ok(PlayerAction::new());
        }
        Ok(self.inner.action_for_idx(index))
    }

    /// Java's BS2 `sampleWorld`.
    pub fn sample_world(&mut self, _player: i32, gs: &GameState) -> Result<GameState> {
        let mut new_world = gs.clone();
        let mut to_delete: Vec<u64> = Vec::new();
        for unit in &self.last_known_position {
            if gs.observable(unit.x, unit.y) {
                to_delete.push(unit.id);
            } else if let Err(error) = new_world.pgs_mut().add_unit(unit.clone()) {
                if self.fixes.belief_state {
                    to_delete.push(unit.id);
                } else {
                    return Err(error);
                }
            }
        }
        for id in to_delete {
            remove_unit_by_id(&mut self.last_known_position, id);
        }
        Ok(new_world)
    }

    /// Java's BS2 `updateBelieveState`.
    pub fn update_believe_state(&mut self, player: i32, gs: &GameState) -> Result<()> {
        let opponent = 1 - player;
        let Some(last_observed_game) = self.last_observed_game.clone() else {
            if self.fixes.belief_state {
                // Establish a baseline instead of repeating the Java NPE path
                // (and instead of skipping the update forever).
                self.last_observed_game = Some(gs.clone());
            } else {
                // Java would throw a NullPointerException here when no pre-game
                // analysis was performed. Skip the update instead.
                eprintln!("BS2_NaiveMCTS: no last observed game state");
            }
            return Ok(());
        };

        // Handling missing units from the previous game state.
        for unit in last_observed_game.get_units().to_vec() {
            if unit.player != opponent {
                continue;
            }
            if !gs.free(unit.x, unit.y) {
                continue;
            }
            if move_into_fog(&last_observed_game, gs, &unit) {
                self.last_known_position.push(unit.clone());
            } else {
                let assignment = last_observed_game.get_action_assignment(&unit);
                let is_move = assignment
                    .map(|a| a.action.action_type == crate::action::TYPE_MOVE)
                    .unwrap_or(false);
                if !is_move
                    && !gs.observable(unit.x, unit.y)
                    && !was_under_attack(&last_observed_game, &unit)
                {
                    self.last_known_position.push(unit.clone());
                }
            }
        }

        // Handling new units from the previous game state.
        for unit in gs.get_units().to_vec() {
            if unit.player != opponent {
                continue;
            }

            if let Some(position) = self
                .last_known_position
                .iter()
                .position(|believed| believed.id == unit.id)
            {
                self.last_known_position.remove(position);
            }

            if let Some(assignment) = gs.get_action_assignment(&unit) {
                if is_move_or_produce(assignment.action.action_type) {
                    let (unit_offset_x, unit_offset_y) =
                        direction_offset(assignment.action.parameter);
                    let target_x = unit.x + unit_offset_x;
                    let target_y = unit.y + unit_offset_y;
                    if let Some(position) = self
                        .last_known_position
                        .iter()
                        .position(|believed| believed.x == target_x && believed.y == target_y)
                    {
                        self.last_known_position.remove(position);
                    }
                }
            }
        }

        self.last_observed_game = Some(gs.clone());
        Ok(())
    }

    pub fn pre_game_analysis(&mut self, gs: &GameState, _milliseconds: i64) -> Result<()> {
        self.initial_game_state = Some(gs.clone());
        Ok(())
    }

    fn clone_internal(&self) -> Self {
        Self {
            inner: self.inner.clone_internal(),
            initial_game_state: None,
            last_known_position: Vec::new(),
            last_observed_game: None,
            fixes: self.fixes,
        }
    }
}

impl AI for BS2_NaiveMCTS {
    fn reset(&mut self) {
        if self.fixes.belief_state {
            self.inner.reset();
            self.initial_game_state = None;
            self.last_known_position.clear();
            self.last_observed_game = None;
        } else {
            // Java's BS2 reset only clears the pre-game state.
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
            "BS2_NaiveMCTS"
        } else {
            "BS2_NaiveMCTSFixed"
        }
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }

    fn pre_game_analysis(&mut self, gs: &GameState, milliseconds: i64) -> Result<()> {
        BS2_NaiveMCTS::pre_game_analysis(self, gs, milliseconds)
    }
}

impl AIWithBelieveState for BS2_NaiveMCTS {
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
            if unit.player == opponent && !pogs.observable(unit.x, unit.y) {
                self.last_known_position.push(unit.clone());
            }
        }
        self.last_observed_game = Some(pogs.state.clone());
    }

    fn get_believe_units(&self) -> Vec<Unit> {
        self.last_known_position.clone()
    }
}

impl AIWithComputationBudget for BS2_NaiveMCTS {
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

impl InterruptibleAI for BS2_NaiveMCTS {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        BS2_NaiveMCTS::start_new_computation(self, player, gs)
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        BS2_NaiveMCTS::compute_during_one_game_frame(self)
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        BS2_NaiveMCTS::get_best_action_so_far(self)
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}

/// Corrected [`BS2_NaiveMCTS`]: full reset, baseline initialization for belief
/// updates, and duplicate-belief safety.
pub struct BS2_NaiveMCTSFixed {
    pub inner: BS2_NaiveMCTS,
}

impl BS2_NaiveMCTSFixed {
    fn from_inner(inner: BS2_NaiveMCTS) -> Self {
        Self {
            inner: inner.with_fixes(MctsFixes::ALL),
        }
    }

    pub fn new(iterations: i32) -> Self {
        Self::from_inner(BS2_NaiveMCTS::new(iterations))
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
        Self::from_inner(BS2_NaiveMCTS::with_parameters(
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
        Self::from_inner(BS2_NaiveMCTS::with_parameters_no_discount(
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
        Self::from_inner(BS2_NaiveMCTS::java_default_with_seed(seed))
    }
}

impl std::ops::Deref for BS2_NaiveMCTSFixed {
    type Target = BS2_NaiveMCTS;
    fn deref(&self) -> &BS2_NaiveMCTS {
        &self.inner
    }
}

impl std::ops::DerefMut for BS2_NaiveMCTSFixed {
    fn deref_mut(&mut self) -> &mut BS2_NaiveMCTS {
        &mut self.inner
    }
}

impl AI for BS2_NaiveMCTSFixed {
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
        "BS2_NaiveMCTSFixed"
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

impl AIWithBelieveState for BS2_NaiveMCTSFixed {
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

impl AIWithComputationBudget for BS2_NaiveMCTSFixed {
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

impl InterruptibleAI for BS2_NaiveMCTSFixed {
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
