//! `ai.mcts.believestatemcts.BS3_NaiveMCTS`.
//!
//! BS3 tracks last-known positions like BS2 and additionally infers unseen
//! producer buildings when a new opponent unit type appears. It relocates
//! believed units with the same clockwise spiral search as Java.

use std::sync::Arc;

use crate::ai::core::{AIWithComputationBudget, InterruptibleAI, ParameterSpecification};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::believestatemcts::{
    believe_free, direction_offset, ensure_type_seen, get_closest_not_observable_location_near,
    is_move_or_produce, move_into_fog, remove_unit_by_id, was_under_attack,
    was_visible_opponent_moving_to, AIWithBelieveState,
};
use crate::ai::mcts::naivemcts::NaiveMCTS;
use crate::ai::{RandomBiasedAI, AI};
use crate::error::Result;
use crate::observation::PartiallyObservableGameState;
use crate::state::GameState;
use crate::units::Unit;
use crate::PlayerAction;

/// Java's `BS3_NaiveMCTS`.
pub struct BS3_NaiveMCTS {
    pub inner: NaiveMCTS,
    pub initial_game_state: Option<GameState>,
    pub last_known_position: Vec<Unit>,
    pub infered_units: Vec<Unit>,
    pub last_observed_game: Option<GameState>,
    pub type_seen: Vec<bool>,
}

impl BS3_NaiveMCTS {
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
            infered_units: Vec::new(),
            last_observed_game: None,
            type_seen: Vec::new(),
        }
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

    /// Java's BS3 override, including the same unreachable tie branch and the
    /// multi-best branch that returns an index into `best_idxs`. Java also
    /// prints "Random action from N" in that branch; the branch is unreachable
    /// because ties never enter `best_idxs`.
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
                best_idxs.push(index);
            }
        }

        if best_idxs.is_empty() {
            return -1;
        }
        if best_idxs.len() == 1 {
            return best_idxs[0] as i32;
        }
        println!("Random action from {}", best_idxs.len());
        self.inner.rng.next_int(best_idxs.len() as i32)
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        let index = self.get_most_visited_action_idx();
        if index == -1 {
            return Ok(PlayerAction::new());
        }
        Ok(self.inner.action_for_idx(index))
    }

    /// Java's BS3 `sampleWorld`.
    pub fn sample_world(&mut self, _player: i32, gs: &GameState) -> Result<GameState> {
        let mut new_world = gs.clone();
        let mut to_delete: Vec<u64> = Vec::new();

        for index in 0..self.last_known_position.len() {
            let mut unit = self.last_known_position[index].clone();
            let mut valid_position = true;
            if gs.observable(unit.x, unit.y) {
                let start_x = unit.x;
                let start_y = unit.y;
                valid_position = get_closest_not_observable_location_near(
                    gs,
                    &mut unit,
                    start_x,
                    start_y,
                    &self.last_known_position,
                    &self.infered_units,
                );
            }
            if valid_position {
                self.last_known_position[index] = unit.clone();
                new_world.pgs_mut().add_unit(unit)?;
            } else {
                to_delete.push(unit.id);
            }
        }
        for id in to_delete {
            remove_unit_by_id(&mut self.last_known_position, id);
        }

        let mut to_delete: Vec<u64> = Vec::new();
        for index in 0..self.infered_units.len() {
            let mut unit = self.infered_units[index].clone();
            // Java computes `validPosition = true`, calls the relocation and
            // ignores its return value; the unit is still added. Preserved.
            let valid_position = true;
            if gs.observable(unit.x, unit.y) {
                let start_x = unit.x;
                let start_y = unit.y;
                get_closest_not_observable_location_near(
                    gs,
                    &mut unit,
                    start_x,
                    start_y,
                    &self.last_known_position,
                    &self.infered_units,
                );
            }
            if valid_position {
                self.infered_units[index] = unit.clone();
                new_world.pgs_mut().add_unit(unit)?;
            } else {
                to_delete.push(unit.id);
            }
        }
        for id in to_delete {
            remove_unit_by_id(&mut self.infered_units, id);
        }

        Ok(new_world)
    }

    /// Java's BS3 `updateBelieveState`.
    pub fn update_believe_state(&mut self, player: i32, gs: &GameState) -> Result<()> {
        let opponent = 1 - player;
        let Some(last_observed_game) = self.last_observed_game.clone() else {
            eprintln!("BS3_NaiveMCTS: no last observed game state");
            return Ok(());
        };

        ensure_type_seen(&mut self.type_seen, gs.utt().unit_types.len());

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
            ensure_type_seen(&mut self.type_seen, gs.utt().unit_types.len());

            // Check whether a new type was seen and infer its producer.
            if !self.type_seen[unit.type_id] {
                self.type_seen[unit.type_id] = true;
                let producer = gs.utt().unit_types[unit.type_id]
                    .produced_by
                    .first()
                    .copied();
                match producer {
                    Some(producer) => {
                        if !self.type_seen[producer] {
                            let hp = gs.utt().unit_types[producer].hp;
                            let mut new_unit = Unit::new(opponent, producer, hp, 0, 0, 0);
                            let valid_position = get_closest_not_observable_location_near(
                                gs,
                                &mut new_unit,
                                unit.x,
                                unit.y,
                                &self.last_known_position,
                                &self.infered_units,
                            );
                            if valid_position {
                                self.infered_units.push(new_unit);
                            }
                        }
                    }
                    None => {
                        // Java throws IndexOutOfBoundsException for producedBy
                        // being empty; skip inference instead.
                        eprintln!("BS3_NaiveMCTS: unit type has no producer");
                    }
                }
            }

            // Check if an inferred unit is now visible.
            self.infered_units
                .retain(|infered| infered.type_id != unit.type_id);

            // Check if a newly visible unit matches a last-known position.
            if !last_observed_game.observable(unit.x, unit.y)
                || !was_visible_opponent_moving_to(&last_observed_game, opponent, unit.x, unit.y)
            {
                remove_unit_by_id(&mut self.last_known_position, unit.id);
            }

            // Relocate believed units that conflict with a move/produce target.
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
                        let mut believed = self.last_known_position[position].clone();
                        let start_x = believed.x;
                        let start_y = believed.y;
                        let valid_position = get_closest_not_observable_location_near(
                            gs,
                            &mut believed,
                            start_x,
                            start_y,
                            &self.last_known_position,
                            &self.infered_units,
                        );
                        if valid_position {
                            self.last_known_position[position] = believed;
                        } else {
                            self.last_known_position.remove(position);
                        }
                    }
                    if let Some(position) = self
                        .infered_units
                        .iter()
                        .position(|believed| believed.x == target_x && believed.y == target_y)
                    {
                        let mut believed = self.infered_units[position].clone();
                        let start_x = believed.x;
                        let start_y = believed.y;
                        let valid_position = get_closest_not_observable_location_near(
                            gs,
                            &mut believed,
                            start_x,
                            start_y,
                            &self.last_known_position,
                            &self.infered_units,
                        );
                        if valid_position {
                            self.infered_units[position] = believed;
                        } else {
                            self.infered_units.remove(position);
                        }
                    }
                }
            }
        }

        self.last_observed_game = Some(gs.clone());
        Ok(())
    }

    /// Java's `getClosestNotObservableLocationNear`.
    pub fn get_closest_not_observable_location_near(
        &self,
        gs: &GameState,
        unit: &mut Unit,
        start_x: i32,
        start_y: i32,
    ) -> bool {
        get_closest_not_observable_location_near(
            gs,
            unit,
            start_x,
            start_y,
            &self.last_known_position,
            &self.infered_units,
        )
    }

    /// Java's `believeFree`.
    pub fn believe_free(&self, x: i32, y: i32) -> bool {
        believe_free(&self.last_known_position, &self.infered_units, x, y)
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
            infered_units: Vec::new(),
            last_observed_game: None,
            type_seen: Vec::new(),
        }
    }
}

impl AI for BS3_NaiveMCTS {
    fn reset(&mut self) {
        // Java's BS3 reset only clears the pre-game state.
        self.initial_game_state = None;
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
        "BS3_NaiveMCTS"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }

    fn pre_game_analysis(&mut self, gs: &GameState, milliseconds: i64) -> Result<()> {
        BS3_NaiveMCTS::pre_game_analysis(self, gs, milliseconds)
    }
}

impl AIWithBelieveState for BS3_NaiveMCTS {
    fn set_initial_believe_state(
        &mut self,
        player: i32,
        gs: &GameState,
        pogs: &PartiallyObservableGameState,
    ) {
        let opponent = 1 - player;
        self.type_seen = vec![false; gs.utt().unit_types.len()];
        for unit in gs.get_units() {
            if unit.player == opponent && !pogs.observable(unit.x, unit.y) {
                self.last_known_position.push(unit.clone());
                self.type_seen[unit.type_id] = true;
            }
        }
        self.last_observed_game = Some(pogs.state.clone());
    }

    fn get_believe_units(&self) -> Vec<Unit> {
        let mut units = self.last_known_position.clone();
        units.extend(self.infered_units.iter().cloned());
        units
    }
}

impl AIWithComputationBudget for BS3_NaiveMCTS {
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

impl InterruptibleAI for BS3_NaiveMCTS {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        BS3_NaiveMCTS::start_new_computation(self, player, gs)
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        BS3_NaiveMCTS::compute_during_one_game_frame(self)
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        BS3_NaiveMCTS::get_best_action_so_far(self)
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}
