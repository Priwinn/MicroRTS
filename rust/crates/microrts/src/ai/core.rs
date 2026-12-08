//! AI controller contract (`ai.core`).

use crate::error::Result;
use crate::state::GameState;
use crate::units::UnitTypeTable;
use crate::PlayerAction;

/// Java's `ParameterSpecification`, represented with Rust values.
#[derive(Clone, Debug, PartialEq)]
pub enum ParameterValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    String(String),
    UnitType(String),
    None,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParameterType {
    Int,
    Long,
    Float,
    Double,
    Boolean,
    String,
    UnitType,
    Custom(&'static str),
}

#[derive(Clone, Debug)]
pub struct ParameterSpecification {
    pub name: String,
    pub parameter_type: ParameterType,
    pub default_value: ParameterValue,
    pub possible_values: Vec<ParameterValue>,
    pub min_value: Option<f64>,
    pub max_value: Option<f64>,
}

impl ParameterSpecification {
    pub fn new(
        name: impl Into<String>,
        parameter_type: ParameterType,
        default_value: ParameterValue,
    ) -> Self {
        Self {
            name: name.into(),
            parameter_type,
            default_value,
            possible_values: Vec::new(),
            min_value: None,
            max_value: None,
        }
    }

    pub fn add_possible_value(&mut self, value: ParameterValue) {
        self.possible_values.push(value);
    }

    pub fn set_range(&mut self, min: f64, max: f64) {
        self.min_value = Some(min);
        self.max_value = Some(max);
    }
}

/// Controllers that can split computation across game frames.
pub trait InterruptibleAI: super::AI {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()>;
    fn compute_during_one_game_frame(&mut self) -> Result<()>;
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction>;
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI>;
}

/// Controllers with a time or iteration budget (`ai.core.AIWithComputationBudget`).
pub trait AIWithComputationBudget: super::AI {
    fn time_budget(&self) -> i32;
    fn set_time_budget(&mut self, milliseconds: i32);
    fn iterations_budget(&self) -> i32;
    fn set_iterations_budget(&mut self, iterations: i32);
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget>;
}

/// Wraps an interruptible AI and spreads its search over frames.
pub struct ContinuingAI {
    inner: Box<dyn InterruptibleAI>,
    computation_going_on: bool,
    game_state_used_for_computation: Option<GameState>,
}

impl ContinuingAI {
    pub fn new(inner: Box<dyn InterruptibleAI>) -> Self {
        Self {
            inner,
            computation_going_on: false,
            game_state_used_for_computation: None,
        }
    }
}

impl super::AI for ContinuingAI {
    fn reset(&mut self) {
        self.computation_going_on = false;
        self.game_state_used_for_computation = None;
        self.inner.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.computation_going_on = false;
        self.game_state_used_for_computation = None;
        self.inner.reset_with_utt(utt);
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            if let Some(previous) = &self.game_state_used_for_computation {
                if !previous.equals(gs) {
                    self.computation_going_on = false;
                    self.game_state_used_for_computation = None;
                }
            }
            if !self.computation_going_on {
                self.inner.start_new_computation(player, gs.clone())?;
            }
            self.inner.compute_during_one_game_frame()?;
            self.computation_going_on = false;
            self.game_state_used_for_computation = None;
            return self.inner.get_best_action_so_far();
        }

        if !self.computation_going_on {
            let mut next = gs.clone();
            while next.winner() == -1
                && !next.gameover()
                && !next.can_execute_any_action(0)
                && !next.can_execute_any_action(1)
            {
                next.cycle()?;
            }
            if next.winner() == -1 && !next.gameover() && next.can_execute_any_action(player) {
                self.computation_going_on = true;
                self.game_state_used_for_computation = Some(next.clone());
                self.inner.start_new_computation(player, next)?;
                self.inner.compute_during_one_game_frame()?;
            }
        } else {
            self.inner.compute_during_one_game_frame()?;
        }
        Ok(PlayerAction::new())
    }

    fn clone_box(&self) -> Box<dyn super::AI> {
        Box::new(ContinuingAI {
            inner: self.inner.clone_interruptible(),
            computation_going_on: self.computation_going_on,
            game_state_used_for_computation: self.game_state_used_for_computation.clone(),
        })
    }

    fn name(&self) -> &'static str {
        "ContinuingAI"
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

/// Wraps a budgeted AI and gives it all accumulated idle-frame time at once.
pub struct PseudoContinuingAI {
    inner: Box<dyn AIWithComputationBudget>,
    cycles_to_think: i32,
    forecasted_game_state: Option<GameState>,
}

impl PseudoContinuingAI {
    pub fn new(inner: Box<dyn AIWithComputationBudget>) -> Self {
        Self {
            inner,
            cycles_to_think: 1,
            forecasted_game_state: None,
        }
    }

    pub fn base_ai(&self) -> &dyn AIWithComputationBudget {
        self.inner.as_ref()
    }
}

impl super::AI for PseudoContinuingAI {
    fn reset(&mut self) {
        self.cycles_to_think = 1;
        self.forecasted_game_state = None;
        self.inner.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.cycles_to_think = 1;
        self.forecasted_game_state = None;
        self.inner.reset_with_utt(utt);
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            if let Some(forecasted) = &self.forecasted_game_state {
                if !forecasted.equals(gs) {
                    self.cycles_to_think = 1;
                    self.forecasted_game_state = None;
                }
            }
            let time_budget = self.inner.time_budget();
            let iterations_budget = self.inner.iterations_budget();
            if time_budget > 0 {
                self.inner
                    .set_time_budget(time_budget.saturating_mul(self.cycles_to_think));
            }
            if iterations_budget > 0 {
                self.inner
                    .set_iterations_budget(iterations_budget.saturating_mul(self.cycles_to_think));
            }
            let action = self.inner.get_action(player, gs);
            self.inner.set_time_budget(time_budget);
            self.inner.set_iterations_budget(iterations_budget);
            self.cycles_to_think = 1;
            self.forecasted_game_state = None;
            return action;
        }

        if self.cycles_to_think == 1 {
            let mut next = gs.clone();
            while next.winner() == -1
                && !next.gameover()
                && !next.can_execute_any_action(0)
                && !next.can_execute_any_action(1)
            {
                next.cycle()?;
            }
            if next.winner() == -1 && !next.gameover() && next.can_execute_any_action(player) {
                self.cycles_to_think += 1;
                self.forecasted_game_state = Some(next);
            }
        } else {
            self.cycles_to_think += 1;
        }
        Ok(PlayerAction::new())
    }

    fn clone_box(&self) -> Box<dyn super::AI> {
        Box::new(PseudoContinuingAI {
            inner: self.inner.clone_budgeted(),
            cycles_to_think: self.cycles_to_think,
            forecasted_game_state: self.forecasted_game_state.clone(),
        })
    }

    fn name(&self) -> &'static str {
        "PseudoContinuingAI"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }
}
