//! Flat Monte Carlo action sampling (`ai.montecarlo`).

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::action::PlayerActionGenerator;
use crate::ai::evaluation::{EvaluationFunction, SimpleSqrtEvaluationFunction};
use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, AI,
};
use crate::error::Result;
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::PlayerAction;

pub struct MonteCarlo {
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub lookahead: i32,
    pub max_actions: usize,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub rng: JavaRandom,
    player_for_evaluation: i32,
}

impl MonteCarlo {
    pub fn new(iterations: i32, lookahead: i32) -> Self {
        Self {
            time_budget_ms: -1,
            iterations,
            lookahead,
            max_actions: 100,
            evaluation: Arc::new(SimpleSqrtEvaluationFunction::number3()),
            rng: JavaRandom::new(0),
            player_for_evaluation: 0,
        }
    }

    fn simulate(&mut self, mut state: GameState) -> f32 {
        let target = state.get_time() + self.lookahead;
        let mut policy = crate::ai::RandomBiasedAI::new(self.rng.next_int(i32::MAX).into());
        while state.get_time() < target && state.winner() == -1 && !state.gameover() {
            if state.is_complete() {
                if state.cycle().is_err() {
                    break;
                }
            } else {
                let mut issued = false;
                for player in [0, 1] {
                    if state.can_execute_any_action(player) {
                        if let Ok(mut action) = policy.get_action(player, &state) {
                            if !action.is_empty() {
                                let _ = state.issue(&mut action);
                                issued = true;
                            }
                        }
                    }
                }
                if !issued && state.cycle().is_err() {
                    break;
                }
            }
        }
        self.evaluation.evaluate(
            self.player_for_evaluation,
            1 - self.player_for_evaluation,
            &state,
        )
    }

    pub fn get_action_for(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.player_for_evaluation = player;
        let started = Instant::now();
        let generator = PlayerActionGenerator::new(gs, player, 10)
            .map_err(|e| crate::error::Error::Invalid(e.to_string()))?;
        let mut candidates = Vec::new();
        for _ in 0..self.max_actions {
            let action = generator.get_random_with(&mut self.rng);
            if action.is_empty() {
                break;
            }
            candidates.push(action);
        }
        if candidates.is_empty() {
            return Ok(PlayerAction::new());
        }
        let mut scores = vec![0.0f64; candidates.len()];
        let mut visits = vec![0u32; candidates.len()];
        let iterations = self.iterations.max(1);
        let mut performed = 0;
        for _ in 0..iterations {
            if self.time_budget_ms >= 0
                && started.elapsed() >= Duration::from_millis(self.time_budget_ms as u64)
            {
                break;
            }
            let index = performed as usize % candidates.len();
            let mut action = candidates[index].clone();
            let next = gs.clone_issue(&mut action);
            let score = self.simulate(next);
            scores[index] += score as f64;
            visits[index] += 1;
            performed += 1;
        }
        let best = scores
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| {
                let va = if visits[*ia] == 0 {
                    f64::NEG_INFINITY
                } else {
                    **a / visits[*ia] as f64
                };
                let vb = if visits[*ib] == 0 {
                    f64::NEG_INFINITY
                } else {
                    **b / visits[*ib] as f64
                };
                va.total_cmp(&vb)
            })
            .map(|(index, _)| index)
            .unwrap_or(0);
        Ok(candidates.swap_remove(best))
    }
}

// A small interior field set by `get_action_for`; kept out of the public API.
impl MonteCarlo {
    fn set_player_for_evaluation(&mut self, player: i32) {
        self.player_for_evaluation = player;
    }
}

impl AI for MonteCarlo {
    fn reset(&mut self) {
        self.rng = JavaRandom::new(0);
    }
    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.set_player_for_evaluation(player);
        self.get_action_for(player, gs)
    }
    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            time_budget_ms: self.time_budget_ms,
            iterations: self.iterations,
            lookahead: self.lookahead,
            max_actions: self.max_actions,
            evaluation: Arc::clone(&self.evaluation),
            rng: self.rng.clone(),
            player_for_evaluation: 0,
        })
    }
    fn name(&self) -> &'static str {
        "MonteCarlo"
    }
    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new(
                "TimeBudget",
                ParameterType::Int,
                ParameterValue::Int(self.time_budget_ms as i64),
            ),
            ParameterSpecification::new(
                "IterationsBudget",
                ParameterType::Int,
                ParameterValue::Int(self.iterations as i64),
            ),
            ParameterSpecification::new(
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(self.lookahead as i64),
            ),
        ]
    }
}

impl AIWithComputationBudget for MonteCarlo {
    fn time_budget(&self) -> i32 {
        self.time_budget_ms
    }
    fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget_ms = milliseconds;
    }
    fn iterations_budget(&self) -> i32 {
        self.iterations
    }
    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations = iterations;
    }
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(Self {
            time_budget_ms: self.time_budget_ms,
            iterations: self.iterations,
            lookahead: self.lookahead,
            max_actions: self.max_actions,
            evaluation: Arc::clone(&self.evaluation),
            rng: self.rng.clone(),
            player_for_evaluation: 0,
        })
    }
}
