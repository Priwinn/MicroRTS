//! Portfolio AI (`ai.portfolio`).

pub mod portfoliogreedysearch;

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::ai::abstraction::{LightRush, RangedRush, WorkerRush};
use crate::ai::evaluation::{EvaluationFunction, SimpleSqrtEvaluationFunction};
use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, AI,
};
use crate::error::Result;
use crate::state::GameState;
use crate::units::UnitTypeTable;
use crate::PlayerAction;

pub struct PortfolioAI {
    pub strategies: Vec<Box<dyn AI>>,
    pub deterministic: Vec<bool>,
    pub lookahead: i32,
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub evaluation: Arc<dyn EvaluationFunction>,
}

impl PortfolioAI {
    pub fn default_portfolio(utt: &UnitTypeTable) -> Self {
        Self {
            strategies: vec![
                Box::new(WorkerRush::new(utt.clone())),
                Box::new(LightRush::new(utt.clone())),
                Box::new(RangedRush::new(utt.clone())),
                Box::new(crate::ai::RandomBiasedAI::new(0)),
            ],
            deterministic: vec![true, true, true, false],
            lookahead: 100,
            time_budget_ms: 100,
            iterations: -1,
            evaluation: Arc::new(SimpleSqrtEvaluationFunction::number3()),
        }
    }

    pub fn new(
        strategies: Vec<Box<dyn AI>>,
        deterministic: Vec<bool>,
        lookahead: i32,
        time_budget_ms: i32,
        iterations: i32,
        evaluation: Arc<dyn EvaluationFunction>,
    ) -> Self {
        Self {
            strategies,
            deterministic,
            lookahead,
            time_budget_ms,
            iterations,
            evaluation,
        }
    }

    fn playout(&self, index1: usize, index2: usize, player: i32, gs: &GameState) -> f32 {
        let mut ai1 = self.strategies[index1].clone_box();
        let mut ai2 = self.strategies[index2].clone_box();
        ai1.reset();
        ai2.reset();
        let mut state = gs.clone();
        let target = state.get_time() + self.lookahead;
        while state.get_time() < target && state.winner() == -1 && !state.gameover() {
            if state.is_complete() {
                if state.cycle().is_err() {
                    break;
                }
            } else {
                let mut issued = false;
                for (slot, ai) in [(player, ai1.as_mut()), (1 - player, ai2.as_mut())] {
                    if state.can_execute_any_action(slot) {
                        if let Ok(mut action) = ai.get_action(slot, &state) {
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
        self.evaluation.evaluate(player, 1 - player, &state)
    }
}

impl AI for PortfolioAI {
    fn reset(&mut self) {
        for strategy in &mut self.strategies {
            strategy.reset();
        }
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if !gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }
        let n = self.strategies.len();
        let mut scores = vec![vec![0.0f64; n]; n];
        let mut counts = vec![vec![0u32; n]; n];
        let started = Instant::now();
        let mut performed = 0i32;
        loop {
            if self.time_budget_ms >= 0
                && started.elapsed() >= Duration::from_millis(self.time_budget_ms as u64)
            {
                break;
            }
            if self.iterations > 0 && performed >= self.iterations {
                break;
            }
            let mut any = false;
            for i in 0..n {
                for j in 0..n {
                    if counts[i][j] == 0
                        || !self.deterministic.get(i).copied().unwrap_or(false)
                        || !self.deterministic.get(j).copied().unwrap_or(false)
                    {
                        any = true;
                        scores[i][j] += self.playout(i, j, player, gs) as f64;
                        counts[i][j] += 1;
                        performed += 1;
                        if self.time_budget_ms >= 0
                            && started.elapsed()
                                >= Duration::from_millis(self.time_budget_ms as u64)
                        {
                            break;
                        }
                    }
                }
            }
            if !any {
                break;
            }
        }
        let mut best_max = None;
        let mut best_max_score = f64::NEG_INFINITY;
        for i in 0..n {
            let mut best_min = f64::INFINITY;
            for j in 0..n {
                if counts[i][j] == 0 {
                    continue;
                }
                best_min = best_min.min(scores[i][j] / counts[i][j] as f64);
            }
            if best_max.is_none() || best_min > best_max_score {
                best_max = Some(i);
                best_max_score = best_min;
            }
        }
        let chosen = best_max.unwrap_or(0);
        let mut ai = self.strategies[chosen].clone_box();
        ai.reset();
        ai.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            strategies: self
                .strategies
                .iter()
                .map(|strategy| strategy.clone_box())
                .collect(),
            deterministic: self.deterministic.clone(),
            lookahead: self.lookahead,
            time_budget_ms: self.time_budget_ms,
            iterations: self.iterations,
            evaluation: Arc::clone(&self.evaluation),
        })
    }

    fn name(&self) -> &'static str {
        "PortfolioAI"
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

impl AIWithComputationBudget for PortfolioAI {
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
            strategies: self
                .strategies
                .iter()
                .map(|strategy| strategy.clone_box())
                .collect(),
            deterministic: self.deterministic.clone(),
            lookahead: self.lookahead,
            time_budget_ms: self.time_budget_ms,
            iterations: self.iterations,
            evaluation: Arc::clone(&self.evaluation),
        })
    }
}
