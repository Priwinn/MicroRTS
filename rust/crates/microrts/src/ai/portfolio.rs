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
        Self::default_portfolio_with_seed(utt, 0)
    }

    /// Java's `PortfolioAI(UnitTypeTable)` uses `new RandomBiasedAI()`; the
    /// harness seeds that instance, so expose the seed explicitly.
    pub fn default_portfolio_with_seed(utt: &UnitTypeTable, seed: i64) -> Self {
        Self {
            strategies: vec![
                Box::new(WorkerRush::new(utt.clone())),
                Box::new(LightRush::new(utt.clone())),
                Box::new(RangedRush::new(utt.clone())),
                Box::new(crate::ai::RandomBiasedAI::new(seed)),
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

/// Java's exact minimax selection. Cells that were never played have
/// `count == 0`, so Java divides 0/0 and keeps the first row/column via NaN
/// comparisons; using infinities would instead prefer an untested strategy
/// when the time budget expires mid-grid.
fn select_best_strategy(scores: &[Vec<f64>], counts: &[Vec<u32>]) -> usize {
    let n = scores.len();
    let mut best_max = None;
    let mut best_max_score = 0.0f64;
    for i in 0..n {
        let mut best_min = None;
        let mut best_min_score = 0.0f64;
        for j in 0..n {
            let score = scores[i][j] / counts[i][j] as f64;
            if best_min.is_none() || score < best_min_score {
                best_min = Some(j);
                best_min_score = score;
            }
        }
        if best_max.is_none() || best_min_score > best_max_score {
            best_max = Some(i);
            best_max_score = best_min_score;
        }
    }
    best_max.unwrap_or(0)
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
        let chosen = select_best_strategy(&scores, &counts);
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

#[cfg(test)]
mod tests {
    use super::select_best_strategy;

    #[test]
    fn unplayed_rows_do_not_beat_a_measured_strategy() {
        // Java's 0/0 produces NaN, so row 1 loses every comparison and the
        // measured row 0 remains selected.
        let scores = vec![vec![0.5, 0.5], vec![0.0, 0.0]];
        let counts = vec![vec![1, 1], vec![0, 0]];
        assert_eq!(select_best_strategy(&scores, &counts), 0);
    }

    #[test]
    fn all_unplayed_rows_select_the_first_strategy() {
        let scores = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
        let counts = vec![vec![0, 0], vec![0, 0]];
        assert_eq!(select_best_strategy(&scores, &counts), 0);
    }
}
