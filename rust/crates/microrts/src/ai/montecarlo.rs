//! Flat Monte Carlo action sampling (`ai.montecarlo`).

pub mod lsi;

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::action::PlayerActionGenerator;
use crate::ai::evaluation::{EvaluationFunction, SimpleSqrtEvaluationFunction};
use crate::ai::mcts::{discount, simulate};
use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, RandomBiasedAI,
    AI,
};
use crate::error::Result;
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::PlayerAction;

pub struct MonteCarlo {
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub lookahead: i32,
    /// Java's `MAXACTIONS`. A non-positive value keeps every generated action;
    /// a positive value caps both the random-sampling and enumeration paths
    /// exactly like `ai.montecarlo.MonteCarlo`.
    pub max_actions: i64,
    pub evaluation: Arc<dyn EvaluationFunction>,
    /// Java's instance `Random r`, used to reduce an over-long action list and
    /// as the fallback when no simulation runs.
    pub rng: JavaRandom,
    /// Java keeps one `randomAI` playout policy for the whole game; reuse it so
    /// its RNG stream advances across turns like the reference.
    playout_policy: Box<dyn AI>,
    player_for_evaluation: i32,
}

impl MonteCarlo {
    /// Rust convenience constructor: an iteration-budgeted Monte Carlo with a
    /// bounded random sample of actions. Java's no-argument defaults are
    /// available through [`MonteCarlo::java_default_with_seed`].
    pub fn new(iterations: i32, lookahead: i32) -> Self {
        Self::with_parameters(-1, iterations, lookahead, 100, 0)
    }

    /// Equivalent to Java's
    /// `MonteCarlo(int available_time, int playouts_per_cycle, int lookahead,
    /// long maxactions, AI policy, EvaluationFunction ef)` with a
    /// `RandomBiasedAI` playout policy.
    pub fn with_parameters(
        time_budget_ms: i32,
        iterations: i32,
        lookahead: i32,
        max_actions: i64,
        seed: i64,
    ) -> Self {
        Self {
            time_budget_ms,
            iterations,
            lookahead,
            max_actions,
            evaluation: Arc::new(SimpleSqrtEvaluationFunction::number3()),
            rng: JavaRandom::new(seed),
            playout_policy: Box::new(RandomBiasedAI::new(seed)),
            player_for_evaluation: 0,
        }
    }

    /// Java's `MonteCarlo(UnitTypeTable)` defaults: 100 ms per frame, no
    /// iteration limit, lookahead 100 and unlimited action enumeration.
    pub fn java_default_with_seed(seed: i64) -> Self {
        Self::with_parameters(100, -1, 100, -1, seed)
    }

    fn generate_candidates(
        &mut self,
        generator: &mut PlayerActionGenerator,
        deadline: Option<Instant>,
    ) -> Vec<PlayerAction> {
        let mut candidates = Vec::new();
        if self.max_actions > 0 && generator.get_size() > 2 * self.max_actions {
            // Java's random-sampling path: it calls `getRandom()` (which uses a
            // local `new Random()`); we use the instance stream so the run is
            // reproducible.
            for _ in 0..self.max_actions {
                candidates.push(generator.get_random_with(&mut self.rng));
            }
            return candidates;
        }

        let limit = if self.max_actions > 0 {
            (2 * self.max_actions) as usize
        } else {
            usize::MAX
        };
        while candidates.len() < limit {
            match generator.get_next_action(deadline) {
                Some(action) => candidates.push(action),
                None => break,
            }
        }
        if self.max_actions > 0 {
            while candidates.len() > self.max_actions as usize {
                let index = self.rng.next_int(candidates.len() as i32) as usize;
                candidates.remove(index);
            }
        }
        candidates
    }

    fn simulate(&mut self, mut state: GameState) -> f64 {
        let start_time = state.get_time();
        let target = start_time + self.lookahead;
        simulate(&mut state, target, self.playout_policy.as_mut());
        let delta_time = state.get_time() - start_time;
        let score = self.evaluation.evaluate(
            self.player_for_evaluation,
            1 - self.player_for_evaluation,
            &state,
        );
        discount(score as f64, delta_time)
    }

    pub fn get_action_for(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.player_for_evaluation = player;
        if !gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }
        let mut generator = PlayerActionGenerator::new(gs, player, 10)
            .map_err(|e| crate::error::Error::Invalid(e.to_string()))?;
        // Java's `startNewComputation` shuffles each unit's choices with the
        // static `PlayerActionGenerator.r` before generating candidates.
        generator.randomize_order();
        let started = Instant::now();
        let deadline = (self.time_budget_ms > 0)
            .then(|| started + Duration::from_millis(self.time_budget_ms as u64));
        let candidates = self.generate_candidates(&mut generator, deadline);
        if candidates.is_empty() {
            return Ok(PlayerAction::new());
        }

        let mut scores = vec![0.0f64; candidates.len()];
        let mut visits = vec![0u32; candidates.len()];
        // Java treats non-positive time and iteration budgets as disabled. If
        // both are disabled it would spin forever; return the first candidate
        // instead of hanging.
        let time_enabled = self.time_budget_ms > 0;
        let iteration_enabled = self.iterations > 0;
        let mut performed = 0usize;
        if time_enabled || iteration_enabled {
            loop {
                if time_enabled
                    && started.elapsed() >= Duration::from_millis(self.time_budget_ms as u64)
                {
                    break;
                }
                if iteration_enabled && performed >= self.iterations as usize {
                    break;
                }
                let index = performed % candidates.len();
                let mut action = candidates[index].clone();
                let next = gs.clone_issue(&mut action);
                scores[index] += self.simulate(next);
                visits[index] += 1;
                performed += 1;
            }
        }

        // Java picks the first action on ties, and when no simulation ran all
        // averages are NaN, which also leaves the first entry selected.
        let mut best = 0usize;
        for index in 1..candidates.len() {
            let average = scores[index] / visits[index].max(1) as f64;
            let best_average = scores[best] / visits[best].max(1) as f64;
            let better = if visits[index] == 0 || visits[best] == 0 {
                false
            } else {
                average > best_average
            };
            if better {
                best = index;
            }
        }
        Ok(candidates[best].clone())
    }
}

impl AI for MonteCarlo {
    fn reset(&mut self) {
        // Java's reset clears search state only; the playout policy and its RNG
        // are deliberately untouched.
        self.player_for_evaluation = 0;
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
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
            playout_policy: self.playout_policy.clone_box(),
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
            ParameterSpecification::new(
                "MaxActions",
                ParameterType::Int,
                ParameterValue::Int(self.max_actions),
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
            playout_policy: self.playout_policy.clone_box(),
            player_for_evaluation: 0,
        })
    }
}
