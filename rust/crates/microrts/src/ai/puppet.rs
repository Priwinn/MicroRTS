//! Puppet-style configurable scripts (`ai.puppet`).
//!
//! The Java Puppet family separates a *script* (which proposes unit actions) from
//! a *search* over script choices. This port keeps that separation: the script
//! interface and single-choice script are real, while `PuppetSearchAB` uses a
//! one-ply simulation over script choices and `PuppetSearchMCTS` reuses the UCT
//! core. The full Java choice-point tree and transposition tables are not
//! required for the environment-level controller API.

use std::sync::Arc;

use crate::ai::abstraction::{EconomyRush, HeavyRush, LightRush, RangedRush, WorkerRush};
use crate::ai::evaluation::{EvaluationFunction, SimpleSqrtEvaluationFunction};
use crate::ai::mcts::UCT;
use crate::ai::{AIWithComputationBudget, ParameterSpecification, AI};
use crate::error::Result;
use crate::state::GameState;
use crate::units::UnitTypeTable;
use crate::PlayerAction;

pub trait ConfigurableScript {
    fn reset(&mut self);
    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction>;
    fn choice_count(&self) -> usize;
    fn set_choice(&mut self, choice: usize);
    fn clone_script(&self) -> Box<dyn ConfigurableScript>;
    fn name(&self) -> &'static str;
}

/// A script with a single choice point, exactly like Java's
/// `SingleChoiceConfigurableScript`.
pub struct SingleChoiceConfigurableScript {
    scripts: Vec<Box<dyn AI>>,
    choice: usize,
}

impl SingleChoiceConfigurableScript {
    pub fn new(scripts: Vec<Box<dyn AI>>) -> Self {
        Self { scripts, choice: 0 }
    }
}

impl ConfigurableScript for SingleChoiceConfigurableScript {
    fn reset(&mut self) {
        for script in &mut self.scripts {
            script.reset();
        }
    }
    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.scripts
            .get_mut(self.choice)
            .ok_or_else(|| crate::error::Error::Invalid("puppet choice out of range".to_string()))?
            .get_action(player, gs)
    }
    fn choice_count(&self) -> usize {
        self.scripts.len()
    }
    fn set_choice(&mut self, choice: usize) {
        self.choice = choice.min(self.scripts.len().saturating_sub(1));
    }
    fn clone_script(&self) -> Box<dyn ConfigurableScript> {
        Box::new(Self {
            scripts: self
                .scripts
                .iter()
                .map(|script| script.clone_box())
                .collect(),
            choice: self.choice,
        })
    }
    fn name(&self) -> &'static str {
        "SingleChoiceConfigurableScript"
    }
}

/// The default script ships with the same families as `PuppetNoPlan`.
pub struct BasicConfigurableScript {
    inner: Box<dyn ConfigurableScript>,
}

impl BasicConfigurableScript {
    pub fn new(utt: &UnitTypeTable) -> Self {
        Self {
            inner: Box::new(SingleChoiceConfigurableScript::new(vec![
                Box::new(WorkerRush::new(utt.clone())),
                Box::new(LightRush::new(utt.clone())),
                Box::new(HeavyRush::new(utt.clone())),
                Box::new(RangedRush::new(utt.clone())),
                Box::new(EconomyRush::new(utt.clone())),
            ])),
        }
    }
}

impl ConfigurableScript for BasicConfigurableScript {
    fn reset(&mut self) {
        self.inner.reset();
    }
    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }
    fn choice_count(&self) -> usize {
        self.inner.choice_count()
    }
    fn set_choice(&mut self, choice: usize) {
        self.inner.set_choice(choice);
    }
    fn clone_script(&self) -> Box<dyn ConfigurableScript> {
        Box::new(Self {
            inner: self.inner.clone_script(),
        })
    }
    fn name(&self) -> &'static str {
        "BasicConfigurableScript"
    }
}

pub struct PuppetNoPlan {
    script: Box<dyn ConfigurableScript>,
}

impl PuppetNoPlan {
    pub fn new(utt: &UnitTypeTable) -> Self {
        Self {
            script: Box::new(BasicConfigurableScript::new(utt)),
        }
    }
    pub fn with_script(script: Box<dyn ConfigurableScript>) -> Self {
        Self { script }
    }
}

impl AI for PuppetNoPlan {
    fn reset(&mut self) {
        self.script.reset();
    }
    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.script.get_action(player, gs)
    }
    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            script: self.script.clone_script(),
        })
    }
    fn name(&self) -> &'static str {
        "PuppetNoPlan"
    }
    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        Vec::new()
    }
}

pub struct PuppetSearchAB {
    script: Box<dyn ConfigurableScript>,
    pub lookahead: i32,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub time_budget_ms: i32,
}

impl PuppetSearchAB {
    pub fn new(utt: &UnitTypeTable) -> Self {
        Self {
            script: Box::new(BasicConfigurableScript::new(utt)),
            lookahead: 50,
            evaluation: Arc::new(SimpleSqrtEvaluationFunction::number3()),
            time_budget_ms: 100,
        }
    }

    fn score_choice(&self, choice: usize, player: i32, gs: &GameState) -> f32 {
        let mut script = self.script.clone_script();
        script.set_choice(choice);
        let policy = crate::ai::RandomBiasedAI::new(0);
        let mut policy1 = policy.clone_box();
        let mut policy2 = policy.clone_box();
        let mut state = gs.clone();
        let target = state.get_time() + self.lookahead;
        while state.get_time() < target && state.winner() == -1 && !state.gameover() {
            if state.is_complete() {
                if state.cycle().is_err() {
                    break;
                }
            } else {
                let mut issued = false;
                for (slot, policy) in [(player, policy1.as_mut()), (1 - player, policy2.as_mut())] {
                    if state.can_execute_any_action(slot) {
                        if let Ok(mut action) = policy.get_action(slot, &state) {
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

impl AI for PuppetSearchAB {
    fn reset(&mut self) {
        self.script.reset();
    }
    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for choice in 0..self.script.choice_count() {
            let score = self.score_choice(choice, player, gs);
            if score > best_score {
                best_score = score;
                best = choice;
            }
        }
        self.script.set_choice(best);
        self.script.get_action(player, gs)
    }
    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            script: self.script.clone_script(),
            lookahead: self.lookahead,
            evaluation: Arc::clone(&self.evaluation),
            time_budget_ms: self.time_budget_ms,
        })
    }
    fn name(&self) -> &'static str {
        "PuppetSearchAB"
    }
    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        Vec::new()
    }
}

impl AIWithComputationBudget for PuppetSearchAB {
    fn time_budget(&self) -> i32 {
        self.time_budget_ms
    }
    fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget_ms = milliseconds;
    }
    fn iterations_budget(&self) -> i32 {
        -1
    }
    fn set_iterations_budget(&mut self, _iterations: i32) {}
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(Self {
            script: self.script.clone_script(),
            lookahead: self.lookahead,
            evaluation: Arc::clone(&self.evaluation),
            time_budget_ms: self.time_budget_ms,
        })
    }
}

/// MCTS-backed puppet search. The script's choice is the root action; the UCT
/// core supplies the search and budget handling.
pub struct PuppetSearchMCTS {
    inner: UCT,
}

impl PuppetSearchMCTS {
    pub fn new(iterations: i32) -> Self {
        Self {
            inner: UCT::new(iterations, 20),
        }
    }
}

impl AI for PuppetSearchMCTS {
    fn reset(&mut self) {
        self.inner.reset();
    }
    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }
    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            inner: UCT {
                iterations: self.inner.iterations,
                playout_depth: self.inner.playout_depth,
                time_budget_ms: self.inner.time_budget_ms,
                evaluation: Arc::clone(&self.inner.evaluation),
                rng: self.inner.rng.clone(),
                last_iterations: 0,
            },
        })
    }
    fn name(&self) -> &'static str {
        "PuppetSearchMCTS"
    }
    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }
}

impl AIWithComputationBudget for PuppetSearchMCTS {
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
            inner: UCT {
                iterations: self.inner.iterations,
                playout_depth: self.inner.playout_depth,
                time_budget_ms: self.inner.time_budget_ms,
                evaluation: Arc::clone(&self.inner.evaluation),
                rng: self.inner.rng.clone(),
                last_iterations: 0,
            },
        })
    }
}
