//! Monte Carlo tree search (`ai.mcts`).

#![allow(non_camel_case_types)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::action::{PlayerAction, PlayerActionGenerator};
use crate::ai::evaluation::{EvaluationFunction, SimpleSqrtEvaluationFunction};
use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, AI,
};
use crate::error::Result;
use crate::rng::JavaRandom;
use crate::state::GameState;

struct Node {
    state: GameState,
    player: i32,
    parent: Option<usize>,
    children: Vec<usize>,
    untried: Vec<PlayerAction>,
    incoming_action: Option<PlayerAction>,
    visits: u32,
    value: f32,
}

impl Node {
    fn new(state: GameState, player: i32, parent: Option<usize>) -> Self {
        let mut untried = state.get_player_actions(player);
        // Avoid pathological root branching on large maps.
        if untried.len() > 2048 {
            untried.truncate(2048);
        }
        Self {
            state,
            player,
            parent,
            children: Vec::new(),
            untried,
            incoming_action: None,
            visits: 0,
            value: 0.0,
        }
    }

    fn terminal(&self) -> bool {
        self.state.winner() != -1 || self.state.gameover()
    }
}

/// UCT-style MCTS. The implementation uses the Rust `PlayerActionGenerator`
/// random action stream for playouts, so a seed makes it reproducible.
pub struct UCT {
    pub iterations: i32,
    pub playout_depth: i32,
    pub time_budget_ms: i32,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub rng: JavaRandom,
    pub last_iterations: u32,
}

impl UCT {
    pub fn new(iterations: i32, playout_depth: i32) -> Self {
        Self {
            iterations,
            playout_depth,
            time_budget_ms: -1,
            evaluation: Arc::new(SimpleSqrtEvaluationFunction::number3()),
            rng: JavaRandom::new(0),
            last_iterations: 0,
        }
    }

    pub fn with_evaluation(
        iterations: i32,
        playout_depth: i32,
        evaluation: Arc<dyn EvaluationFunction>,
    ) -> Self {
        Self {
            iterations,
            playout_depth,
            time_budget_ms: -1,
            evaluation,
            rng: JavaRandom::new(0),
            last_iterations: 0,
        }
    }

    fn ucb(&self, nodes: &[Node], node_index: usize, child_index: usize) -> f32 {
        let parent = &nodes[node_index];
        let child = &nodes[child_index];
        if child.visits == 0 {
            return f32::INFINITY;
        }
        let mean = child.value / child.visits as f32;
        let exploitation = if parent.player == 0 { mean } else { -mean };
        let exploration = (2.0 * (parent.visits.max(1) as f32).ln() / child.visits as f32).sqrt();
        exploitation + exploration
    }

    fn select(&self, nodes: &[Node], mut index: usize) -> usize {
        loop {
            let node = &nodes[index];
            if node.terminal() || !node.untried.is_empty() || node.children.is_empty() {
                return index;
            }
            let best = node
                .children
                .iter()
                .copied()
                .max_by(|a, b| {
                    self.ucb(nodes, index, *a)
                        .total_cmp(&self.ucb(nodes, index, *b))
                })
                .unwrap();
            index = best;
        }
    }

    fn expand(&mut self, nodes: &mut Vec<Node>, index: usize) -> usize {
        let player = nodes[index].player;
        let action = {
            let node = &mut nodes[index];
            if node.untried.is_empty() {
                return index;
            }
            let choice = self.rng.next_int(node.untried.len() as i32) as usize;
            node.untried.swap_remove(choice)
        };
        let mut action = action;
        let next_state = nodes[index].state.clone_issue(&mut action);
        let next_player = 1 - player;
        let mut child = Node::new(next_state, next_player, Some(index));
        child.incoming_action = Some(action);
        let child_index = nodes.len();
        nodes.push(child);
        nodes[index].children.push(child_index);
        child_index
    }

    fn random_action(&mut self, state: &GameState, player: i32) -> PlayerAction {
        match PlayerActionGenerator::new(state, player, 10) {
            Ok(generator) => generator.get_random_with(&mut self.rng),
            Err(_) => PlayerAction::new(),
        }
    }

    fn playout(&mut self, mut state: GameState, maxplayer: i32) -> f32 {
        let mut depth = 0;
        while depth < self.playout_depth && state.winner() == -1 && !state.gameover() {
            if state.is_complete() {
                if state.cycle().is_err() {
                    break;
                }
            } else {
                let mut issued = false;
                for player in [0, 1] {
                    if state.can_execute_any_action(player) {
                        let action = self.random_action(&state, player);
                        if !action.is_empty() {
                            let _ = state.issue(&mut action.clone());
                            issued = true;
                        }
                    }
                }
                if !issued && state.cycle().is_err() {
                    break;
                }
            }
            depth += 1;
        }
        self.evaluation.evaluate(maxplayer, 1 - maxplayer, &state)
    }

    fn run(&mut self, root_state: GameState, maxplayer: i32) -> Option<PlayerAction> {
        let mut nodes = vec![Node::new(root_state, maxplayer, None)];
        let started = Instant::now();
        let iterations = self.iterations.max(1);
        let mut performed = 0u32;
        for _ in 0..iterations {
            if self.time_budget_ms >= 0
                && started.elapsed() >= Duration::from_millis(self.time_budget_ms as u64)
            {
                break;
            }
            let selected = self.select(&nodes, 0);
            let expanded = if nodes[selected].untried.is_empty() {
                selected
            } else {
                self.expand(&mut nodes, selected)
            };
            let value = if nodes[expanded].terminal() {
                self.evaluation
                    .evaluate(maxplayer, 1 - maxplayer, &nodes[expanded].state)
            } else {
                let state = nodes[expanded].state.clone();
                self.playout(state, maxplayer)
            };
            let mut current = Some(expanded);
            while let Some(index) = current {
                nodes[index].visits += 1;
                nodes[index].value += value;
                current = nodes[index].parent;
            }
            performed += 1;
        }
        self.last_iterations = performed;
        let root = &nodes[0];
        root.children
            .iter()
            .copied()
            .max_by_key(|child| nodes[*child].visits)
            .and_then(|child| nodes[child].incoming_action.clone())
            .or_else(|| {
                // Fallback: greedy action scan using immediate evaluation.
                let mut best: Option<(PlayerAction, f32)> = None;
                for action in nodes[0].state.get_player_actions(maxplayer) {
                    let mut action = action;
                    let next = nodes[0].state.clone_issue(&mut action);
                    let score = self.evaluation.evaluate(maxplayer, 1 - maxplayer, &next);
                    if best
                        .as_ref()
                        .is_none_or(|(_, best_score)| score > *best_score)
                    {
                        best = Some((action, score));
                    }
                }
                best.map(|(action, _)| action)
            })
    }
}

impl AI for UCT {
    fn reset(&mut self) {
        self.rng = JavaRandom::new(0);
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if !gs.can_execute_any_action(player) || gs.winner() != -1 {
            return Ok(PlayerAction::new());
        }
        let action = self.run(gs.clone(), player).unwrap_or_default();
        let mut action = action;
        action.fill_with_nones(gs, player, 10);
        Ok(action)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            iterations: self.iterations,
            playout_depth: self.playout_depth,
            time_budget_ms: self.time_budget_ms,
            evaluation: Arc::clone(&self.evaluation),
            rng: self.rng.clone(),
            last_iterations: 0,
        })
    }

    fn name(&self) -> &'static str {
        "UCT"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new(
                "Iterations",
                ParameterType::Int,
                ParameterValue::Int(self.iterations as i64),
            ),
            ParameterSpecification::new(
                "PlayoutDepth",
                ParameterType::Int,
                ParameterValue::Int(self.playout_depth as i64),
            ),
        ]
    }

    fn statistics_string(&self) -> Option<String> {
        Some(format!("iterations: {}", self.last_iterations))
    }
}

impl AIWithComputationBudget for UCT {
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
            iterations: self.iterations,
            playout_depth: self.playout_depth,
            time_budget_ms: self.time_budget_ms,
            evaluation: Arc::clone(&self.evaluation),
            rng: self.rng.clone(),
            last_iterations: 0,
        })
    }
}

/// `NaiveMCTS` uses the same UCT core with a shallow playout.
pub struct NaiveMCTS {
    inner: UCT,
}

impl NaiveMCTS {
    pub fn new(iterations: i32) -> Self {
        Self {
            inner: UCT::new(iterations, 20),
        }
    }
}

impl AI for NaiveMCTS {
    fn reset(&mut self) {
        self.inner.reset();
    }
    fn reset_with_utt(&mut self, utt: &crate::units::UnitTypeTable) {
        self.inner.reset_with_utt(utt);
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
        "NaiveMCTS"
    }
    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }
}

macro_rules! uct_variant {
    ($name:ident, $label:literal) => {
        pub struct $name {
            inner: UCT,
        }

        impl $name {
            pub fn new(iterations: i32) -> Self {
                Self {
                    inner: UCT::new(iterations, 20),
                }
            }
        }

        impl AI for $name {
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
                $label
            }
            fn statistics_string(&self) -> Option<String> {
                self.inner.statistics_string()
            }
        }

        impl AIWithComputationBudget for $name {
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
    };
}

uct_variant!(TwoPhaseNaiveMCTS, "TwoPhaseNaiveMCTS");
uct_variant!(InformedNaiveMCTS, "InformedNaiveMCTS");
uct_variant!(BS1_NaiveMCTS, "BS1_NaiveMCTS");
uct_variant!(BS2_NaiveMCTS, "BS2_NaiveMCTS");
uct_variant!(BS3_NaiveMCTS, "BS3_NaiveMCTS");
uct_variant!(MLPSMCTS, "MLPSMCTS");
uct_variant!(DownsamplingUCT, "DownsamplingUCT");
uct_variant!(UCTUnitActions, "UCTUnitActions");
uct_variant!(UCTFirstPlayUrgency, "UCTFirstPlayUrgency");

impl AIWithComputationBudget for NaiveMCTS {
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
