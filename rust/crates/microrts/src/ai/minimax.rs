//! Real-time minimax (`ai.minimax`).

use std::sync::Arc;

use crate::ai::evaluation::{EvaluationFunction, SimpleSqrtEvaluationFunction, VICTORY};
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, AI};
use crate::error::Result;
use crate::state::GameState;
use crate::PlayerAction;

#[derive(Clone, Debug)]
pub struct MiniMaxResult {
    pub action: Option<PlayerAction>,
    pub evaluation: f32,
}

/// Java `RTMiniMax`: alternating max/min player alpha-beta with time-based
/// lookahead. `lookahead` is an absolute game time, as in Java.
pub struct RTMinimax {
    pub lookahead: i32,
    pub default_none_duration: i32,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub max_branching_so_far: u64,
    pub max_leaves_so_far: u64,
}

impl RTMinimax {
    pub fn new(lookahead: i32) -> Self {
        Self {
            lookahead,
            default_none_duration: 8,
            evaluation: Arc::new(SimpleSqrtEvaluationFunction::number3()),
            max_branching_so_far: 0,
            max_leaves_so_far: 0,
        }
    }

    pub fn with_evaluation(lookahead: i32, evaluation: Arc<dyn EvaluationFunction>) -> Self {
        Self {
            lookahead,
            default_none_duration: 8,
            evaluation,
            max_branching_so_far: 0,
            max_leaves_so_far: 0,
        }
    }

    fn search(
        &mut self,
        gs: &GameState,
        maxplayer: i32,
        minplayer: i32,
        alpha: f32,
        beta: f32,
        lookahead: i32,
    ) -> MiniMaxResult {
        if gs.get_time() >= lookahead || gs.winner() != -1 {
            return MiniMaxResult {
                action: None,
                evaluation: self.evaluation.evaluate(maxplayer, minplayer, gs),
            };
        }
        if gs.can_execute_any_action(maxplayer) {
            let actions = gs.get_player_actions(maxplayer);
            self.max_branching_so_far = self.max_branching_so_far.max(actions.len() as u64);
            let mut best: Option<MiniMaxResult> = None;
            let mut alpha = alpha;
            for action in actions {
                let mut action = action;
                let next = gs.clone_issue(&mut action);
                let mut result = self.search(&next, maxplayer, minplayer, alpha, beta, lookahead);
                result.action = Some(action);
                alpha = alpha.max(result.evaluation);
                if best
                    .as_ref()
                    .is_none_or(|current| result.evaluation > current.evaluation)
                {
                    best = Some(result);
                }
                if beta <= alpha {
                    return best.unwrap();
                }
            }
            return best.unwrap_or_else(|| MiniMaxResult {
                action: None,
                evaluation: self.evaluation.evaluate(maxplayer, minplayer, gs),
            });
        }
        if gs.can_execute_any_action(minplayer) {
            let actions = gs.get_player_actions(minplayer);
            self.max_branching_so_far = self.max_branching_so_far.max(actions.len() as u64);
            let mut best: Option<MiniMaxResult> = None;
            let mut beta = beta;
            for action in actions {
                let mut action = action;
                let next = gs.clone_issue(&mut action);
                let mut result = self.search(&next, maxplayer, minplayer, alpha, beta, lookahead);
                result.action = Some(action);
                beta = beta.min(result.evaluation);
                if best
                    .as_ref()
                    .is_none_or(|current| result.evaluation < current.evaluation)
                {
                    best = Some(result);
                }
                if beta <= alpha {
                    return best.unwrap();
                }
            }
            return best.unwrap_or_else(|| MiniMaxResult {
                action: None,
                evaluation: self.evaluation.evaluate(maxplayer, minplayer, gs),
            });
        }

        let mut next = gs.clone();
        while next.winner() == -1
            && !next.gameover()
            && !next.can_execute_any_action(maxplayer)
            && !next.can_execute_any_action(minplayer)
        {
            if next.cycle().is_err() {
                break;
            }
        }
        self.search(&next, maxplayer, minplayer, alpha, beta, lookahead)
    }
}

impl AI for RTMinimax {
    fn reset(&mut self) {}

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if !gs.can_execute_any_action(player) || gs.winner() != -1 {
            return Ok(PlayerAction::new());
        }
        let mut action = self
            .search(gs, player, 1 - player, -VICTORY, VICTORY, self.lookahead)
            .action
            .unwrap_or_default();
        action.fill_with_nones(gs, player, self.default_none_duration);
        Ok(action)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            lookahead: self.lookahead,
            default_none_duration: self.default_none_duration,
            evaluation: Arc::clone(&self.evaluation),
            max_branching_so_far: 0,
            max_leaves_so_far: 0,
        })
    }

    fn name(&self) -> &'static str {
        "RTMinimax"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new(
                "LookAhead",
                ParameterType::Int,
                ParameterValue::Int(self.lookahead as i64),
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::String,
                ParameterValue::String(self.evaluation.name().to_string()),
            ),
        ]
    }

    fn statistics_string(&self) -> Option<String> {
        Some(format!(
            "max branching: {}, max leaves: {}",
            self.max_branching_so_far, self.max_leaves_so_far
        ))
    }
}
