//! Real-time minimax (`ai.minimax`).
//!
//! Faithful ports of the four Java controllers:
//!
//! - `RTMinimax`: recursive alpha-beta bounded by a game-time horizon.
//! - `IDRTMinimax`: iterative-deepening alpha-beta with an explicit stack.
//! - `ABCD`: alpha-beta considering durations with a WorkerRush playout.
//! - `IDABCD`: iterative-deepening ABCD with randomly ordered generators.
//!
//! Java's `IDRTMinimaxRandomized` is also ported, reproducing its checked-in
//! behavior: `IDRTMinimax.computeDuringOneGameFrame` always calls the
//! non-randomized search method, so the randomized variant silently behaves
//! exactly like its parent. The randomized stack search is exposed for
//! completeness and tests, but is never invoked by `getAction`.
//!
//! # Corrected variants
//!
//! [`ABCDFixed`] and [`IDABCDFixed`] fix the simultaneous-node player
//! bookkeeping: Java advances `nextPlayerInSimultaneousNode` only when both
//! players can execute, so a due player that moves alone can move again at the
//! next simultaneous node. [`IDRTMinimaxRandomizedFixed`] actually runs the
//! randomized-root search during normal play instead of inheriting the
//! non-randomized `computeDuringOneGameFrame`, and labels the result with the
//! root action (the port previously kept a child action).
//!
//! All other Java quirks (leaf playout policy, alpha/beta update order,
//! `IDRTMinimax`'s consecutive-frame statistic and the IDABCD NaN averages
//! after reset) are preserved. Corrected controllers must not be added to the
//! Java-exact equivalence matrix.

pub mod abcd;
pub mod java_evaluation;
pub mod rt_minimax;
pub mod worker_rush_playout;

pub use abcd::{ABCDFixed, ABCDNode, IDABCDFixed, ABCD, IDABCD};
pub use rt_minimax::{
    IDRTMinimax, IDRTMinimaxRandomized, IDRTMinimaxRandomizedFixed, RTMiniMaxNode,
    RTMiniMaxRandomizedRootNode, RTMinimax, RTMinimaxRandomized,
};

use crate::state::GameState;
use crate::PlayerAction;

/// `ai.minimax.MiniMaxResult`: the action, its evaluation, and the leaf state
/// where the evaluation was computed.
#[derive(Clone, Debug)]
pub struct MiniMaxResult {
    pub action: Option<PlayerAction>,
    pub evaluation: f32,
    pub gs: Option<GameState>,
}

impl MiniMaxResult {
    pub fn new(action: Option<PlayerAction>, evaluation: f32, gs: Option<GameState>) -> Self {
        Self {
            action,
            evaluation,
            gs,
        }
    }
}
