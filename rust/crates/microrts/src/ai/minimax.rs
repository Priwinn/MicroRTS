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

pub mod abcd;
pub mod java_evaluation;
pub mod rt_minimax;
pub mod worker_rush_playout;

pub use abcd::{ABCDNode, ABCD, IDABCD};
pub use rt_minimax::{
    IDRTMinimax, IDRTMinimaxRandomized, RTMiniMaxNode, RTMiniMaxRandomizedRootNode, RTMinimax,
    RTMinimaxRandomized,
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
