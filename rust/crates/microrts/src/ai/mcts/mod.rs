//! Monte Carlo tree search (`ai.mcts`).
//!
//! This is a family port of the Java classes:
//!
//! * `ai.mcts.MCTSNode`               -> [`MCTSNode`]
//! * `ai.mcts.uct.*`                  -> [`uct`]
//! * `ai.mcts.naivemcts.*`            -> [`naivemcts`]
//! * `ai.mcts.informedmcts.*`         -> [`informedmcts`]
//! * `ai.mcts.believestatemcts.*`     -> [`believestatemcts`]
//! * `ai.mcts.mlps.*`                 -> [`mlps`]
//!
//! The Java node classes hold `GameState` objects and link children by object
//! reference. Rust uses an arena (`Vec<Node>`) per search, with `parent` and
//! `children` stored as indices. All search decisions, budgets, statistics and
//! quirks are otherwise preserved.
//!
//! Randomness: Java uses several unseedable `new Random()` instances (one
//! `MCTSNode.r` shared by all node classes and one `Random` per AI object).
//! The Rust port gives every AI an explicit [`JavaRandom`] seed and passes it
//! into node operations, so seeded runs are reproducible. Exact action-stream
//! parity with Java is therefore not expected.
//!
//! # Java quirks preserved
//!
//! * Nodes silently call `cycle()` until at least one player can act.
//! * `UCT`'s iteration budget allows `budget + 1` playouts
//!   (`nPlayouts > ITERATIONS_BUDGET`), while the other variants use
//!   `count >= ITERATIONS_BUDGET`.
//! * `UCTNode`/`DownsamplingUCTNode` mix the exploration constant differently
//!   from `UCTNodeFirstPlayUrgency` (see the individual modules).
//! * `UCTUnitActionsNode` uses `sqrt(log(parent/child))` instead of
//!   `sqrt(log(parent)/child)`.
//! * `NaiveMCTSNode` joint actions are keyed by an arbitrary-precision code;
//!   [`BigUint`] provides the same exact key.
//! * `MLPSNode` uses Java `long` (wrapping) action codes and a deliberately
//!   capped 10-attempt sampling loop.
//! * The belief-state AIs keep the Java class bugs (e.g. `BS1.reset` only
//!   clears the pre-game state, and `BS1`'s tie branch is unreachable).
//!
//! # Corrected variants
//!
//! The `*Fixed` controllers keep the same algorithms but repair the bugs
//! catalogued above. They are separate types (or newtypes) so the faithful
//! controllers remain byte-compatible with Java action streams:
//!
//! * [`UCTFixed`] runs exactly `ITERATIONS_BUDGET` playouts (including the
//!   zero/one-playout boundary), and never compares NaN scores.
//! * [`UCTUnitActionsFixed`] uses the standard UCT exploration term
//!   `sqrt(log(parent_visits) / child_visits)`.
//! * [`BS1_NaiveMCTSFixed`], [`BS2_NaiveMCTSFixed`] and
//!   [`BS3_NaiveMCTSFixed`] clear the full search/belief state on reset,
//!   collect equal-visit ties and return the selected action index (not an
//!   index into the tie list). BS3 also honours failed fog relocations and
//!   skips unplaceable inferred units instead of aborting the search.
//! * [`MLPSMCTSFixed`] only selects complete samples; if the ten-attempt
//!   sampling loop omits a unit it deterministically completes the joint
//!   action, so legal unit actions are not silently dropped.
//!
//! All corrected variants expose the unsuffixed short registry name
//! (`<Name>`) and the scoped `ai.fixed.mcts.<Name>Fixed` alias; their faithful
//! counterparts are `<Name>Java`. They are intentionally not part of the
//! Java-exact standard equivalence matrix.

// Java constructors naturally take many configuration arguments (time,
// iterations, lookahead, depth, epsilons, policy, evaluation, seed), and the
// Java class names intentionally repeat the package name.
#![allow(clippy::too_many_arguments, clippy::module_inception)]

use std::sync::Arc;

use crate::action::ResourceUsage;
use crate::ai::evaluation::{EvaluationFunction, SimpleSqrtEvaluationFunction};
use crate::ai::AI;
use crate::rng::JavaRandom;
use crate::state::GameState;

pub mod believestatemcts;
pub mod informedmcts;
pub mod mlps;
pub mod naivemcts;
pub mod node;
pub mod uct;

/// Repair flags shared by the `*Fixed` MCTS controllers.
///
/// The faithful controllers construct every node with [`MctsFixes::FAITHFUL`]
/// and therefore keep the Java behavior. Corrected controllers set the flags
/// they need; [`MctsFixes::ALL`] enables every correction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MctsFixes {
    /// UCT: run exactly `ITERATIONS_BUDGET` playouts (and avoid the
    /// zero-budget infinite loop).
    pub uct_iteration_budget: bool,
    /// UCTUnitActionsNode: `sqrt(log(parent)/child)` instead of
    /// `sqrt(log(parent/child))`, plus zero-visit guards.
    pub uct_unit_actions_formula: bool,
    /// BS1/BS2/BS3: complete reset, equal-visit ties, and robust belief-state
    /// updates.
    pub belief_state: bool,
    /// MLPSNode: prefer complete samples and complete partial ones.
    pub mlps_sampling: bool,
    /// Selection code: treat a zero visit count as an average of zero instead
    /// of propagating `NaN`.
    pub zero_division: bool,
}

impl MctsFixes {
    /// No corrections (the faithful Java behavior).
    pub const FAITHFUL: Self = Self {
        uct_iteration_budget: false,
        uct_unit_actions_formula: false,
        belief_state: false,
        mlps_sampling: false,
        zero_division: false,
    };

    /// Every documented correction.
    pub const ALL: Self = Self {
        uct_iteration_budget: true,
        uct_unit_actions_formula: true,
        belief_state: true,
        mlps_sampling: true,
        zero_division: true,
    };

    pub fn is_faithful(&self) -> bool {
        *self == Self::FAITHFUL
    }
}

pub use believestatemcts::{
    AIWithBelieveState, BS1_NaiveMCTS, BS1_NaiveMCTSFixed, BS2_NaiveMCTS, BS2_NaiveMCTSFixed,
    BS3_NaiveMCTS, BS3_NaiveMCTSFixed,
};
pub use informedmcts::{InformedNaiveMCTS, InformedNaiveMCTSNode, InformedUnitActionTableEntry};
pub use mlps::{MLPSMCTSFixed, MLPSNode, MLPSMCTS};
pub use naivemcts::{
    NaiveMCTS, NaiveMCTSNode, TwoPhaseNaiveMCTS, TwoPhaseNaiveMCTSNode, TwoPhaseNaiveMCTSPerNode,
    UnitActionTableEntry,
};
pub use uct::{
    DownsamplingUCT, DownsamplingUCTNode, UCTFirstPlayUrgency, UCTFixed, UCTNode,
    UCTNodeFirstPlayUrgency, UCTUnitActions, UCTUnitActionsFixed, UCTUnitActionsNode, UCT,
};

pub use node::{BigUint, MCTSNode};

/// Java's `GameState.getUnitAction(u)` resource usage for all assigned units.
pub(crate) fn base_resource_usage(gs: &GameState) -> ResourceUsage {
    let mut ru = ResourceUsage::default();
    for unit in gs.get_units() {
        if let Some(assignment) = gs.get_action_assignment(unit) {
            let usage = assignment.action.resource_usage(unit, gs.pgs(), gs.utt());
            ru.merge(&usage);
        }
    }
    ru
}

/// Equivalent to `PhysicalGameState::gameover` without its per-call `Vec`
/// allocation. `gameover()` is true iff zero or exactly one player has units;
/// Java's MCTS node constructors additionally test `winner() != -1`, which
/// implies `gameover()`, so the combined test is exactly this function.
#[inline]
pub(crate) fn is_game_over(gs: &GameState) -> bool {
    let player_count = gs.pgs().players.len();
    if player_count <= 128 {
        let mut mask: u128 = 0;
        for unit in gs.get_units() {
            if unit.player >= 0 && (unit.player as usize) < player_count {
                mask |= 1u128 << (unit.player as u32);
            }
        }
        return mask.count_ones() <= 1;
    }
    gs.gameover()
}

/// Whether every unit that can act already has an action assignment.
///
/// Action assignments are unique per slot (`put_assignment` replaces) and the
/// state mutators drop assignments for units that no longer exist, so in every
/// state reached through `issue`/`cycle` this count comparison is exactly
/// `GameState::is_complete()` but linear instead of quadratic.
#[inline]
pub(crate) fn all_actionable_units_assigned(gs: &GameState) -> bool {
    let actionable = gs
        .get_units()
        .iter()
        .filter(|unit| unit.player != -1)
        .count();
    gs.unit_actions.len() == actionable
}

/// Advances the state exactly like the Java MCTS constructors do.
pub(crate) fn advance_to_playable(gs: &mut GameState) {
    while !is_game_over(gs) {
        // When every actionable unit is assigned, neither player can act and
        // the two (potentially full) `can_execute_any_action` scans are known
        // to be false; skip them.
        if !all_actionable_units_assigned(gs)
            && (gs.can_execute_any_action(0) || gs.can_execute_any_action(1))
        {
            break;
        }
        if gs.cycle().is_err() {
            break;
        }
    }
}

/// `GameState::is_complete()` with the linear fast path above.
#[inline]
fn is_complete_fast(gs: &GameState) -> bool {
    all_actionable_units_assigned(gs) || gs.is_complete()
}

/// Java's `MCTS.simulate`: issue random-biased actions for both players until
/// the requested time or game over. The loop body always runs at least once.
pub(crate) fn simulate(gs: &mut GameState, time: i32, playout_policy: &mut dyn AI) {
    let mut gameover = false;
    loop {
        if is_complete_fast(gs) {
            gameover = gs.cycle().unwrap_or(true);
        } else {
            for player in [0, 1] {
                if let Ok(mut pa) = playout_policy.get_action(player, gs) {
                    let _ = gs.issue(&mut pa);
                }
            }
        }
        if gameover || gs.get_time() >= time {
            break;
        }
    }
}

/// Applies the Java discount factor `0.99^(delta_time/10.0)`.
pub(crate) fn discount(evaluation: f64, delta_time: i32) -> f64 {
    evaluation * 0.99f64.powf(delta_time as f64 / 10.0)
}

/// `simulate(gs, gs.getTime() + lookahead, policy)` without borrow conflicts.
pub(crate) fn simulate_lookahead(gs: &mut GameState, lookahead: i32, playout_policy: &mut dyn AI) {
    let target = gs.get_time() + lookahead;
    simulate(gs, target, playout_policy);
}

/// Java's `util.Sampler.weighted(double[])`, including its zero-total fallback
/// to a uniformly random index.
pub(crate) fn weighted(rng: &mut JavaRandom, distribution: &[f64]) -> usize {
    debug_assert!(!distribution.is_empty());
    let total: f64 = distribution.iter().sum();
    if total == 0.0 {
        return rng.next_int(distribution.len() as i32) as usize;
    }
    let target = rng.next_double() * total;
    let mut accum = 0.0;
    for (index, value) in distribution.iter().enumerate() {
        accum += *value;
        if accum >= target {
            return index;
        }
    }
    // Java throws here; the distributions used by the MCTS nodes always sum to
    // more than the random target, so fall back to the last entry defensively.
    distribution.len() - 1
}

/// Java's `util.Sampler.weighted(List<Double>, List<?>)`: returns one of
/// `outputs`. `None` corresponds to the Java exception when the list is empty.
pub(crate) fn weighted_outputs(
    rng: &mut JavaRandom,
    distribution: &[f64],
    outputs: &[usize],
) -> Option<usize> {
    debug_assert_eq!(distribution.len(), outputs.len());
    if distribution.is_empty() {
        return None;
    }
    let total: f64 = distribution.iter().sum();
    if total == 0.0 {
        return Some(outputs[rng.next_int(outputs.len() as i32) as usize]);
    }
    let target = rng.next_double() * total;
    let mut accum = 0.0;
    for (index, value) in distribution.iter().enumerate() {
        accum += *value;
        if accum >= target {
            return Some(outputs[index]);
        }
    }
    None
}

/// Default evaluation function used by all Java MCTS constructors that do not
/// take one: `SimpleSqrtEvaluationFunction3`.
pub(crate) fn default_evaluation() -> Arc<dyn EvaluationFunction> {
    Arc::new(SimpleSqrtEvaluationFunction::number3())
}

/// Initial arena size for a fresh search.
///
/// Every iteration allocates at most one node and nodes are large (each owns a
/// `GameState`), so growing the arena copies whole node structs. Time-budgeted
/// searches commonly complete 1-3k runs in 50 ms; 2048 slots avoid the growth
/// copies without a meaningful memory cost. Fixed-budget searches reserve the
/// exact bound.
pub(crate) fn tree_capacity(iterations: i32) -> usize {
    if iterations > 0 {
        (iterations as usize).saturating_add(1).min(4096)
    } else {
        2048
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biguint_add_and_multiply_are_exact() {
        let a = BigUint::from_u64(u32::MAX as u64);
        let b = a.mul_small(2);
        assert_eq!(b.to_string(), "8589934590");
        let c = b.add(&BigUint::one());
        assert_eq!(c.to_string(), "8589934591");
        assert!(BigUint::zero().add(&BigUint::zero()).is_zero());
        let huge = BigUint::from_u64(u64::MAX).mul_small(7);
        assert_eq!(huge.to_string(), "129127208515966861305");

        // In-place multiply-add must match `add(&mul_small(..))` exactly.
        for (base, multiplier, factor) in [
            (0u64, 0u64, 0u32),
            (0, 1, 1),
            (123456789, u32::MAX as u64 + 17, 9999),
            (u64::MAX, u64::MAX, u32::MAX),
            (u64::MAX / 3, 97, 1),
        ] {
            let mut actual = BigUint::from_u64(base);
            let multiplier = BigUint::from_u64(multiplier);
            actual.add_product_assign(&multiplier, factor);
            let expected = BigUint::from_u64(base).add(&multiplier.mul_small(factor));
            assert_eq!(actual, expected);
        }
    }
}
