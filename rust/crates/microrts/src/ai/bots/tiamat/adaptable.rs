//! `ai.asymmetric.SSS.AdaptableStratType`.
//!
//! The Java class stores its adaptive state in `static` fields shared by every
//! SSS instance in the JVM. Rust has no process-wide safe mutable statics here,
//! so the state is thread-local. This preserves the "survives across SSS/Tiamat
//! instances" behavior for a normal single-threaded game loop while keeping
//! parallel tests isolated.
//!
//! The state machine itself is shared with Izanagi and MixedBot; see
//! [`crate::ai::bots::common::strat`].

use std::cell::RefCell;

pub use crate::ai::bots::common::strat::AdaptableStratType;

use crate::ai::bots::common::strat::AdaptableStratState;
use crate::state::GameState;
use crate::units::Unit;

thread_local! {
    static STATE: RefCell<AdaptableStratState> = RefCell::new(AdaptableStratState::default());
}

/// `AdaptableStratType(Unit, GameState)` using the JVM-wide (here
/// thread-local) configuration.
pub fn classify(unit: &Unit, gs: &GameState) -> AdaptableStratType {
    STATE.with(|state| state.borrow().classify(unit, gs))
}

pub fn increase(time_playout: f64, time_limit: i32, portfolio_size: usize) {
    STATE.with(|state| {
        state
            .borrow_mut()
            .increase(time_playout, time_limit, portfolio_size)
    });
}

pub fn decrease(number_types: i32) {
    STATE.with(|state| state.borrow_mut().decrease(number_types.max(0) as usize));
}

pub fn reset_state_for_tests() {
    STATE.with(|state| {
        *state.borrow_mut() = AdaptableStratState::default();
    });
}

#[allow(dead_code)]
pub fn debug_state() -> (i32, bool, bool, Vec<i32>) {
    STATE.with(|state| state.borrow().debug_state())
}
