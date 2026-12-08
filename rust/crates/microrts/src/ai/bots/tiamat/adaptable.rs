//! `ai.asymmetric.SSS.AdaptableStratType`.
//!
//! The Java class stores its adaptive state in `static` fields shared by every
//! SSS instance in the JVM.  Rust has no process-wide safe mutable statics
//! here, so the state is thread-local.  This preserves the "survives across
//! SSS/Tiamat instances" behavior for a normal single-threaded game loop while
//! keeping parallel tests isolated.

use std::cell::RefCell;

use crate::state::GameState;
use crate::units::Unit;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AdaptableStratType {
    unit_type: i32,
    hp_level: i32,
}

#[derive(Clone, Debug, Default)]
struct StratState {
    knob: i32,
    single_type: bool,
    attack_type: bool,
    #[allow(dead_code)]
    counter: i32,
    number_types: Vec<i32>,
}

thread_local! {
    static STATE: RefCell<StratState> = RefCell::new(StratState::default());
}

#[derive(Clone, Copy, Debug)]
struct Snapshot {
    knob: i32,
    single_type: bool,
    attack_type: bool,
}

fn snapshot() -> Snapshot {
    STATE.with(|state| {
        let state = state.borrow();
        Snapshot {
            knob: state.knob,
            single_type: state.single_type,
            attack_type: state.attack_type,
        }
    })
}

impl AdaptableStratType {
    pub fn new(unit: &Unit, gs: &GameState) -> Self {
        let state = snapshot();
        if state.single_type {
            AdaptableStratType {
                unit_type: -1,
                hp_level: -1,
            }
        } else if state.attack_type {
            let name = gs
                .utt()
                .get_unit_type(unit.type_id)
                .map(|unit_type| unit_type.name.as_str())
                .unwrap_or("");
            let unit_type = if name == "Ranged" {
                0
            } else if name == "Heavy" || name == "Worker" || name == "Light" {
                1
            } else {
                2
            };
            AdaptableStratType {
                unit_type,
                hp_level: -1,
            }
        } else {
            let hp_level = if state.knob > 0 {
                let max_hp = gs
                    .utt()
                    .get_unit_type(unit.type_id)
                    .map(|unit_type| unit_type.hp)
                    .unwrap_or(1);
                let divisor = max_hp / state.knob;
                if divisor == 0 {
                    // Java would divide by zero.  Only reachable for units
                    // whose max HP is below the knob value; keep the port
                    // non-panicking.
                    0
                } else {
                    unit.hitpoints / divisor
                }
            } else {
                -1
            };
            AdaptableStratType {
                unit_type: unit.type_id as i32,
                hp_level,
            }
        }
    }

    pub fn increase(time_playout: f64, time_limit: i32, portfolio_size: usize) {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            let Some(last) = state.number_types.last().copied() else {
                return;
            };
            if (last as f64) * time_playout * (portfolio_size as f64) < (time_limit as f64) {
                state.number_types.pop();
                if state.single_type {
                    state.single_type = false;
                } else if state.attack_type {
                    state.attack_type = false;
                } else if state.knob < 3 {
                    state.knob += 1;
                }
            }
        });
    }

    pub fn decrease(number_types: i32) {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            if !state.single_type {
                state.number_types.push(number_types);
            }
            if state.knob > 0 {
                state.knob -= 1;
            } else if !state.attack_type {
                state.attack_type = true;
            } else {
                state.single_type = true;
            }
        });
    }

    pub fn reset_state_for_tests() {
        STATE.with(|state| {
            *state.borrow_mut() = StratState::default();
        });
    }

    pub fn debug_state() -> (i32, bool, bool, Vec<i32>) {
        STATE.with(|state| {
            let state = state.borrow();
            (
                state.knob,
                state.single_type,
                state.attack_type,
                state.number_types.clone(),
            )
        })
    }
}
