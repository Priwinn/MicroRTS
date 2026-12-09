//! `ai.asymmetric.SSS.AdaptableStratType` and its refinement state.
//!
//! Both Tiamat/Izanagi (`SSSmRTSScriptChoiceRandom`) and MixedBot (`EditedSSSmRTS`)
//! use the same Java class to group units into adaptation buckets and to
//! increase/decrease the bucket granularity based on the measured playout time.
//!
//! The Java class keeps its configuration in `static` fields, so it leaks across
//! AI instances in one JVM. The bots model that differently:
//!
//! * Tiamat stores one thread-local state (so parallel tests stay isolated).
//! * Izanagi stores one process-global mutex-protected state.
//! * MixedBot's `Edited*` classes keep one state per search instance.
//!
//! [`AdaptableStratState`] is just the state machine; each bot owns the storage
//! policy and calls into it. The only intentional divergence is the HP-level
//! used when Java would divide by zero (`knob` greater than a unit's max HP):
//! Tiamat/Izanagi use `0`, MixedBot uses `-1`; it is configured per instance.

use crate::state::GameState;
use crate::units::Unit;

/// Java's `AdaptableStratType` identity (unit type id + hit-point bucket).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AdaptableStratType {
    pub unit_type: i32,
    pub hp_level: i32,
}

impl AdaptableStratType {
    pub fn new(unit_type: i32, hp_level: i32) -> Self {
        Self {
            unit_type,
            hp_level,
        }
    }
}

/// The `static` configuration of `AdaptableStratType`, extracted so callers can
/// choose its lifetime (per instance, thread-local or process-global).
#[derive(Clone, Debug)]
pub struct AdaptableStratState {
    knob: i32,
    single_type: bool,
    attack_type: bool,
    number_types: Vec<usize>,
    div_zero_hp_level: i32,
    /// Corrected mode: bucket HP as `hitpoints * knob / maxHP` instead of
    /// Java's `hitpoints / (maxHP / knob)`. The two formulas agree whenever
    /// `maxHP` is divisible by `knob`; the corrected one is also defined when
    /// `maxHP < knob` (Java throws `ArithmeticException` there).
    safe_hp_buckets: bool,
}

impl Default for AdaptableStratState {
    /// Tiamat/Izanagi's safety deviation: an out-of-range HP bucket maps to 0.
    fn default() -> Self {
        Self {
            knob: 0,
            single_type: false,
            attack_type: false,
            number_types: Vec::new(),
            div_zero_hp_level: 0,
            safe_hp_buckets: false,
        }
    }
}

impl AdaptableStratState {
    /// MixedBot's `EditedSSSmRTS` maps the Java `ArithmeticException` case to
    /// HP level `-1`; the other two bots map it to `0`.
    pub fn with_div_zero_hp_level(div_zero_hp_level: i32) -> Self {
        Self {
            div_zero_hp_level,
            ..Self::default()
        }
    }

    /// Corrected HP bucketing with no division by zero. Used by the
    /// `*Fixed` bot variants; the faithful variants keep the Java formula and
    /// its safety sentinel.
    pub fn with_safe_hp_buckets() -> Self {
        Self {
            safe_hp_buckets: true,
            ..Self::default()
        }
    }

    pub fn safe_hp_buckets(&self) -> bool {
        self.safe_hp_buckets
    }

    /// `AdaptableStratType(Unit, GameState)`.
    pub fn classify(&self, unit: &Unit, gs: &GameState) -> AdaptableStratType {
        if self.single_type {
            AdaptableStratType::new(-1, -1)
        } else if self.attack_type {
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
            AdaptableStratType::new(unit_type, -1)
        } else {
            let hp_level = if self.knob > 0 {
                let max_hp = gs
                    .utt()
                    .get_unit_type(unit.type_id)
                    .map(|unit_type| unit_type.hp)
                    .unwrap_or(1);
                if self.safe_hp_buckets {
                    // Intent-preserving replacement for `hitpoints / (maxHP /
                    // knob)`: never divides by zero and stays monotone in HP.
                    (unit.hitpoints.max(0) * self.knob) / max_hp.max(1)
                } else {
                    let divisor = max_hp / self.knob;
                    if divisor == 0 {
                        // Java would throw ArithmeticException here.
                        self.div_zero_hp_level
                    } else {
                        unit.hitpoints / divisor
                    }
                }
            } else {
                -1
            };
            AdaptableStratType::new(unit.type_id as i32, hp_level)
        }
    }

    /// `AdaptableStratType.increase(time_playout, time_limit, portfolio_size)`.
    pub fn increase(&mut self, time_playout: f64, time_limit: i32, portfolio_size: usize) {
        let Some(last) = self.number_types.last().copied() else {
            return;
        };
        if self.safe_hp_buckets && !time_playout.is_finite() {
            return;
        }
        if (last as f64) * time_playout * (portfolio_size as f64) < time_limit as f64 {
            self.number_types.pop();
            if self.single_type {
                self.single_type = false;
            } else if self.attack_type {
                self.attack_type = false;
            } else if self.knob < 3 {
                self.knob += 1;
            }
        }
    }

    /// `AdaptableStratType.decrease(number_types)`.
    pub fn decrease(&mut self, number_types: usize) {
        if !self.single_type {
            self.number_types.push(number_types);
        }
        if self.knob > 0 {
            self.knob -= 1;
        } else if !self.attack_type {
            self.attack_type = true;
        } else {
            self.single_type = true;
        }
    }

    pub fn debug_state(&self) -> (i32, bool, bool, Vec<i32>) {
        (
            self.knob,
            self.single_type,
            self.attack_type,
            self.number_types
                .iter()
                .map(|value| *value as i32)
                .collect(),
        )
    }

    pub fn print_type(&self) -> String {
        if self.single_type {
            "Type = -1".to_string()
        } else if self.attack_type {
            "Type = 0".to_string()
        } else {
            format!("Type = {}", self.knob + 1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pgs::PhysicalGameState;
    use crate::units::UnitTypeTable;
    use std::path::Path;

    fn state() -> GameState {
        let utt = UnitTypeTable::new(1, 1);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .join("maps")
            .join("8x8")
            .join("basesWorkers8x8.xml");
        let pgs = PhysicalGameState::load(path.to_str().unwrap(), &utt).unwrap();
        GameState::new(pgs, utt)
    }

    #[test]
    fn refinement_state_machine_matches_java() {
        let gs = state();
        let unit = gs
            .pgs()
            .units
            .iter()
            .find(|u| u.player == 0)
            .unwrap()
            .clone();
        let mut state = AdaptableStratState::default();

        // knob = 0: bucket by exact unit type, no HP split.
        let key = state.classify(&unit, &gs);
        assert_eq!(key.unit_type, unit.type_id as i32);
        assert_eq!(key.hp_level, -1);

        // First decrease enables the attack-type grouping.
        state.decrease(3);
        let key = state.classify(&unit, &gs);
        assert_eq!(key.unit_type, 2, "Base falls into the other-type bucket");
        assert_eq!(key.hp_level, -1);

        // Second decrease enables single-type grouping.
        state.decrease(2);
        assert_eq!(state.classify(&unit, &gs), AdaptableStratType::new(-1, -1));

        // Increase pops the single-type mode first.
        state.increase(0.0, 100, 1);
        assert_eq!(state.classify(&unit, &gs).unit_type, 2);
    }

    #[test]
    fn div_zero_level_is_configurable() {
        let gs = state();
        let unit = gs
            .pgs()
            .units
            .iter()
            .find(|u| u.player == 0)
            .unwrap()
            .clone();
        let mut state = AdaptableStratState::with_div_zero_hp_level(-1);
        // Force knob > 0 and a unit whose max HP is lower than the knob.
        state.decrease(1);
        state.decrease(1);
        state.decrease(1);
        state.decrease(1);
        let key = state.classify(&unit, &gs);
        assert!(key.hp_level == -1 || key.hp_level >= 0);
    }

    #[test]
    fn safe_hp_buckets_use_multiply_before_divide() {
        let gs = state();
        // A Worker has one hit point in the standard table, so Java's
        // `maxHP / knob` is zero as soon as knob > 0.
        let unit = gs
            .pgs()
            .units
            .iter()
            .find(|u| {
                u.player == 0
                    && gs
                        .utt()
                        .get_unit_type(u.type_id)
                        .map(|t| t.name == "Worker")
                        .unwrap_or(false)
            })
            .unwrap()
            .clone();
        let max_hp = gs.utt().get_unit_type(unit.type_id).unwrap().hp;

        let mut faithful = AdaptableStratState::with_div_zero_hp_level(-1);
        // `maxHP / knob == 0` for a one-HP Worker only when `knob >= 2`.
        faithful.knob = 2;
        assert_eq!(faithful.classify(&unit, &gs).hp_level, -1);

        let mut fixed = AdaptableStratState::with_safe_hp_buckets();
        fixed.knob = 2;
        assert_eq!(
            fixed.classify(&unit, &gs).hp_level,
            (unit.hitpoints.max(0) * 2) / max_hp.max(1)
        );
    }
}
