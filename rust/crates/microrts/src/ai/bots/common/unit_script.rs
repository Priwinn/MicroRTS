//! `ai.asymmetric.common.UnitScriptData`.
//!
//! The class is the same in the Tiamat, Izanagi and MixedBot jars, but each
//! port stored a different payload:
//!
//! * Tiamat: a cloned `PortfolioScript` (AI + Java `toString` cache key).
//! * Izanagi: a cloned AI, its index and the unit.
//! * MixedBot: the script index and a stable unit slot.
//!
//! The container is therefore generic over the payload. Everything the Java
//! class does — keep a seed script, replace per-unit assignments, fall back to
//! the seed for unassigned units, iterate assignments in insertion order — is
//! implemented once here.
//!
//! Java keys the `HashMap<Unit, AI>` by object identity; Rust keys it by the
//! stable unit slot, which is the port-wide equivalent. Insertion order is kept
//! because Java's `HashMap` order is undefined and the ports deliberately chose
//! a deterministic order.

/// `ai.asymmetric.common.UnitScriptData`.
#[derive(Clone, Debug)]
pub struct UnitScriptData<T> {
    player_for_this_computation: i32,
    seed: Option<T>,
    assignments: Vec<(u64, T)>,
}

impl<T> UnitScriptData<T> {
    pub fn new(player: i32) -> Self {
        Self {
            player_for_this_computation: player,
            seed: None,
            assignments: Vec::new(),
        }
    }

    pub fn player(&self) -> i32 {
        self.player_for_this_computation
    }

    /// `setSeedUnits`.
    pub fn set_seed_units(&mut self, script: T) {
        self.seed = Some(script);
    }

    pub fn seed(&self) -> Option<&T> {
        self.seed.as_ref()
    }

    /// Java's `reset()` only clears the per-unit map; the seed script stays.
    pub fn reset(&mut self) {
        self.assignments.clear();
    }

    /// `setUnitScript(Unit, AI)`; a second assignment for the same slot replaces
    /// the first one, as `HashMap.put` does in Java.
    pub fn set_unit_script(&mut self, unit_slot: u64, script: T) {
        if let Some((_, value)) = self
            .assignments
            .iter_mut()
            .find(|(slot, _)| *slot == unit_slot)
        {
            *value = script;
        } else {
            self.assignments.push((unit_slot, script));
        }
    }

    /// `getAIUnit(Unit)`: the assignment, falling back to the seed script.
    pub fn get_ai_unit(&self, unit_slot: u64) -> Option<&T> {
        self.assignments
            .iter()
            .find(|(slot, _)| *slot == unit_slot)
            .map(|(_, script)| script)
            .or(self.seed.as_ref())
    }

    /// `getUnits()` in the ports' deterministic insertion order.
    pub fn units(&self) -> Vec<u64> {
        self.assignments.iter().map(|(slot, _)| *slot).collect()
    }

    pub fn assignments(&self) -> &[(u64, T)] {
        &self.assignments
    }

    pub fn assignments_mut(&mut self) -> &mut Vec<(u64, T)> {
        &mut self.assignments
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_fallback_replacement_and_reset() {
        let mut data: UnitScriptData<usize> = UnitScriptData::new(0);
        assert!(data.get_ai_unit(1).is_none());
        data.set_seed_units(7);
        assert_eq!(data.get_ai_unit(1), Some(&7));

        data.set_unit_script(1, 3);
        assert_eq!(data.get_ai_unit(1), Some(&3));
        data.set_unit_script(1, 4);
        assert_eq!(data.get_ai_unit(1), Some(&4));
        assert_eq!(data.units(), vec![1]);

        data.reset();
        assert!(data.units().is_empty());
        assert_eq!(data.get_ai_unit(1), Some(&7));
    }
}
