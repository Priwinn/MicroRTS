use crate::{PhysicalGameState, ResourceUsage, UnitAction, UnitId};

/// An ordered collection of unit orders, plus the resources reserved by it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlayerAction {
    pub actions: Vec<(UnitId, UnitAction)>,
    resource_usage: ResourceUsage,
}

impl PlayerAction {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_unit_action(&mut self, unit_id: UnitId, action: UnitAction) {
        self.actions.push((unit_id, action));
    }

    pub fn remove_unit_action(&mut self, unit_id: UnitId) -> bool {
        if let Some(index) = self.actions.iter().position(|(id, _)| *id == unit_id) {
            self.actions.remove(index);
            true
        } else {
            false
        }
    }

    pub fn is_empty(&self) -> bool {
        self.actions.is_empty()
    }

    pub fn has_non_none_actions(&self) -> bool {
        self.actions
            .iter()
            .any(|(_, action)| action.action_type() != crate::action::TYPE_NONE)
    }

    pub fn count_non_none_actions(&self) -> usize {
        self.actions
            .iter()
            .filter(|(_, action)| action.action_type() != crate::action::TYPE_NONE)
            .count()
    }

    pub fn resource_usage(&self) -> &ResourceUsage {
        &self.resource_usage
    }

    pub fn set_resource_usage(&mut self, resource_usage: ResourceUsage) {
        self.resource_usage = resource_usage;
    }

    pub fn action_for(&self, unit_id: UnitId) -> Option<&UnitAction> {
        self.actions
            .iter()
            .find(|(id, _)| *id == unit_id)
            .map(|(_, action)| action)
    }

    pub fn merge(&self, another: &Self) -> Self {
        let mut merged = Self::new();
        merged.actions.extend(self.actions.iter().cloned());
        merged.actions.extend(another.actions.iter().cloned());
        merged.resource_usage = self.resource_usage.merge_into_new(&another.resource_usage);
        merged
    }

    pub fn clear(&mut self) {
        self.actions.clear();
        self.resource_usage = ResourceUsage::default();
    }

    pub fn integrity_check(&self, physical_state: &PhysicalGameState) -> bool {
        let mut owner = None;
        for (unit_id, _) in &self.actions {
            let Some(unit) = physical_state.unit(*unit_id) else {
                return false;
            };
            if physical_state.player(unit.player).is_none() {
                return false;
            }
            if let Some(expected) = owner {
                if expected != unit.player {
                    return false;
                }
            } else {
                owner = Some(unit.player);
            }
        }
        true
    }
}
