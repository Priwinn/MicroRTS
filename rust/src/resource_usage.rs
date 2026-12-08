use crate::{GameState, Unit};

/// Cells and player resources reserved by one action or action set.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResourceUsage {
    pub positions_used: Vec<i32>,
    pub resources_used: [i32; 2],
}

impl ResourceUsage {
    pub fn positions_used(&self) -> &[i32] {
        &self.positions_used
    }

    pub fn resources_used(&self, player: usize) -> Option<i32> {
        self.resources_used.get(player).copied()
    }

    pub fn is_empty(&self) -> bool {
        self.positions_used.is_empty() && self.resources_used == [0; 2]
    }

    /// Returns whether these reservations can be combined with `another`.
    pub fn consistent_with(&self, another: &Self, game_state: &GameState) -> bool {
        if another
            .positions_used
            .iter()
            .any(|position| self.positions_used.contains(position))
        {
            return false;
        }

        for player in 0..self.resources_used.len() {
            if another.resources_used[player] == 0 {
                continue;
            }
            let total = self.resources_used[player].wrapping_add(another.resources_used[player]);
            if total > 0
                && game_state
                    .physical_game_state()
                    .player(player as i32)
                    .is_none_or(|owner| total > owner.resources)
            {
                return false;
            }
        }
        true
    }

    pub fn merge_into_new(&self, another: &Self) -> Self {
        let mut merged = self.clone();
        merged.merge(another);
        merged
    }

    pub fn merge(&mut self, another: &Self) {
        self.positions_used
            .extend(another.positions_used.iter().copied());
        for player in 0..self.resources_used.len() {
            self.resources_used[player] =
                self.resources_used[player].wrapping_add(another.resources_used[player]);
        }
    }

    pub fn resource_usage_for_unit(
        action: &crate::UnitAction,
        unit: &Unit,
        game_state: &GameState,
    ) -> crate::Result<Self> {
        action.resource_usage(
            unit,
            game_state.physical_game_state(),
            game_state.unit_type_table(),
        )
    }
}
