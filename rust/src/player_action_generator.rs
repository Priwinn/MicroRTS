use crate::{EngineError, GameState, PlayerAction, ResourceUsage, Result, UnitAction, UnitId};

/// Lazily enumerates resource-consistent joint actions in Java's mixed-radix order.
#[derive(Clone, Debug)]
pub struct PlayerActionGenerator {
    base_usage: ResourceUsage,
    choices: Vec<(UnitId, Vec<UnitAction>)>,
    current_choice: Vec<usize>,
    more_actions: bool,
    last_action: Option<PlayerAction>,
    size: u64,
    generated: u64,
}

impl PlayerActionGenerator {
    pub fn new(game_state: &GameState, player: i32, none_duration: i32) -> Result<Self> {
        let base_usage = game_state.get_resource_usage()?;
        let mut choices = Vec::new();
        let mut size = 1u64;
        for unit in game_state.units() {
            if unit.player == player && game_state.action_assignment(unit.id).is_none() {
                let actions = game_state.legal_unit_actions(unit.id, none_duration)?;
                let action_count = actions.len() as u64;
                size = if size > i64::MAX as u64 / action_count.max(1) {
                    i64::MAX as u64
                } else {
                    size * action_count
                };
                choices.push((unit.id, actions));
            }
        }

        if choices.is_empty() {
            return Err(EngineError::new(format!(
                "player {player} has no units that can receive an action"
            )));
        }

        let current_choice = vec![0; choices.len()];
        Ok(Self {
            base_usage,
            choices,
            current_choice,
            more_actions: true,
            last_action: None,
            size,
            generated: 0,
        })
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn generated(&self) -> u64 {
        self.generated
    }

    pub fn last_action(&self) -> Option<&PlayerAction> {
        self.last_action.as_ref()
    }

    pub fn choices(&self) -> &[(UnitId, Vec<UnitAction>)] {
        &self.choices
    }

    /// Returns the next consistent joint action, or `None` when enumeration is exhausted.
    pub fn next_action(&mut self, game_state: &GameState) -> Result<Option<PlayerAction>> {
        while self.more_actions {
            let mut action = PlayerAction::new();
            action.set_resource_usage(self.base_usage.clone());
            let mut consistent = true;
            let mut failed_choice = 0;

            for index in (0..self.choices.len()).rev() {
                let (unit_id, unit_actions) = &self.choices[index];
                let unit_action = &unit_actions[self.current_choice[index]];
                let unit = game_state.unit(*unit_id).ok_or_else(|| {
                    EngineError::new(format!("unit {unit_id} disappeared during enumeration"))
                })?;
                let usage = unit_action.resource_usage(
                    unit,
                    game_state.physical_game_state(),
                    game_state.unit_type_table(),
                )?;
                if action.resource_usage().consistent_with(&usage, game_state) {
                    let mut merged_usage = action.resource_usage().clone();
                    merged_usage.merge(&usage);
                    action.set_resource_usage(merged_usage);
                    action.add_unit_action(*unit_id, unit_action.clone());
                } else {
                    consistent = false;
                    failed_choice = index;
                    break;
                }
            }

            self.increment_current_choice(failed_choice);
            if consistent {
                self.generated = self.generated.saturating_add(1);
                self.last_action = Some(action.clone());
                return Ok(Some(action));
            }
        }

        self.last_action = None;
        Ok(None)
    }

    pub fn action_index(&self, action: &PlayerAction) -> i64 {
        let mut digits = vec![0usize; self.choices.len()];
        for (unit_id, unit_action) in &action.actions {
            let Some((index, (_, actions))) = self
                .choices
                .iter()
                .enumerate()
                .find(|(_, (choice_id, _))| choice_id == unit_id)
            else {
                return -1;
            };
            let Some(choice) = actions
                .iter()
                .position(|candidate| candidate == unit_action)
            else {
                return -1;
            };
            digits[index] = choice;
        }

        let mut index = 0i64;
        let mut multiplier = 1i64;
        for (digit, (_, actions)) in digits.iter().zip(&self.choices) {
            index = index.saturating_add((*digit as i64).saturating_mul(multiplier));
            multiplier = multiplier.saturating_mul(actions.len() as i64);
        }
        index
    }

    fn increment_current_choice(&mut self, start_position: usize) {
        for choice in self.current_choice.iter_mut().take(start_position) {
            *choice = 0;
        }
        self.current_choice[start_position] += 1;
        if self.current_choice[start_position] >= self.choices[start_position].1.len() {
            if start_position + 1 < self.current_choice.len() {
                self.increment_current_choice(start_position + 1);
            } else {
                self.more_actions = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Direction, GameState, PhysicalGameState, Player, Unit, UnitAction, UnitTypeTable};

    use super::PlayerActionGenerator;

    #[test]
    fn joint_action_generator_respects_unit_order_and_move_reservations() {
        let unit_types = UnitTypeTable::new();
        let worker = unit_types.unit_type_by_name("Worker").unwrap();
        let mut pgs = PhysicalGameState::new(3, 3).unwrap();
        pgs.add_player(Player::new(0, 0)).unwrap();
        pgs.add_player(Player::new(1, 0)).unwrap();
        pgs.add_unit(Unit::new(0, 0, worker, 0, 1, 0)).unwrap();
        pgs.add_unit(Unit::new(1, 0, worker, 2, 1, 0)).unwrap();
        let state = GameState::new(pgs, unit_types);

        let mut generator = PlayerActionGenerator::new(&state, 0, 10).unwrap();
        assert_eq!(generator.choices().len(), 2);
        assert!(generator.size() > 0);
        let mut found = false;
        let mut previous_index = -1;
        while let Some(action) = generator.next_action(&state).unwrap() {
            let left = action.action_for(0);
            let right = action.action_for(1);
            if left
                == Some(&UnitAction::Move {
                    direction: Direction::Right,
                })
                && right
                    == Some(&UnitAction::Move {
                        direction: Direction::Left,
                    })
            {
                found = true;
            }
            let index = generator.action_index(&action);
            assert!(index > previous_index);
            previous_index = index;
        }
        assert!(
            !found,
            "joint moves into a shared destination must be filtered"
        );
    }

    #[test]
    fn generator_rejects_states_without_idle_units() {
        let unit_types = UnitTypeTable::new();
        let worker = unit_types.unit_type_by_name("Worker").unwrap();
        let mut pgs = PhysicalGameState::new(2, 2).unwrap();
        pgs.add_player(Player::new(0, 0)).unwrap();
        pgs.add_unit(Unit::new(0, 0, worker, 0, 0, 0)).unwrap();
        pgs.add_player(Player::new(1, 0)).unwrap();
        let mut state = GameState::new(pgs, unit_types);
        let mut action = crate::PlayerAction::new();
        action.add_unit_action(0, UnitAction::None { duration: 10 });
        state.issue_safe(&mut action).unwrap();
        assert!(PlayerActionGenerator::new(&state, 0, 10).is_err());
    }
}
