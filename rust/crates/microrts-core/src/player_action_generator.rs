//! Enumeration of joint `PlayerAction`s for one player.
//!
//! This is a direct port of `rts.PlayerActionGenerator`, including its
//! mixed-radix enumeration order, resource-consistency pruning, and the
//! reverse-order action construction that determines `PlayerAction.actions`
//! order.

use crate::action::UnitAction;
use crate::error::{Error, Result};
use crate::game_state::GameState;
use crate::player_action::PlayerAction;
use crate::random::JavaRandom;
use crate::resource_usage::ResourceUsage;
use crate::unit::Unit;

#[derive(Clone, Debug)]
struct UnitChoice {
    unit: Unit,
    actions: Vec<UnitAction>,
}

/// Generates all legal player actions for a game state.
///
/// Java holds references to the live state; the Rust port borrows it for the
/// same lifetime, so the generator is invalidated if the state is mutated.
pub struct PlayerActionGenerator<'a> {
    game_state: &'a GameState,
    base_ru: ResourceUsage,
    choices: Vec<UnitChoice>,
    last_action: Option<PlayerAction>,
    size: i64,
    generated: i64,
    choice_sizes: Vec<usize>,
    current_choice: Vec<usize>,
    more_actions: bool,
}

impl<'a> PlayerActionGenerator<'a> {
    /// Create a generator with the default `NONE` action duration of 10.
    pub fn new(game_state: &'a GameState, player: i32) -> Result<Self> {
        Self::with_none_duration(game_state, player, 10)
    }

    /// Create a generator with an explicit `NONE` action duration.
    pub fn with_none_duration(
        game_state: &'a GameState,
        player: i32,
        none_duration: i32,
    ) -> Result<Self> {
        let mut base_ru = ResourceUsage::new();
        for unit in game_state.get_units() {
            if let Some(assignment) = game_state.get_action_assignment(unit.id) {
                let usage = assignment.action.resource_usage(
                    unit,
                    game_state.get_physical_game_state(),
                    game_state.get_unit_type_table(),
                );
                base_ru.merge(&usage);
            }
        }

        let mut choices = Vec::new();
        let mut size: i64 = 1;
        for unit in game_state.get_units() {
            if unit.player == player && !game_state.has_assignment(unit.id) {
                let actions = unit.get_unit_actions_with_none_duration(game_state, none_duration);
                let action_count = actions.len() as i64;
                // Java: `if (Long.MAX_VALUE / size <= tmp) size = Long.MAX_VALUE;`
                if i64::MAX / size <= action_count {
                    size = i64::MAX;
                } else {
                    size *= action_count;
                }
                choices.push(UnitChoice {
                    unit: unit.clone(),
                    actions,
                });
            }
        }

        if choices.is_empty() {
            return Err(Error::Illegal(format!(
                "move generator for player {player} created with no units that can execute actions"
            )));
        }

        let choice_sizes = choices.iter().map(|choice| choice.actions.len()).collect();
        let current_choice = vec![0usize; choices.len()];
        Ok(Self {
            game_state,
            base_ru,
            choices,
            last_action: None,
            size,
            generated: 0,
            choice_sizes,
            current_choice,
            more_actions: true,
        })
    }

    pub fn get_generated(&self) -> i64 {
        self.generated
    }

    pub fn get_size(&self) -> i64 {
        self.size
    }

    pub fn get_last_action(&self) -> Option<&PlayerAction> {
        self.last_action.as_ref()
    }

    /// The `(unit, legal actions)` choices, in `PhysicalGameState.units` order.
    pub fn get_choices(&self) -> impl Iterator<Item = (&Unit, &[UnitAction])> {
        self.choices
            .iter()
            .map(|choice| (&choice.unit, choice.actions.as_slice()))
    }

    /// Shuffle each unit's action list in place, matching `randomizeOrder`.
    pub fn randomize_order(&mut self, random: &mut JavaRandom) {
        for choice in &mut self.choices {
            let mut remaining: Vec<UnitAction> = std::mem::take(&mut choice.actions);
            choice.actions.clear();
            while !remaining.is_empty() {
                let index = random.next_int_bound(remaining.len() as i32) as usize;
                choice.actions.push(remaining.remove(index));
            }
        }
    }

    /// Advance the mixed-radix choice index.
    ///
    /// Mirrors the Java loop-body-without-braces quirk: lower positions are
    /// reset, then `start_position` is incremented (and may cascade upward).
    fn increment_current_choice(&mut self, start_position: usize) {
        self.current_choice[..start_position].fill(0);
        if start_position >= self.current_choice.len() {
            self.more_actions = false;
            return;
        }
        self.current_choice[start_position] += 1;
        if self.current_choice[start_position] >= self.choice_sizes[start_position] {
            if start_position < self.current_choice.len() - 1 {
                self.increment_current_choice(start_position + 1);
            } else {
                self.more_actions = false;
            }
        }
    }

    /// Return the next legal player action, or `None` when exhausted.
    ///
    /// `cut_off_time` is a Unix-epoch millisecond deadline like the Java
    /// `System.currentTimeMillis()` contract; pass `0` to disable it. The
    /// deadline is only sampled once every 1000 generated candidates, exactly
    /// like the reference implementation.
    pub fn get_next_action(&mut self, cut_off_time: i64) -> Option<PlayerAction> {
        let mut count = 0usize;
        while self.more_actions {
            let mut consistent = true;
            let mut pa = PlayerAction::new();
            pa.set_resource_usage(self.base_ru.clone());
            let mut i = self.choices.len();
            if i == 0 {
                self.last_action = None;
                self.more_actions = false;
                return None;
            }

            while i > 0 {
                i -= 1;
                let choice = &self.choices[i];
                let action_index = self.current_choice[i];
                let unit = &choice.unit;
                let action = &choice.actions[action_index];
                let usage = action.resource_usage(
                    unit,
                    self.game_state.get_physical_game_state(),
                    self.game_state.get_unit_type_table(),
                );

                if pa
                    .get_resource_usage()
                    .consistent_with(&usage, self.game_state)
                {
                    pa.get_resource_usage_mut().merge(&usage);
                    pa.add_unit_action(unit, action.clone());
                } else {
                    consistent = false;
                    break;
                }
            }

            self.increment_current_choice(i);
            if consistent {
                self.last_action = Some(pa.clone());
                self.generated += 1;
                return Some(pa);
            }

            if cut_off_time > 0 && count % 1000 == 0 && now_millis() > cut_off_time {
                self.last_action = None;
                return None;
            }
            count += 1;
        }
        self.last_action = None;
        None
    }

    /// Return a random legal player action, using the supplied RNG.
    pub fn get_random(&mut self, random: &mut JavaRandom) -> PlayerAction {
        let mut pa = PlayerAction::new();
        pa.set_resource_usage(self.base_ru.clone());
        for choice in &self.choices {
            let mut remaining = choice.actions.clone();
            let unit = &choice.unit;
            loop {
                let index = random.next_int_bound(remaining.len() as i32) as usize;
                let action = remaining.remove(index);
                let usage = action.resource_usage(
                    unit,
                    self.game_state.get_physical_game_state(),
                    self.game_state.get_unit_type_table(),
                );
                if pa
                    .get_resource_usage()
                    .consistent_with(&usage, self.game_state)
                {
                    pa.get_resource_usage_mut().merge(&usage);
                    pa.add_unit_action(unit, action);
                    break;
                }
            }
        }
        pa
    }

    /// Find the mixed-radix index of a player action, or -1.
    ///
    /// Java compares units by object identity. Rust identifies them by ID,
    /// which is equivalent for actions produced by this generator.
    pub fn get_action_index(&self, action: &PlayerAction) -> i64 {
        let mut choice = vec![0i64; self.choices.len()];
        for entry in &action.actions {
            let Some(index) = self
                .choices
                .iter()
                .position(|candidate| candidate.unit.id == entry.unit.id)
            else {
                return -1;
            };
            // Java uses `List.indexOf`, which returns -1 when absent.
            choice[index] = self.choices[index]
                .actions
                .iter()
                .position(|candidate| candidate == &entry.action)
                .map(|position| position as i64)
                .unwrap_or(-1);
        }

        let mut index = 0i64;
        let mut multiplier = 1i64;
        for (choice, size) in choice.iter().zip(&self.choice_sizes) {
            index += choice * multiplier;
            multiplier = multiplier.wrapping_mul(*size as i64);
        }
        index
    }
}

fn now_millis() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as i64)
        .unwrap_or(0)
}
