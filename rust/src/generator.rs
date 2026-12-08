//! Action generation, ported from `rts.units.Unit.getUnitActions` and
//! `rts.PlayerActionGenerator`.
//!
//! Ordering is part of the contract: attacks first (neighbour order up/right/
//! down/left, or unit-list order for long range), harvest/return, produce, move,
//! and an always-present NONE action last. `PlayerActionGenerator` applies the
//! choices in reverse unit order and increments the first unit fastest.

use crate::actions::{
    PlayerAction, ResourceUsage, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_RIGHT,
    DIRECTION_UP, TYPE_HARVEST, TYPE_MOVE, TYPE_PRODUCE, TYPE_RETURN,
};
use crate::engine::{GameState, TERRAIN_NONE, TERRAIN_WALL};
use crate::types::JavaRandom;

pub const MAX_ACTIONS: usize = 20_000;

/// `Unit.getUnitActions(GameState, int)`.
pub fn unit_actions(slot: usize, gs: &GameState, none_duration: i32) -> Vec<UnitAction> {
    let mut actions = Vec::new();
    let pgs = &gs.pgs;
    let unit = &pgs.units[slot];
    let (x, y, player) = (unit.x, unit.y, unit.player);
    let t = &gs.utt.unit_types[unit.type_id];

    // Java's neighbour scan: last matching unit wins.
    let mut uup = None;
    let mut uright = None;
    let mut udown = None;
    let mut uleft = None;
    for &other in &pgs.order {
        let u = &pgs.units[other];
        if u.x == x {
            if u.y == y - 1 {
                uup = Some(other);
            } else if u.y == y + 1 {
                udown = Some(other);
            }
        } else if u.y == y {
            if u.x == x - 1 {
                uleft = Some(other);
            } else if u.x == x + 1 {
                uright = Some(other);
            }
        }
    }

    if t.can_attack {
        if t.attack_range == 1 {
            let checks = [
                (y > 0, uup, DIRECTION_UP),
                (x < pgs.width - 1, uright, DIRECTION_RIGHT),
                (y < pgs.height - 1, udown, DIRECTION_DOWN),
                (x > 0, uleft, DIRECTION_LEFT),
            ];
            for (in_bounds, neighbour, _) in checks {
                if let Some(other) = neighbour {
                    let other_unit = &pgs.units[other];
                    if in_bounds && other_unit.player != player && other_unit.player >= 0 {
                        actions.push(UnitAction::attack(other_unit.x, other_unit.y));
                    }
                }
            }
        } else {
            let range_squared = t.attack_range * t.attack_range;
            for &other in &pgs.order {
                let u = &pgs.units[other];
                if u.player < 0 || u.player == player {
                    continue;
                }
                let dx = u.x - x;
                let dy = u.y - y;
                if dx * dx + dy * dy <= range_squared {
                    actions.push(UnitAction::attack(u.x, u.y));
                }
            }
        }
    }

    if t.can_harvest {
        if unit.resources == 0 {
            let checks = [
                (y > 0, uup, DIRECTION_UP),
                (x < pgs.width - 1, uright, DIRECTION_RIGHT),
                (y < pgs.height - 1, udown, DIRECTION_DOWN),
                (x > 0, uleft, DIRECTION_LEFT),
            ];
            for (in_bounds, neighbour, direction) in checks {
                if let Some(other) = neighbour {
                    if in_bounds && gs.utt.unit_types[pgs.units[other].type_id].is_resource {
                        actions.push(UnitAction::direction(TYPE_HARVEST, direction));
                    }
                }
            }
        }
        if unit.resources > 0 {
            let checks = [
                (y > 0, uup, DIRECTION_UP),
                (x < pgs.width - 1, uright, DIRECTION_RIGHT),
                (y < pgs.height - 1, udown, DIRECTION_DOWN),
                (x > 0, uleft, DIRECTION_LEFT),
            ];
            for (in_bounds, neighbour, direction) in checks {
                if let Some(other) = neighbour {
                    let other_unit = &pgs.units[other];
                    if in_bounds
                        && gs.utt.unit_types[other_unit.type_id].is_stockpile
                        && other_unit.player == player
                    {
                        actions.push(UnitAction::direction(TYPE_RETURN, direction));
                    }
                }
            }
        }
    }

    // Production is only offered when the player can afford the unit.
    if player >= 0 {
        let available = pgs.players[player as usize].resources;
        for &produced in &t.produces {
            let produced_type = &gs.utt.unit_types[produced];
            if available < produced_type.cost {
                continue;
            }
            let neighbours = [
                (y > 0, x, y - 1, DIRECTION_UP),
                (x < pgs.width - 1, x + 1, y, DIRECTION_RIGHT),
                (y < pgs.height - 1, x, y + 1, DIRECTION_DOWN),
                (x > 0, x - 1, y, DIRECTION_LEFT),
            ];
            for (in_bounds, tx, ty, direction) in neighbours {
                let terrain = if in_bounds {
                    pgs.get_terrain(tx, ty)
                } else {
                    TERRAIN_WALL
                };
                if terrain == TERRAIN_NONE && pgs.unit_at(tx, ty).is_none() {
                    actions.push(UnitAction::produce(
                        direction,
                        produced,
                        produced_type.produce_time,
                        produced_type.cost,
                    ));
                }
            }
        }
    }

    if t.can_move {
        let neighbours = [
            (y > 0, x, y - 1, uup, DIRECTION_UP),
            (x < pgs.width - 1, x + 1, y, uright, DIRECTION_RIGHT),
            (y < pgs.height - 1, x, y + 1, udown, DIRECTION_DOWN),
            (x > 0, x - 1, y, uleft, DIRECTION_LEFT),
        ];
        for (in_bounds, tx, ty, neighbour, direction) in neighbours {
            let terrain = if in_bounds {
                pgs.get_terrain(tx, ty)
            } else {
                TERRAIN_WALL
            };
            if terrain == TERRAIN_NONE && neighbour.is_none() {
                actions.push(UnitAction::direction(TYPE_MOVE, direction));
            }
        }
    }

    actions.push(UnitAction::none_with_duration(none_duration));
    actions
}

/// `Unit.canExecuteAction(UnitAction, GameState)`.
pub fn can_execute_action(slot: usize, action: &UnitAction, gs: &GameState) -> bool {
    let duration = action.eta(&gs.pgs.units[slot]);
    unit_actions(slot, gs, duration).contains(action)
}

/// Mirrors `rts.PlayerActionGenerator`.
pub struct PlayerActionGenerator<'a> {
    gs: &'a GameState,
    player: i32,
    base_usage: ResourceUsage,
    choices: Vec<(usize, Vec<UnitAction>)>,
    choice_sizes: Vec<usize>,
    current: Vec<usize>,
    /// Scratch space reused across candidates to avoid per-candidate allocation.
    chosen: Vec<usize>,
    usage_buffer: ResourceUsage,
    more_actions: bool,
    pub generated: u64,
    pub size: u64,
}

impl<'a> PlayerActionGenerator<'a> {
    pub fn new(gs: &'a GameState, player: i32, none_duration: i32) -> Result<Self, String> {
        let mut base_usage = ResourceUsage::default();
        for &slot in &gs.pgs.order {
            if let Some(assignment) = gs.get_assignment(slot) {
                let usage = assignment.action.resource_usage(&gs.pgs.units[slot], &gs.pgs);
                base_usage.merge(&usage);
            }
        }

        let mut choices = Vec::new();
        let mut size = 1u64;
        for &slot in &gs.pgs.order {
            if gs.pgs.units[slot].player == player && gs.get_assignment(slot).is_none() {
                let actions = unit_actions(slot, gs, none_duration);
                choices.push((slot, actions));
                let count = choices.last().unwrap().1.len() as u64;
                size = size.saturating_mul(count);
            }
        }
        if choices.is_empty() {
            return Err(format!(
                "Move generator for player {player} created with no units that can execute actions!"
            ));
        }
        let choice_count = choices.len();
        let choice_sizes = choices.iter().map(|(_, a)| a.len()).collect();
        let current = vec![0; choice_count];
        let mut usage_buffer = base_usage.clone();
        usage_buffer.positions_used.reserve(choice_count);
        Ok(Self {
            gs,
            player,
            base_usage,
            choices,
            choice_sizes,
            current,
            chosen: vec![0; choice_count],
            usage_buffer,
            more_actions: true,
            generated: 0,
            size,
        })
    }

    pub fn player(&self) -> i32 {
        self.player
    }

    fn increment_current_choice(&mut self, start: usize) {
        for i in 0..start {
            self.current[i] = 0;
        }
        self.current[start] += 1;
        if self.current[start] >= self.choice_sizes[start] {
            if start + 1 < self.current.len() {
                self.increment_current_choice(start + 1);
            } else {
                self.more_actions = false;
            }
        }
    }

    /// Advance to the next consistent combination and record its choice indices.
    ///
    /// The conflict check is performed directly against a reusable buffer, so
    /// rejected candidates never allocate a `PlayerAction`. This is equivalent
    /// to `ResourceUsage.consistentWith` followed by `merge` for every choice.
    fn advance(&mut self) -> bool {
        while self.more_actions {
            let mut consistent = true;
            let base = &self.base_usage;
            let usage = &mut self.usage_buffer;
            usage.positions_used.clear();
            usage.positions_used.extend_from_slice(&base.positions_used);
            usage.resources_used = base.resources_used;
            let mut i = self.choices.len();

            while i > 0 {
                i -= 1;
                let (slot, actions) = &self.choices[i];
                let action = &actions[self.current[i]];
                let unit = &self.gs.pgs.units[*slot];

                // Only MOVE and PRODUCE reserve anything (see UnitAction.resourceUsage).
                if action.type_ == TYPE_MOVE || action.type_ == TYPE_PRODUCE {
                    let mut position = unit.x + unit.y * self.gs.pgs.width;
                    match action.parameter {
                        0 => position -= self.gs.pgs.width,
                        1 => position += 1,
                        2 => position += self.gs.pgs.width,
                        3 => position -= 1,
                        _ => {}
                    }
                    if usage.positions_used.contains(&position) {
                        consistent = false;
                        break;
                    }
                    let cost = if action.type_ == TYPE_PRODUCE {
                        action.cost
                    } else {
                        0
                    };
                    if cost != 0 && unit.player >= 0 {
                        let total = usage.resources_used[unit.player as usize] + cost;
                        if total > 0 && total > self.gs.pgs.players[unit.player as usize].resources {
                            consistent = false;
                            break;
                        }
                    }
                    usage.positions_used.push(position);
                    if cost != 0 && unit.player >= 0 {
                        usage.resources_used[unit.player as usize] += cost;
                    }
                }
                self.chosen[i] = self.current[i];
            }

            self.increment_current_choice(i);
            if consistent {
                self.generated += 1;
                return true;
            }
        }
        false
    }

    fn materialize(&self) -> PlayerAction {
        // Java adds pairs in reverse unit order.
        let mut pa = PlayerAction::new();
        for index in (0..self.choices.len()).rev() {
            let slot = self.choices[index].0;
            let action = self.choices[index].1[self.chosen[index]].clone();
            pa.add(slot, action);
        }
        pa
    }

    /// `PlayerActionGenerator.getNextAction(0)` (no time cutoff).
    pub fn next_action(&mut self) -> Option<PlayerAction> {
        if self.advance() {
            Some(self.materialize())
        } else {
            None
        }
    }

    /// Restart enumeration from the first combination.
    pub fn reset(&mut self) {
        self.current.fill(0);
        self.more_actions = true;
        self.generated = 0;
    }

    /// Equivalent to Java's `all.get(rng.nextInt(all.size()))` where `all` is
    /// the capped list returned by repeated `getNextAction(0)` calls, but only
    /// materializes the selected action. O(count + index) in conflict checks.
    pub fn select_one(&mut self, rng: &mut JavaRandom, cap: usize) -> Option<PlayerAction> {
        let mut count = 0usize;
        while count < cap && self.advance() {
            count += 1;
        }
        if count == 0 {
            return None;
        }
        let index = rng.next_int_bound(count as i32) as usize;
        self.reset();
        for _ in 0..index {
            if !self.advance() {
                return None;
            }
        }
        if self.advance() {
            Some(self.materialize())
        } else {
            None
        }
    }

    /// Collect all valid actions, with the same cap as the golden generator.
    pub fn collect_all(&mut self) -> Vec<PlayerAction> {
        let mut all = Vec::new();
        while let Some(pa) = self.next_action() {
            all.push(pa);
            if all.len() >= MAX_ACTIONS {
                break;
            }
        }
        all
    }

    /// Mixed-radix index, mirroring `getActionIndex` (choice 0 least significant).
    pub fn action_index(&self, action: &PlayerAction) -> i64 {
        let mut choices = vec![-1i64; self.choices.len()];
        for entry in &action.entries {
            let idx = match self.choices.iter().position(|(slot, _)| *slot == entry.unit) {
                Some(idx) => idx,
                None => return -1,
            };
            choices[idx] = self.choices[idx]
                .1
                .iter()
                .position(|a| a == &entry.action)
                .map(|p| p as i64)
                .unwrap_or(-1);
        }
        let mut index = 0i64;
        let mut multiplier = 1i64;
        for (i, choice) in choices.iter().enumerate() {
            index += choice * multiplier;
            multiplier *= self.choice_sizes[i] as i64;
        }
        index
    }
}

/// Helper used by golden tests: encode an action using the golden file's textual
/// unit type convention (`-` when no type is attached).
pub fn action_tuple(gs: &GameState, slot: usize, action: &UnitAction) -> (i64, i32, i32, i32, i32, String) {
    let type_name = action
        .unit_type
        .map(|id| gs.utt.unit_types[id].name.clone())
        .unwrap_or_else(|| "-".to_string());
    (
        gs.pgs.units[slot].id,
        action.type_,
        action.parameter,
        action.x,
        action.y,
        type_name,
    )
}

