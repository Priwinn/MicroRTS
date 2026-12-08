//! `UnitAction`, `ResourceUsage` and `PlayerAction` — ported from `rts/`.
//!
//! All numeric constants, ETA rules and conflict rules match Java `master`.
//! In particular: NONE uses `parameter` as its duration, RETURN uses move time,
//! and only MOVE/PRODUCE reserve resources or positions.

use crate::engine::{GameState, PhysicalGameState, Unit};

pub const TYPE_NONE: i32 = 0;
pub const TYPE_MOVE: i32 = 1;
pub const TYPE_HARVEST: i32 = 2;
pub const TYPE_RETURN: i32 = 3;
pub const TYPE_PRODUCE: i32 = 4;
pub const TYPE_ATTACK_LOCATION: i32 = 5;
pub const NUMBER_OF_ACTION_TYPES: i32 = 6;

pub const DIRECTION_NONE: i32 = -1;
pub const DIRECTION_UP: i32 = 0;
pub const DIRECTION_RIGHT: i32 = 1;
pub const DIRECTION_DOWN: i32 = 2;
pub const DIRECTION_LEFT: i32 = 3;
pub const DIRECTION_OFFSET_X: [i32; 4] = [0, 1, 0, -1];
pub const DIRECTION_OFFSET_Y: [i32; 4] = [-1, 0, 1, 0];
pub const DIRECTION_NAMES: [&str; 4] = ["up", "right", "down", "left"];
pub const ACTION_NAMES: [&str; 6] = ["wait", "move", "harvest", "return", "produce", "attack_location"];

/// Mirrors `rts.UnitAction`. `unit_type` is a `UnitTypeTable` index; production
/// time and cost are captured at construction (the UTT is immutable in a game),
/// which avoids a table lookup on the hot path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitAction {
    pub type_: i32,
    pub parameter: i32,
    pub x: i32,
    pub y: i32,
    pub unit_type: Option<usize>,
    pub produce_time: i32,
    pub cost: i32,
}

impl Default for UnitAction {
    fn default() -> Self {
        Self::none()
    }
}

impl UnitAction {
    pub fn none() -> Self {
        Self {
            type_: TYPE_NONE,
            parameter: DIRECTION_NONE,
            x: 0,
            y: 0,
            unit_type: None,
            produce_time: 0,
            cost: 0,
        }
    }

    pub fn none_with_duration(duration: i32) -> Self {
        Self {
            parameter: duration,
            ..Self::none()
        }
    }

    pub fn direction(type_: i32, direction: i32) -> Self {
        Self {
            type_,
            parameter: direction,
            ..Self::none()
        }
    }

    pub fn attack(x: i32, y: i32) -> Self {
        Self {
            type_: TYPE_ATTACK_LOCATION,
            x,
            y,
            ..Self::none()
        }
    }

    pub fn produce(direction: i32, unit_type: usize, produce_time: i32, cost: i32) -> Self {
        Self {
            type_: TYPE_PRODUCE,
            parameter: direction,
            unit_type: Some(unit_type),
            produce_time,
            cost,
            ..Self::none()
        }
    }

    /// `UnitAction.ETA(Unit)`.
    pub fn eta(&self, unit: &Unit) -> i32 {
        match self.type_ {
            TYPE_NONE => self.parameter,
            TYPE_MOVE => unit.move_time,
            TYPE_ATTACK_LOCATION => unit.attack_time,
            TYPE_HARVEST => unit.harvest_time,
            TYPE_RETURN => unit.move_time,
            TYPE_PRODUCE => self.produce_time,
            _ => 0,
        }
    }

    /// `UnitAction.resourceUsage(Unit, PhysicalGameState)` — recomputed rather
    /// than memoized; for engine-generated actions the values are identical to
    /// Java's sticky `r_cache`.
    pub fn resource_usage(&self, unit: &Unit, pgs: &PhysicalGameState) -> ResourceUsage {
        let mut usage = ResourceUsage::default();
        match self.type_ {
            TYPE_MOVE | TYPE_PRODUCE => {
                if self.type_ == TYPE_PRODUCE {
                    if unit.player >= 0 {
                        usage.resources_used[unit.player as usize] += self.cost;
                    }
                }
                let mut position = unit.x + unit.y * pgs.width;
                match self.parameter {
                    DIRECTION_UP => position -= pgs.width,
                    DIRECTION_RIGHT => position += 1,
                    DIRECTION_DOWN => position += pgs.width,
                    DIRECTION_LEFT => position -= 1,
                    _ => {}
                }
                usage.positions_used.push(position);
            }
            _ => {}
        }
        usage
    }

    /// `UnitAction.execute(Unit, GameState)`, with the unit addressed by its
    /// stable slot so removals during a cycle do not disturb other assignments.
    pub fn execute(&self, slot: usize, gs: &mut GameState) {
        match self.type_ {
            TYPE_NONE => {}
            TYPE_MOVE => {
                let (dx, dy) = self.offset();
                let (x, y) = {
                    let u = &gs.pgs.units[slot];
                    (u.x + dx, u.y + dy)
                };
                gs.pgs.move_unit(slot, x, y);
            }
            TYPE_ATTACK_LOCATION => {
                let (min, max) = {
                    let u = &gs.pgs.units[slot];
                    let t = &gs.utt.unit_types[u.type_id];
                    (t.min_damage, t.max_damage)
                };
                let damage = if min == max {
                    min
                } else {
                    min + gs.damage_rng.next_int_bound(1 + (max - min))
                };
                if let Some(target) = gs.pgs.unit_at(self.x, self.y) {
                    let hp = gs.pgs.units[target].hitpoints.wrapping_sub(damage);
                    gs.pgs.units[target].hitpoints = hp;
                    if hp <= 0 {
                        gs.remove_unit(target);
                    }
                }
            }
            TYPE_HARVEST => {
                let (x, y, amount, can_harvest, resources) = {
                    let u = &gs.pgs.units[slot];
                    let t = &gs.utt.unit_types[u.type_id];
                    let (dx, dy) = self.offset();
                    (u.x + dx, u.y + dy, t.harvest_amount, t.can_harvest, u.resources)
                };
                if let Some(resource_slot) = gs.pgs.unit_at(x, y) {
                    let is_resource = gs.utt.unit_types[gs.pgs.units[resource_slot].type_id].is_resource;
                    if is_resource && can_harvest && resources == 0 {
                        let left = gs.pgs.units[resource_slot].resources.wrapping_sub(amount);
                        gs.pgs.units[resource_slot].resources = left;
                        if left <= 0 {
                            gs.remove_unit(resource_slot);
                        }
                        gs.pgs.units[slot].resources = amount;
                    }
                }
            }
            TYPE_RETURN => {
                let (x, y, carried, player) = {
                    let u = &gs.pgs.units[slot];
                    let (dx, dy) = self.offset();
                    (u.x + dx, u.y + dy, u.resources, u.player)
                };
                if let Some(base_slot) = gs.pgs.unit_at(x, y) {
                    let is_stockpile = gs.utt.unit_types[gs.pgs.units[base_slot].type_id].is_stockpile;
                    if is_stockpile && carried > 0 && player >= 0 {
                        gs.pgs.players[player as usize].resources += carried;
                        gs.pgs.units[slot].resources = 0;
                    }
                }
            }
            TYPE_PRODUCE => {
                let (x, y, player) = {
                    let u = &gs.pgs.units[slot];
                    let (dx, dy) = self.offset();
                    (u.x + dx, u.y + dy, u.player)
                };
                // Java allocates the global ID *before* the affordability check.
                let id = gs.pgs.next_id;
                gs.pgs.next_id += 1;
                let unit_type = self.unit_type.expect("PRODUCE without unit type");
                let new_unit = Unit::new_auto(player, unit_type, x, y, &gs.utt, id);
                if player >= 0 && gs.pgs.players[player as usize].resources - self.cost >= 0 {
                    gs.pgs.add_unit(new_unit);
                    gs.pgs.players[player as usize].resources -= self.cost;
                } else {
                    // Java logs to stderr and leaves the state otherwise unchanged.
                }
            }
            _ => {}
        }
    }

    fn offset(&self) -> (i32, i32) {
        if self.parameter >= 0 && (self.parameter as usize) < DIRECTION_OFFSET_X.len() {
            (
                DIRECTION_OFFSET_X[self.parameter as usize],
                DIRECTION_OFFSET_Y[self.parameter as usize],
            )
        } else {
            (0, 0)
        }
    }

    /// Java-style `toString`, useful when diffing action lists.
    pub fn display(&self, utt: &crate::types::UnitTypeTable) -> String {
        match self.type_ {
            TYPE_ATTACK_LOCATION => format!("attack_location({},{})", self.x, self.y),
            TYPE_NONE => format!("wait({})", self.parameter),
            _ => {
                let direction = if self.parameter >= 0 && (self.parameter as usize) < 4 {
                    DIRECTION_NAMES[self.parameter as usize]
                } else {
                    "?"
                };
                match self.unit_type {
                    Some(id) => format!(
                        "{}({},{})",
                        ACTION_NAMES[self.type_ as usize],
                        direction,
                        utt.unit_types[id].name
                    ),
                    None => format!("{}({})", ACTION_NAMES[self.type_ as usize], direction),
                }
            }
        }
    }
}

/// Mirrors `rts.ResourceUsage` (hardcoded to two players, as in Java).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResourceUsage {
    pub positions_used: Vec<i32>,
    pub resources_used: [i32; 2],
}

impl ResourceUsage {
    pub fn consistent_with(&self, other: &Self, gs: &GameState) -> bool {
        // Java uses `LinkedList.contains`; the reserved-position list is
        // normally 0-2 entries, so a linear scan avoids an allocation here.
        for position in &other.positions_used {
            if self.positions_used.contains(position) {
                return false;
            }
        }
        for i in 0..2 {
            if other.resources_used[i] == 0 {
                continue;
            }
            let total = self.resources_used[i] + other.resources_used[i];
            if total > 0 && total > gs.pgs.players[i].resources {
                return false;
            }
        }
        true
    }

    pub fn merge(&mut self, other: &Self) {
        self.positions_used.extend_from_slice(&other.positions_used);
        for i in 0..2 {
            self.resources_used[i] += other.resources_used[i];
        }
    }

    pub fn merge_into_new(&self, other: &Self) -> Self {
        let mut merged = self.clone();
        merged.merge(other);
        merged
    }
}

/// Mirrors `rts.PlayerAction`: pairs are kept in insertion order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlayerAction {
    pub entries: Vec<PlayerActionEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlayerActionEntry {
    pub unit: usize, // stable unit slot
    pub action: UnitAction,
}

impl PlayerAction {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, unit: usize, action: UnitAction) {
        self.entries.push(PlayerActionEntry { unit, action });
    }

    pub fn get_action(&self, unit: usize) -> Option<&UnitAction> {
        self.entries.iter().find(|e| e.unit == unit).map(|e| &e.action)
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn has_non_none_actions(&self) -> bool {
        self.entries.iter().any(|e| e.action.type_ != TYPE_NONE)
    }
}
