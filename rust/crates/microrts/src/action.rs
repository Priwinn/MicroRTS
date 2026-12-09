//! Actions and action generation (`rts.UnitAction`, `rts.ResourceUsage`,
//! `rts.PlayerAction`, `rts.PlayerActionGenerator`).

use crate::error::{Error, Result};
use crate::json;
use crate::pgs::{PhysicalGameState, TERRAIN_NONE, TERRAIN_WALL};
use crate::rng;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};
use crate::xml::{self, XmlWriter};
use serde_json::Value;
use std::time::Instant;

pub const TYPE_NONE: i32 = 0;
pub const TYPE_MOVE: i32 = 1;
pub const TYPE_HARVEST: i32 = 2;
pub const TYPE_RETURN: i32 = 3;
pub const TYPE_PRODUCE: i32 = 4;
pub const TYPE_ATTACK_LOCATION: i32 = 5;
pub const NUMBER_OF_ACTION_TYPES: i32 = 6;

pub const ACTION_NAMES: [&str; 6] = [
    "wait",
    "move",
    "harvest",
    "return",
    "produce",
    "attack_location",
];

pub const DIRECTION_NONE: i32 = -1;
pub const DIRECTION_UP: i32 = 0;
pub const DIRECTION_RIGHT: i32 = 1;
pub const DIRECTION_DOWN: i32 = 2;
pub const DIRECTION_LEFT: i32 = 3;

pub const DIRECTION_OFFSET_X: [i32; 4] = [0, 1, 0, -1];
pub const DIRECTION_OFFSET_Y: [i32; 4] = [-1, 0, 1, 0];
pub const DIRECTION_NAMES: [&str; 4] = ["up", "right", "down", "left"];

/// A unit action (`rts.UnitAction`).
#[derive(Clone, Debug)]
pub struct UnitAction {
    pub action_type: i32,
    pub parameter: i32,
    pub x: i32,
    pub y: i32,
    pub unit_type: Option<UnitTypeId>,
}

/// The map cell and resource totals reserved by one unit action.
///
/// `UnitAction::resource_usage` returns a `ResourceUsage`, whose
/// `positions_used: Vec<usize>` heap-allocates for every move/produce action.
/// Simulation hot loops only need the values, so they build this stack form
/// instead and avoid the allocation. At most one cell is ever reserved by one
/// action, which is what makes the compact representation possible.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActionReservation {
    pub position: Option<usize>,
    pub resources_used: [i32; 2],
}

impl ActionReservation {
    /// Equivalent to `ResourceUsage::consistent_with` when both sides are
    /// single-action reservations. `self` plays the role of the accumulated
    /// usage and `another` of the candidate action.
    pub fn consistent_with(&self, another: &ActionReservation, pgs: &PhysicalGameState) -> bool {
        if self.position.is_some() && self.position == another.position {
            return false;
        }
        for i in 0..2 {
            if another.resources_used[i] == 0 {
                continue;
            }
            let total = self.resources_used[i] + another.resources_used[i];
            let available = pgs.players.get(i).map(|p| p.resources).unwrap_or(0);
            if total > 0 && total > available {
                return false;
            }
        }
        true
    }

    /// Equivalent to `ResourceUsage::consistent_with` with this reservation as
    /// `self` and an accumulated usage as `another`.
    #[inline]
    pub fn consistent_with_usage(
        &self,
        accumulated: &ResourceUsage,
        pgs: &PhysicalGameState,
    ) -> bool {
        if let Some(position) = self.position {
            if accumulated.positions_used.contains(&position) {
                return false;
            }
        }
        for i in 0..2 {
            if accumulated.resources_used[i] == 0 {
                continue;
            }
            let total = self.resources_used[i] + accumulated.resources_used[i];
            let available = pgs.players.get(i).map(|p| p.resources).unwrap_or(0);
            if total > 0 && total > available {
                return false;
            }
        }
        true
    }
}

impl UnitAction {
    /// Earliest legal actions include a `.max(0)` clamp on the moved-to cell,
    /// so both this and `resource_usage` share the same position computation.
    #[inline]
    fn reserved_position(unit: &Unit, parameter: i32, pgs: &PhysicalGameState) -> usize {
        let mut pos = unit.x + unit.y * pgs.width();
        match parameter {
            DIRECTION_UP => pos -= pgs.width(),
            DIRECTION_RIGHT => pos += 1,
            DIRECTION_DOWN => pos += pgs.width(),
            DIRECTION_LEFT => pos -= 1,
            _ => {}
        }
        pos.max(0) as usize
    }

    /// Stack form of `resource_usage`, used by allocation-sensitive callers.
    #[inline]
    pub fn reservation(
        &self,
        unit: &Unit,
        pgs: &PhysicalGameState,
        utt: &UnitTypeTable,
    ) -> ActionReservation {
        let mut reservation = ActionReservation::default();
        match self.action_type {
            TYPE_MOVE => {
                reservation.position = Some(Self::reserved_position(unit, self.parameter, pgs));
            }
            TYPE_PRODUCE => {
                let tid = self.unit_type.expect("produce action without unit type");
                reservation.resources_used[unit.player as usize] += utt.unit_types[tid].cost;
                reservation.position = Some(Self::reserved_position(unit, self.parameter, pgs));
            }
            _ => {}
        }
        reservation
    }

    /// Java caches this in `r_cache`. The value is a pure function of the action,
    /// unit and map, so Rust recomputes it and avoids mutable aliasing.
    pub fn resource_usage(
        &self,
        unit: &Unit,
        pgs: &PhysicalGameState,
        utt: &UnitTypeTable,
    ) -> ResourceUsage {
        let reservation = self.reservation(unit, pgs, utt);
        let mut ru = ResourceUsage {
            positions_used: Vec::new(),
            resources_used: reservation.resources_used,
        };
        if let Some(position) = reservation.position {
            ru.positions_used.push(position);
        }
        ru
    }

    pub fn new(action_type: i32) -> Self {
        UnitAction {
            action_type,
            parameter: DIRECTION_NONE,
            x: 0,
            y: 0,
            unit_type: None,
        }
    }

    pub fn with_parameter(action_type: i32, parameter: i32) -> Self {
        UnitAction {
            action_type,
            parameter,
            x: 0,
            y: 0,
            unit_type: None,
        }
    }

    pub fn with_unit_type(action_type: i32, parameter: i32, unit_type: UnitTypeId) -> Self {
        UnitAction {
            action_type,
            parameter,
            x: 0,
            y: 0,
            unit_type: Some(unit_type),
        }
    }

    pub fn attack_location(x: i32, y: i32) -> Self {
        UnitAction {
            action_type: TYPE_ATTACK_LOCATION,
            parameter: DIRECTION_NONE,
            x,
            y,
            unit_type: None,
        }
    }

    pub fn none(duration: i32) -> Self {
        UnitAction::with_parameter(TYPE_NONE, duration)
    }

    /// Java's `equals` deliberately compares only the fields relevant to each
    /// action type.
    pub fn java_eq(&self, other: &UnitAction) -> bool {
        if self.action_type != other.action_type {
            return false;
        }
        match self.action_type {
            TYPE_NONE | TYPE_MOVE | TYPE_HARVEST | TYPE_RETURN => self.parameter == other.parameter,
            TYPE_ATTACK_LOCATION => self.x == other.x && self.y == other.y,
            _ => self.parameter == other.parameter && self.unit_type == other.unit_type,
        }
    }

    pub fn get_type(&self) -> i32 {
        self.action_type
    }

    pub fn clear_resource_usage_cache(&mut self) {
        // Rust does not cache resource usage; this method exists for API parity.
    }

    pub fn get_action_name(&self) -> &'static str {
        ACTION_NAMES
            .get(self.action_type as usize)
            .copied()
            .unwrap_or("?")
    }

    pub fn get_direction(&self) -> i32 {
        self.parameter
    }

    pub fn eta(&self, unit: &Unit, utt: &UnitTypeTable) -> i32 {
        let ut = &utt.unit_types[unit.type_id];
        match self.action_type {
            TYPE_NONE => self.parameter,
            TYPE_MOVE => ut.move_time,
            TYPE_ATTACK_LOCATION => ut.attack_time,
            TYPE_HARVEST => ut.harvest_time,
            TYPE_RETURN => ut.move_time,
            TYPE_PRODUCE => {
                let tid = self.unit_type.expect("produce action without unit type");
                utt.unit_types[tid].produce_time
            }
            _ => 0,
        }
    }

    /// Executes the action on a unit that has already been detached from `pgs`.
    /// The caller reinserts the unit afterwards; this avoids aliasing while
    /// preserving Java's behavior for actions that inspect the map.
    /// Returns the index of a unit removed from `pgs`, if any. The caller uses it
    /// to reinsert a detached source unit at the correct list position.
    pub fn execute_on(
        &self,
        unit: &mut Unit,
        pgs: &mut PhysicalGameState,
        utt: &UnitTypeTable,
    ) -> Result<Option<usize>> {
        let mut removed_index = None;
        match self.action_type {
            TYPE_NONE => {}
            TYPE_MOVE => match self.parameter {
                DIRECTION_UP => unit.y -= 1,
                DIRECTION_RIGHT => unit.x += 1,
                DIRECTION_DOWN => unit.y += 1,
                DIRECTION_LEFT => unit.x -= 1,
                _ => {}
            },
            TYPE_ATTACK_LOCATION => {
                if let Some(target_slot) = pgs.get_unit_at(self.x, self.y).map(|u| u.slot) {
                    let ut = &utt.unit_types[unit.type_id];
                    let damage = if ut.min_damage == ut.max_damage {
                        ut.min_damage
                    } else {
                        ut.min_damage + rng::damage_next_int(1 + (ut.max_damage - ut.min_damage))
                    };
                    let target_index = pgs.index_of_slot(target_slot).unwrap();
                    pgs.units[target_index].hitpoints -= damage;
                    if pgs.units[target_index].hitpoints <= 0 {
                        pgs.remove_unit(target_slot);
                        removed_index = Some(target_index);
                    }
                }
            }
            TYPE_HARVEST => {
                let target_pos = match self.parameter {
                    DIRECTION_UP => Some((unit.x, unit.y - 1)),
                    DIRECTION_RIGHT => Some((unit.x + 1, unit.y)),
                    DIRECTION_DOWN => Some((unit.x, unit.y + 1)),
                    DIRECTION_LEFT => Some((unit.x - 1, unit.y)),
                    _ => None,
                };
                if let Some((x, y)) = target_pos {
                    if let Some(target) = pgs.get_unit_at(x, y) {
                        let target_slot = target.slot;
                        let target_is_resource = utt.unit_types[target.type_id].is_resource;
                        let source_type = &utt.unit_types[unit.type_id];
                        if target_is_resource && source_type.can_harvest && unit.resources == 0 {
                            let amount = source_type.harvest_amount;
                            let target_index = pgs.index_of_slot(target_slot).unwrap();
                            pgs.units[target_index].resources -= amount;
                            if pgs.units[target_index].resources <= 0 {
                                pgs.remove_unit(target_slot);
                                removed_index = Some(target_index);
                            }
                            unit.resources = amount;
                        }
                    }
                }
            }
            TYPE_RETURN => {
                let base_pos = match self.parameter {
                    DIRECTION_UP => Some((unit.x, unit.y - 1)),
                    DIRECTION_RIGHT => Some((unit.x + 1, unit.y)),
                    DIRECTION_DOWN => Some((unit.x, unit.y + 1)),
                    DIRECTION_LEFT => Some((unit.x - 1, unit.y)),
                    _ => None,
                };
                if let Some((x, y)) = base_pos {
                    if let Some(base) = pgs.get_unit_at(x, y) {
                        let is_stockpile = utt.unit_types[base.type_id].is_stockpile;
                        if is_stockpile && unit.resources > 0 {
                            if let Some(p) = pgs.get_player_mut(unit.player) {
                                p.resources += unit.resources;
                            }
                            unit.resources = 0;
                        }
                    }
                }
            }
            TYPE_PRODUCE => {
                let tid = self.unit_type.expect("produce action without unit type");
                let mut target_x = unit.x;
                let mut target_y = unit.y;
                match self.parameter {
                    DIRECTION_UP => target_y -= 1,
                    DIRECTION_RIGHT => target_x += 1,
                    DIRECTION_DOWN => target_y += 1,
                    DIRECTION_LEFT => target_x -= 1,
                    _ => {}
                }
                let type_hp = utt.unit_types[tid].hp;
                // Java constructs the unit first, which consumes an ID even when
                // the production is rejected.
                let new_unit = Unit::new(unit.player, tid, type_hp, target_x, target_y, 0);
                let cost = new_unit_cost(&new_unit, utt);
                let player_resources = pgs
                    .get_player(unit.player)
                    .map(|p| p.resources)
                    .unwrap_or(0);
                if player_resources - cost >= 0 {
                    pgs.add_unit(new_unit)?;
                    if let Some(p) = pgs.get_player_mut(unit.player) {
                        p.resources -= cost;
                    }
                } else {
                    // Java prints to stderr and leaves the state untouched.
                    eprintln!(
                        "Illegal action attempted ({self})! Resources of player {} would have been negative!",
                        unit.player
                    );
                }
            }
            _ => {}
        }
        Ok(removed_index)
    }

    pub fn to_xml_named(&self, w: &mut XmlWriter, utt: &UnitTypeTable) {
        let mut attrs = format!("type=\"{}\" ", self.action_type);
        if self.action_type == TYPE_ATTACK_LOCATION {
            attrs.push_str(&format!("x=\"{}\" y=\"{}\"", self.x, self.y));
        } else {
            if self.parameter != DIRECTION_NONE {
                attrs.push_str(&format!("parameter=\"{}\"", self.parameter));
                if self.unit_type.is_some() {
                    attrs.push(' ');
                }
            }
            if let Some(tid) = self.unit_type {
                attrs.push_str(&format!("unitType=\"{}\"", utt.unit_types[tid].name));
            }
        }
        w.open_attrs("UnitAction", &attrs);
        w.close("UnitAction");
    }

    pub fn to_json(&self, out: &mut String, utt: &UnitTypeTable) {
        out.push_str("{\"type\":");
        out.push_str(&self.action_type.to_string());
        if self.action_type == TYPE_ATTACK_LOCATION {
            out.push_str(", \"x\":");
            out.push_str(&self.x.to_string());
            out.push_str(",\"y\":");
            out.push_str(&self.y.to_string());
        } else {
            if self.parameter != DIRECTION_NONE {
                out.push_str(", \"parameter\":");
                out.push_str(&self.parameter.to_string());
            }
            if let Some(tid) = self.unit_type {
                out.push_str(", \"unitType\":");
                out.push_str(&json::string(&utt.unit_types[tid].name));
            }
        }
        out.push('}');
    }

    pub fn from_xml_node(n: roxmltree::Node<'_, '_>, utt: &UnitTypeTable) -> Result<Self> {
        let mut ua = UnitAction::new(xml::attr_i32(n, "type")?);
        if let Some(v) = n.attribute("parameter") {
            ua.parameter = v
                .parse()
                .map_err(|_| Error::Xml("invalid parameter".to_string()))?;
        }
        if let Some(v) = n.attribute("x") {
            ua.x = v.parse().map_err(|_| Error::Xml("invalid x".to_string()))?;
        }
        if let Some(v) = n.attribute("y") {
            ua.y = v.parse().map_err(|_| Error::Xml("invalid y".to_string()))?;
        }
        if let Some(name) = n.attribute("unitType") {
            ua.unit_type = Some(utt.get_unit_type_id(name)?);
        }
        Ok(ua)
    }

    pub fn from_json_value(v: &Value, utt: &UnitTypeTable) -> Result<Self> {
        let mut ua = UnitAction::new(json::get_i32(v, "type", TYPE_NONE)?);
        ua.parameter = json::get_i32(v, "parameter", DIRECTION_NONE)?;
        ua.x = json::get_i32(v, "x", DIRECTION_NONE)?;
        ua.y = json::get_i32(v, "y", DIRECTION_NONE)?;
        if let Some(name) = json::get_str_opt(v, "unitType") {
            ua.unit_type = Some(utt.get_unit_type_id(name)?);
        }
        Ok(ua)
    }

    /// Vector representation documented in `UnitAction.fromVectorAction`.
    pub fn from_vector_action(
        action: &[i32],
        utt: &UnitTypeTable,
        unit: &Unit,
        max_attack_range: i32,
    ) -> UnitAction {
        let action_type = action[1];
        let mut ua = UnitAction::new(action_type);
        let center = max_attack_range / 2;
        match action_type {
            TYPE_NONE => {}
            TYPE_MOVE => ua.parameter = action[2],
            TYPE_HARVEST => ua.parameter = action[3],
            TYPE_RETURN => ua.parameter = action[4],
            TYPE_PRODUCE => {
                ua.parameter = action[5];
                let tid = action[6] as usize;
                assert!(tid < utt.unit_types.len());
                ua.unit_type = Some(tid);
            }
            TYPE_ATTACK_LOCATION => {
                let relative_x = action[7] % max_attack_range - center;
                let relative_y = action[7] / max_attack_range - center;
                ua.x = unit.x + relative_x;
                ua.y = unit.y + relative_y;
            }
            _ => {}
        }
        ua
    }

    pub fn get_valid_action_array(
        unit: &Unit,
        pgs: &PhysicalGameState,
        utt: &UnitTypeTable,
        mask: &mut [i32],
        max_attack_range: i32,
        idx_offset: usize,
    ) {
        let uas = unit.get_unit_actions(pgs, utt, 10);
        let center = max_attack_range / 2;
        let num_unit_types = utt.unit_types.len() as i32;
        for ua in uas {
            mask[idx_offset + ua.action_type as usize] = 1;
            match ua.action_type {
                TYPE_NONE => {}
                TYPE_MOVE => {
                    mask[idx_offset + NUMBER_OF_ACTION_TYPES as usize + ua.parameter as usize] = 1;
                }
                TYPE_HARVEST => {
                    mask[idx_offset
                        + NUMBER_OF_ACTION_TYPES as usize
                        + 4
                        + ua.parameter as usize] = 1;
                }
                TYPE_RETURN => {
                    mask[idx_offset
                        + NUMBER_OF_ACTION_TYPES as usize
                        + 4
                        + 4
                        + ua.parameter as usize] = 1;
                }
                TYPE_PRODUCE => {
                    mask[idx_offset
                        + NUMBER_OF_ACTION_TYPES as usize
                        + 4
                        + 4
                        + 4
                        + ua.parameter as usize] = 1;
                    let tid = ua.unit_type.unwrap() as i32;
                    mask[idx_offset
                        + NUMBER_OF_ACTION_TYPES as usize
                        + 4
                        + 4
                        + 4
                        + 4
                        + tid as usize] = 1;
                }
                TYPE_ATTACK_LOCATION => {
                    let relative_x = ua.x - unit.x;
                    let relative_y = ua.y - unit.y;
                    mask[idx_offset
                        + NUMBER_OF_ACTION_TYPES as usize
                        + 4
                        + 4
                        + 4
                        + 4
                        + num_unit_types as usize
                        + ((center + relative_y) * max_attack_range + (center + relative_x))
                            as usize] = 1;
                }
                _ => {}
            }
        }
    }
}

impl PartialEq for UnitAction {
    fn eq(&self, other: &Self) -> bool {
        self.java_eq(other)
    }
}

impl Eq for UnitAction {}

impl Unit {
    pub fn get_unit_actions(
        &self,
        pgs: &PhysicalGameState,
        utt: &UnitTypeTable,
        none_duration: i32,
    ) -> Vec<UnitAction> {
        let mut actions = Vec::with_capacity(16);
        let player = pgs
            .get_player(self.player)
            .expect("unit with invalid player");
        let ut = &utt.unit_types[self.type_id];

        let mut uup: Option<&Unit> = None;
        let mut uright: Option<&Unit> = None;
        let mut udown: Option<&Unit> = None;
        let mut uleft: Option<&Unit> = None;
        for u in &pgs.units {
            if u.x == self.x {
                if u.y == self.y - 1 {
                    uup = Some(u);
                } else if u.y == self.y + 1 {
                    udown = Some(u);
                }
            } else if u.y == self.y {
                if u.x == self.x - 1 {
                    uleft = Some(u);
                } else if u.x == self.x + 1 {
                    uright = Some(u);
                }
            }
        }

        if ut.can_attack {
            if ut.attack_range == 1 {
                if self.y > 0 {
                    if let Some(u) = uup {
                        if u.player != self.player && u.player >= 0 {
                            actions.push(UnitAction::attack_location(u.x, u.y));
                        }
                    }
                }
                if self.x < pgs.width() - 1 {
                    if let Some(u) = uright {
                        if u.player != self.player && u.player >= 0 {
                            actions.push(UnitAction::attack_location(u.x, u.y));
                        }
                    }
                }
                if self.y < pgs.height() - 1 {
                    if let Some(u) = udown {
                        if u.player != self.player && u.player >= 0 {
                            actions.push(UnitAction::attack_location(u.x, u.y));
                        }
                    }
                }
                if self.x > 0 {
                    if let Some(u) = uleft {
                        if u.player != self.player && u.player >= 0 {
                            actions.push(UnitAction::attack_location(u.x, u.y));
                        }
                    }
                }
            } else {
                let sqrange = ut.attack_range * ut.attack_range;
                for u in &pgs.units {
                    if u.player < 0 || u.player == self.player {
                        continue;
                    }
                    let sq_dx = (u.x - self.x) * (u.x - self.x);
                    let sq_dy = (u.y - self.y) * (u.y - self.y);
                    if sq_dx + sq_dy <= sqrange {
                        actions.push(UnitAction::attack_location(u.x, u.y));
                    }
                }
            }
        }

        if ut.can_harvest {
            if self.resources == 0 {
                if self.y > 0 {
                    if let Some(u) = uup {
                        if utt.unit_types[u.type_id].is_resource {
                            actions.push(UnitAction::with_parameter(TYPE_HARVEST, DIRECTION_UP));
                        }
                    }
                }
                if self.x < pgs.width() - 1 {
                    if let Some(u) = uright {
                        if utt.unit_types[u.type_id].is_resource {
                            actions.push(UnitAction::with_parameter(TYPE_HARVEST, DIRECTION_RIGHT));
                        }
                    }
                }
                if self.y < pgs.height() - 1 {
                    if let Some(u) = udown {
                        if utt.unit_types[u.type_id].is_resource {
                            actions.push(UnitAction::with_parameter(TYPE_HARVEST, DIRECTION_DOWN));
                        }
                    }
                }
                if self.x > 0 {
                    if let Some(u) = uleft {
                        if utt.unit_types[u.type_id].is_resource {
                            actions.push(UnitAction::with_parameter(TYPE_HARVEST, DIRECTION_LEFT));
                        }
                    }
                }
            }
            if self.resources > 0 {
                if self.y > 0 {
                    if let Some(u) = uup {
                        if utt.unit_types[u.type_id].is_stockpile && u.player == self.player {
                            actions.push(UnitAction::with_parameter(TYPE_RETURN, DIRECTION_UP));
                        }
                    }
                }
                if self.x < pgs.width() - 1 {
                    if let Some(u) = uright {
                        if utt.unit_types[u.type_id].is_stockpile && u.player == self.player {
                            actions.push(UnitAction::with_parameter(TYPE_RETURN, DIRECTION_RIGHT));
                        }
                    }
                }
                if self.y < pgs.height() - 1 {
                    if let Some(u) = udown {
                        if utt.unit_types[u.type_id].is_stockpile && u.player == self.player {
                            actions.push(UnitAction::with_parameter(TYPE_RETURN, DIRECTION_DOWN));
                        }
                    }
                }
                if self.x > 0 {
                    if let Some(u) = uleft {
                        if utt.unit_types[u.type_id].is_stockpile && u.player == self.player {
                            actions.push(UnitAction::with_parameter(TYPE_RETURN, DIRECTION_LEFT));
                        }
                    }
                }
            }
        }

        let tup = if self.y > 0 {
            pgs.get_terrain(self.x, self.y - 1)
        } else {
            TERRAIN_WALL
        };
        let tright = if self.x < pgs.width() - 1 {
            pgs.get_terrain(self.x + 1, self.y)
        } else {
            TERRAIN_WALL
        };
        let tdown = if self.y < pgs.height() - 1 {
            pgs.get_terrain(self.x, self.y + 1)
        } else {
            TERRAIN_WALL
        };
        let tleft = if self.x > 0 {
            pgs.get_terrain(self.x - 1, self.y)
        } else {
            TERRAIN_WALL
        };

        for target_id in &ut.produces {
            let target = &utt.unit_types[*target_id];
            if player.resources >= target.cost {
                if tup == TERRAIN_NONE && uup.is_none() {
                    actions.push(UnitAction::with_unit_type(
                        TYPE_PRODUCE,
                        DIRECTION_UP,
                        *target_id,
                    ));
                }
                if tright == TERRAIN_NONE && uright.is_none() {
                    actions.push(UnitAction::with_unit_type(
                        TYPE_PRODUCE,
                        DIRECTION_RIGHT,
                        *target_id,
                    ));
                }
                if tdown == TERRAIN_NONE && udown.is_none() {
                    actions.push(UnitAction::with_unit_type(
                        TYPE_PRODUCE,
                        DIRECTION_DOWN,
                        *target_id,
                    ));
                }
                if tleft == TERRAIN_NONE && uleft.is_none() {
                    actions.push(UnitAction::with_unit_type(
                        TYPE_PRODUCE,
                        DIRECTION_LEFT,
                        *target_id,
                    ));
                }
            }
        }

        if ut.can_move {
            if tup == TERRAIN_NONE && uup.is_none() {
                actions.push(UnitAction::with_parameter(TYPE_MOVE, DIRECTION_UP));
            }
            if tright == TERRAIN_NONE && uright.is_none() {
                actions.push(UnitAction::with_parameter(TYPE_MOVE, DIRECTION_RIGHT));
            }
            if tdown == TERRAIN_NONE && udown.is_none() {
                actions.push(UnitAction::with_parameter(TYPE_MOVE, DIRECTION_DOWN));
            }
            if tleft == TERRAIN_NONE && uleft.is_none() {
                actions.push(UnitAction::with_parameter(TYPE_MOVE, DIRECTION_LEFT));
            }
        }

        actions.push(UnitAction::none(none_duration));
        actions
    }

    pub fn can_execute_action(
        &self,
        ua: &UnitAction,
        pgs: &PhysicalGameState,
        utt: &UnitTypeTable,
    ) -> bool {
        self.get_unit_actions(pgs, utt, ua.eta(self, utt))
            .iter()
            .any(|candidate| candidate.java_eq(ua))
    }
}

impl std::fmt::Display for UnitAction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = format!("{}(", self.get_action_name());
        match self.action_type {
            TYPE_ATTACK_LOCATION => {
                s.push_str(&format!("{},{}", self.x, self.y));
            }
            TYPE_NONE => {
                s.push_str(&self.parameter.to_string());
            }
            _ => {
                if self.parameter != DIRECTION_NONE {
                    if let Some(name) = DIRECTION_NAMES.get(self.parameter as usize) {
                        s.push_str(name);
                    }
                }
                if self.parameter != DIRECTION_NONE && self.unit_type.is_some() {
                    s.push(',');
                }
                if let Some(tid) = self.unit_type {
                    s.push_str(&format!("type#{tid}"));
                }
            }
        }
        s.push(')');
        f.write_str(&s)
    }
}

fn new_unit_cost(unit: &Unit, utt: &UnitTypeTable) -> i32 {
    utt.unit_types[unit.type_id].cost
}

/// Resources reserved by an action (`rts.ResourceUsage`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResourceUsage {
    pub positions_used: Vec<usize>,
    pub resources_used: [i32; 2],
}

impl ResourceUsage {
    #[inline]
    pub fn consistent_with(&self, another: &ResourceUsage, pgs: &PhysicalGameState) -> bool {
        for pos in &another.positions_used {
            if self.positions_used.contains(pos) {
                return false;
            }
        }
        for i in 0..2 {
            if another.resources_used[i] == 0 {
                continue;
            }
            let total = self.resources_used[i] + another.resources_used[i];
            let available = pgs.players.get(i).map(|p| p.resources).unwrap_or(0);
            if total > 0 && total > available {
                return false;
            }
        }
        true
    }

    /// Allocation-free equivalent of `consistent_with` for a candidate action.
    #[inline]
    pub fn consistent_with_reservation(
        &self,
        another: &ActionReservation,
        pgs: &PhysicalGameState,
    ) -> bool {
        if let Some(position) = another.position {
            if self.positions_used.contains(&position) {
                return false;
            }
        }
        for i in 0..2 {
            if another.resources_used[i] == 0 {
                continue;
            }
            let total = self.resources_used[i] + another.resources_used[i];
            let available = pgs.players.get(i).map(|p| p.resources).unwrap_or(0);
            if total > 0 && total > available {
                return false;
            }
        }
        true
    }

    pub fn get_resources_used(&self, player: usize) -> i32 {
        self.resources_used[player]
    }

    pub fn merge_into_new(&self, other: &ResourceUsage) -> ResourceUsage {
        let mut ru = ResourceUsage {
            positions_used: Vec::with_capacity(
                self.positions_used.len() + other.positions_used.len(),
            ),
            resources_used: [0; 2],
        };
        ru.positions_used.extend_from_slice(&self.positions_used);
        ru.positions_used.extend_from_slice(&other.positions_used);
        for i in 0..2 {
            ru.resources_used[i] = self.resources_used[i] + other.resources_used[i];
        }
        ru
    }

    /// Appends the reservation of a single action without a temporary
    /// `ResourceUsage` allocation.
    #[inline]
    pub fn merge_reservation(&mut self, other: &ActionReservation) {
        if let Some(position) = other.position {
            self.positions_used.push(position);
        }
        for i in 0..2 {
            self.resources_used[i] += other.resources_used[i];
        }
    }

    /// `merge_reservation` into a fresh usage with one exact-size allocation.
    pub fn merge_reservation_into_new(&self, other: &ActionReservation) -> ResourceUsage {
        let mut ru = ResourceUsage {
            positions_used: Vec::with_capacity(
                self.positions_used.len() + usize::from(other.position.is_some()),
            ),
            resources_used: [0; 2],
        };
        ru.positions_used.extend_from_slice(&self.positions_used);
        if let Some(position) = other.position {
            ru.positions_used.push(position);
        }
        for i in 0..2 {
            ru.resources_used[i] = self.resources_used[i] + other.resources_used[i];
        }
        ru
    }

    #[inline]
    pub fn merge(&mut self, other: &ResourceUsage) {
        self.positions_used.extend_from_slice(&other.positions_used);
        for i in 0..2 {
            self.resources_used[i] += other.resources_used[i];
        }
    }
}

impl std::fmt::Display for ResourceUsage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ResourceUsage: {},{} positions: {:?}",
            self.resources_used[0], self.resources_used[1], self.positions_used
        )
    }
}

/// A list of unit/action pairs (`rts.PlayerAction`).
#[derive(Clone, Debug, Default)]
pub struct PlayerAction {
    pub actions: Vec<(Unit, UnitAction)>,
    pub r: ResourceUsage,
}

impl PlayerAction {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.actions.is_empty()
    }

    pub fn has_non_none_actions(&self) -> bool {
        self.actions.iter().any(|(_, a)| a.action_type != TYPE_NONE)
    }

    pub fn has_nam_none_actions(&self) -> usize {
        self.actions
            .iter()
            .filter(|(_, a)| a.action_type != TYPE_NONE)
            .count()
    }

    pub fn resource_usage(&self) -> &ResourceUsage {
        &self.r
    }

    pub fn set_resource_usage(&mut self, r: ResourceUsage) {
        self.r = r;
    }

    pub fn add_unit_action(&mut self, u: Unit, a: UnitAction) {
        self.actions.push((u, a));
    }

    pub fn remove_unit_action(&mut self, u: &Unit, a: &UnitAction) {
        if let Some(pos) = self
            .actions
            .iter()
            .position(|(unit, action)| unit.slot == u.slot && action == a)
        {
            self.actions.remove(pos);
        }
    }

    pub fn merge(&self, other: &PlayerAction) -> PlayerAction {
        let mut merged = PlayerAction::new();
        merged.actions.extend_from_slice(&self.actions);
        merged.actions.extend_from_slice(&other.actions);
        merged.r = self.r.merge_into_new(&other.r);
        merged
    }

    pub fn get_action(&self, u: &Unit) -> Option<&UnitAction> {
        self.actions
            .iter()
            .find(|(unit, _)| unit.slot == u.slot)
            .map(|(_, a)| a)
    }

    pub fn cartesian_product(
        &self,
        lu: &[UnitAction],
        u: &Unit,
        pgs: &PhysicalGameState,
        utt: &UnitTypeTable,
    ) -> Vec<PlayerAction> {
        let mut out = Vec::new();
        self.cartesian_product_into(lu, u, pgs, utt, &mut out);
        out
    }

    /// Same result as `cartesian_product`, appended to an existing vector so
    /// enumeration loops do not allocate a temporary vector per prefix.
    pub fn cartesian_product_into(
        &self,
        lu: &[UnitAction],
        u: &Unit,
        pgs: &PhysicalGameState,
        utt: &UnitTypeTable,
        out: &mut Vec<PlayerAction>,
    ) {
        out.reserve(lu.len());
        for ua in lu {
            let reservation = ua.reservation(u, pgs, utt);
            if self.r.consistent_with_reservation(&reservation, pgs) {
                let mut a = PlayerAction {
                    actions: Vec::with_capacity(self.actions.len() + 1),
                    r: self.r.merge_reservation_into_new(&reservation),
                };
                a.actions.extend_from_slice(&self.actions);
                a.add_unit_action(u.clone(), ua.clone());
                out.push(a);
            }
        }
    }

    pub fn consistent_with(&self, u: &ResourceUsage, pgs: &PhysicalGameState) -> bool {
        self.r.consistent_with(u, pgs)
    }

    pub fn fill_with_nones(&mut self, gs: &GameState, p_id: i32, duration: i32) {
        let assigned = gs.assignment_slot_filter();
        for u in &gs.pgs().units {
            let is_assigned = match &assigned {
                Some(filter) => filter.contains(u.slot),
                None => gs.get_action_assignment(u).is_some(),
            };
            if u.player == p_id && !is_assigned {
                let found = self.actions.iter().any(|(unit, _)| unit.slot == u.slot);
                if !found {
                    self.add_unit_action(u.clone(), UnitAction::none(duration));
                }
            }
        }
    }

    pub fn integrity_check(&self) -> bool {
        let mut player = -1;
        for (u, _) in &self.actions {
            if player == -1 {
                player = u.player;
            } else if player != u.player {
                return false;
            }
        }
        true
    }

    pub fn clear(&mut self) {
        self.actions.clear();
        self.r = ResourceUsage::default();
    }

    pub fn to_xml(&self, utt: &UnitTypeTable) -> String {
        let mut w = XmlWriter::new();
        w.open("PlayerAction");
        for (u, a) in &self.actions {
            w.open_attrs("action", &format!("unitID=\"{}\"", u.id));
            a.to_xml_named(&mut w, utt);
            w.close("action");
        }
        w.close("PlayerAction");
        w.into_string()
    }

    pub fn to_json(&self, utt: &UnitTypeTable) -> String {
        let mut s = String::new();
        s.push('[');
        for (i, (u, a)) in self.actions.iter().enumerate() {
            if i > 0 {
                s.push_str(" ,");
            }
            s.push_str("{\"unitID\":");
            s.push_str(&u.id.to_string());
            s.push_str(", \"unitAction\":");
            a.to_json(&mut s, utt);
            s.push('}');
        }
        s.push(']');
        s
    }

    pub fn from_xml_node(
        n: roxmltree::Node<'_, '_>,
        gs: &GameState,
        utt: &UnitTypeTable,
    ) -> Result<Self> {
        let mut pa = PlayerAction::new();
        for c in xml::element_children(n).filter(|c| c.tag_name().name() == "action") {
            let id = xml::attr_i64(c, "unitID")? as u64;
            let u = gs
                .get_unit(id)
                .ok_or_else(|| Error::Invalid(format!("unknown unit ID {id}")))?
                .clone();
            let ua_node = xml::req_child(c, "UnitAction")?;
            let ua = UnitAction::from_xml_node(ua_node, utt)?;
            pa.add_unit_action(u, ua);
        }
        Ok(pa)
    }

    pub fn from_json_str(s: &str, gs: &GameState, utt: &UnitTypeTable) -> Result<Self> {
        let v = json::parse(s)?;
        Self::from_json_value(&v, gs, utt)
    }

    pub fn from_json_value(v: &Value, gs: &GameState, utt: &UnitTypeTable) -> Result<Self> {
        let mut pa = PlayerAction::new();
        let arr = v
            .as_array()
            .ok_or_else(|| Error::Json("PlayerAction must be an array".to_string()))?;
        for item in arr {
            let id = json::get_i64(item, "unitID", -1)? as u64;
            let u = gs
                .get_unit(id)
                .ok_or_else(|| Error::Invalid(format!("unknown unit ID {id}")))?
                .clone();
            let ua_value = item
                .get("unitAction")
                .ok_or_else(|| Error::Json("missing unitAction".to_string()))?;
            let ua = UnitAction::from_json_value(ua_value, utt)?;
            pa.add_unit_action(u, ua);
        }
        Ok(pa)
    }
}

impl std::fmt::Display for PlayerAction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{{ ")?;
        for (u, a) in &self.actions {
            write!(f, "({u:?},{a})")?;
        }
        write!(f, " }}")
    }
}

/// Enumerates player actions (`rts.PlayerActionGenerator`).
pub struct PlayerActionGenerator {
    /// Shared with the game state: the generator never mutates the map, so it
    /// can keep an `Arc` instead of cloning units/players per construction.
    pub physical_game_state: std::sync::Arc<PhysicalGameState>,
    pub utt: std::sync::Arc<UnitTypeTable>,
    pub base_ru: ResourceUsage,
    pub choices: Vec<(Unit, Vec<UnitAction>)>,
    pub last_action: Option<PlayerAction>,
    pub size: i64,
    pub generated: i64,
    pub choice_sizes: Vec<i32>,
    pub current_choice: Vec<i32>,
    pub more_actions: bool,
}

impl PlayerActionGenerator {
    pub fn new(gs: &GameState, p_id: i32, none_duration: i32) -> Result<Self> {
        let pgs = gs.pgs_arc();
        let base_ru = gs.get_resource_usage();
        let assigned = gs.assignment_slot_filter();

        let mut choices = Vec::new();
        let mut size: i64 = 1;
        for u in &pgs.units {
            let is_assigned = match &assigned {
                Some(filter) => filter.contains(u.slot),
                None => gs.get_action_assignment(u).is_some(),
            };
            if u.player == p_id && !is_assigned {
                let l = u.get_unit_actions(&pgs, gs.utt(), none_duration);
                let tmp = l.len() as i64;
                if i64::MAX / size <= tmp {
                    size = i64::MAX;
                } else {
                    size *= tmp;
                }
                choices.push((u.clone(), l));
            }
        }
        if choices.is_empty() {
            return Err(Error::Invalid(format!(
                "Move generator for player {p_id} created with no units that can execute actions!"
            )));
        }
        let choice_sizes = choices.iter().map(|(_, l)| l.len() as i32).collect();
        let current_choice = vec![0; choices.len()];
        Ok(PlayerActionGenerator {
            physical_game_state: pgs,
            utt: gs.utt_arc(),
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

    pub fn randomize_order(&mut self) {
        for (_, actions) in &mut self.choices {
            let mut tmp = std::mem::take(actions);
            while !tmp.is_empty() {
                let idx = rng::generator_next_int(tmp.len() as i32) as usize;
                actions.push(tmp.remove(idx));
            }
        }
    }

    pub fn increment_current_choice(&mut self, start_position: usize) {
        for choice in self.current_choice.iter_mut().take(start_position) {
            *choice = 0;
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

    /// Generate the next joint action, retaining a copy for `get_last_action`
    /// (Java's `getLastAction` contract). All existing callers keep this
    /// behavior.
    pub fn get_next_action(&mut self, cutoff_time: Option<Instant>) -> Option<PlayerAction> {
        self.next_action(cutoff_time, true)
    }

    /// Same candidate sequence, RNG use, conflict handling and `generated`
    /// statistics as [`Self::get_next_action`], but does not retain a clone in
    /// `last_action`; `get_last_action` returns `None` after this call.
    ///
    /// Minimax is the only consumer of `get_last_action`, and its stack nodes
    /// keep the returned action themselves. Using this variant removes one
    /// joint-action clone (`actions` + `positions_used` allocations) per
    /// generated candidate.
    pub fn get_next_action_owned(&mut self, cutoff_time: Option<Instant>) -> Option<PlayerAction> {
        self.next_action(cutoff_time, false)
    }

    fn next_action(
        &mut self,
        cutoff_time: Option<Instant>,
        remember_last: bool,
    ) -> Option<PlayerAction> {
        let mut count = 0;
        while self.more_actions {
            let mut consistent = true;
            let mut pa = PlayerAction::new();
            pa.set_resource_usage(self.base_ru.clone());
            let mut i = self.choices.len();
            if i == 0 {
                return None;
            }
            while i > 0 {
                i -= 1;
                let (unit, actions) = &self.choices[i];
                let choice = self.current_choice[i] as usize;
                let ua = &actions[choice];
                let reservation = ua.reservation(unit, &self.physical_game_state, &self.utt);
                if pa
                    .resource_usage()
                    .consistent_with_reservation(&reservation, &self.physical_game_state)
                {
                    pa.r.merge_reservation(&reservation);
                    pa.add_unit_action(unit.clone(), ua.clone());
                } else {
                    consistent = false;
                    break;
                }
            }
            self.increment_current_choice(i);
            if consistent {
                self.last_action = if remember_last {
                    Some(pa.clone())
                } else {
                    None
                };
                self.generated += 1;
                return Some(pa);
            }
            if let Some(cutoff) = cutoff_time {
                if count % 1000 == 0 && Instant::now() > cutoff {
                    self.last_action = None;
                    return None;
                }
            }
            count += 1;
        }
        self.last_action = None;
        None
    }

    pub fn get_random(&self) -> PlayerAction {
        let mut state = rng::generator_rng_copy();
        self.get_random_with(&mut state)
    }

    pub fn get_random_with(&self, random: &mut crate::rng::JavaRandom) -> PlayerAction {
        let mut pa = PlayerAction::new();
        pa.set_resource_usage(self.base_ru.clone());
        let mut remaining = Vec::new();
        for (unit, choices) in &self.choices {
            remaining.clear();
            remaining.extend_from_slice(choices);
            loop {
                let idx = random.next_int(remaining.len() as i32) as usize;
                let ua = remaining.remove(idx);
                let reservation = ua.reservation(unit, &self.physical_game_state, &self.utt);
                if pa
                    .resource_usage()
                    .consistent_with_reservation(&reservation, &self.physical_game_state)
                {
                    pa.r.merge_reservation(&reservation);
                    pa.add_unit_action(unit.clone(), ua);
                    break;
                }
                assert!(!remaining.is_empty(), "no consistent action found");
            }
        }
        pa
    }

    pub fn get_action_index(&self, a: &PlayerAction) -> i64 {
        let mut choice = vec![0i32; self.choices.len()];
        for (ua_unit, ua_action) in &a.actions {
            let mut idx = 0;
            let mut found = None;
            for (i, (c_unit, _)) in self.choices.iter().enumerate() {
                if c_unit.slot == ua_unit.slot {
                    found = Some(i);
                    break;
                }
                idx += 1;
            }
            let Some(i) = found else { return -1 };
            // Java uses List.indexOf and stores -1 when the action is absent.
            choice[idx] = self.choices[i]
                .1
                .iter()
                .position(|candidate| candidate.java_eq(ua_action))
                .map(|pos| pos as i32)
                .unwrap_or(-1);
        }
        let mut index = 0i64;
        let mut multiplier = 1i64;
        for (i, c) in choice.iter().enumerate() {
            index += (*c as i64) * multiplier;
            multiplier *= self.choice_sizes[i] as i64;
        }
        index
    }
}
