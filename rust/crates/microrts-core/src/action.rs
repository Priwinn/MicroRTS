//! Unit actions and their execution semantics.

use crate::error::{Error, Result};
use crate::game_state::GameState;
use crate::map::{PhysicalGameState, TERRAIN_NONE, TERRAIN_WALL};
use crate::resource_usage::ResourceUsage;
use crate::unit::Unit;
use crate::unit_type::{UnitType, UnitTypeTable};
use crate::xml::{XmlNode, XmlOut};
use serde_json::{json, Value};
use std::cell::RefCell;

pub const TYPE_NONE: i32 = 0;
pub const TYPE_MOVE: i32 = 1;
pub const TYPE_HARVEST: i32 = 2;
pub const TYPE_RETURN: i32 = 3;
pub const TYPE_PRODUCE: i32 = 4;
pub const TYPE_ATTACK_LOCATION: i32 = 5;
pub const NUMBER_OF_ACTION_TYPES: usize = 6;

pub const DIRECTION_NONE: i32 = -1;
pub const DIRECTION_UP: i32 = 0;
pub const DIRECTION_RIGHT: i32 = 1;
pub const DIRECTION_DOWN: i32 = 2;
pub const DIRECTION_LEFT: i32 = 3;

pub const DIRECTION_OFFSET_X: [i32; 4] = [0, 1, 0, -1];
pub const DIRECTION_OFFSET_Y: [i32; 4] = [-1, 0, 1, 0];
pub const DIRECTION_NAMES: [&str; 4] = ["up", "right", "down", "left"];

pub const ACTION_NAMES: [&str; 6] = [
    "wait",
    "move",
    "harvest",
    "return",
    "produce",
    "attack_location",
];

/// An action that can be assigned to a unit.
#[derive(Debug)]
pub struct UnitAction {
    pub action_type: i32,
    pub parameter: i32,
    pub x: i32,
    pub y: i32,
    pub unit_type: Option<usize>,
    /// Java caches resource usage on first use and never invalidates it.
    r_cache: RefCell<Option<ResourceUsage>>,
}

impl Clone for UnitAction {
    fn clone(&self) -> Self {
        Self {
            action_type: self.action_type,
            parameter: self.parameter,
            x: self.x,
            y: self.y,
            unit_type: self.unit_type,
            // The Java copy constructor does not copy the cache.
            r_cache: RefCell::new(None),
        }
    }
}

impl PartialEq for UnitAction {
    fn eq(&self, other: &Self) -> bool {
        if self.action_type != other.action_type {
            return false;
        }
        match self.action_type {
            TYPE_NONE | TYPE_MOVE | TYPE_HARVEST | TYPE_RETURN => self.parameter == other.parameter,
            TYPE_ATTACK_LOCATION => self.x == other.x && self.y == other.y,
            _ => self.parameter == other.parameter && self.unit_type == other.unit_type,
        }
    }
}

impl Eq for UnitAction {}

impl UnitAction {
    pub fn new(action_type: i32) -> Self {
        Self {
            action_type,
            parameter: DIRECTION_NONE,
            x: 0,
            y: 0,
            unit_type: None,
            r_cache: RefCell::new(None),
        }
    }

    pub fn with_parameter(action_type: i32, parameter: i32) -> Self {
        Self {
            action_type,
            parameter,
            x: 0,
            y: 0,
            unit_type: None,
            r_cache: RefCell::new(None),
        }
    }

    pub fn with_unit_type(action_type: i32, parameter: i32, unit_type: usize) -> Self {
        Self {
            action_type,
            parameter,
            x: 0,
            y: 0,
            unit_type: Some(unit_type),
            r_cache: RefCell::new(None),
        }
    }

    pub fn attack_location(x: i32, y: i32) -> Self {
        Self {
            action_type: TYPE_ATTACK_LOCATION,
            parameter: DIRECTION_NONE,
            x,
            y,
            unit_type: None,
            r_cache: RefCell::new(None),
        }
    }

    pub fn get_type(&self) -> i32 {
        self.action_type
    }

    pub fn get_action_name(&self) -> &'static str {
        ACTION_NAMES[self.action_type as usize]
    }

    pub fn get_direction(&self) -> i32 {
        self.parameter
    }

    pub fn get_location_x(&self) -> i32 {
        self.x
    }

    pub fn get_location_y(&self) -> i32 {
        self.y
    }

    pub fn get_unit_type(&self) -> Option<usize> {
        self.unit_type
    }

    pub fn clear_resource_usage_cache(&self) {
        *self.r_cache.borrow_mut() = None;
    }

    /// The reference implementation caches this object. We cache the value as
    /// well so repeated calls observe the same (possibly stale) positions.
    pub fn resource_usage(
        &self,
        unit: &Unit,
        pgs: &PhysicalGameState,
        utt: &UnitTypeTable,
    ) -> ResourceUsage {
        if let Some(cache) = self.r_cache.borrow().as_ref() {
            return cache.clone();
        }

        let mut usage = ResourceUsage::new();
        match self.action_type {
            TYPE_MOVE => {
                let mut pos = unit.x + unit.y * pgs.get_width();
                match self.parameter {
                    DIRECTION_UP => pos -= pgs.get_width(),
                    DIRECTION_RIGHT => pos += 1,
                    DIRECTION_DOWN => pos += pgs.get_width(),
                    DIRECTION_LEFT => pos -= 1,
                    _ => {}
                }
                usage.positions_used.push(pos);
            }
            TYPE_PRODUCE => {
                let unit_type = self.unit_type.expect("produce action without unit type");
                usage.resources_used[unit.player as usize] +=
                    utt.get_unit_type(unit_type).unwrap().cost;
                let mut pos = unit.x + unit.y * pgs.get_width();
                match self.parameter {
                    DIRECTION_UP => pos -= pgs.get_width(),
                    DIRECTION_RIGHT => pos += 1,
                    DIRECTION_DOWN => pos += pgs.get_width(),
                    DIRECTION_LEFT => pos -= 1,
                    _ => {}
                }
                usage.positions_used.push(pos);
            }
            _ => {}
        }

        *self.r_cache.borrow_mut() = Some(usage.clone());
        usage
    }

    pub fn eta(&self, unit: &Unit, utt: &UnitTypeTable) -> i32 {
        let unit_type = unit.unit_type(utt);
        match self.action_type {
            TYPE_NONE => self.parameter,
            TYPE_MOVE => unit_type.move_time,
            TYPE_ATTACK_LOCATION => unit_type.attack_time,
            TYPE_HARVEST => unit_type.harvest_time,
            TYPE_RETURN => unit_type.move_time,
            TYPE_PRODUCE => {
                utt.get_unit_type(self.unit_type.expect("produce action without unit type"))
                    .expect("unknown produced unit type")
                    .produce_time
            }
            _ => 0,
        }
    }

    /// Execute this action. `unit_id` may refer to a unit that was killed
    /// earlier in the same cycle; the reference implementation still executes
    /// such assignments.
    pub fn execute(&self, unit_id: i64, gs: &mut GameState) {
        match self.action_type {
            TYPE_NONE => {}
            TYPE_MOVE => {
                if let Some(unit) = gs.get_physical_game_state_mut().get_unit_any_mut(unit_id) {
                    match self.parameter {
                        DIRECTION_UP => unit.y -= 1,
                        DIRECTION_RIGHT => unit.x += 1,
                        DIRECTION_DOWN => unit.y += 1,
                        DIRECTION_LEFT => unit.x -= 1,
                        _ => {}
                    }
                }
            }
            TYPE_ATTACK_LOCATION => {
                let target_id = gs
                    .get_physical_game_state()
                    .get_unit_at(self.x, self.y)
                    .map(|unit| unit.id);
                let Some(target_id) = target_id else {
                    return;
                };
                let (min_damage, max_damage) = {
                    let attacker = gs
                        .get_physical_game_state()
                        .get_unit_any(unit_id)
                        .expect("attacking unit does not exist");
                    let attacker_type = attacker.unit_type(gs.get_unit_type_table());
                    (attacker_type.min_damage, attacker_type.max_damage)
                };
                let damage = if min_damage == max_damage {
                    min_damage
                } else {
                    min_damage
                        + gs.damage_rng_mut()
                            .next_int_bound(1 + (max_damage - min_damage))
                };
                let dead = {
                    let target = gs
                        .get_physical_game_state_mut()
                        .get_unit_mut(target_id)
                        .expect("target unit does not exist");
                    target.hitpoints -= damage;
                    target.hitpoints <= 0
                };
                if dead {
                    gs.remove_unit(target_id);
                }
            }
            TYPE_HARVEST => {
                let (unit_x, unit_y) = {
                    let unit = gs
                        .get_physical_game_state()
                        .get_unit_any(unit_id)
                        .expect("harvesting unit does not exist");
                    (unit.x, unit.y)
                };
                let (target_x, target_y) = match self.parameter {
                    DIRECTION_UP => (unit_x, unit_y - 1),
                    DIRECTION_RIGHT => (unit_x + 1, unit_y),
                    DIRECTION_DOWN => (unit_x, unit_y + 1),
                    DIRECTION_LEFT => (unit_x - 1, unit_y),
                    _ => return,
                };
                let Some(resource_id) = gs
                    .get_physical_game_state()
                    .get_unit_at(target_x, target_y)
                    .map(|unit| unit.id)
                else {
                    return;
                };
                let harvest_amount = {
                    let resource = gs
                        .get_physical_game_state()
                        .get_unit(resource_id)
                        .expect("resource disappeared");
                    let resource_type = resource.unit_type(gs.get_unit_type_table());
                    let unit = gs
                        .get_physical_game_state()
                        .get_unit_any(unit_id)
                        .expect("harvesting unit does not exist");
                    let unit_type = unit.unit_type(gs.get_unit_type_table());
                    if resource_type.is_resource && unit_type.can_harvest && unit.resources == 0 {
                        unit_type.harvest_amount
                    } else {
                        return;
                    }
                };
                let depleted = {
                    let resource = gs
                        .get_physical_game_state_mut()
                        .get_unit_mut(resource_id)
                        .expect("resource disappeared");
                    resource.resources -= harvest_amount;
                    resource.resources <= 0
                };
                if depleted {
                    gs.remove_unit(resource_id);
                }
                if let Some(unit) = gs.get_physical_game_state_mut().get_unit_any_mut(unit_id) {
                    unit.resources = harvest_amount;
                }
            }
            TYPE_RETURN => {
                let (unit_x, unit_y, player, carried) = {
                    let unit = gs
                        .get_physical_game_state()
                        .get_unit_any(unit_id)
                        .expect("returning unit does not exist");
                    (unit.x, unit.y, unit.player, unit.resources)
                };
                let (target_x, target_y) = match self.parameter {
                    DIRECTION_UP => (unit_x, unit_y - 1),
                    DIRECTION_RIGHT => (unit_x + 1, unit_y),
                    DIRECTION_DOWN => (unit_x, unit_y + 1),
                    DIRECTION_LEFT => (unit_x - 1, unit_y),
                    _ => return,
                };
                let is_stockpile = gs
                    .get_physical_game_state()
                    .get_unit_at(target_x, target_y)
                    .map(|base| base.unit_type(gs.get_unit_type_table()).is_stockpile)
                    .unwrap_or(false);
                if is_stockpile && carried > 0 {
                    let player_resources = gs.get_player(player).get_resources();
                    gs.get_physical_game_state_mut()
                        .get_player_mut(player)
                        .set_resources(player_resources + carried);
                    if let Some(unit) = gs.get_physical_game_state_mut().get_unit_any_mut(unit_id) {
                        unit.resources = 0;
                    }
                }
            }
            TYPE_PRODUCE => {
                let (unit_x, unit_y, player) = {
                    let unit = gs
                        .get_physical_game_state()
                        .get_unit_any(unit_id)
                        .expect("producing unit does not exist");
                    (unit.x, unit.y, unit.player)
                };
                let (target_x, target_y) = match self.parameter {
                    DIRECTION_UP => (unit_x, unit_y - 1),
                    DIRECTION_RIGHT => (unit_x + 1, unit_y),
                    DIRECTION_DOWN => (unit_x, unit_y + 1),
                    DIRECTION_LEFT => (unit_x - 1, unit_y),
                    _ => return,
                };
                let unit_type = self.unit_type.expect("produce action without unit type");
                let cost = gs
                    .get_unit_type_table()
                    .get_unit_type(unit_type)
                    .expect("unknown produced unit type")
                    .cost;
                let id = gs.next_unit_id_for_production();
                let can_afford = gs.get_player(player).get_resources() - cost >= 0;
                if can_afford {
                    let unit = Unit::new_with_id(
                        id,
                        player,
                        unit_type,
                        target_x,
                        target_y,
                        0,
                        gs.get_unit_type_table(),
                    )
                    .expect("invalid produced unit type");
                    gs.get_physical_game_state_mut()
                        .add_unit(unit)
                        .expect("produced unit in an occupied position");
                    let resources = gs.get_player(player).get_resources();
                    gs.get_physical_game_state_mut()
                        .get_player_mut(player)
                        .set_resources(resources - cost);
                } else {
                    // Java prints an error and still consumes the unit ID.
                    eprintln!(
                        "Illegal action attempted ({})! Resources of player {} would have been negative!",
                        self, player
                    );
                }
            }
            _ => {}
        }
    }

    pub fn from_xml_node(node: &XmlNode, utt: &UnitTypeTable) -> Result<Self> {
        let action_type = node.int_attr("type")?;
        let mut action = UnitAction::new(action_type);
        if let Some(parameter) = node.attr("parameter") {
            action.parameter = parameter
                .trim()
                .parse()
                .map_err(|_| Error::Xml("invalid action parameter".to_string()))?;
        }
        if let Some(x) = node.attr("x") {
            action.x = x
                .trim()
                .parse()
                .map_err(|_| Error::Xml("invalid action x".to_string()))?;
        }
        if let Some(y) = node.attr("y") {
            action.y = y
                .trim()
                .parse()
                .map_err(|_| Error::Xml("invalid action y".to_string()))?;
        }
        if let Some(unit_type) = node.attr("unitType") {
            action.unit_type = Some(
                utt.index_of(unit_type)
                    .ok_or_else(|| Error::Invalid(format!("unknown unit type '{unit_type}'")))?,
            );
        }
        Ok(action)
    }

    pub fn from_json_value(value: &Value, utt: &UnitTypeTable) -> Result<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| Error::Json("UnitAction must be an object".to_string()))?;
        let mut action = UnitAction::new(
            object
                .get("type")
                .and_then(Value::as_i64)
                .unwrap_or(TYPE_NONE as i64) as i32,
        );
        action.parameter = object
            .get("parameter")
            .and_then(Value::as_i64)
            .map(|value| value as i32)
            .unwrap_or(DIRECTION_NONE);
        action.x = object
            .get("x")
            .and_then(Value::as_i64)
            .map(|value| value as i32)
            .unwrap_or(DIRECTION_NONE);
        action.y = object
            .get("y")
            .and_then(Value::as_i64)
            .map(|value| value as i32)
            .unwrap_or(DIRECTION_NONE);
        if let Some(unit_type) = object.get("unitType").and_then(Value::as_str) {
            action.unit_type = Some(
                utt.index_of(unit_type)
                    .ok_or_else(|| Error::Invalid(format!("unknown unit type '{unit_type}'")))?,
            );
        }
        Ok(action)
    }

    pub fn to_xml(&self, out: &mut XmlOut, utt: &UnitTypeTable) {
        let mut attrs = vec![("type", self.action_type.to_string())];
        if self.action_type == TYPE_ATTACK_LOCATION {
            attrs.push(("x", self.x.to_string()));
            attrs.push(("y", self.y.to_string()));
        } else {
            if self.parameter != DIRECTION_NONE {
                attrs.push(("parameter", self.parameter.to_string()));
            }
            if let Some(unit_type) = self.unit_type {
                attrs.push((
                    "unitType",
                    utt.get_unit_type(unit_type)
                        .expect("unknown produced unit type")
                        .name
                        .clone(),
                ));
            }
        }
        out.tag_with_attrs("UnitAction", &attrs);
        out.close("UnitAction");
    }

    pub fn to_json_value(&self, utt: &UnitTypeTable) -> Value {
        let mut object = serde_json::Map::new();
        object.insert("type".to_string(), json!(self.action_type));
        if self.action_type == TYPE_ATTACK_LOCATION {
            object.insert("x".to_string(), json!(self.x));
            object.insert("y".to_string(), json!(self.y));
        } else {
            if self.parameter != DIRECTION_NONE {
                object.insert("parameter".to_string(), json!(self.parameter));
            }
            if let Some(unit_type) = self.unit_type {
                object.insert(
                    "unitType".to_string(),
                    json!(
                        utt.get_unit_type(unit_type)
                            .expect("unknown produced unit type")
                            .name
                    ),
                );
            }
        }
        Value::Object(object)
    }
}

impl std::fmt::Display for UnitAction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}(", ACTION_NAMES[self.action_type as usize])?;
        match self.action_type {
            TYPE_ATTACK_LOCATION => write!(f, "{},{}", self.x, self.y)?,
            TYPE_NONE => write!(f, "{}", self.parameter)?,
            _ => {
                if self.parameter != DIRECTION_NONE {
                    match self.parameter {
                        DIRECTION_UP => write!(f, "up")?,
                        DIRECTION_RIGHT => write!(f, "right")?,
                        DIRECTION_DOWN => write!(f, "down")?,
                        DIRECTION_LEFT => write!(f, "left")?,
                        _ => write!(f, "{}", self.parameter)?,
                    }
                }
                if self.parameter != DIRECTION_NONE && self.unit_type.is_some() {
                    write!(f, ",")?;
                }
                if let Some(unit_type) = self.unit_type {
                    write!(f, "type#{unit_type}")?;
                }
            }
        }
        write!(f, ")")
    }
}

/// This is the reference implementation's implementation of `getUnitActions`.
/// It is kept here so `UnitAction::can_execute` can use it.
pub fn get_unit_actions(unit: &Unit, gs: &GameState, none_duration: i32) -> Vec<UnitAction> {
    let pgs = gs.get_physical_game_state();
    let utt = gs.get_unit_type_table();
    let player = match pgs.get_players().get(unit.player as usize) {
        Some(player) => player,
        None => return vec![UnitAction::with_parameter(TYPE_NONE, none_duration)],
    };
    let mut actions = Vec::new();

    let mut uup: Option<&Unit> = None;
    let mut uright: Option<&Unit> = None;
    let mut udown: Option<&Unit> = None;
    let mut uleft: Option<&Unit> = None;
    for other in pgs.get_units() {
        if other.x == unit.x {
            if other.y == unit.y - 1 {
                uup = Some(other);
            } else if other.y == unit.y + 1 {
                udown = Some(other);
            }
        } else if other.y == unit.y {
            if other.x == unit.x - 1 {
                uleft = Some(other);
            } else if other.x == unit.x + 1 {
                uright = Some(other);
            }
        }
    }

    let my_type = unit.unit_type(utt);
    if my_type.can_attack {
        if my_type.attack_range == 1 {
            if unit.y > 0 {
                if let Some(other) = uup {
                    if other.player != unit.player && other.player >= 0 {
                        actions.push(UnitAction::attack_location(other.x, other.y));
                    }
                }
            }
            if unit.x < pgs.get_width() - 1 {
                if let Some(other) = uright {
                    if other.player != unit.player && other.player >= 0 {
                        actions.push(UnitAction::attack_location(other.x, other.y));
                    }
                }
            }
            if unit.y < pgs.get_height() - 1 {
                if let Some(other) = udown {
                    if other.player != unit.player && other.player >= 0 {
                        actions.push(UnitAction::attack_location(other.x, other.y));
                    }
                }
            }
            if unit.x > 0 {
                if let Some(other) = uleft {
                    if other.player != unit.player && other.player >= 0 {
                        actions.push(UnitAction::attack_location(other.x, other.y));
                    }
                }
            }
        } else {
            let sqrange = my_type.attack_range * my_type.attack_range;
            for other in pgs.get_units() {
                if other.player < 0 || other.player == unit.player {
                    continue;
                }
                let sq_dx = (other.x - unit.x) * (other.x - unit.x);
                let sq_dy = (other.y - unit.y) * (other.y - unit.y);
                if sq_dx + sq_dy <= sqrange {
                    actions.push(UnitAction::attack_location(other.x, other.y));
                }
            }
        }
    }

    if my_type.can_harvest {
        if unit.resources == 0 {
            if unit.y > 0 {
                if let Some(other) = uup {
                    if other.unit_type(utt).is_resource {
                        actions.push(UnitAction::with_parameter(TYPE_HARVEST, DIRECTION_UP));
                    }
                }
            }
            if unit.x < pgs.get_width() - 1 {
                if let Some(other) = uright {
                    if other.unit_type(utt).is_resource {
                        actions.push(UnitAction::with_parameter(TYPE_HARVEST, DIRECTION_RIGHT));
                    }
                }
            }
            if unit.y < pgs.get_height() - 1 {
                if let Some(other) = udown {
                    if other.unit_type(utt).is_resource {
                        actions.push(UnitAction::with_parameter(TYPE_HARVEST, DIRECTION_DOWN));
                    }
                }
            }
            if unit.x > 0 {
                if let Some(other) = uleft {
                    if other.unit_type(utt).is_resource {
                        actions.push(UnitAction::with_parameter(TYPE_HARVEST, DIRECTION_LEFT));
                    }
                }
            }
        }
        if unit.resources > 0 {
            if unit.y > 0 {
                if let Some(other) = uup {
                    if other.unit_type(utt).is_stockpile && other.player == unit.player {
                        actions.push(UnitAction::with_parameter(TYPE_RETURN, DIRECTION_UP));
                    }
                }
            }
            if unit.x < pgs.get_width() - 1 {
                if let Some(other) = uright {
                    if other.unit_type(utt).is_stockpile && other.player == unit.player {
                        actions.push(UnitAction::with_parameter(TYPE_RETURN, DIRECTION_RIGHT));
                    }
                }
            }
            if unit.y < pgs.get_height() - 1 {
                if let Some(other) = udown {
                    if other.unit_type(utt).is_stockpile && other.player == unit.player {
                        actions.push(UnitAction::with_parameter(TYPE_RETURN, DIRECTION_DOWN));
                    }
                }
            }
            if unit.x > 0 {
                if let Some(other) = uleft {
                    if other.unit_type(utt).is_stockpile && other.player == unit.player {
                        actions.push(UnitAction::with_parameter(TYPE_RETURN, DIRECTION_LEFT));
                    }
                }
            }
        }
    }

    for produced_type_index in &my_type.produces {
        let produced_type = utt
            .get_unit_type(*produced_type_index)
            .expect("unknown produced unit type");
        if player.get_resources() >= produced_type.cost {
            let t_up = if unit.y > 0 {
                pgs.get_terrain(unit.x, unit.y - 1)
            } else {
                TERRAIN_WALL
            };
            let t_right = if unit.x < pgs.get_width() - 1 {
                pgs.get_terrain(unit.x + 1, unit.y)
            } else {
                TERRAIN_WALL
            };
            let t_down = if unit.y < pgs.get_height() - 1 {
                pgs.get_terrain(unit.x, unit.y + 1)
            } else {
                TERRAIN_WALL
            };
            let t_left = if unit.x > 0 {
                pgs.get_terrain(unit.x - 1, unit.y)
            } else {
                TERRAIN_WALL
            };

            if t_up == TERRAIN_NONE && pgs.get_unit_at(unit.x, unit.y - 1).is_none() {
                actions.push(UnitAction::with_unit_type(
                    TYPE_PRODUCE,
                    DIRECTION_UP,
                    *produced_type_index,
                ));
            }
            if t_right == TERRAIN_NONE && pgs.get_unit_at(unit.x + 1, unit.y).is_none() {
                actions.push(UnitAction::with_unit_type(
                    TYPE_PRODUCE,
                    DIRECTION_RIGHT,
                    *produced_type_index,
                ));
            }
            if t_down == TERRAIN_NONE && pgs.get_unit_at(unit.x, unit.y + 1).is_none() {
                actions.push(UnitAction::with_unit_type(
                    TYPE_PRODUCE,
                    DIRECTION_DOWN,
                    *produced_type_index,
                ));
            }
            if t_left == TERRAIN_NONE && pgs.get_unit_at(unit.x - 1, unit.y).is_none() {
                actions.push(UnitAction::with_unit_type(
                    TYPE_PRODUCE,
                    DIRECTION_LEFT,
                    *produced_type_index,
                ));
            }
        }
    }

    if my_type.can_move {
        let t_up = if unit.y > 0 {
            pgs.get_terrain(unit.x, unit.y - 1)
        } else {
            TERRAIN_WALL
        };
        let t_right = if unit.x < pgs.get_width() - 1 {
            pgs.get_terrain(unit.x + 1, unit.y)
        } else {
            TERRAIN_WALL
        };
        let t_down = if unit.y < pgs.get_height() - 1 {
            pgs.get_terrain(unit.x, unit.y + 1)
        } else {
            TERRAIN_WALL
        };
        let t_left = if unit.x > 0 {
            pgs.get_terrain(unit.x - 1, unit.y)
        } else {
            TERRAIN_WALL
        };

        if t_up == TERRAIN_NONE && uup.is_none() {
            actions.push(UnitAction::with_parameter(TYPE_MOVE, DIRECTION_UP));
        }
        if t_right == TERRAIN_NONE && uright.is_none() {
            actions.push(UnitAction::with_parameter(TYPE_MOVE, DIRECTION_RIGHT));
        }
        if t_down == TERRAIN_NONE && udown.is_none() {
            actions.push(UnitAction::with_parameter(TYPE_MOVE, DIRECTION_DOWN));
        }
        if t_left == TERRAIN_NONE && uleft.is_none() {
            actions.push(UnitAction::with_parameter(TYPE_MOVE, DIRECTION_LEFT));
        }
    }

    actions.push(UnitAction::with_parameter(TYPE_NONE, none_duration));
    actions
}

impl Unit {
    pub fn get_unit_actions(&self, gs: &GameState) -> Vec<UnitAction> {
        get_unit_actions(self, gs, 10)
    }

    pub fn get_unit_actions_with_none_duration(
        &self,
        gs: &GameState,
        none_duration: i32,
    ) -> Vec<UnitAction> {
        get_unit_actions(self, gs, none_duration)
    }

    pub fn is_idle(&self, gs: &GameState) -> bool {
        gs.get_unit_action(self.id).is_none()
    }

    pub fn can_execute_action(&self, action: &UnitAction, gs: &GameState) -> bool {
        let eta = action.eta(self, gs.get_unit_type_table());
        get_unit_actions(self, gs, eta)
            .iter()
            .any(|candidate| candidate == action)
    }
}

/// The `UnitType` helper used by the action generator.
pub fn unit_type_of<'a>(unit: &Unit, utt: &'a UnitTypeTable) -> &'a UnitType {
    unit.unit_type(utt)
}

impl UnitAction {
    /// Decode the vector action layout used by the RL clients.
    ///
    /// `action` is `[location, type, move_dir, harvest_dir, return_dir,
    /// produce_dir, produce_type, attack_index, frameskip]`. The `location`
    /// and `frameskip` slots are ignored here, exactly like Java.
    pub fn from_vector_action(
        action: &[i32],
        utt: &UnitTypeTable,
        _gs: &GameState,
        unit: &Unit,
        max_attack_range: i32,
    ) -> Self {
        let action_type = action[1];
        let mut result = UnitAction::new(action_type);
        let center_coordinate = max_attack_range / 2;
        match action_type {
            TYPE_NONE => {}
            TYPE_MOVE => result.parameter = action[2],
            TYPE_HARVEST => result.parameter = action[3],
            TYPE_RETURN => result.parameter = action[4],
            TYPE_PRODUCE => {
                result.parameter = action[5];
                let index = action[6];
                assert!(index >= 0, "negative unit type index in vector action");
                utt.get_unit_type(index as usize)
                    .expect("unknown unit type index in vector action");
                result.unit_type = Some(index as usize);
            }
            TYPE_ATTACK_LOCATION => {
                let relative_x = action[7] % max_attack_range - center_coordinate;
                let relative_y = action[7] / max_attack_range - center_coordinate;
                result.x = unit.x + relative_x;
                result.y = unit.y + relative_y;
            }
            _ => {}
        }
        result
    }

    /// Fill the flat action mask layout used by `JNIGridnetClient`.
    ///
    /// The `produce` slot uses the unit type's `ID` field, while the number of
    /// produce slots is the unit-type count. This mismatch is intentional and
    /// matters for XML unit type tables whose IDs are not list indices.
    pub fn get_valid_action_array(
        unit: &Unit,
        gs: &GameState,
        utt: &UnitTypeTable,
        mask: &mut [i32],
        max_attack_range: i32,
        idx_offset: usize,
    ) {
        let actions = unit.get_unit_actions(gs);
        let center_coordinate = max_attack_range / 2;
        let num_unit_types = utt.get_unit_types().len();
        for action in &actions {
            mask[idx_offset + action.action_type as usize] = 1;
            match action.action_type {
                TYPE_NONE => {}
                TYPE_MOVE => {
                    mask[idx_offset + NUMBER_OF_ACTION_TYPES + action.parameter as usize] = 1;
                }
                TYPE_HARVEST => {
                    mask[idx_offset + NUMBER_OF_ACTION_TYPES + 4 + action.parameter as usize] = 1;
                }
                TYPE_RETURN => {
                    mask[idx_offset + NUMBER_OF_ACTION_TYPES + 4 + 4 + action.parameter as usize] =
                        1;
                }
                TYPE_PRODUCE => {
                    mask[idx_offset
                        + NUMBER_OF_ACTION_TYPES
                        + 4
                        + 4
                        + 4
                        + action.parameter as usize] = 1;
                    let unit_type_id = action
                        .unit_type
                        .and_then(|index| utt.get_unit_type(index))
                        .expect("produce action without a unit type")
                        .id;
                    mask[idx_offset + NUMBER_OF_ACTION_TYPES + 4 + 4 + 4 + 4 + unit_type_id] = 1;
                }
                TYPE_ATTACK_LOCATION => {
                    let relative_x = action.x - unit.x;
                    let relative_y = action.y - unit.y;
                    mask[idx_offset
                        + NUMBER_OF_ACTION_TYPES
                        + 4
                        + 4
                        + 4
                        + 4
                        + num_unit_types
                        + ((center_coordinate + relative_y) * max_attack_range
                            + (center_coordinate + relative_x))
                            as usize] = 1;
                }
                _ => {}
            }
        }
    }
}
