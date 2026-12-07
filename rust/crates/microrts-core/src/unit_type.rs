//! Unit type tables and unit type definitions.
//!
//! This mirrors `rts.units.UnitTypeTable` and `rts.units.UnitType`, including
//! the original JSON parsing quirks (`harvestTime` is read from `produceTime`,
//! `returnTime` is ignored, and some defaults are 10 instead of the field
//! initialisers used by the XML path).

use crate::error::{Error, Result};
use crate::xml::{XmlNode, XmlOut};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

pub const EMPTY_TYPE_TABLE: i32 = -1;
pub const VERSION_ORIGINAL: i32 = 1;
pub const VERSION_ORIGINAL_FINETUNED: i32 = 2;
pub const VERSION_NON_DETERMINISTIC: i32 = 3;

pub const MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH: i32 = 1;
pub const MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM: i32 = 2;
pub const MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING: i32 = 3;

/// A general unit definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitType {
    pub id: usize,
    pub name: String,
    pub cost: i32,
    pub hp: i32,
    pub min_damage: i32,
    pub max_damage: i32,
    pub attack_range: i32,
    pub produce_time: i32,
    pub move_time: i32,
    pub attack_time: i32,
    pub harvest_time: i32,
    pub return_time: i32,
    pub harvest_amount: i32,
    pub sight_radius: i32,
    pub is_resource: bool,
    pub is_stockpile: bool,
    pub can_harvest: bool,
    pub can_move: bool,
    pub can_attack: bool,
    pub produces: Vec<usize>,
    pub produced_by: Vec<usize>,
}

impl Default for UnitType {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            cost: 1,
            hp: 1,
            min_damage: 1,
            max_damage: 1,
            attack_range: 1,
            produce_time: 10,
            move_time: 10,
            attack_time: 10,
            harvest_time: 10,
            return_time: 10,
            harvest_amount: 1,
            sight_radius: 4,
            is_resource: false,
            is_stockpile: false,
            can_harvest: false,
            can_move: true,
            can_attack: true,
            produces: Vec::new(),
            produced_by: Vec::new(),
        }
    }
}

impl UnitType {
    /// Java's `UnitType.equals` compares names only.
    pub fn same_as(&self, other: &UnitType) -> bool {
        self.name == other.name
    }

    fn add_produces(&mut self, other: usize) {
        self.produces.push(other);
    }

    fn add_produced_by(&mut self, other: usize) {
        self.produced_by.push(other);
    }

    fn update_from_xml(
        &mut self,
        node: &XmlNode,
        name_to_index: &HashMap<String, usize>,
    ) -> Result<()> {
        self.cost = node.int_attr("cost")?;
        self.hp = node.int_attr("hp")?;
        self.min_damage = node.int_attr("minDamage")?;
        self.max_damage = node.int_attr("maxDamage")?;
        self.attack_range = node.int_attr("attackRange")?;
        self.produce_time = node.int_attr("produceTime")?;
        self.move_time = node.int_attr("moveTime")?;
        self.attack_time = node.int_attr("attackTime")?;
        self.harvest_time = node.int_attr("harvestTime")?;
        self.return_time = node.int_attr("returnTime")?;
        self.harvest_amount = node.int_attr("harvestAmount")?;
        self.sight_radius = node.int_attr("sightRadius")?;
        self.is_resource = node.bool_attr("isResource")?;
        self.is_stockpile = node.bool_attr("isStockpile")?;
        self.can_harvest = node.bool_attr("canHarvest")?;
        self.can_move = node.bool_attr("canMove")?;
        self.can_attack = node.bool_attr("canAttack")?;

        for child in node.children_named("produces") {
            let name = child
                .attr("type")
                .ok_or_else(|| Error::Xml("missing type on <produces>".to_string()))?;
            let index = name_to_index
                .get(name)
                .ok_or_else(|| Error::Xml(format!("unknown unit type '{name}' in <produces>")))?;
            self.produces.push(*index);
        }
        for child in node.children_named("producedBy") {
            let name = child
                .attr("type")
                .ok_or_else(|| Error::Xml("missing type on <producedBy>".to_string()))?;
            let index = name_to_index
                .get(name)
                .ok_or_else(|| Error::Xml(format!("unknown unit type '{name}' in <producedBy>")))?;
            self.produced_by.push(*index);
        }
        Ok(())
    }

    fn update_from_json(
        &mut self,
        object: &Map<String, Value>,
        name_to_index: &HashMap<String, usize>,
    ) -> Result<()> {
        self.cost = json_int(object, "cost", 1);
        self.hp = json_int(object, "hp", 1);
        self.min_damage = json_int(object, "minDamage", 1);
        self.max_damage = json_int(object, "maxDamage", 1);
        self.attack_range = json_int(object, "attackRange", 1);

        self.produce_time = json_int(object, "produceTime", 10);
        self.move_time = json_int(object, "moveTime", 10);
        self.attack_time = json_int(object, "attackTime", 10);
        // Reference implementation quirk: harvestTime is read from produceTime.
        self.harvest_time = json_int(object, "produceTime", 10);
        self.produce_time = json_int(object, "produceTime", 10);
        // returnTime is intentionally not read.

        self.harvest_amount = json_int(object, "harvestAmount", 10);
        self.sight_radius = json_int(object, "sightRadius", 10);

        self.is_resource = json_bool(object, "isResource", false);
        self.is_stockpile = json_bool(object, "isStockpile", false);
        self.can_harvest = json_bool(object, "canHarvest", false);
        self.can_move = json_bool(object, "canMove", false);
        self.can_attack = json_bool(object, "canAttack", false);

        let produces = object
            .get("produces")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Json("unit type missing produces array".to_string()))?;
        for value in produces {
            let name = value
                .as_str()
                .ok_or_else(|| Error::Json("produces entries must be strings".to_string()))?;
            let index = name_to_index
                .get(name)
                .ok_or_else(|| Error::Json(format!("unknown unit type '{name}' in produces")))?;
            self.produces.push(*index);
        }

        let produced_by = object
            .get("producedBy")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Json("unit type missing producedBy array".to_string()))?;
        for value in produced_by {
            let name = value
                .as_str()
                .ok_or_else(|| Error::Json("producedBy entries must be strings".to_string()))?;
            let index = name_to_index
                .get(name)
                .ok_or_else(|| Error::Json(format!("unknown unit type '{name}' in producedBy")))?;
            self.produced_by.push(*index);
        }
        Ok(())
    }

    pub fn to_xml(&self, out: &mut XmlOut, names: &[String]) {
        out.tag_with_attrs(
            "rts.units.UnitType",
            &[
                ("ID", self.id.to_string()),
                ("name", self.name.clone()),
                ("cost", self.cost.to_string()),
                ("hp", self.hp.to_string()),
                ("minDamage", self.min_damage.to_string()),
                ("maxDamage", self.max_damage.to_string()),
                ("attackRange", self.attack_range.to_string()),
                ("produceTime", self.produce_time.to_string()),
                ("moveTime", self.move_time.to_string()),
                ("attackTime", self.attack_time.to_string()),
                ("harvestTime", self.harvest_time.to_string()),
                ("returnTime", self.return_time.to_string()),
                ("harvestAmount", self.harvest_amount.to_string()),
                ("sightRadius", self.sight_radius.to_string()),
                ("isResource", self.is_resource.to_string()),
                ("isStockpile", self.is_stockpile.to_string()),
                ("canHarvest", self.can_harvest.to_string()),
                ("canMove", self.can_move.to_string()),
                ("canAttack", self.can_attack.to_string()),
            ],
        );
        for index in &self.produces {
            out.tag_with_attrs("produces", &[("type", names[*index].clone())]);
            out.close("produces");
        }
        for index in &self.produced_by {
            out.tag_with_attrs("producedBy", &[("type", names[*index].clone())]);
            out.close("producedBy");
        }
        out.close("rts.units.UnitType");
    }

    pub fn to_json(&self, names: &[String]) -> Value {
        json!({
            "ID": self.id,
            "name": self.name,
            "cost": self.cost,
            "hp": self.hp,
            "minDamage": self.min_damage,
            "maxDamage": self.max_damage,
            "attackRange": self.attack_range,
            "produceTime": self.produce_time,
            "moveTime": self.move_time,
            "attackTime": self.attack_time,
            "harvestTime": self.harvest_time,
            "returnTime": self.return_time,
            "harvestAmount": self.harvest_amount,
            "sightRadius": self.sight_radius,
            "isResource": self.is_resource,
            "isStockpile": self.is_stockpile,
            "canHarvest": self.can_harvest,
            "canMove": self.can_move,
            "canAttack": self.can_attack,
            "produces": self.produces.iter().map(|index| names[*index].clone()).collect::<Vec<_>>(),
            "producedBy": self.produced_by.iter().map(|index| names[*index].clone()).collect::<Vec<_>>(),
        })
    }
}

/// The table of unit types allowed in a game.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitTypeTable {
    pub unit_types: Vec<UnitType>,
    pub move_conflict_resolution_strategy: i32,
}

impl Default for UnitTypeTable {
    fn default() -> Self {
        Self::new(VERSION_ORIGINAL)
    }
}

impl UnitTypeTable {
    pub fn new(version: i32) -> Self {
        Self::new_with_conflict(version, MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH)
    }

    pub fn new_with_conflict(version: i32, crs: i32) -> Self {
        let mut table = Self {
            unit_types: Vec::new(),
            move_conflict_resolution_strategy: crs,
        };
        table.set_unit_type_table(version, crs);
        table
    }

    pub fn empty(crs: i32) -> Self {
        Self {
            unit_types: Vec::new(),
            move_conflict_resolution_strategy: crs,
        }
    }

    pub fn set_unit_type_table(&mut self, version: i32, crs: i32) {
        self.move_conflict_resolution_strategy = crs;
        if version == EMPTY_TYPE_TABLE {
            return;
        }

        // Resource.
        let mut resource = UnitType {
            name: "Resource".to_string(),
            is_resource: true,
            is_stockpile: false,
            can_harvest: false,
            can_move: false,
            can_attack: false,
            sight_radius: 0,
            ..UnitType::default()
        };
        self.add_unit_type(&mut resource);

        // Base.
        let mut base = UnitType {
            name: "Base".to_string(),
            cost: 10,
            hp: 10,
            ..UnitType::default()
        };
        match version {
            VERSION_ORIGINAL => base.produce_time = 250,
            VERSION_ORIGINAL_FINETUNED => base.produce_time = 200,
            // VERSION_NON_DETERMINISTIC deliberately leaves the field at 10.
            _ => {}
        }
        base.is_resource = false;
        base.is_stockpile = true;
        base.can_harvest = false;
        base.can_move = false;
        base.can_attack = false;
        base.sight_radius = 5;
        let base_index = self.unit_types.len();
        self.add_unit_type(&mut base);

        // Barracks.
        let mut barracks = UnitType {
            name: "Barracks".to_string(),
            cost: 5,
            hp: 4,
            ..UnitType::default()
        };
        match version {
            VERSION_ORIGINAL => barracks.produce_time = 200,
            VERSION_ORIGINAL_FINETUNED | VERSION_NON_DETERMINISTIC => barracks.produce_time = 100,
            _ => {}
        }
        barracks.is_resource = false;
        barracks.is_stockpile = false;
        barracks.can_harvest = false;
        barracks.can_move = false;
        barracks.can_attack = false;
        barracks.sight_radius = 3;
        let barracks_index = self.unit_types.len();
        self.add_unit_type(&mut barracks);

        // Worker.
        let mut worker = UnitType {
            name: "Worker".to_string(),
            cost: 1,
            hp: 1,
            attack_range: 1,
            produce_time: 50,
            move_time: 10,
            attack_time: 5,
            harvest_time: 20,
            return_time: 10,
            is_resource: false,
            is_stockpile: false,
            can_harvest: true,
            can_move: true,
            can_attack: true,
            sight_radius: 3,
            ..UnitType::default()
        };
        match version {
            VERSION_ORIGINAL | VERSION_ORIGINAL_FINETUNED => {
                worker.min_damage = 1;
                worker.max_damage = 1;
            }
            VERSION_NON_DETERMINISTIC => {
                worker.min_damage = 0;
                worker.max_damage = 2;
            }
            _ => {}
        }
        let worker_index = self.unit_types.len();
        self.add_unit_type(&mut worker);

        // Light.
        let mut light = UnitType {
            name: "Light".to_string(),
            cost: 2,
            hp: 4,
            attack_range: 1,
            produce_time: 80,
            move_time: 8,
            attack_time: 5,
            is_resource: false,
            is_stockpile: false,
            can_harvest: false,
            can_move: true,
            can_attack: true,
            sight_radius: 2,
            ..UnitType::default()
        };
        match version {
            VERSION_ORIGINAL | VERSION_ORIGINAL_FINETUNED => {
                light.min_damage = 2;
                light.max_damage = 2;
            }
            VERSION_NON_DETERMINISTIC => {
                light.min_damage = 1;
                light.max_damage = 3;
            }
            _ => {}
        }
        let light_index = self.unit_types.len();
        self.add_unit_type(&mut light);

        // Heavy.
        let mut heavy = UnitType {
            name: "Heavy".to_string(),
            attack_range: 1,
            produce_time: 120,
            ..UnitType::default()
        };
        match version {
            VERSION_ORIGINAL | VERSION_ORIGINAL_FINETUNED => {
                heavy.min_damage = 4;
                heavy.max_damage = 4;
            }
            VERSION_NON_DETERMINISTIC => {
                heavy.min_damage = 0;
                heavy.max_damage = 6;
            }
            _ => {}
        }
        match version {
            VERSION_ORIGINAL => {
                heavy.move_time = 12;
                heavy.hp = 4;
                heavy.cost = 2;
            }
            VERSION_ORIGINAL_FINETUNED | VERSION_NON_DETERMINISTIC => {
                heavy.move_time = 10;
                heavy.hp = 8;
                heavy.cost = 3;
            }
            _ => {}
        }
        heavy.attack_time = 5;
        heavy.is_resource = false;
        heavy.is_stockpile = false;
        heavy.can_harvest = false;
        heavy.can_move = true;
        heavy.can_attack = true;
        heavy.sight_radius = 2;
        let heavy_index = self.unit_types.len();
        self.add_unit_type(&mut heavy);

        // Ranged.
        let mut ranged = UnitType {
            name: "Ranged".to_string(),
            cost: 2,
            hp: 1,
            attack_range: 3,
            produce_time: 100,
            move_time: 10,
            attack_time: 5,
            is_resource: false,
            is_stockpile: false,
            can_harvest: false,
            can_move: true,
            can_attack: true,
            sight_radius: 3,
            ..UnitType::default()
        };
        match version {
            VERSION_ORIGINAL | VERSION_ORIGINAL_FINETUNED => {
                ranged.min_damage = 1;
                ranged.max_damage = 1;
            }
            VERSION_NON_DETERMINISTIC => {
                ranged.min_damage = 1;
                ranged.max_damage = 2;
            }
            _ => {}
        }
        let ranged_index = self.unit_types.len();
        self.add_unit_type(&mut ranged);

        self.unit_types[base_index].add_produces(worker_index);
        self.unit_types[worker_index].add_produced_by(base_index);
        self.unit_types[barracks_index].add_produces(light_index);
        self.unit_types[light_index].add_produced_by(barracks_index);
        self.unit_types[barracks_index].add_produces(heavy_index);
        self.unit_types[heavy_index].add_produced_by(barracks_index);
        self.unit_types[barracks_index].add_produces(ranged_index);
        self.unit_types[ranged_index].add_produced_by(barracks_index);
        self.unit_types[worker_index].add_produces(base_index);
        self.unit_types[base_index].add_produced_by(worker_index);
        self.unit_types[worker_index].add_produces(barracks_index);
        self.unit_types[barracks_index].add_produced_by(worker_index);
    }

    pub fn add_unit_type(&mut self, unit_type: &mut UnitType) -> usize {
        unit_type.id = self.unit_types.len();
        let index = self.unit_types.len();
        self.unit_types.push(unit_type.clone());
        index
    }

    /// Java-style lookup by numeric ID (list index).
    pub fn get_unit_type(&self, id: usize) -> Option<&UnitType> {
        self.unit_types.get(id)
    }

    /// Java-style name lookup, returning the first match.
    pub fn get_unit_type_by_name(&self, name: &str) -> Option<&UnitType> {
        self.unit_types.iter().find(|ut| ut.name == name)
    }

    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.unit_types.iter().position(|ut| ut.name == name)
    }

    pub fn get_unit_types(&self) -> &[UnitType] {
        &self.unit_types
    }

    pub fn get_max_attack_range(&self) -> i32 {
        self.unit_types
            .iter()
            .map(|ut| ut.attack_range)
            .max()
            .unwrap_or(0)
    }

    pub fn names(&self) -> Vec<String> {
        self.unit_types.iter().map(|ut| ut.name.clone()).collect()
    }

    pub fn from_xml_node(root: &XmlNode) -> Result<Self> {
        let crs = root
            .attr("moveConflictResolutionStrategy")
            .ok_or_else(|| {
                Error::Xml("UnitTypeTable missing moveConflictResolutionStrategy".to_string())
            })?
            .trim()
            .parse::<i32>()
            .map_err(|_| Error::Xml("invalid moveConflictResolutionStrategy".to_string()))?;
        let mut table = Self::empty(crs);

        // Stubs first, exactly like the reference implementation.
        let mut name_to_index = HashMap::new();
        for child in root
            .children
            .iter()
            .filter(|child| child.name == "rts.units.UnitType")
        {
            let mut stub = UnitType::default();
            let raw_id = child
                .required_attr("ID")?
                .trim()
                .parse::<usize>()
                .map_err(|_| Error::Xml("invalid UnitType ID".to_string()))?;
            stub.id = raw_id;
            stub.name = child.required_attr("name")?.to_string();
            let index = table.unit_types.len();
            if !name_to_index.contains_key(&stub.name) {
                name_to_index.insert(stub.name.clone(), index);
            }
            table.unit_types.push(stub);
        }

        for child in root
            .children
            .iter()
            .filter(|child| child.name == "rts.units.UnitType")
        {
            let name = child.required_attr("name")?.to_string();
            let index = *name_to_index
                .get(&name)
                .ok_or_else(|| Error::Xml(format!("unknown unit type '{name}'")))?;
            table.unit_types[index].update_from_xml(child, &name_to_index)?;
        }

        Ok(table)
    }

    pub fn from_xml_str(xml: &str) -> Result<Self> {
        let node = crate::xml::parse_xml(xml.as_bytes())?;
        Self::from_xml_node(&node)
    }

    pub fn from_json_str(json: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(json)?;
        Self::from_json_value(&value)
    }

    pub fn from_json_value(value: &Value) -> Result<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| Error::Json("UnitTypeTable must be an object".to_string()))?;
        let crs = object
            .get("moveConflictResolutionStrategy")
            .and_then(Value::as_i64)
            .unwrap_or(MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH as i64) as i32;
        let mut table = Self::empty(crs);

        let array = object
            .get("unitTypes")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Json("UnitTypeTable missing unitTypes".to_string()))?;

        let mut name_to_index = HashMap::new();
        for value in array {
            let unit_object = value
                .as_object()
                .ok_or_else(|| Error::Json("unit type must be an object".to_string()))?;
            let stub = UnitType {
                id: unit_object
                    .get("ID")
                    .and_then(Value::as_i64)
                    .map(|value| value as usize)
                    .unwrap_or(usize::MAX),
                name: unit_object
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                ..UnitType::default()
            };
            let index = table.unit_types.len();
            if !name_to_index.contains_key(&stub.name) {
                name_to_index.insert(stub.name.clone(), index);
            }
            table.unit_types.push(stub);
        }

        for value in array {
            let unit_object = value
                .as_object()
                .ok_or_else(|| Error::Json("unit type must be an object".to_string()))?;
            let name = unit_object
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::Json("unit type missing name".to_string()))?;
            let index = *name_to_index
                .get(name)
                .ok_or_else(|| Error::Json(format!("unknown unit type '{name}'")))?;
            table.unit_types[index].update_from_json(unit_object, &name_to_index)?;
        }

        Ok(table)
    }

    pub fn to_xml(&self) -> String {
        let mut out = XmlOut::new();
        out.tag_with_attrs(
            "rts.units.UnitTypeTable",
            &[(
                "moveConflictResolutionStrategy",
                self.move_conflict_resolution_strategy.to_string(),
            )],
        );
        let names = self.names();
        for unit_type in &self.unit_types {
            unit_type.to_xml(&mut out, &names);
        }
        out.close("rts.units.UnitTypeTable");
        out.into_string()
    }

    pub fn to_json_value(&self) -> Value {
        let names = self.names();
        json!({
            "moveConflictResolutionStrategy": self.move_conflict_resolution_strategy,
            "unitTypes": self.unit_types.iter().map(|ut| ut.to_json(&names)).collect::<Vec<_>>(),
        })
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(&self.to_json_value()).expect("serde_json serialisation cannot fail")
    }
}

fn json_int(object: &Map<String, Value>, key: &str, default: i32) -> i32 {
    object
        .get(key)
        .and_then(Value::as_i64)
        .unwrap_or(default as i64) as i32
}

fn json_bool(object: &Map<String, Value>, key: &str, default: bool) -> bool {
    object.get(key).and_then(Value::as_bool).unwrap_or(default)
}
