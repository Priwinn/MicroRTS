//! Unit types, unit instances and players.
//!
//! This is a faithful port of `rts.units.UnitType`, `rts.units.UnitTypeTable`,
//! `rts.units.Unit` and `rts.Player`. See the quirk list in
//! `docs/RUST_MIGRATION_PLAN.md`.

use crate::error::{Error, Result};
use crate::json;
use crate::rng;
use crate::xml::{self, XmlWriter};
use serde_json::Value;
use std::fmt;
use std::hash::{Hash, Hasher};

pub type UnitTypeId = usize;

pub const EMPTY_TYPE_TABLE: i32 = -1;
pub const VERSION_ORIGINAL: i32 = 1;
pub const VERSION_ORIGINAL_FINETUNED: i32 = 2;
pub const VERSION_NON_DETERMINISTIC: i32 = 3;

pub const MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH: i32 = 1;
pub const MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM: i32 = 2;
pub const MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING: i32 = 3;

/// A general unit definition (`rts.units.UnitType`).
#[derive(Clone, Debug, PartialEq)]
pub struct UnitType {
    pub id: i32,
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
    /// Indices into `UnitTypeTable::unit_types`, in declaration order.
    pub produces: Vec<UnitTypeId>,
    /// Indices into `UnitTypeTable::unit_types`, in declaration order.
    pub produced_by: Vec<UnitTypeId>,
}

impl Default for UnitType {
    fn default() -> Self {
        UnitType {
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

/// The unit type table (`rts.units.UnitTypeTable`).
#[derive(Clone, Debug)]
pub struct UnitTypeTable {
    pub unit_types: Vec<UnitType>,
    pub move_conflict_resolution_strategy: i32,
}

impl Default for UnitTypeTable {
    fn default() -> Self {
        Self::new(VERSION_ORIGINAL, MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH)
    }
}

impl UnitTypeTable {
    pub fn empty() -> Self {
        UnitTypeTable {
            unit_types: Vec::new(),
            move_conflict_resolution_strategy: MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH,
        }
    }

    /// Equivalent to `new UnitTypeTable(version, crs)`.
    pub fn new(version: i32, crs: i32) -> Self {
        let mut utt = UnitTypeTable::empty();
        utt.set_unit_type_table(version, crs);
        utt
    }

    /// Equivalent to `UnitTypeTable.setUnitTypeTable`. Note that, like Java, this
    /// appends to the existing list rather than clearing it.
    pub fn set_unit_type_table(&mut self, version: i32, crs: i32) {
        self.move_conflict_resolution_strategy = crs;
        if version == EMPTY_TYPE_TABLE {
            return;
        }

        // RESOURCE
        let mut resource = UnitType::default();
        resource.name = "Resource".to_string();
        resource.is_resource = true;
        resource.is_stockpile = false;
        resource.can_harvest = false;
        resource.can_move = false;
        resource.can_attack = false;
        resource.sight_radius = 0;
        let resource_id = self.add_unit_type(resource);

        // BASE
        let mut base = UnitType::default();
        base.name = "Base".to_string();
        base.cost = 10;
        base.hp = 10;
        match version {
            VERSION_ORIGINAL => base.produce_time = 250,
            VERSION_ORIGINAL_FINETUNED => base.produce_time = 200,
            _ => {}
        }
        base.is_resource = false;
        base.is_stockpile = true;
        base.can_harvest = false;
        base.can_move = false;
        base.can_attack = false;
        base.sight_radius = 5;
        let base_id = self.add_unit_type(base);

        // BARRACKS
        let mut barracks = UnitType::default();
        barracks.name = "Barracks".to_string();
        barracks.cost = 5;
        barracks.hp = 4;
        match version {
            VERSION_ORIGINAL => barracks.produce_time = 200,
            VERSION_ORIGINAL_FINETUNED | VERSION_NON_DETERMINISTIC => {
                barracks.produce_time = 100
            }
            _ => {}
        }
        barracks.is_resource = false;
        barracks.is_stockpile = false;
        barracks.can_harvest = false;
        barracks.can_move = false;
        barracks.can_attack = false;
        barracks.sight_radius = 3;
        let barracks_id = self.add_unit_type(barracks);

        // WORKER
        let mut worker = UnitType::default();
        worker.name = "Worker".to_string();
        worker.cost = 1;
        worker.hp = 1;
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
        worker.attack_range = 1;
        worker.produce_time = 50;
        worker.move_time = 10;
        worker.attack_time = 5;
        worker.harvest_time = 20;
        worker.return_time = 10;
        worker.is_resource = false;
        worker.is_stockpile = false;
        worker.can_harvest = true;
        worker.can_move = true;
        worker.can_attack = true;
        worker.sight_radius = 3;
        let worker_id = self.add_unit_type(worker);

        // LIGHT
        let mut light = UnitType::default();
        light.name = "Light".to_string();
        light.cost = 2;
        light.hp = 4;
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
        light.attack_range = 1;
        light.produce_time = 80;
        light.move_time = 8;
        light.attack_time = 5;
        light.is_resource = false;
        light.is_stockpile = false;
        light.can_harvest = false;
        light.can_move = true;
        light.can_attack = true;
        light.sight_radius = 2;
        let light_id = self.add_unit_type(light);

        // HEAVY
        let mut heavy = UnitType::default();
        heavy.name = "Heavy".to_string();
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
        heavy.attack_range = 1;
        heavy.produce_time = 120;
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
        let heavy_id = self.add_unit_type(heavy);

        // RANGED
        let mut ranged = UnitType::default();
        ranged.name = "Ranged".to_string();
        ranged.cost = 2;
        ranged.hp = 1;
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
        ranged.attack_range = 3;
        ranged.produce_time = 100;
        ranged.move_time = 10;
        ranged.attack_time = 5;
        ranged.is_resource = false;
        ranged.is_stockpile = false;
        ranged.can_harvest = false;
        ranged.can_move = true;
        ranged.can_attack = true;
        ranged.sight_radius = 3;
        let ranged_id = self.add_unit_type(ranged);

        Self::link_produces(&mut self.unit_types, base_id, worker_id);
        Self::link_produces(&mut self.unit_types, barracks_id, light_id);
        Self::link_produces(&mut self.unit_types, barracks_id, heavy_id);
        Self::link_produces(&mut self.unit_types, barracks_id, ranged_id);
        Self::link_produces(&mut self.unit_types, worker_id, base_id);
        Self::link_produces(&mut self.unit_types, worker_id, barracks_id);

        let _ = resource_id;
    }

    fn link_produces(all: &mut [UnitType], producer: UnitTypeId, target: UnitTypeId) {
        all[producer].produces.push(target);
        all[target].produced_by.push(producer);
    }

    pub fn add_unit_type(&mut self, mut ut: UnitType) -> UnitTypeId {
        ut.id = self.unit_types.len() as i32;
        let id = self.unit_types.len();
        self.unit_types.push(ut);
        id
    }

    pub fn get_unit_type(&self, id: UnitTypeId) -> Option<&UnitType> {
        self.unit_types.get(id)
    }

    pub fn get_unit_type_checked(&self, id: UnitTypeId) -> Result<&UnitType> {
        self.get_unit_type(id)
            .ok_or_else(|| Error::Invalid(format!("unknown unit type ID {id}")))
    }

    pub fn get_unit_type_by_name(&self, name: &str) -> Option<&UnitType> {
        self.unit_types.iter().find(|ut| ut.name == name)
    }

    pub fn index_of_name(&self, name: &str) -> Option<UnitTypeId> {
        self.unit_types.iter().position(|ut| ut.name == name)
    }

    pub fn get_unit_type_id(&self, name: &str) -> Result<UnitTypeId> {
        self.index_of_name(name)
            .ok_or_else(|| Error::Invalid(format!("unknown unit type '{name}'")))
    }

    pub fn max_attack_range(&self) -> i32 {
        self.unit_types
            .iter()
            .map(|ut| ut.attack_range)
            .max()
            .unwrap_or(0)
    }

    /// Equivalent to `UnitTypeTable.fromXML(Element)`.
    pub fn from_xml_str(s: &str) -> Result<Self> {
        let doc = xml::parse(s)?;
        Self::from_xml_node(xml::root(&doc))
    }

    pub fn from_xml_node(root: roxmltree::Node<'_, '_>) -> Result<Self> {
        let mut utt = UnitTypeTable::empty();
        utt.move_conflict_resolution_strategy =
            xml::attr_i32(root, "moveConflictResolutionStrategy")?;

        let nodes: Vec<roxmltree::Node<'_, '_>> = xml::element_children(root).collect();
        for n in &nodes {
            utt.unit_types.push(UnitType {
                id: xml::attr_i32(*n, "ID")?,
                name: xml::req_attr(*n, "name")?.to_string(),
                ..UnitType::default()
            });
        }
        for (i, n) in nodes.iter().enumerate() {
            utt.update_from_xml(i, *n)?;
        }
        Ok(utt)
    }

    fn update_from_xml(&mut self, index: UnitTypeId, n: roxmltree::Node<'_, '_>) -> Result<()> {
        let mut ut = self.unit_types[index].clone();
        ut.cost = xml::attr_i32(n, "cost")?;
        ut.hp = xml::attr_i32(n, "hp")?;
        ut.min_damage = xml::attr_i32(n, "minDamage")?;
        ut.max_damage = xml::attr_i32(n, "maxDamage")?;
        ut.attack_range = xml::attr_i32(n, "attackRange")?;
        ut.produce_time = xml::attr_i32(n, "produceTime")?;
        ut.move_time = xml::attr_i32(n, "moveTime")?;
        ut.attack_time = xml::attr_i32(n, "attackTime")?;
        ut.harvest_time = xml::attr_i32(n, "harvestTime")?;
        ut.return_time = xml::attr_i32(n, "returnTime")?;
        ut.harvest_amount = xml::attr_i32(n, "harvestAmount")?;
        ut.sight_radius = xml::attr_i32(n, "sightRadius")?;
        ut.is_resource = xml::attr_bool(n, "isResource")?;
        ut.is_stockpile = xml::attr_bool(n, "isStockpile")?;
        ut.can_harvest = xml::attr_bool(n, "canHarvest")?;
        ut.can_move = xml::attr_bool(n, "canMove")?;
        ut.can_attack = xml::attr_bool(n, "canAttack")?;

        let mut produces = Vec::new();
        for c in xml::element_children(n).filter(|c| c.tag_name().name() == "produces") {
            let name = xml::req_attr(c, "type")?;
            produces.push(self.get_unit_type_id(name)?);
        }
        let mut produced_by = Vec::new();
        for c in xml::element_children(n).filter(|c| c.tag_name().name() == "producedBy") {
            let name = xml::req_attr(c, "type")?;
            produced_by.push(self.get_unit_type_id(name)?);
        }
        ut.produces = produces;
        ut.produced_by = produced_by;
        self.unit_types[index] = ut;
        Ok(())
    }

    /// Equivalent to `UnitTypeTable.fromJSON(String)`.
    pub fn from_json_str(s: &str) -> Result<Self> {
        let v = json::parse(s)?;
        Self::from_json_value(&v)
    }

    pub fn from_json_value(v: &Value) -> Result<Self> {
        let mut utt = UnitTypeTable::empty();
        utt.move_conflict_resolution_strategy = json::get_i32(
            v,
            "moveConflictResolutionStrategy",
            MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH,
        )?;

        let arr = json::get_array(v, "unitTypes")?;
        for item in arr {
            let id = json::get_i32(item, "ID", -1)?;
            let name = json::get_str_opt(item, "name").unwrap_or("").to_string();
            utt.unit_types.push(UnitType {
                id,
                name,
                ..UnitType::default()
            });
        }
        for (i, item) in arr.iter().enumerate() {
            utt.update_from_json(i, item)?;
        }
        Ok(utt)
    }

    fn update_from_json(&mut self, index: UnitTypeId, o: &Value) -> Result<()> {
        let mut ut = self.unit_types[index].clone();
        ut.cost = json::get_i32(o, "cost", 1)?;
        ut.hp = json::get_i32(o, "hp", 1)?;
        ut.min_damage = json::get_i32(o, "minDamage", 1)?;
        ut.max_damage = json::get_i32(o, "maxDamage", 1)?;
        ut.attack_range = json::get_i32(o, "attackRange", 1)?;
        ut.produce_time = json::get_i32(o, "produceTime", 10)?;
        ut.move_time = json::get_i32(o, "moveTime", 10)?;
        ut.attack_time = json::get_i32(o, "attackTime", 10)?;
        // Java reads "produceTime" here, not "harvestTime".
        ut.harvest_time = json::get_i32(o, "produceTime", 10)?;
        ut.produce_time = json::get_i32(o, "produceTime", 10)?;
        ut.harvest_amount = json::get_i32(o, "harvestAmount", 10)?;
        ut.sight_radius = json::get_i32(o, "sightRadius", 10)?;
        ut.is_resource = json::get_bool(o, "isResource", false)?;
        ut.is_stockpile = json::get_bool(o, "isStockpile", false)?;
        ut.can_harvest = json::get_bool(o, "canHarvest", false)?;
        ut.can_move = json::get_bool(o, "canMove", false)?;
        ut.can_attack = json::get_bool(o, "canAttack", false)?;

        let mut produces = Vec::new();
        for item in json::get_array(o, "produces")? {
            let name = item
                .as_str()
                .ok_or_else(|| Error::Json("produces entry is not a string".to_string()))?;
            produces.push(self.get_unit_type_id(name)?);
        }
        let mut produced_by = Vec::new();
        for item in json::get_array(o, "producedBy")? {
            let name = item
                .as_str()
                .ok_or_else(|| Error::Json("producedBy entry is not a string".to_string()))?;
            produced_by.push(self.get_unit_type_id(name)?);
        }
        ut.produces = produces;
        ut.produced_by = produced_by;
        self.unit_types[index] = ut;
        Ok(())
    }

    pub fn to_xml(&self) -> String {
        let mut w = XmlWriter::new();
        self.write_xml(&mut w);
        w.into_string()
    }

    pub fn write_xml(&self, w: &mut XmlWriter) {
        w.open_attrs(
            "rts.units.UnitTypeTable",
            &format!(
                "moveConflictResolutionStrategy=\"{}\"",
                self.move_conflict_resolution_strategy
            ),
        );
        for ut in &self.unit_types {
            ut.write_xml(w, self);
        }
        w.close("rts.units.UnitTypeTable");
    }

    pub fn to_json_string(&self) -> String {
        let mut s = String::new();
        s.push_str("{\"moveConflictResolutionStrategy\":");
        s.push_str(&self.move_conflict_resolution_strategy.to_string());
        s.push_str(",\"unitTypes\":[");
        for (i, ut) in self.unit_types.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            ut.write_json(&mut s, self);
        }
        s.push_str("]}");
        s
    }
}

impl UnitType {
    pub fn add_produces(&mut self, target: UnitTypeId, all: &mut [UnitType]) {
        self.produces.push(target);
        all[target].produced_by.push(self.id as usize);
    }

    pub fn write_xml(&self, w: &mut XmlWriter, utt: &UnitTypeTable) {
        w.open_attrs(
            "rts.units.UnitType",
            &format!(
                "ID=\"{}\" name=\"{}\" cost=\"{}\" hp=\"{}\" minDamage=\"{}\" maxDamage=\"{}\" attackRange=\"{}\" produceTime=\"{}\" moveTime=\"{}\" attackTime=\"{}\" harvestTime=\"{}\" returnTime=\"{}\" harvestAmount=\"{}\" sightRadius=\"{}\" isResource=\"{}\" isStockpile=\"{}\" canHarvest=\"{}\" canMove=\"{}\" canAttack=\"{}\"",
                self.id,
                self.name,
                self.cost,
                self.hp,
                self.min_damage,
                self.max_damage,
                self.attack_range,
                self.produce_time,
                self.move_time,
                self.attack_time,
                self.harvest_time,
                self.return_time,
                self.harvest_amount,
                self.sight_radius,
                self.is_resource,
                self.is_stockpile,
                self.can_harvest,
                self.can_move,
                self.can_attack
            ),
        );
        for id in &self.produces {
            w.open_attrs("produces", &format!("type=\"{}\"", utt.unit_types[*id].name));
            w.close("produces");
        }
        for id in &self.produced_by {
            w.open_attrs(
                "producedBy",
                &format!("type=\"{}\"", utt.unit_types[*id].name),
            );
            w.close("producedBy");
        }
        w.close("rts.units.UnitType");
    }

    pub fn write_json(&self, out: &mut String, utt: &UnitTypeTable) {
        out.push_str("{\"ID\":");
        out.push_str(&self.id.to_string());
        out.push_str(", \"name\":");
        out.push_str(&json::string(&self.name));
        out.push_str(", \"cost\":");
        out.push_str(&self.cost.to_string());
        out.push_str(", \"hp\":");
        out.push_str(&self.hp.to_string());
        out.push_str(", \"minDamage\":");
        out.push_str(&self.min_damage.to_string());
        out.push_str(", \"maxDamage\":");
        out.push_str(&self.max_damage.to_string());
        out.push_str(", \"attackRange\":");
        out.push_str(&self.attack_range.to_string());
        out.push_str(", \"produceTime\":");
        out.push_str(&self.produce_time.to_string());
        out.push_str(", \"moveTime\":");
        out.push_str(&self.move_time.to_string());
        out.push_str(", \"attackTime\":");
        out.push_str(&self.attack_time.to_string());
        out.push_str(", \"harvestTime\":");
        out.push_str(&self.harvest_time.to_string());
        out.push_str(", \"returnTime\":");
        out.push_str(&self.return_time.to_string());
        out.push_str(", \"harvestAmount\":");
        out.push_str(&self.harvest_amount.to_string());
        out.push_str(", \"sightRadius\":");
        out.push_str(&self.sight_radius.to_string());
        out.push_str(", \"isResource\":");
        out.push_str(if self.is_resource { "true" } else { "false" });
        out.push_str(", \"isStockpile\":");
        out.push_str(if self.is_stockpile { "true" } else { "false" });
        out.push_str(", \"canHarvest\":");
        out.push_str(if self.can_harvest { "true" } else { "false" });
        out.push_str(", \"canMove\":");
        out.push_str(if self.can_move { "true" } else { "false" });
        out.push_str(", \"canAttack\":");
        out.push_str(if self.can_attack { "true" } else { "false" });
        out.push_str(", \"produces\":[");
        for (i, id) in self.produces.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&json::string(&utt.unit_types[*id].name));
        }
        out.push_str("], \"producedBy\":[");
        for (i, id) in self.produced_by.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&json::string(&utt.unit_types[*id].name));
        }
        out.push_str("]}");
    }
}

/// A unit instance (`rts.units.Unit`).
///
/// `slot` emulates Java object identity: it never changes and is what action
/// assignments are keyed by. `id` is the public, mutable ID serialized in traces.
#[derive(Clone, Debug)]
pub struct Unit {
    pub slot: u64,
    pub id: u64,
    pub player: i32,
    pub type_id: UnitTypeId,
    pub x: i32,
    pub y: i32,
    pub resources: i32,
    pub hitpoints: i32,
}

impl PartialEq for Unit {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot
    }
}

impl Eq for Unit {}

impl Hash for Unit {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.slot.hash(state);
    }
}

impl Unit {
    /// Equivalent to `new Unit(int player, UnitType, x, y, resources)`.
    pub fn new(
        player: i32,
        type_id: UnitTypeId,
        type_hp: i32,
        x: i32,
        y: i32,
        resources: i32,
    ) -> Self {
        Unit {
            slot: rng::next_unit_slot(),
            id: rng::next_unit_id(),
            player,
            type_id,
            x,
            y,
            resources,
            hitpoints: type_hp,
        }
    }

    /// Equivalent to the constructor that receives an explicit ID.
    pub fn with_id(
        id: u64,
        player: i32,
        type_id: UnitTypeId,
        type_hp: i32,
        x: i32,
        y: i32,
        resources: i32,
    ) -> Self {
        rng::ensure_next_unit_id(id);
        Unit {
            slot: rng::next_unit_slot(),
            id,
            player,
            type_id,
            x,
            y,
            resources,
            hitpoints: type_hp,
        }
    }

    #[inline]
    pub fn get_position(&self, width: i32) -> i32 {
        self.x + width * self.y
    }

    pub fn to_xml(&self, w: &mut XmlWriter, utt: &UnitTypeTable) {
        let name = &utt.unit_types[self.type_id].name;
        w.open_attrs(
            "rts.units.Unit",
            &format!(
                "type=\"{}\" ID=\"{}\" player=\"{}\" x=\"{}\" y=\"{}\" resources=\"{}\" hitpoints=\"{}\" ",
                name, self.id, self.player, self.x, self.y, self.resources, self.hitpoints
            ),
        );
        w.close("rts.units.Unit");
    }

    pub fn write_json(&self, out: &mut String, utt: &UnitTypeTable) {
        out.push_str("{\"type\":");
        out.push_str(&json::string(&utt.unit_types[self.type_id].name));
        out.push_str(", \"ID\":");
        out.push_str(&self.id.to_string());
        out.push_str(", \"player\":");
        out.push_str(&self.player.to_string());
        out.push_str(", \"x\":");
        out.push_str(&self.x.to_string());
        out.push_str(", \"y\":");
        out.push_str(&self.y.to_string());
        out.push_str(", \"resources\":");
        out.push_str(&self.resources.to_string());
        out.push_str(", \"hitpoints\":");
        out.push_str(&self.hitpoints.to_string());
        out.push('}');
    }

    pub fn from_xml_node(n: roxmltree::Node<'_, '_>, utt: &UnitTypeTable) -> Result<Self> {
        let type_name = xml::req_attr(n, "type")?;
        let type_id = utt.get_unit_type_id(type_name)?;
        let id = xml::attr_i64(n, "ID")? as u64;
        let player = xml::attr_i32(n, "player")?;
        let x = xml::attr_i32(n, "x")?;
        let y = xml::attr_i32(n, "y")?;
        let resources = xml::attr_i32(n, "resources")?;
        let hitpoints = xml::attr_i32(n, "hitpoints")?;
        let mut u = Unit::with_id(
            id,
            player,
            type_id,
            utt.unit_types[type_id].hp,
            x,
            y,
            resources,
        );
        u.hitpoints = hitpoints;
        Ok(u)
    }

    pub fn from_json_value(v: &Value, utt: &UnitTypeTable) -> Result<Self> {
        let type_name = json::get_str_opt(v, "type")
            .ok_or_else(|| Error::Json("unit is missing 'type'".to_string()))?;
        let type_id = utt.get_unit_type_id(type_name)?;
        let id = json::get_i64(v, "ID", -1)? as u64;
        let player = json::get_i32(v, "player", -1)?;
        let x = json::get_i32(v, "x", 0)?;
        let y = json::get_i32(v, "y", 0)?;
        let resources = json::get_i32(v, "resources", 0)?;
        let hitpoints = json::get_i32(v, "hitpoints", 1)?;
        let mut u = Unit::with_id(
            id,
            player,
            type_id,
            utt.unit_types[type_id].hp,
            x,
            y,
            resources,
        );
        u.hitpoints = hitpoints;
        Ok(u)
    }
}

/// A microRTS player (`rts.Player`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Player {
    pub id: i32,
    pub resources: i32,
}

impl Player {
    pub fn new(id: i32, resources: i32) -> Self {
        Player { id, resources }
    }

    pub fn to_xml(&self, w: &mut XmlWriter) {
        w.open_attrs(
            "rts.Player",
            &format!("ID=\"{}\" resources=\"{}\"", self.id, self.resources),
        );
        w.close("rts.Player");
    }

    pub fn write_json(&self, out: &mut String) {
        out.push_str("{\"ID\":");
        out.push_str(&self.id.to_string());
        out.push_str(", \"resources\":");
        out.push_str(&self.resources.to_string());
        out.push('}');
    }

    pub fn from_xml_node(n: roxmltree::Node<'_, '_>) -> Result<Self> {
        Ok(Player::new(
            xml::attr_i32(n, "ID")?,
            xml::attr_i32(n, "resources")?,
        ))
    }

    pub fn from_json_value(v: &Value) -> Result<Self> {
        Ok(Player::new(
            json::get_i32(v, "ID", -1)?,
            json::get_i32(v, "resources", 0)?,
        ))
    }
}

impl fmt::Display for Player {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "player {}({})", self.id, self.resources)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balance_versions_match_java_rules() {
        let original = UnitTypeTable::new(VERSION_ORIGINAL, 1);
        assert_eq!(original.unit_types.len(), 7);
        assert_eq!(original.unit_types[0].name, "Resource");
        assert_eq!(original.unit_types[1].produce_time, 250);
        assert_eq!(original.unit_types[2].produce_time, 200);
        assert_eq!(original.unit_types[5].hp, 4);
        assert_eq!(original.unit_types[5].move_time, 12);
        assert_eq!(original.unit_types[5].cost, 2);

        let fine = UnitTypeTable::new(VERSION_ORIGINAL_FINETUNED, 1);
        assert_eq!(fine.unit_types[1].produce_time, 200);
        assert_eq!(fine.unit_types[2].produce_time, 100);
        assert_eq!(fine.unit_types[5].hp, 8);
        assert_eq!(fine.unit_types[5].move_time, 10);
        assert_eq!(fine.unit_types[5].cost, 3);

        let nondet = UnitTypeTable::new(VERSION_NON_DETERMINISTIC, 1);
        // Java leaves the base produce time at the UnitType default (10) for v3.
        assert_eq!(nondet.unit_types[1].produce_time, 10);
        assert_eq!(nondet.unit_types[2].produce_time, 100);
        assert_eq!(nondet.unit_types[3].min_damage, 0);
        assert_eq!(nondet.unit_types[3].max_damage, 2);
        assert_eq!(nondet.unit_types[6].min_damage, 1);
        assert_eq!(nondet.unit_types[6].max_damage, 2);
    }

    #[test]
    fn produces_relationships() {
        let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
        let base = utt.get_unit_type_by_name("Base").unwrap();
        assert_eq!(base.produces.len(), 1);
        assert_eq!(
            utt.unit_types[base.produces[0]].name,
            "Worker"
        );
        let worker = utt.get_unit_type_by_name("Worker").unwrap();
        let names: Vec<&str> = worker
            .produces
            .iter()
            .map(|id| utt.unit_types[*id].name.as_str())
            .collect();
        assert_eq!(names, vec!["Base", "Barracks"]);
        let barracks = utt.get_unit_type_by_name("Barracks").unwrap();
        let names: Vec<&str> = barracks
            .produces
            .iter()
            .map(|id| utt.unit_types[*id].name.as_str())
            .collect();
        assert_eq!(names, vec!["Light", "Heavy", "Ranged"]);
    }

    #[test]
    fn json_round_trip_keeps_java_quirk() {
        let utt = UnitTypeTable::new(VERSION_ORIGINAL, 2);
        let json = utt.to_json_string();
        let parsed = UnitTypeTable::from_json_str(&json).unwrap();
        assert_eq!(
            parsed.move_conflict_resolution_strategy,
            utt.move_conflict_resolution_strategy
        );
        // The Java JSON reader takes harvestTime from produceTime.
        assert_eq!(parsed.unit_types[3].harvest_time, 50);
        assert_eq!(parsed.unit_types[0].sight_radius, 0);
    }
}
