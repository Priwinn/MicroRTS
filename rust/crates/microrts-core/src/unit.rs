//! Unit instances.

use crate::error::{Error, Result};
use crate::unit_type::{UnitType, UnitTypeTable};
use crate::xml::{XmlNode, XmlOut};
use serde_json::{json, Value};

/// An instance of a unit in a game.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub id: i64,
    pub player: i32,
    /// Index into the associated [`UnitTypeTable`].
    pub unit_type: usize,
    pub x: i32,
    pub y: i32,
    pub resources: i32,
    pub hitpoints: i32,
}

impl Unit {
    pub fn new_with_id(
        id: i64,
        player: i32,
        unit_type: usize,
        x: i32,
        y: i32,
        resources: i32,
        utt: &UnitTypeTable,
    ) -> Result<Self> {
        let hp = utt
            .get_unit_type(unit_type)
            .ok_or_else(|| Error::Invalid(format!("unknown unit type index {unit_type}")))?
            .hp;
        Ok(Self {
            id,
            player,
            unit_type,
            x,
            y,
            resources,
            hitpoints: hp,
        })
    }

    pub fn unit_type<'a>(&self, utt: &'a UnitTypeTable) -> &'a UnitType {
        &utt.unit_types[self.unit_type]
    }

    pub fn get_type<'a>(&self, utt: &'a UnitTypeTable) -> &'a UnitType {
        self.unit_type(utt)
    }

    pub fn get_player(&self) -> i32 {
        self.player
    }

    pub fn get_id(&self) -> i64 {
        self.id
    }

    pub fn set_id(&mut self, id: i64) {
        self.id = id;
    }

    pub fn get_x(&self) -> i32 {
        self.x
    }

    pub fn get_y(&self) -> i32 {
        self.y
    }

    pub fn set_x(&mut self, x: i32) {
        self.x = x;
    }

    pub fn set_y(&mut self, y: i32) {
        self.y = y;
    }

    pub fn get_resources(&self) -> i32 {
        self.resources
    }

    pub fn set_resources(&mut self, resources: i32) {
        self.resources = resources;
    }

    pub fn get_hit_points(&self) -> i32 {
        self.hitpoints
    }

    pub fn set_hit_points(&mut self, hitpoints: i32) {
        self.hitpoints = hitpoints;
    }

    pub fn position(&self, width: i32) -> i32 {
        self.x + width * self.y
    }

    pub fn from_xml_node(node: &XmlNode, utt: &UnitTypeTable) -> Result<Self> {
        let type_name = node.required_attr("type")?;
        let unit_type = utt.index_of(type_name).ok_or_else(|| {
            Error::Invalid(format!("unknown unit type '{type_name}' in unit XML"))
        })?;
        let id = node.i64_attr("ID")?;
        let player = node.int_attr("player")?;
        let x = node.int_attr("x")?;
        let y = node.int_attr("y")?;
        let resources = node.int_attr("resources")?;
        let hitpoints = node.int_attr("hitpoints")?;
        let mut unit = Self::new_with_id(id, player, unit_type, x, y, resources, utt)?;
        unit.hitpoints = hitpoints;
        Ok(unit)
    }

    pub fn from_json_value(value: &Value, utt: &UnitTypeTable) -> Result<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| Error::Json("unit must be an object".to_string()))?;
        let type_name = object.get("type").and_then(Value::as_str).unwrap_or("");
        let unit_type = utt.index_of(type_name).ok_or_else(|| {
            Error::Invalid(format!("unknown unit type '{type_name}' in unit JSON"))
        })?;
        let mut unit = Self::new_with_id(
            object.get("ID").and_then(Value::as_i64).unwrap_or(-1),
            object.get("player").and_then(Value::as_i64).unwrap_or(-1) as i32,
            unit_type,
            object.get("x").and_then(Value::as_i64).unwrap_or(0) as i32,
            object.get("y").and_then(Value::as_i64).unwrap_or(0) as i32,
            object.get("resources").and_then(Value::as_i64).unwrap_or(0) as i32,
            utt,
        )?;
        unit.hitpoints = object.get("hitpoints").and_then(Value::as_i64).unwrap_or(1) as i32;
        Ok(unit)
    }

    pub fn to_xml(&self, out: &mut XmlOut, utt: &UnitTypeTable) {
        out.tag_with_attrs(
            "rts.units.Unit",
            &[
                ("type", self.unit_type(utt).name.clone()),
                ("ID", self.id.to_string()),
                ("player", self.player.to_string()),
                ("x", self.x.to_string()),
                ("y", self.y.to_string()),
                ("resources", self.resources.to_string()),
                ("hitpoints", self.hitpoints.to_string()),
            ],
        );
        out.close("rts.units.Unit");
    }

    pub fn to_json_value(&self, utt: &UnitTypeTable) -> Value {
        json!({
            "type": self.unit_type(utt).name,
            "ID": self.id,
            "player": self.player,
            "x": self.x,
            "y": self.y,
            "resources": self.resources,
            "hitpoints": self.hitpoints,
        })
    }
}
