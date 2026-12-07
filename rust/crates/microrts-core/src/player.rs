//! Player entity.

use serde_json::{json, Value};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Player {
    pub id: i32,
    pub resources: i32,
}

impl Player {
    pub fn new(id: i32, resources: i32) -> Self {
        Self { id, resources }
    }

    pub fn get_id(&self) -> i32 {
        self.id
    }

    pub fn get_resources(&self) -> i32 {
        self.resources
    }

    pub fn set_resources(&mut self, resources: i32) {
        self.resources = resources;
    }

    pub fn to_json_value(&self) -> Value {
        json!({ "ID": self.id, "resources": self.resources })
    }
}
