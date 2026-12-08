use crate::{UnitId, UnitType, UnitTypeId};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Player {
    pub id: i32,
    pub resources: i32,
}

impl Player {
    pub fn new(id: i32, resources: i32) -> Self {
        Self { id, resources }
    }
}

/// Mutable in-game unit state. The definition is stored in the shared type table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub id: UnitId,
    pub player: i32,
    pub unit_type: UnitTypeId,
    pub x: usize,
    pub y: usize,
    pub resources: i32,
    pub hit_points: i32,
}

impl Unit {
    pub fn new(
        id: UnitId,
        player: i32,
        unit_type: &UnitType,
        x: usize,
        y: usize,
        resources: i32,
    ) -> Self {
        Self {
            id,
            player,
            unit_type: unit_type.id,
            x,
            y,
            resources,
            hit_points: unit_type.hp,
        }
    }

    pub fn position(&self, width: usize) -> usize {
        self.x + self.y * width
    }
}
