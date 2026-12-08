use crate::{EngineError, Result};

pub type UnitTypeId = usize;

pub const VERSION_EMPTY_TYPE_TABLE: i32 = -1;
pub const VERSION_ORIGINAL: i32 = 1;
pub const VERSION_ORIGINAL_FINETUNED: i32 = 2;
pub const VERSION_NON_DETERMINISTIC: i32 = 3;

pub const MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH: i32 = 1;
pub const MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM: i32 = 2;
pub const MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING: i32 = 3;

/// Definition of a unit kind (worker, ranged unit, building, resource, etc.).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitType {
    pub id: UnitTypeId,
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
    pub produces: Vec<UnitTypeId>,
    pub produced_by: Vec<UnitTypeId>,
}

impl UnitType {
    /// Creates a custom unit definition with the same defaults as Java's UnitType constructor.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            id: 0,
            name: name.into(),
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

/// Unit definitions and the move-conflict policy for one match.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitTypeTable {
    unit_types: Vec<UnitType>,
    move_conflict_resolution_strategy: i32,
}

impl Default for UnitTypeTable {
    fn default() -> Self {
        Self::with_version_and_conflict(VERSION_ORIGINAL, MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH)
    }
}

impl UnitTypeTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_version(version: i32) -> Self {
        Self::with_version_and_conflict(version, MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH)
    }

    /// Builds the same standard unit table and rule values as the Java engine.
    pub fn with_version_and_conflict(version: i32, conflict_policy: i32) -> Self {
        let mut table = Self {
            unit_types: Vec::new(),
            move_conflict_resolution_strategy: conflict_policy,
        };

        if version == VERSION_EMPTY_TYPE_TABLE {
            return table;
        }

        let mut resource = UnitType::new("Resource");
        resource.is_resource = true;
        resource.can_move = false;
        resource.can_attack = false;
        resource.sight_radius = 0;
        table.add_unit_type(resource);

        let mut base = UnitType::new("Base");
        base.cost = 10;
        base.hp = 10;
        base.produce_time = match version {
            VERSION_ORIGINAL => 250,
            VERSION_ORIGINAL_FINETUNED => 200,
            _ => base.produce_time,
        };
        base.is_stockpile = true;
        base.can_move = false;
        base.can_attack = false;
        base.sight_radius = 5;
        table.add_unit_type(base);

        let mut barracks = UnitType::new("Barracks");
        barracks.cost = 5;
        barracks.hp = 4;
        barracks.produce_time = match version {
            VERSION_ORIGINAL => 200,
            VERSION_ORIGINAL_FINETUNED | VERSION_NON_DETERMINISTIC => 100,
            _ => barracks.produce_time,
        };
        barracks.can_move = false;
        barracks.can_attack = false;
        barracks.sight_radius = 3;
        table.add_unit_type(barracks);

        let mut worker = UnitType::new("Worker");
        worker.cost = 1;
        worker.hp = 1;
        if version == VERSION_NON_DETERMINISTIC {
            worker.min_damage = 0;
            worker.max_damage = 2;
        }
        worker.produce_time = 50;
        worker.move_time = 10;
        worker.attack_time = 5;
        worker.harvest_time = 20;
        worker.can_harvest = true;
        worker.sight_radius = 3;
        table.add_unit_type(worker);

        let mut light = UnitType::new("Light");
        light.cost = 2;
        light.hp = 4;
        if version == VERSION_NON_DETERMINISTIC {
            light.min_damage = 1;
            light.max_damage = 3;
        } else {
            light.min_damage = 2;
            light.max_damage = 2;
        }
        light.produce_time = 80;
        light.move_time = 8;
        light.attack_time = 5;
        light.can_harvest = false;
        light.sight_radius = 2;
        table.add_unit_type(light);

        let mut heavy = UnitType::new("Heavy");
        if version == VERSION_NON_DETERMINISTIC {
            heavy.min_damage = 0;
            heavy.max_damage = 6;
        } else {
            heavy.min_damage = 4;
            heavy.max_damage = 4;
        }
        heavy.produce_time = 120;
        if version == VERSION_ORIGINAL {
            heavy.move_time = 12;
            heavy.hp = 4;
            heavy.cost = 2;
        } else if version == VERSION_ORIGINAL_FINETUNED || version == VERSION_NON_DETERMINISTIC {
            heavy.move_time = 10;
            heavy.hp = 8;
            heavy.cost = 3;
        }
        heavy.attack_time = 5;
        heavy.can_harvest = false;
        heavy.sight_radius = 2;
        table.add_unit_type(heavy);

        let mut ranged = UnitType::new("Ranged");
        ranged.cost = 2;
        ranged.hp = 1;
        if version == VERSION_NON_DETERMINISTIC {
            ranged.min_damage = 1;
            ranged.max_damage = 2;
        }
        ranged.attack_range = 3;
        ranged.produce_time = 100;
        ranged.move_time = 10;
        ranged.attack_time = 5;
        ranged.can_harvest = false;
        ranged.sight_radius = 3;
        table.add_unit_type(ranged);

        table.add_production(1, 3);
        table.add_production(2, 4);
        table.add_production(2, 5);
        table.add_production(2, 6);
        table.add_production(3, 1);
        table.add_production(3, 2);

        table
    }

    pub fn add_unit_type(&mut self, mut unit_type: UnitType) -> UnitTypeId {
        let id = self.unit_types.len();
        unit_type.id = id;
        self.unit_types.push(unit_type);
        id
    }

    fn add_production(&mut self, producer: UnitTypeId, produced: UnitTypeId) {
        self.unit_types[producer].produces.push(produced);
        self.unit_types[produced].produced_by.push(producer);
    }

    pub fn add_production_relation(
        &mut self,
        producer: UnitTypeId,
        produced: UnitTypeId,
    ) -> Result<()> {
        self.validate_type_id(producer)?;
        self.validate_type_id(produced)?;
        self.add_production(producer, produced);
        Ok(())
    }

    pub fn unit_type(&self, id: UnitTypeId) -> Option<&UnitType> {
        self.unit_types.get(id)
    }

    pub fn unit_type_by_name(&self, name: &str) -> Option<&UnitType> {
        self.unit_types
            .iter()
            .find(|unit_type| unit_type.name == name)
    }

    pub fn unit_type_id_by_name(&self, name: &str) -> Option<UnitTypeId> {
        self.unit_type_by_name(name).map(|unit_type| unit_type.id)
    }

    pub fn unit_types(&self) -> &[UnitType] {
        &self.unit_types
    }

    pub fn move_conflict_resolution_strategy(&self) -> i32 {
        self.move_conflict_resolution_strategy
    }

    pub fn max_attack_range(&self) -> i32 {
        self.unit_types
            .iter()
            .map(|unit_type| unit_type.attack_range)
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn unknown_type_error(name: &str) -> EngineError {
        EngineError::new(format!("unknown unit type: {name}"))
    }

    pub fn validate_type_id(&self, id: UnitTypeId) -> Result<()> {
        self.unit_type(id)
            .map(|_| ())
            .ok_or_else(|| EngineError::new(format!("unknown unit type id: {id}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_table_matches_java_v1_stats_and_production_order() {
        let table = UnitTypeTable::new();
        assert_eq!(table.unit_types().len(), 7);
        assert_eq!(table.unit_type_id_by_name("Worker"), Some(3));
        assert_eq!(table.unit_type(1).unwrap().produce_time, 250);
        assert_eq!(table.unit_type(3).unwrap().harvest_time, 20);
        assert_eq!(table.unit_type(4).unwrap().move_time, 8);
        assert_eq!(table.unit_type(5).unwrap().hp, 4);
        assert_eq!(table.unit_type(2).unwrap().produces, vec![4, 5, 6]);
        assert_eq!(table.unit_type(3).unwrap().produces, vec![1, 2]);
        assert_eq!(table.max_attack_range(), 3);
    }

    #[test]
    fn alternate_tables_keep_java_rule_values() {
        let fine_tuned = UnitTypeTable::with_version(VERSION_ORIGINAL_FINETUNED);
        let nondeterministic = UnitTypeTable::with_version(VERSION_NON_DETERMINISTIC);
        assert_eq!(fine_tuned.unit_type(1).unwrap().produce_time, 200);
        assert_eq!(fine_tuned.unit_type(5).unwrap().cost, 3);
        assert_eq!(nondeterministic.unit_type(3).unwrap().max_damage, 2);
        assert_eq!(nondeterministic.unit_type(5).unwrap().min_damage, 0);
    }

    #[test]
    fn custom_unit_types_can_be_registered_in_an_empty_table() {
        let mut table = UnitTypeTable::with_version(VERSION_EMPTY_TYPE_TABLE);
        let worker = table.add_unit_type(UnitType::new("CustomWorker"));
        let factory = table.add_unit_type(UnitType::new("CustomFactory"));
        table.add_production_relation(factory, worker).unwrap();
        assert_eq!(table.unit_type(worker).unwrap().produced_by, vec![factory]);
        assert_eq!(table.unit_type(factory).unwrap().produces, vec![worker]);
    }
}
