//! `ai.configurablescript.Parameters` for the Tiamat script family.
//!
//! The Java class stores both unit-type IDs and the "choice point" IDs used by
//! `BasicExpandedConfigurableScript`.  The latter are fixed integers (7..20),
//! not unit-type IDs, and must not be confused with them.

use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::units::{UnitTypeId, UnitTypeTable};

/// Composite unit-type choice IDs (`Parameters.workerLight`, etc.).
pub const WORKER_LIGHT: i32 = 7;
pub const WORKER_HEAVY: i32 = 8;
pub const WORKER_RANGED: i32 = 9;
pub const LIGHT_HEAVY: i32 = 10;
pub const LIGHT_RANGED: i32 = 11;
pub const HEAVY_RANGED: i32 = 12;
pub const WORKER_LIGHT_HEAVY: i32 = 13;
pub const WORKER_LIGHT_RANGED: i32 = 14;
pub const WORKER_HEAVY_RANGED: i32 = 15;
pub const LIGHT_HEAVY_RANGED: i32 = 16;
pub const ALL_TYPES_UNITS: i32 = 17;

/// Strategy choice IDs (`Parameters.rushStrategy`, etc.).
pub const RUSH_STRATEGY: i32 = 18;
pub const DEFENSE_STRATEGY: i32 = 19;
pub const ECONOMY_RUSH_SIMPLE_STRATEGY: i32 = 20;

#[derive(Clone, Debug)]
pub struct Parameters {
    pub resource: UnitTypeId,
    pub worker: UnitTypeId,
    pub light: UnitTypeId,
    pub heavy: UnitTypeId,
    pub ranged: UnitTypeId,

    pub worker_light: i32,
    pub worker_heavy: i32,
    pub worker_ranged: i32,
    pub light_heavy: i32,
    pub light_ranged: i32,
    pub heavy_ranged: i32,
    pub worker_light_heavy: i32,
    pub worker_light_ranged: i32,
    pub worker_heavy_ranged: i32,
    pub light_heavy_ranged: i32,
    pub all_types_units: i32,

    pub n_bases_expand: i32,
    pub n_barracks_expand: i32,
    pub rush_strategy: i32,
    pub defense_strategy: i32,
    pub economy_rush_simple_strategy: i32,

    pub n_units_attack: i32,
    pub formation_radius: i32,
    pub reactive_radius: i32,
    pub defense_radius: i32,
    pub n_units_harvest: i32,

    available_options: HashMap<i32, Vec<i32>>,
}

impl Parameters {
    pub fn new(utt: &UnitTypeTable) -> Result<Self> {
        let resource = type_id(utt, "Resource")?;
        let worker = type_id(utt, "Worker")?;
        let light = type_id(utt, "Light")?;
        let heavy = type_id(utt, "Heavy")?;
        let ranged = type_id(utt, "Ranged")?;

        let worker_light = WORKER_LIGHT;
        let worker_heavy = WORKER_HEAVY;
        let worker_ranged = WORKER_RANGED;
        let light_heavy = LIGHT_HEAVY;
        let light_ranged = LIGHT_RANGED;
        let heavy_ranged = HEAVY_RANGED;
        let worker_light_heavy = WORKER_LIGHT_HEAVY;
        let worker_light_ranged = WORKER_LIGHT_RANGED;
        let worker_heavy_ranged = WORKER_HEAVY_RANGED;
        let light_heavy_ranged = LIGHT_HEAVY_RANGED;
        let all_types_units = ALL_TYPES_UNITS;

        let mut available_options = HashMap::new();
        available_options.insert(worker as i32, vec![worker as i32]);
        available_options.insert(light as i32, vec![light as i32]);
        available_options.insert(heavy as i32, vec![heavy as i32]);
        available_options.insert(ranged as i32, vec![ranged as i32]);
        available_options.insert(worker_light, vec![worker as i32, light as i32]);
        available_options.insert(worker_heavy, vec![worker as i32, heavy as i32]);
        available_options.insert(worker_ranged, vec![worker as i32, ranged as i32]);
        available_options.insert(light_heavy, vec![light as i32, heavy as i32]);
        available_options.insert(light_ranged, vec![light as i32, ranged as i32]);
        available_options.insert(heavy_ranged, vec![heavy as i32, ranged as i32]);
        available_options.insert(
            worker_light_heavy,
            vec![worker as i32, light as i32, heavy as i32],
        );
        available_options.insert(
            worker_light_ranged,
            vec![worker as i32, light as i32, ranged as i32],
        );
        available_options.insert(
            worker_heavy_ranged,
            vec![worker as i32, heavy as i32, ranged as i32],
        );
        available_options.insert(
            light_heavy_ranged,
            vec![light as i32, heavy as i32, ranged as i32],
        );
        available_options.insert(
            all_types_units,
            vec![worker as i32, light as i32, heavy as i32, ranged as i32],
        );

        Ok(Parameters {
            resource,
            worker,
            light,
            heavy,
            ranged,
            worker_light,
            worker_heavy,
            worker_ranged,
            light_heavy,
            light_ranged,
            heavy_ranged,
            worker_light_heavy,
            worker_light_ranged,
            worker_heavy_ranged,
            light_heavy_ranged,
            all_types_units,
            n_bases_expand: 1,
            n_barracks_expand: 1,
            rush_strategy: RUSH_STRATEGY,
            defense_strategy: DEFENSE_STRATEGY,
            economy_rush_simple_strategy: ECONOMY_RUSH_SIMPLE_STRATEGY,
            n_units_attack: 2,
            formation_radius: 4,
            reactive_radius: 4,
            defense_radius: 2,
            n_units_harvest: 2,
            available_options,
        })
    }

    /// Java's `HashMap.get(choice)`, returning `null` for an unknown choice.
    pub fn options(&self, choice: i32) -> Option<&[i32]> {
        self.available_options.get(&choice).map(Vec::as_slice)
    }

    pub fn base_type(&self, utt: &UnitTypeTable) -> Result<UnitTypeId> {
        type_id(utt, "Base")
    }

    pub fn barracks_type(&self, utt: &UnitTypeTable) -> Result<UnitTypeId> {
        type_id(utt, "Barracks")
    }
}

fn type_id(utt: &UnitTypeTable, name: &str) -> Result<UnitTypeId> {
    utt.get_unit_type_id(name)
        .map_err(|_| Error::Invalid(format!("Tiamat: unit type '{name}' is missing")))
}
