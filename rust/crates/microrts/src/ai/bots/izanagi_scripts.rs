//! Script stack used by the Izanagi competition bot.
//!
//! Izanagi's jar ships the same `ai.configurablescript` classes as Tiamat's
//! (and MixedBot's, modulo the package prefix and two `null` guards). The
//! implementation lives in [`crate::ai::bots::common::script`]; this module
//! keeps the bot-specific names and the materialized `ScriptsCreator` sets that
//! Izanagi indexes by id.
//!
//! Izanagi uses the Java-faithful `BehaviorDefense` base-distance ratio
//! (`DEFENSERADIOUS`); no compatibility override is applied.

pub use crate::ai::bots::common::script::BasicExpandedConfigurableScript as ConfigurableScript;
pub use crate::ai::bots::common::script::{
    Parameters as ScriptParameters, BASE_RESOURCE_RADIUS, DEFENSERADIOUS, FORMATIONRADIUS,
    NBARRACKSEXPAND, NBASESEXPAND, NUNITSATTACK, NUNITSHARVEST, REACTIVERADIUS, STRATEGY, UNITTYPE,
};

use crate::ai::bots::common::script::ScriptsCreator as SharedScriptsCreator;
use crate::units::UnitTypeTable;

/// `ai.configurablescript.ScriptsCreator`.
#[derive(Clone)]
pub struct ScriptsCreator {
    pub complete_set: Vec<ConfigurableScript>,
    pub mix_reduced_set: Vec<ConfigurableScript>,
    tam_mix_set: i32,
}

impl ScriptsCreator {
    pub fn new(utt: &UnitTypeTable, tam_mix_set: i32) -> Self {
        let shared = SharedScriptsCreator::new(utt, tam_mix_set);
        Self {
            complete_set: shared
                .complete
                .iter()
                .map(|config| ConfigurableScript::from_config(utt.clone(), config))
                .collect(),
            mix_reduced_set: shared
                .reduced
                .iter()
                .map(|config| ConfigurableScript::from_config(utt.clone(), config))
                .collect(),
            tam_mix_set,
        }
    }

    pub fn get_scripts_complete_set(&self) -> &[ConfigurableScript] {
        &self.complete_set
    }

    pub fn get_scripts_mix_reduced_set(&self) -> &[ConfigurableScript] {
        &self.mix_reduced_set
    }

    pub fn get_tam_mix_set(&self) -> i32 {
        self.tam_mix_set
    }
}
