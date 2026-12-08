//! Port of `ai.JZ.configurablescript`.
//!
//! The MixedBot jar is a repackaged copy of `ai.configurablescript` (the
//! package prefix differs, and its behavior classes add two `null` guards that
//! the Tiamat/Izanagi jars lack). The stack itself lives in the shared bot
//! infrastructure; this module re-exports it under the names the MixedBot port
//! has always used.
//!
//! MixedBot keeps its historical `BehaviorDefense` base-distance ratio
//! (`FORMATIONRADIUS`) by setting
//! [`DefenseMeleeRatio::LegacyFormationRadius`] on the scripts it builds; see
//! [`crate::ai::bots::common::script`] for the full quirk list.

pub use crate::ai::bots::common::script::{
    BasicExpandedConfigurableScript, DefenseMeleeRatio, Parameters, ScriptConfig,
    ScriptCreatorOptions, ScriptsCreator, BASE_RESOURCE_RADIUS, DEFENSERADIOUS, FORMATIONRADIUS,
    NBARRACKSEXPAND, NBASESEXPAND, NUNITSATTACK, NUNITSHARVEST, REACTIVERADIUS, STRATEGY, UNITTYPE,
};

use crate::ai::AI;
use crate::units::UnitTypeTable;

/// Build a script configured exactly like the MixedBot port always has.
pub fn make_script(utt: UnitTypeTable, config: &ScriptConfig) -> BasicExpandedConfigurableScript {
    let mut script = BasicExpandedConfigurableScript::from_config(utt, config);
    script.set_defense_melee_ratio(DefenseMeleeRatio::LegacyFormationRadius);
    script
}

/// Boxed form used by the strategy/tactics portfolios.
pub fn make_portfolio_script(utt: &UnitTypeTable, config: &ScriptConfig) -> Box<dyn AI> {
    Box::new(make_script(utt.clone(), config))
}
