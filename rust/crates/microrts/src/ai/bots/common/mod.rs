//! Shared infrastructure for the competition-bot ports in `lib/bots`.
//!
//! The bots were ported independently and several classes are literally the
//! same upstream code under different package names. This module hosts the
//! implementations that are genuinely shared; the per-bot modules keep only
//! their own controllers and configuration.
//!
//! Current contents:
//!
//! * [`manager`] — `ai.asymmetric.ManagerUnits.ManagerClosestEnemy`, used by
//!   MixedBot, Izanagi and GRojoA3N.
//! * [`script`] — `ai.configurablescript` (`Parameters`, `ScriptsCreator`,
//!   `BasicExpandedConfigurableScript` and the three behavior classes), used by
//!   MixedBot, Tiamat and Izanagi.
//! * [`strat`] — `AdaptableStratType` and the adaptive refinement state used by
//!   the SSS/PGS portfolio searches.
//! * [`unit_script`] — `ai.asymmetric.common.UnitScriptData`, generic over the
//!   script payload each bot stores.
//! * [`cmab`] — `ai.competition.capivara` asymmetric CMAB node/generator shared
//!   by MixedBot and Izanagi.

pub(crate) mod behavior;
pub mod cmab;
pub mod manager;
pub mod script;
pub mod strat;
pub mod unit_script;
