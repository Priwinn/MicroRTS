//! `ai.configurablescript.BasicExpandedConfigurableScript`.
//!
//! The implementation is shared with Izanagi and MixedBot; this module only
//! re-exports it. Tiamat's scripts use the historical
//! `LegacyFormationRadius` defense ratio (see
//! [`crate::ai::bots::common::script::DefenseMeleeRatio`]) and the shared
//! script stack preserves the empty `reset()` override.

pub use crate::ai::bots::common::script::BasicExpandedConfigurableScript;
