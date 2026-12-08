//! Competition bots that do not have a counterpart in the `src/ai` core tree.
//!
//! The first bot here is Tiamat (`ai.competition.tiamat.Tiamat`).  Its support
//! code lives in the `tiamat` submodule so the rest of the Rust AI tree only
//! needs a registry entry.
//!
//! Reused shared Rust modules: [`crate::ai::abstraction::AbstractionLayerAI`]
//! (abstract actions/build-position bug), [`crate::ai::abstraction::POLightRush`],
//! [`crate::ai::evaluation::SimpleSqrtEvaluationFunction`] (number 3),
//! [`crate::pathfinding::AStarPathFinder`], [`crate::ai::RandomBiasedAI`], and
//! the budget/AI traits in [`crate::ai::core`].
//!
//! Bot-local pieces that were missing and may deserve centralization if a
//! second bot needs them: the `ai.configurablescript` expanded-script family
//! (`Parameters`, `ScriptsCreator`, `BasicExpandedConfigurableScript`, the
//! three behavior classes) and the asymmetric SSS stack
//! (`UnitScriptData`, `AdaptableStratType`, `SSSmRTSScriptChoiceRandom`).

pub mod tiamat;

pub use tiamat::{
    BasicExpandedConfigurableScript, ScriptsCreator, SssScriptChoiceRandom, Tiamat, TiamatConfig,
};
