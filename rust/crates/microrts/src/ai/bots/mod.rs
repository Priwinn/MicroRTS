//! Third-party competition bots ported into the Rust AI layer.
//!
//! Ported bots:
//!
//! - `coac` (`ai.coac.CoacAI`)
//! - `mayari` (`mayariBot.mayari`)
//! - `tiamat` (`ai.competition.tiamat.Tiamat`)
//! - `droplet` (`GNS.Droplet`)
//!
//! The support code for each bot lives in its own submodule so the rest of the
//! Rust AI tree only needs a registry entry. Bot-local pieces that may be
//! shared by later bots are documented in `docs/BOTS_PORT_PLAN.md`.

pub mod coac;
pub mod droplet;
pub mod mayari;
pub mod tiamat;

pub use coac::CoacAI;
pub use droplet::Droplet;
pub use mayari::Mayari;
pub use tiamat::{
    BasicExpandedConfigurableScript, ScriptsCreator, SssScriptChoiceRandom, Tiamat, TiamatConfig,
};
