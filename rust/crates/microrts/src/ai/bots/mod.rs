//! Controllers that ship as external microRTS jars.
//!
//! Ported bots:
//!
//! - `tiamat` (`ai.competition.tiamat.Tiamat`)
//! - `droplet` (`GNS.Droplet`)
//!
//! The support code for each bot lives in its own submodule so the rest of the
//! Rust AI tree only needs a registry entry. Bot-local pieces that may be
//! shared by later bots are documented in `docs/BOTS_PORT_PLAN.md`.

pub mod droplet;
pub mod tiamat;

pub use droplet::Droplet;
pub use tiamat::{
    BasicExpandedConfigurableScript, ScriptsCreator, SssScriptChoiceRandom, Tiamat, TiamatConfig,
};
