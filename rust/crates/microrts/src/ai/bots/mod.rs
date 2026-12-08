//! Competition bots ported from external jars.
//!
//! Each bot lives in its own module and keeps bot-specific classes together.
//! Shared search/script infrastructure that proves useful to more than one bot
//! should eventually move to a common `ai` module; the per-bot modules document
//! which pieces are candidates.
//!
//! Ported bots:
//!
//! - `coac` (`ai.coac.CoacAI`)
//! - `mayari` (`mayariBot.mayari`)
//! - `tiamat` (`ai.competition.tiamat.Tiamat`)
//! - `droplet` (`GNS.Droplet`)
//! - `grojoa3n` (`ai.competition.GRojoA3N.GuidedRojoA3N`,
//!   `ai.competition.rojobot.Rojo`, `ai.CMAB.GuidedA3NW`)
//! - `izanagi` (`ai.competition.IzanagiBot.Izanagi`) with its
//!   `izanagi_scripts`, `izanagi_cmab`, and `izanagi_portfolio` dependencies
//! - `mixedbot` (`ai.JZ.MixedBot`)

pub mod coac;
pub mod droplet;
pub mod grojoa3n;
pub mod izanagi;
pub mod izanagi_cmab;
pub mod izanagi_portfolio;
pub mod izanagi_scripts;
pub mod mayari;
pub mod mixedbot;
pub mod tiamat;

pub use coac::CoacAI;
pub use droplet::Droplet;
pub use grojoa3n::{GuidedA3NW, GuidedRojoA3N, Rojo};
pub use mayari::Mayari;
pub use tiamat::{
    BasicExpandedConfigurableScript, ScriptsCreator, SssScriptChoiceRandom, Tiamat, TiamatConfig,
};
