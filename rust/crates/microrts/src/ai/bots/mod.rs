//! Competition bots ported from external jars.
//!
//! Each bot lives in its own module and keeps bot-specific classes together.
//! Infrastructure that is literally the same upstream code under different
//! package names (the configurable-script stack, `ManagerClosestEnemy`,
//! `UnitScriptData`, `AdaptableStratType` and the asymmetric CMAB
//! node/generator) lives in [`common`](crate::ai::bots::common); the per-bot
//! modules document the small behavioral differences they preserve.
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
pub mod common;
pub mod droplet;
pub mod grojoa3n;
pub mod izanagi;
pub mod izanagi_cmab;
pub mod izanagi_portfolio;
pub mod izanagi_scripts;
pub mod mayari;
pub mod mixedbot;
pub mod tiamat;

pub use coac::{CoacAIFixed, CoacAI};
pub use droplet::{Droplet, DropletFixed};
pub use grojoa3n::{
    GuidedA3NW, GuidedA3NWFixed, GuidedRojoA3N, GuidedRojoA3NFixed, Rojo, RojoFixed,
};
pub use izanagi::IzanagiFixed;
pub use mayari::{Mayari, MayariFixed};
pub use mixedbot::MixedBotFixed;
pub use tiamat::{
    BasicExpandedConfigurableScript, ScriptsCreator, SssScriptChoiceRandom, Tiamat, TiamatConfig,
    TiamatFixed,
};
