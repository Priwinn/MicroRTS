//! Ports of the `GRojoA3N.jar` competition bots.
//!
//! The jar's actual competition entry is
//! `ai.competition.GRojoA3N.GuidedRojoA3N`; `ai.competition.rojobot.Rojo` is
//! both the script portfolio used by the guided search and a standalone bot in
//! the same jar. `ai.CMAB.GuidedA3NW` is the underlying controller.
//!
//! Reference source: <https://github.com/rubensolv/GRojoA3N>, commit
//! `6c788b00f8e65bcb44a2c7b8e6fe319dfa96a1b4` (2020-07-01). That snapshot is
//! incomplete: it omits the concrete `ScriptsGenerator.Command.*` classes,
//! `A3NWithinGenerator`-adjacent helpers, and the CMAB table entries. The local
//! `lib/bots/GRojoA3N.jar` is authoritative; missing classes were decompiled
//! with CFR and the relevant `javap -c` output checked. Where the source and jar
//! disagreed, the jar behaviour is implemented.

pub mod fixed;
pub mod fixes;
pub mod generator;
pub mod guided_a3n;
pub mod manager;
pub mod node;
pub mod rojo;
pub mod scripts;

pub use fixed::{GuidedA3NWFixed, GuidedRojoA3NFixed, RojoFixed};
pub use fixes::GrojoFixes;
pub use guided_a3n::{GuidedA3NW, GuidedRojoA3N};
pub use rojo::Rojo;
