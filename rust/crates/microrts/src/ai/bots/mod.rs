//! Competition bots ported from external jars.
//!
//! Each bot lives in its own module and keeps bot-specific classes together.
//! Shared search/script infrastructure that proves useful to more than one bot
//! should eventually move to a common `ai` module; the per-bot modules document
//! which pieces are candidates.
//!
//! GRojoA3N candidates for centralization:
//! - the `ai.ScriptsGenerator` interpreter (commands, conditionals, parser);
//! - the `ai.asymmetric.ManagerUnits` abstraction (only `ManagerClosestEnemy`
//!   is needed here);
//! - the A3N action generator and the guided local-MAB node, which could be
//!   generalized for other guided MCTS entries;
//! - `JavaLongSet`, the `HashSet<Long>` iteration-order helper used to match
//!   `HarvestBasic.unitsID`.

pub mod grojoa3n;
