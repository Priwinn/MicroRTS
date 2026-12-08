//! Competition bot ports with bot-specific dependencies.
//!
//! [`izanagi`] is the only bot here; its script/search stack lives in the
//! sibling `izanagi_*` modules and is not shared with the rest of the crate.

pub mod izanagi;
pub mod izanagi_cmab;
pub mod izanagi_portfolio;
pub mod izanagi_scripts;
