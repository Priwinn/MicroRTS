//! Correction switches for the Droplet/GNS family.
//!
//! The faithful [`crate::ai::bots::droplet::Droplet`] always uses
//! [`DropletFixes::NONE`]. [`crate::ai::bots::droplet::DropletFixed`] enables all
//! corrections in [`DropletFixes::ALL`]. Each switch is independent so a test
//! (or a differential run) can isolate one deviation at a time.

/// Corrections applied by the Droplet/GNS fixed variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DropletFixes {
    /// Scan `findBuildingPosition` lines from `-l` to `l` (the stock microRTS
    /// order) instead of GNS's positive-side-first order.
    pub building_scan_order: bool,
    /// Do not create a `Build` abstract action when no free cell exists.
    /// Faithful GNS stores `(-1, 0)` and blocks future retries for that type.
    pub failed_build_position: bool,
    /// A carrying worker's `Harvest` completes when its return base dies.
    /// Faithful GNS only checks the resource target.
    pub harvest_stale_base: bool,
    /// When a blocked harvest fallback draws `nextInt(5) == 4`, continue to the
    /// adjacency check instead of aborting the whole abstract action.
    pub harvest_random_abort: bool,
    /// Limit the economy guide's low-worker mode to maps that are at most
    /// 16x16. Faithful GNS checks only `height <= 16` twice.
    pub economy_worker_limit: bool,
    /// Reset guide scripts once per decision instead of before every guided
    /// expansion. This preserves guide state across proposals within a search
    /// while still starting each decision from a clean script.
    pub guide_reset_per_query: bool,
    /// Choose the guide index from the player that is actually acting. Faithful
    /// GNS always scans the max player's Barracks.
    pub guide_index_acting_player: bool,
    /// `Droplet.reset` discards the existing search tree and statistics instead
    /// of only clearing the lazy-start flag.
    pub wrapper_reset_search: bool,
    /// `GuidedGreedyNaiveMCTS.clone` keeps a non-default global strategy and a
    /// usable search configuration instead of dropping them.
    pub clone_preserves_strategy: bool,
}

impl DropletFixes {
    /// Faithful Java behavior.
    pub const NONE: DropletFixes = DropletFixes {
        building_scan_order: false,
        failed_build_position: false,
        harvest_stale_base: false,
        harvest_random_abort: false,
        economy_worker_limit: false,
        guide_reset_per_query: false,
        guide_index_acting_player: false,
        wrapper_reset_search: false,
        clone_preserves_strategy: false,
    };

    /// Every correction requested by the Droplet/GNS audit.
    pub const ALL: DropletFixes = DropletFixes {
        building_scan_order: true,
        failed_build_position: true,
        harvest_stale_base: true,
        harvest_random_abort: true,
        economy_worker_limit: true,
        guide_reset_per_query: true,
        guide_index_acting_player: true,
        wrapper_reset_search: true,
        clone_preserves_strategy: true,
    };

    pub const fn none() -> Self {
        Self::NONE
    }

    pub const fn all() -> Self {
        Self::ALL
    }

    pub const fn is_empty(&self) -> bool {
        !self.building_scan_order
            && !self.failed_build_position
            && !self.harvest_stale_base
            && !self.harvest_random_abort
            && !self.economy_worker_limit
            && !self.guide_reset_per_query
            && !self.guide_index_acting_player
            && !self.wrapper_reset_search
            && !self.clone_preserves_strategy
    }
}

impl Default for DropletFixes {
    fn default() -> Self {
        Self::ALL
    }
}
