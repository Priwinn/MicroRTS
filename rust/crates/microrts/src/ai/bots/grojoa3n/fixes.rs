//! Correction switches for the GRojoA3N family.
//!
//! The faithful `GuidedRojoA3N`, `GuidedA3NW`, `Rojo` and script interpreter
//! always use [`GrojoFixes::NONE`]. `GuidedRojoA3NFixed` and `GuidedA3NWFixed`
//! enable [`GrojoFixes::ALL`]. Each switch is independent for focused tests.

/// Corrections applied by the GRojoA3N fixed variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrojoFixes {
    /// `build(...)` counts a produced structure by `UnitAction.unit_type`
    /// instead of the source unit's type.
    pub produced_type_build_count: bool,
    /// `build(...)` charges the cost of the structure it actually builds
    /// instead of always using the Barracks cost.
    pub build_cost_by_target: bool,
    /// `lessHealthy`/`mostHealthy` compare current hit points instead of
    /// maximum hit points.
    pub health_behavior_current_hp: bool,
    /// `GuidedA3NW.reset` rebuilds its script portfolio with the same fixed
    /// script configuration instead of silently dropping the corrections.
    pub reset_preserves_scripts: bool,
    /// `GuidedA3NW.clone` produces a usable controller with the UTT, behavior,
    /// scripts, name and correction set instead of Java's half-initialized
    /// clone constructor.
    pub clone_usable: bool,
    /// During idle-frame search interruptions, start a new tree when the
    /// advanced game state differs from the stored search root. Faithful Java
    /// keeps searching the stale tree after the first interruption.
    pub search_interruption_new_tree: bool,
    /// `GuidedRojoA3N.reset` resets the underlying search instead of only
    /// clearing the wrapper's unused `started` flag.
    pub wrapper_reset_search: bool,
    /// Report the actual PlayoutLookahead instead of the wrapper's
    /// `ITERATIONS_BUDGET` value.
    pub wrapper_playout_lookahead: bool,
}

impl GrojoFixes {
    /// Faithful Java behavior.
    pub const NONE: GrojoFixes = GrojoFixes {
        produced_type_build_count: false,
        build_cost_by_target: false,
        health_behavior_current_hp: false,
        reset_preserves_scripts: false,
        clone_usable: false,
        search_interruption_new_tree: false,
        wrapper_reset_search: false,
        wrapper_playout_lookahead: false,
    };

    /// Every correction requested by the GRojoA3N audit.
    pub const ALL: GrojoFixes = GrojoFixes {
        produced_type_build_count: true,
        build_cost_by_target: true,
        health_behavior_current_hp: true,
        reset_preserves_scripts: true,
        clone_usable: true,
        search_interruption_new_tree: true,
        wrapper_reset_search: true,
        wrapper_playout_lookahead: true,
    };

    pub const fn none() -> Self {
        Self::NONE
    }

    pub const fn all() -> Self {
        Self::ALL
    }

    pub const fn is_empty(&self) -> bool {
        !self.produced_type_build_count
            && !self.build_cost_by_target
            && !self.health_behavior_current_hp
            && !self.reset_preserves_scripts
            && !self.clone_usable
            && !self.search_interruption_new_tree
            && !self.wrapper_reset_search
            && !self.wrapper_playout_lookahead
    }
}

impl Default for GrojoFixes {
    fn default() -> Self {
        Self::ALL
    }
}
