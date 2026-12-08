//! `ai.configurablescript` â€” the configurable-script / behavior stack.
//!
//! The Tiamat and Izanagi jars ship the exact same classes (only the package
//! prefix in MixedBot's repackaged copy differs, plus two `null` guards in the
//! MixedBot behaviors). The three ports had three copies; this is the single
//! implementation.
//!
//! The classes are:
//!
//! * [`Parameters`] (`ai.configurablescript.Parameters`)
//! * [`ScriptConfig`] / [`ScriptsCreator`]
//! * [`BasicExpandedConfigurableScript`]
//! * the three behaviors in [`super::behavior`]
//!
//! # Java quirks preserved
//!
//! * `ConfigurableScript.reset()` is empty and overrides
//!   `AbstractionLayerAI.reset()`, so a script's abstract-action map is *not*
//!   cleared by `reset()`. The layer is only cleared when a script is cloned.
//! * `ScriptsCreator` builds 448 complete configurations and a reduced set of
//!   `tamMixSet` entries in the exact Java iteration order.
//! * The reduced economy set may replace its last entry with a hard-coded
//!   configuration. That quirk exists in the Tiamat port only (it is not in the
//!   decompiled jar); [`ScriptCreatorOptions::tiamat_last_entry_override`]
//!   preserves it for Tiamat and leaves the other bots on the jar behavior.
//! * `selectLessPresent()` sorts the three counts and then checks Light, Heavy
//!   and Ranged in that order, so Light wins ties.
//! * `BehaviorEconomyRushSimple.barracksBehavior` uses an `else if` chain: if
//!   there are no light units but Light is not selected, it does not fall
//!   through to Ranged/Heavy.
//! * `BehaviorRush` / `BehaviorEconomyRushSimple` train only the first free
//!   worker when the selected set contains Worker; the rest use the melee
//!   behavior.
//! * `attack(unit, null)` is a no-op after `translateActions` (the target is
//!   absent, so the action is completed and dropped). The port removes the
//!   abstract action directly, which is observably the same.
//! * `BehaviorDefense` uses `DEFENSERADIOUS` (not `FORMATIONRADIUS`) for its
//!   base-distance ratio. The Tiamat and MixedBot Rust ports historically used
//!   `FORMATIONRADIUS`; [`DefenseMeleeRatio::LegacyFormationRadius`] preserves
//!   that port behavior for them, while Izanagi uses the Java-faithful value.

use crate::action::PlayerAction;
use crate::ai::abstraction::{AbstractAction, AbstractionLayerAI, SharedPathFinder};
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, AI};
use crate::error::{Error, Result};
use crate::pathfinding::AStarPathFinder;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};

// `BasicExpandedChoicePoint` ordinals.
pub const UNITTYPE: usize = 0;
pub const STRATEGY: usize = 1;
pub const NBASESEXPAND: usize = 2;
pub const NBARRACKSEXPAND: usize = 3;
pub const NUNITSATTACK: usize = 4;
pub const FORMATIONRADIUS: usize = 5;
pub const REACTIVERADIUS: usize = 6;
pub const DEFENSERADIOUS: usize = 7;
pub const NUNITSHARVEST: usize = 8;

pub const BASE_RESOURCE_RADIUS: i32 = 8;

/// Which radius `BehaviorDefense` compares the own base distance against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefenseMeleeRatio {
    /// `DEFENSERADIOUS`, exactly as the Java `BehaviorDefense` does.
    JavaDefenseRadius,
    /// `FORMATIONRADIUS`, as the Tiamat and MixedBot ports have always done.
    /// Kept so their decision streams do not change in this refactor.
    LegacyFormationRadius,
}

impl Default for DefenseMeleeRatio {
    fn default() -> Self {
        DefenseMeleeRatio::JavaDefenseRadius
    }
}

/// `ai.configurablescript.Parameters`.
#[derive(Clone, Debug)]
pub struct Parameters {
    pub resource: UnitTypeId,
    pub worker: UnitTypeId,
    pub light: UnitTypeId,
    pub heavy: UnitTypeId,
    pub ranged: UnitTypeId,
    pub worker_light: i32,
    pub worker_heavy: i32,
    pub worker_ranged: i32,
    pub light_heavy: i32,
    pub light_ranged: i32,
    pub heavy_ranged: i32,
    pub worker_light_heavy: i32,
    pub worker_light_ranged: i32,
    pub worker_heavy_ranged: i32,
    pub light_heavy_ranged: i32,
    pub all_types_units: i32,
    pub rush_strategy: i32,
    pub defense_strategy: i32,
    pub economy_rush_simple_strategy: i32,
    pub n_bases_expand: i32,
    pub n_barracks_expand: i32,
    pub nunits_attack: i32,
    pub formation_radius: i32,
    pub reactive_radius: i32,
    pub defense_radius: i32,
    pub nunits_harvest: i32,
}

impl Parameters {
    pub fn new(utt: &UnitTypeTable) -> Self {
        let id = |name: &str, fallback: usize| utt.index_of_name(name).unwrap_or(fallback);
        Self {
            resource: id("Resource", 0),
            worker: id("Worker", 3),
            light: id("Light", 4),
            heavy: id("Heavy", 5),
            ranged: id("Ranged", 6),
            worker_light: 7,
            worker_heavy: 8,
            worker_ranged: 9,
            light_heavy: 10,
            light_ranged: 11,
            heavy_ranged: 12,
            worker_light_heavy: 13,
            worker_light_ranged: 14,
            worker_heavy_ranged: 15,
            light_heavy_ranged: 16,
            all_types_units: 17,
            rush_strategy: 18,
            defense_strategy: 19,
            economy_rush_simple_strategy: 20,
            n_bases_expand: 1,
            n_barracks_expand: 1,
            nunits_attack: 2,
            formation_radius: 4,
            reactive_radius: 4,
            defense_radius: 2,
            nunits_harvest: 2,
        }
    }

    /// Unit ids represented by a `UNITTYPE` choice value. Java's synthetic
    /// combination ids are mapped back to concrete `UnitTypeTable` ids.
    pub fn unit_type_list(&self, choice: i32) -> Vec<UnitTypeId> {
        let w = self.worker;
        let l = self.light;
        let h = self.heavy;
        let r = self.ranged;
        if choice == w as i32 {
            vec![w]
        } else if choice == l as i32 {
            vec![l]
        } else if choice == h as i32 {
            vec![h]
        } else if choice == r as i32 {
            vec![r]
        } else {
            match choice {
                7 => vec![w, l],
                8 => vec![w, h],
                9 => vec![w, r],
                10 => vec![l, h],
                11 => vec![l, r],
                12 => vec![h, r],
                13 => vec![w, l, h],
                14 => vec![w, l, r],
                15 => vec![w, h, r],
                16 => vec![l, h, r],
                17 => vec![w, l, h, r],
                _ => Vec::new(),
            }
        }
    }

    pub fn base_type(&self, utt: &UnitTypeTable) -> Option<UnitTypeId> {
        utt.index_of_name("Base")
    }

    pub fn barracks_type(&self, utt: &UnitTypeTable) -> Option<UnitTypeId> {
        utt.index_of_name("Barracks")
    }
}

/// One `BasicExpandedConfigurableScript` configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptConfig {
    pub strategy: i32,
    pub n_bases_expand: i32,
    pub n_barracks_expand: i32,
    pub n_units_attack: i32,
    pub formation_radius: i32,
    pub defense_radius: i32,
    pub reactive_radius: i32,
    pub n_units_harvest: i32,
    pub unit_type: i32,
}

impl ScriptConfig {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        strategy: i32,
        n_bases_expand: i32,
        n_barracks_expand: i32,
        n_units_attack: i32,
        formation_radius: i32,
        defense_radius: i32,
        reactive_radius: i32,
        n_units_harvest: i32,
        unit_type: i32,
    ) -> Self {
        Self {
            strategy,
            n_bases_expand,
            n_barracks_expand,
            n_units_attack,
            formation_radius,
            defense_radius,
            reactive_radius,
            n_units_harvest,
            unit_type,
        }
    }

    /// Enum-ordinal order: unit type first, then strategy, then the rest.
    pub fn choices(&self) -> [i32; 9] {
        [
            self.unit_type,
            self.strategy,
            self.n_bases_expand,
            self.n_barracks_expand,
            self.n_units_attack,
            self.formation_radius,
            self.reactive_radius,
            self.defense_radius,
            self.n_units_harvest,
        ]
    }

    /// Java's `BasicExpandedConfigurableScript.toString()`: the choices are
    /// printed in `EnumMap` (enum ordinal) order, with a trailing comma.
    pub fn to_java_string(&self) -> String {
        let c = self.choices();
        format!(
            "BasicExpandedConfigurableScript({},{},{},{},{},{},{},{},{},)",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8]
        )
    }

    /// Java's `getParametersScript()` (used only for diagnostics).
    pub fn parameters_string(&self) -> String {
        format!(
            "strategy {} nBasesExpand {} nBarracksExpand {} nUnitsAttack {} formationRadius {} defenseRadius {} reactiveRadius {} nUnitsHarvest {} nUnitType {}",
            self.strategy,
            self.n_bases_expand,
            self.n_barracks_expand,
            self.n_units_attack,
            self.formation_radius,
            self.defense_radius,
            self.reactive_radius,
            self.n_units_harvest,
            self.unit_type
        )
    }
}

/// Optional port quirks for [`ScriptsCreator`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ScriptCreatorOptions {
    /// Tiamat's Rust port replaces the last reduced economy configuration with
    /// a hard-coded `(bases=2, barracks=2, attack=1, formation=4, defense=-1,
    /// reactive=4, harvest=4)` entry. The jar does not do this; the flag keeps
    /// Tiamat's pinned reduced-set contents unchanged.
    pub tiamat_last_entry_override: bool,
}

/// `ai.configurablescript.ScriptsCreator`.
#[derive(Clone, Debug)]
pub struct ScriptsCreator {
    pub complete: Vec<ScriptConfig>,
    pub reduced: Vec<ScriptConfig>,
    pub tam_mix_set: i32,
}

impl ScriptsCreator {
    pub fn new(utt: &UnitTypeTable, tam_mix_set: i32) -> Self {
        Self::with_options(utt, tam_mix_set, ScriptCreatorOptions::default())
    }

    pub fn with_options(
        utt: &UnitTypeTable,
        tam_mix_set: i32,
        options: ScriptCreatorOptions,
    ) -> Self {
        let p = Parameters::new(utt);
        let unit_types = vec![
            p.worker as i32,
            p.light as i32,
            p.heavy as i32,
            p.ranged as i32,
            p.light_heavy,
            p.light_ranged,
            p.heavy_ranged,
            p.light_heavy_ranged,
        ];
        let mut creator = Self {
            complete: Vec::new(),
            reduced: Vec::new(),
            tam_mix_set,
        };

        // rushesInitializator
        for defense_radius in [-1] {
            for n_units_harvest in [-1] {
                for reactive_radius in [2, 4] {
                    for formation_radius in [2, 4] {
                        for n_barracks_expand in [0, 1] {
                            for n_bases_expand in [0] {
                                for n_units_attack in [1, 5, 7] {
                                    for unit_type in &unit_types {
                                        let cfg = ScriptConfig::new(
                                            p.rush_strategy,
                                            n_bases_expand,
                                            n_barracks_expand,
                                            n_units_attack,
                                            formation_radius,
                                            defense_radius,
                                            reactive_radius,
                                            n_units_harvest,
                                            *unit_type,
                                        );
                                        creator.complete.push(cfg.clone());
                                        if (creator.reduced.len() as i32) < tam_mix_set / 3 {
                                            creator.reduced.push(cfg);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // defenseInitializator
        for n_units_harvest in [-1] {
            for formation_radius in [-1] {
                for n_units_attack in [-1] {
                    for reactive_radius in [2, 4] {
                        for n_barracks_expand in [0, 1] {
                            for n_bases_expand in [0, 1] {
                                for defense_radius in [2, 4] {
                                    for unit_type in &unit_types {
                                        let cfg = ScriptConfig::new(
                                            p.defense_strategy,
                                            n_bases_expand,
                                            n_barracks_expand,
                                            n_units_attack,
                                            formation_radius,
                                            defense_radius,
                                            reactive_radius,
                                            n_units_harvest,
                                            *unit_type,
                                        );
                                        creator.complete.push(cfg.clone());
                                        if (creator.reduced.len() as i32) < (tam_mix_set / 3) * 2 {
                                            creator.reduced.push(cfg);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // economyInitializator
        let last_index = tam_mix_set.saturating_sub(1);
        for defense_radius in [-1] {
            for reactive_radius in [4] {
                for formation_radius in [4] {
                    for n_barracks_expand in [0, 1] {
                        for n_bases_expand in [0] {
                            for n_units_attack in [1, 5] {
                                for n_units_harvest in [2, 3, 4, 5] {
                                    for unit_type in &unit_types {
                                        let cfg = ScriptConfig::new(
                                            p.economy_rush_simple_strategy,
                                            n_bases_expand,
                                            n_barracks_expand,
                                            n_units_attack,
                                            formation_radius,
                                            defense_radius,
                                            reactive_radius,
                                            n_units_harvest,
                                            *unit_type,
                                        );
                                        // The full set always receives the
                                        // normal configuration, even when the
                                        // reduced set substitutes the special
                                        // last entry.
                                        creator.complete.push(cfg.clone());
                                        let size = creator.reduced.len() as i32;
                                        if size < tam_mix_set {
                                            if !options.tiamat_last_entry_override
                                                || size < last_index
                                            {
                                                creator.reduced.push(cfg);
                                            } else {
                                                creator.reduced.push(ScriptConfig::new(
                                                    p.economy_rush_simple_strategy,
                                                    2,
                                                    2,
                                                    1,
                                                    4,
                                                    -1,
                                                    4,
                                                    4,
                                                    *unit_type,
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        creator
    }

    pub fn reduced_configs(&self) -> &[ScriptConfig] {
        &self.reduced
    }
}

/// `ai.configurablescript.BasicExpandedConfigurableScript`.
pub struct BasicExpandedConfigurableScript {
    pub(crate) layer: AbstractionLayerAI,
    pub(crate) utt: UnitTypeTable,
    pub(crate) params: Parameters,
    pub(crate) config: ScriptConfig,
    pub(crate) choices: [i32; 9],
    pub(crate) defense_melee_ratio: DefenseMeleeRatio,

    pub(crate) resources_used: i32,
    pub(crate) nbases: i32,
    pub(crate) nbarracks: i32,
    pub(crate) nresources: i32,
    pub(crate) ownresources: i32,
    pub(crate) abandonedbases: i32,
    pub(crate) freeresources: i32,
    pub(crate) nworkers: i32,
    pub(crate) nmelees: i32,
    pub(crate) nlight: i32,
    pub(crate) nheavy: i32,
    pub(crate) nranged: i32,
}

impl BasicExpandedConfigurableScript {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::new_with_path_finder(
            utt,
            crate::ai::abstraction::shared_path_finder(AStarPathFinder::default()),
        )
    }

    pub fn new_with_path_finder(utt: UnitTypeTable, pf: SharedPathFinder) -> Self {
        let params = Parameters::new(&utt);
        let config = ScriptConfig::new(
            params.rush_strategy,
            0,
            0,
            1,
            2,
            -1,
            2,
            -1,
            params.worker as i32,
        );
        let mut script = Self::from_config_with(utt, &config, pf);
        // Java's `BasicExpandedConfigurableScript(UnitTypeTable)` constructor
        // leaves the choices map empty. The port has always used the rush
        // defaults here; keep that for `new()`/`with_defaults()`.
        script.defense_melee_ratio = DefenseMeleeRatio::JavaDefenseRadius;
        script
    }

    /// Java's 11-argument constructor. Argument order is identical:
    /// strategy, bases, barracks, units-attack, formation, defense, reactive,
    /// harvest, unit-type-choice.
    #[allow(clippy::too_many_arguments)]
    pub fn with_config(
        utt: UnitTypeTable,
        pf: SharedPathFinder,
        strategy: i32,
        n_bases_expand: i32,
        n_barracks_expand: i32,
        n_units_attack: i32,
        formation_radius: i32,
        defense_radius: i32,
        reactive_radius: i32,
        n_units_harvest: i32,
        n_unit_type: i32,
    ) -> Self {
        let config = ScriptConfig::new(
            strategy,
            n_bases_expand,
            n_barracks_expand,
            n_units_attack,
            formation_radius,
            defense_radius,
            reactive_radius,
            n_units_harvest,
            n_unit_type,
        );
        Self::from_config_with(utt, &config, pf)
    }

    pub fn from_config(utt: UnitTypeTable, config: &ScriptConfig) -> Self {
        Self::from_config_with(
            utt,
            config,
            crate::ai::abstraction::shared_path_finder(AStarPathFinder::default()),
        )
    }

    fn from_config_with(utt: UnitTypeTable, config: &ScriptConfig, pf: SharedPathFinder) -> Self {
        let params = Parameters::new(&utt);
        Self {
            layer: AbstractionLayerAI::with_shared_path_finder(pf),
            params,
            choices: config.choices(),
            config: config.clone(),
            utt,
            defense_melee_ratio: DefenseMeleeRatio::default(),
            resources_used: 0,
            nbases: 0,
            nbarracks: 0,
            nresources: 0,
            ownresources: 0,
            abandonedbases: 0,
            freeresources: 0,
            nworkers: 0,
            nmelees: 0,
            nlight: 0,
            nheavy: 0,
            nranged: 0,
        }
    }

    /// Java's `BasicExpandedConfigurableScript(UnitTypeTable)` constructor
    /// leaves the choices map empty; use the rush defaults so this helper is
    /// still usable in tests.
    pub fn with_defaults(utt: UnitTypeTable) -> Self {
        let cfg = ScriptConfig::new(
            Parameters::new(&utt).rush_strategy,
            0,
            0,
            1,
            2,
            -1,
            2,
            -1,
            utt.index_of_name("Worker").unwrap_or(3) as i32,
        );
        Self::from_config(utt, &cfg)
    }

    pub fn config(&self) -> &ScriptConfig {
        &self.config
    }

    pub fn choices(&self) -> [i32; 9] {
        self.choices
    }

    pub fn layer(&self) -> &AbstractionLayerAI {
        &self.layer
    }

    pub fn layer_mut(&mut self) -> &mut AbstractionLayerAI {
        &mut self.layer
    }

    pub fn defense_melee_ratio(&self) -> DefenseMeleeRatio {
        self.defense_melee_ratio
    }

    /// Select the `BehaviorDefense` base-distance radius. See
    /// [`DefenseMeleeRatio`].
    pub fn set_defense_melee_ratio(&mut self, ratio: DefenseMeleeRatio) {
        self.defense_melee_ratio = ratio;
    }

    pub fn java_string(&self) -> String {
        self.config.to_java_string()
    }

    /// Alias used by the Tiamat port.
    pub fn java_to_string(&self) -> String {
        self.java_string()
    }

    pub fn parameters_string(&self) -> String {
        self.config.parameters_string()
    }

    /// Alias used by the Izanagi port.
    pub fn parameters_string_script(&self) -> String {
        self.parameters_string()
    }

    /// Alias used by the Izanagi port.
    pub fn config_string(&self) -> String {
        self.java_string()
    }

    /// Alias used by the Izanagi port.
    pub fn fresh_clone(&self) -> Self {
        self.clone()
    }

    pub(crate) fn base_type(&self) -> UnitTypeId {
        self.params.base_type(&self.utt).unwrap_or(1)
    }

    pub(crate) fn barracks_type(&self) -> UnitTypeId {
        self.params.barracks_type(&self.utt).unwrap_or(2)
    }

    pub(crate) fn unit_type_list(&self) -> Vec<UnitTypeId> {
        self.params.unit_type_list(self.choices[UNITTYPE])
    }

    pub(crate) fn contains_worker(&self) -> bool {
        self.unit_type_list().contains(&self.params.worker)
    }

    pub(crate) fn is_base(&self, unit: &Unit) -> bool {
        unit.type_id == self.base_type()
    }

    pub(crate) fn is_barracks(&self, unit: &Unit) -> bool {
        unit.type_id == self.barracks_type()
    }

    pub(crate) fn attack_range(&self, unit: &Unit) -> i32 {
        self.utt
            .get_unit_type(unit.type_id)
            .map(|unit_type| unit_type.attack_range)
            .unwrap_or(0)
    }

    pub(crate) fn validation_move(
        &mut self,
        unit: &Unit,
        target: Option<&Unit>,
        gs: &GameState,
    ) -> bool {
        let Some(target) = target else {
            // Java's MixedBot copy returns false here; Tiamat/Izanagi would
            // dereference null and throw. A false result selects the same
            // fallback branch without aborting the game.
            return false;
        };
        let target_position = target.x + target.y * gs.pgs().width();
        let range = self.attack_range(unit);
        let action = self.layer.pf.borrow_mut().find_path_to_position_in_range(
            unit,
            target_position as usize,
            range,
            gs,
            None,
        );
        action
            .map(|action| gs.is_unit_action_allowed(unit, &action))
            .unwrap_or(false)
    }

    /// `bec.attack(unit, null)`: the abstract action is dropped (Java stores an
    /// `Attack` with a null target, which `translateActions` completes and
    /// removes in the same pass).
    pub(crate) fn attack_or_null(&mut self, unit: &Unit, target: Option<&Unit>) {
        match target {
            Some(target) => self.layer.attack(unit, target.slot),
            None => self.layer.actions.retain(|(slot, _)| *slot != unit.slot),
        }
    }

    pub(crate) fn harvest_if_changed(&mut self, unit: &Unit, target: &Unit, base: &Unit) {
        let unchanged = matches!(
            self.layer.get_abstract_action(unit.slot),
            Some(AbstractAction::Harvest {
                target: current_target,
                base: current_base,
                ..
            }) if *current_target == Some(target.slot) && *current_base == Some(base.slot)
        );
        if !unchanged {
            self.layer.harvest(unit, Some(target.slot), Some(base.slot));
        }
    }

    pub(crate) fn find_closest<F>(
        &self,
        from: &Unit,
        pgs: &crate::pgs::PhysicalGameState,
        predicate: F,
    ) -> Option<Unit>
    where
        F: Fn(&Unit) -> bool,
    {
        let mut closest: Option<Unit> = None;
        let mut closest_distance = 0i32;
        for candidate in &pgs.units {
            if !predicate(candidate) {
                continue;
            }
            let distance = (candidate.x - from.x).abs() + (candidate.y - from.y).abs();
            if closest.is_none() || distance < closest_distance {
                closest = Some(candidate.clone());
                closest_distance = distance;
            }
        }
        closest
    }

    /// Java's deliberately odd `selectLessPresent`: it sorts the three counts
    /// and then returns the first combat type whose count matches the sorted
    /// entry, with light before heavy before ranged on ties.
    pub(crate) fn select_less_present(&self) -> Option<UnitTypeId> {
        let mut quantities = [self.nlight, self.nheavy, self.nranged];
        quantities.sort_unstable();
        let unit_types = self.unit_type_list();
        for quantity in quantities {
            if quantity == self.nlight && unit_types.contains(&self.params.light) {
                return Some(self.params.light);
            } else if quantity == self.nheavy && unit_types.contains(&self.params.heavy) {
                return Some(self.params.heavy);
            } else if quantity == self.nranged && unit_types.contains(&self.params.ranged) {
                return Some(self.params.ranged);
            }
        }
        None
    }

    fn count_state(&mut self, gs: &GameState, player: i32) {
        let pgs = gs.pgs();
        self.resources_used = gs
            .get_resource_usage()
            .get_resources_used(player.max(0) as usize);
        self.nworkers = 0;
        self.nbases = 0;
        self.nbarracks = 0;
        self.nresources = 0;
        self.ownresources = 0;
        self.abandonedbases = 0;
        self.freeresources = 0;
        self.nmelees = 0;
        self.nlight = 0;
        self.nheavy = 0;
        self.nranged = 0;

        let worker_type = self.params.worker;
        let base_type = self.base_type();
        let barracks_type = self.barracks_type();
        let resource_type = self.params.resource;
        let light = self.params.light;
        let heavy = self.params.heavy;
        let ranged = self.params.ranged;

        for unit in &pgs.units {
            if unit.type_id == worker_type && unit.player == player {
                self.nworkers += 1;
            }
        }
        for unit in &pgs.units {
            let can_attack = self
                .utt
                .get_unit_type(unit.type_id)
                .map(|unit_type| unit_type.can_attack && !unit_type.can_harvest)
                .unwrap_or(false);
            if can_attack && unit.player == player {
                self.nmelees += 1;
                if unit.type_id == light {
                    self.nlight += 1;
                } else if unit.type_id == heavy {
                    self.nheavy += 1;
                } else if unit.type_id == ranged {
                    self.nranged += 1;
                }
            }
        }
        for unit in &pgs.units {
            if unit.type_id == base_type && unit.player == player {
                self.nbases += 1;
                let has_resource = pgs
                    .get_units_around(unit.x, unit.y, BASE_RESOURCE_RADIUS)
                    .iter()
                    .any(|near| near.type_id == resource_type);
                if !has_resource {
                    self.abandonedbases += 1;
                }
            }
            if unit.type_id == barracks_type && unit.player == player {
                self.nbarracks += 1;
            }
            if unit.type_id == resource_type {
                self.nresources += 1;
                let around = pgs.get_units_around(unit.x, unit.y, BASE_RESOURCE_RADIUS);
                if around
                    .iter()
                    .any(|near| near.player == player && near.type_id == base_type)
                {
                    self.ownresources += 1;
                }
                // Java requires every unit in the square to be either ours
                // (more precisely, not the enemy) and not a base.
                if around
                    .iter()
                    .all(|near| near.player != (1 - player) && near.type_id != base_type)
                {
                    self.freeresources += 1;
                }
            }
        }
    }

    pub fn act(&mut self, player: i32, gs: &GameState) -> PlayerAction {
        self.count_state(gs, player);
        match self.choices[STRATEGY] {
            18 => super::behavior::behavior_rush(self, gs, player),
            19 => super::behavior::behavior_defense(self, gs, player),
            20 => super::behavior::behavior_economy_rush_simple(self, gs, player),
            _ => {}
        }
        self.layer.translate_actions(player, gs)
    }
}

impl Clone for BasicExpandedConfigurableScript {
    /// Mirrors Java's clone: construct a fresh script (empty action map) with
    /// the same pathfinder and then copy only the choices EnumMap. The
    /// non-choice configuration fields stay at their constructor defaults, as
    /// they do in Java.
    fn clone(&self) -> Self {
        let mut script = Self::from_config_with(
            self.utt.clone(),
            &self.config,
            std::rc::Rc::clone(&self.layer.pf),
        );
        script.defense_melee_ratio = self.defense_melee_ratio;
        script
    }
}

impl AI for BasicExpandedConfigurableScript {
    fn reset(&mut self) {
        // Java ConfigurableScript.reset() is an empty override. In particular
        // it does not clear the AbstractionLayerAI action map.
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let strategy = self.choices[STRATEGY];
        if strategy != self.params.rush_strategy
            && strategy != self.params.defense_strategy
            && strategy != self.params.economy_rush_simple_strategy
        {
            return Err(Error::Invalid(format!(
                "BasicExpandedConfigurableScript has unknown strategy {strategy}"
            )));
        }
        Ok(self.act(player, gs))
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone())
    }

    fn name(&self) -> &'static str {
        "BasicExpandedConfigurableScript"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![ParameterSpecification::new(
            "PathFinding",
            ParameterType::Custom("PathFinding"),
            ParameterValue::String("AStarPathFinding".to_string()),
        )]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduced_set_matches_java_layout() {
        let utt = UnitTypeTable::new(1, 1);
        let creator = ScriptsCreator::new(&utt, 300);
        assert_eq!(creator.complete.len(), 448);
        assert_eq!(creator.reduced.len(), 300);
        // Values dumped from the jar with ai.JZ.configurablescript.ScriptsCreator.
        let expected: &[(usize, i32, i32, i32, i32, i32, i32, i32, i32, i32)] = &[
            (0, 3, 18, 0, 0, 1, 2, 2, -1, -1),
            (1, 4, 18, 0, 0, 1, 2, 2, -1, -1),
            (48, 3, 18, 0, 0, 1, 4, 2, -1, -1),
            (93, 11, 18, 0, 1, 7, 4, 2, -1, -1),
            (158, 5, 19, 1, 1, -1, -1, 2, 4, -1),
            (203, 6, 20, 0, 0, 1, 4, 4, -1, 2),
            (297, 4, 20, 0, 1, 5, 4, 4, -1, 2),
        ];
        for &(idx, typ, strategy, bases, rax, attack, formation, reactive, defense, harvest) in
            expected
        {
            let c = &creator.reduced[idx];
            assert_eq!(c.unit_type, typ, "index {idx}");
            assert_eq!(c.strategy, strategy, "index {idx}");
            assert_eq!(c.n_bases_expand, bases, "index {idx}");
            assert_eq!(c.n_barracks_expand, rax, "index {idx}");
            assert_eq!(c.n_units_attack, attack, "index {idx}");
            assert_eq!(c.formation_radius, formation, "index {idx}");
            assert_eq!(c.reactive_radius, reactive, "index {idx}");
            assert_eq!(c.defense_radius, defense, "index {idx}");
            assert_eq!(c.n_units_harvest, harvest, "index {idx}");
        }
    }

    #[test]
    fn tiamat_last_entry_override_is_opt_in() {
        let utt = UnitTypeTable::new(1, 1);
        let plain = ScriptsCreator::new(&utt, 300);
        let tiamat = ScriptsCreator::with_options(
            &utt,
            300,
            ScriptCreatorOptions {
                tiamat_last_entry_override: true,
            },
        );
        assert_eq!(
            plain.reduced[299].to_java_string(),
            "BasicExpandedConfigurableScript(6,20,0,1,5,4,4,-1,2,)"
        );
        assert_eq!(
            tiamat.reduced[299].to_java_string(),
            "BasicExpandedConfigurableScript(6,20,2,2,1,4,4,-1,4,)"
        );
        // The two sets only differ at that last entry.
        assert!(plain
            .reduced
            .iter()
            .zip(tiamat.reduced.iter())
            .take(299)
            .all(|(a, b)| a == b));
    }

    #[test]
    fn script_string_matches_java_format() {
        let utt = UnitTypeTable::new(1, 1);
        let creator = ScriptsCreator::new(&utt, 300);
        let script = BasicExpandedConfigurableScript::from_config(utt, &creator.reduced[48]);
        assert_eq!(
            script.java_string(),
            "BasicExpandedConfigurableScript(3,18,0,0,1,4,2,-1,-1,)"
        );
    }
}
