//! Port of `ai.JZ.configurablescript` from `MixedBot.jar`.
//!
//! The jar is a repackaged copy of the `ai.configurablescript` package used by
//! the MixedBot entry (the public repository ships the same sources with a
//! different package name). The port keeps the original behaviour, including
//! the quirks listed below.
//!
//! * The class hierarchy is `ConfigurableScript` -> `AbstractionLayerAI`.
//!   `ConfigurableScript.reset()` overrides `AbstractionLayerAI.reset()` with an
//!   empty body, so a script's abstract-action map is **not** cleared by
//!   `reset()`. The port reproduces this (the layer is only cleared when a
//!   script is cloned, matching Java's fresh clone).
//! * `ScriptsCreator` builds 448 complete configurations and a reduced mix set
//!   of `tamMixSet` entries using the exact Java iteration order. The reduced
//!   set is what MixedBot indexes by id (`"48;0;"`, ...).
//! * `Parameters` uses synthetic unit-type ids 7..17 for combinations (e.g.
//!   `workerLight = 7`). Only singleton ids 3..6 and combinations 10/11/12/16
//!   are reachable through the reduced set.
//! * `selectLessPresent()` sorts the three counts and then checks Light, Heavy
//!   and Ranged in that order, as in Java. Ties therefore favour Light.
//! * `BehaviorEconomyRushSimple.barracksBehavior` uses an `else if` chain: if
//!   there are no light units but Light is not in the selected unit-type list,
//!   the method does not fall through to Ranged/Heavy. Preserved.
//! * `BehaviorRush` / `BehaviorEconomyRushSimple` only train the first
//!   harvest worker (`freeWorkers.remove(0)`) when the selected set contains
//!   Worker; the remaining workers use `meleeUnitBehavior`.
//! * `attack(unit, null)` in Java stores an `Attack` with a null target; it is
//!   considered completed (because `List.contains(null)` is false) and removed
//!   before execution. The Rust behavior layer represents this by removing any
//!   previous abstract action for the unit, which is the same observable
//!   behaviour.

use crate::action::{PlayerAction, ResourceUsage, UnitAction};
use crate::ai::abstraction::{AbstractAction, AbstractionLayerAI};
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, AI};
use crate::error::Result;
use crate::pathfinding::AStarPathFinder;
use crate::pgs::PhysicalGameState;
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

/// `ai.configurablescript.ScriptsCreator`.
#[derive(Clone, Debug)]
pub struct ScriptsCreator {
    pub complete: Vec<ScriptConfig>,
    pub reduced: Vec<ScriptConfig>,
    pub tam_mix_set: i32,
}

impl ScriptsCreator {
    pub fn new(utt: &UnitTypeTable, tam_mix_set: i32) -> Self {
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
                                        creator.complete.push(cfg.clone());
                                        if (creator.reduced.len() as i32) < tam_mix_set {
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

        creator
    }

    pub fn reduced_configs(&self) -> &[ScriptConfig] {
        &self.reduced
    }
}

fn units_around(pgs: &PhysicalGameState, x: i32, y: i32, range: i32) -> Vec<Unit> {
    pgs.units
        .iter()
        .filter(|u| (u.x - x).abs() <= range && (u.y - y).abs() <= range)
        .cloned()
        .collect()
}

fn java_div(numerator: i32, denominator: i32) -> i32 {
    // Java integer division. The only reachable zero denominator would be an
    // unexpected configuration; return 0 instead of panicking.
    if denominator == 0 {
        0
    } else {
        numerator / denominator
    }
}

/// `ai.configurablescript.BasicExpandedConfigurableScript`.
pub struct BasicExpandedConfigurableScript {
    layer: AbstractionLayerAI,
    utt: UnitTypeTable,
    params: Parameters,
    config: ScriptConfig,
    choices: [i32; 9],

    resources_used: i32,
    nbases: i32,
    nbarracks: i32,
    nresources: i32,
    ownresources: i32,
    abandonedbases: i32,
    freeresources: i32,
    nworkers: i32,
    nmelees: i32,
    nlight: i32,
    nheavy: i32,
    nranged: i32,
}

impl BasicExpandedConfigurableScript {
    pub fn from_config(utt: UnitTypeTable, config: &ScriptConfig) -> Self {
        let params = Parameters::new(&utt);
        Self {
            layer: AbstractionLayerAI::from_boxed(Box::new(AStarPathFinder::default())),
            utt,
            params,
            choices: config.choices(),
            config: config.clone(),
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

    pub fn layer(&self) -> &AbstractionLayerAI {
        &self.layer
    }

    pub fn layer_mut(&mut self) -> &mut AbstractionLayerAI {
        &mut self.layer
    }

    pub fn java_string(&self) -> String {
        self.config.to_java_string()
    }

    pub fn parameters_string(&self) -> String {
        self.config.parameters_string()
    }

    fn unit_type_allowed(&self, type_id: UnitTypeId) -> bool {
        self.selected_unit_types().contains(&type_id)
    }

    fn selected_unit_types(&self) -> Vec<UnitTypeId> {
        self.params.unit_type_list(self.choices[UNITTYPE])
    }

    fn contains_worker(&self) -> bool {
        self.unit_type_allowed(self.params.worker)
    }

    fn cost(&self, type_id: UnitTypeId) -> i32 {
        self.utt
            .get_unit_type(type_id)
            .map(|t| t.cost)
            .unwrap_or(i32::MAX)
    }

    fn can_harvest(&self, type_id: UnitTypeId) -> bool {
        self.utt
            .get_unit_type(type_id)
            .map(|t| t.can_harvest)
            .unwrap_or(false)
    }

    fn is_base(&self, unit: &Unit) -> bool {
        unit.type_id == self.utt.index_of_name("Base").unwrap_or(1)
    }

    fn is_barracks(&self, unit: &Unit) -> bool {
        unit.type_id == self.utt.index_of_name("Barracks").unwrap_or(2)
    }

    fn is_resource(&self, unit: &Unit) -> bool {
        self.utt
            .get_unit_type(unit.type_id)
            .map(|t| t.is_resource)
            .unwrap_or(false)
    }

    fn is_stockpile(&self, unit: &Unit) -> bool {
        self.utt
            .get_unit_type(unit.type_id)
            .map(|t| t.is_stockpile)
            .unwrap_or(false)
    }

    fn attack_range(&self, unit: &Unit) -> i32 {
        self.utt
            .get_unit_type(unit.type_id)
            .map(|t| t.attack_range)
            .unwrap_or(0)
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
        let base_type = self.utt.index_of_name("Base").unwrap_or(1);
        let barracks_type = self.utt.index_of_name("Barracks").unwrap_or(2);
        let resource_type = self.params.resource;
        let light = self.params.light;
        let heavy = self.params.heavy;
        let ranged = self.params.ranged;

        // 8-neighborhood resources (BASE_RESOURCE_RADIUS).
        for u2 in &pgs.units {
            if u2.type_id == worker_type && u2.player == player {
                self.nworkers += 1;
            }
        }
        for u2 in &pgs.units {
            let can_attack = self
                .utt
                .get_unit_type(u2.type_id)
                .map(|t| t.can_attack && !t.can_harvest)
                .unwrap_or(false);
            if can_attack && u2.player == player {
                self.nmelees += 1;
                if u2.type_id == light {
                    self.nlight += 1;
                } else if u2.type_id == heavy {
                    self.nheavy += 1;
                } else if u2.type_id == ranged {
                    self.nranged += 1;
                }
            }
        }
        for u2 in &pgs.units {
            if u2.type_id == base_type && u2.player == player {
                self.nbases += 1;
                let has_resource = units_around(pgs, u2.x, u2.y, 8)
                    .iter()
                    .any(|a| a.type_id == resource_type);
                if !has_resource {
                    self.abandonedbases += 1;
                }
            }
            if u2.type_id == barracks_type && u2.player == player {
                self.nbarracks += 1;
            }
            if u2.type_id == resource_type {
                self.nresources += 1;
                let around = units_around(pgs, u2.x, u2.y, 8);
                if around
                    .iter()
                    .any(|a| a.player == player && a.type_id == base_type)
                {
                    self.ownresources += 1;
                }
                let enemy = 1 - player;
                if around
                    .iter()
                    .all(|a| a.player != enemy && a.type_id != base_type)
                {
                    self.freeresources += 1;
                }
            }
        }
    }

    fn selected_less_present(&self) -> Option<UnitTypeId> {
        let mut quantities = [self.nlight, self.nheavy, self.nranged];
        quantities.sort_unstable();
        let selected = self.selected_unit_types();
        for quantity in quantities {
            if quantity == self.nlight && selected.contains(&self.params.light) {
                return Some(self.params.light);
            } else if quantity == self.nheavy && selected.contains(&self.params.heavy) {
                return Some(self.params.heavy);
            } else if quantity == self.nranged && selected.contains(&self.params.ranged) {
                return Some(self.params.ranged);
            }
        }
        None
    }

    fn base_behavior(
        &mut self,
        unit: &Unit,
        player: i32,
        gs: &GameState,
        use_resources_used: bool,
        charge_cost: bool,
    ) {
        let resources = gs.get_player(player).map(|p| p.resources).unwrap_or(0);
        let cost = self.cost(self.params.worker);
        let available = if use_resources_used {
            cost + self.resources_used
        } else {
            cost
        };
        if self.selected_unit_types().contains(&self.params.worker) {
            if resources >= available {
                self.layer.train(unit, self.params.worker);
                if charge_cost {
                    self.resources_used += cost;
                }
            }
        } else if resources >= available && self.nworkers < 1 {
            self.layer.train(unit, self.params.worker);
            if charge_cost {
                self.resources_used += cost;
            }
        }
    }

    fn barracks_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        let selected = self.selected_unit_types();
        let to_build = if selected.len() > 1 {
            self.selected_less_present()
        } else {
            let id = self.choices[UNITTYPE];
            if id >= 0 && (id as usize) < self.utt.unit_types.len() {
                Some(id as UnitTypeId)
            } else {
                None
            }
        };
        let Some(to_build) = to_build else {
            return;
        };
        let can_harvest = self.can_harvest(to_build);
        if !can_harvest {
            let resources = gs.get_player(player).map(|p| p.resources).unwrap_or(0);
            let cost = self.cost(to_build);
            if resources >= cost + self.resources_used {
                self.layer.train(unit, to_build);
                self.resources_used += cost;
            }
        }
    }

    fn attack_or_clear(&mut self, unit: &Unit, target: Option<&Unit>) {
        match target {
            Some(target) => self.layer.attack(unit, target.slot),
            // Java stores an Attack(null) that is completed and deleted in the
            // same `translateActions` pass; the net effect is "no action".
            None => self.layer.actions.retain(|(slot, _)| *slot != unit.slot),
        }
    }

    fn validation_move(&mut self, unit: &Unit, target: Option<&Unit>, gs: &GameState) -> bool {
        let Some(target) = target else {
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

    fn melee_unit_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState, count_gate: bool) {
        let pgs = gs.pgs();
        let ratio_attack = self.choices[FORMATIONRADIUS];
        let ratio_reactive = self.choices[REACTIVERADIUS];

        let mut closest_enemy: Option<Unit> = None;
        let mut closest_distance = 0;
        let mut farthest_friend: Option<Unit> = None;
        let mut farthest_distance = 0;
        let mut mybase = 0;
        for u2 in &pgs.units {
            if u2.player >= 0 && u2.player != player {
                let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                if closest_enemy.is_none() || d < closest_distance {
                    closest_enemy = Some(u2.clone());
                    closest_distance = d;
                }
            } else if u2.player == player && self.is_base(u2) {
                // Java keeps the *last* own base found, not the nearest.
                mybase = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
            }
        }
        for u2 in &pgs.units {
            if u2.player >= 0 && u2.player == player {
                let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                if (farthest_friend.is_none() || d > farthest_distance)
                    && self.validation_move(unit, Some(u2), gs)
                {
                    farthest_friend = Some(u2.clone());
                    farthest_distance = d;
                }
            }
        }

        let should_consider =
            !count_gate || self.nmelees + self.nworkers < self.choices[NUNITSATTACK];
        if should_consider {
            if self.validation_move(unit, closest_enemy.as_ref(), gs) {
                let near_enemy = closest_enemy.as_ref().is_some_and(|_| {
                    closest_distance < java_div(pgs.height(), ratio_reactive)
                        || mybase < java_div(pgs.height(), ratio_attack)
                });
                if near_enemy {
                    self.attack_or_clear(unit, closest_enemy.as_ref());
                } else {
                    self.attack_or_clear(unit, None);
                }
            } else if let Some(friend) = &farthest_friend {
                self.layer.move_to(unit, friend.x, friend.y);
            } else {
                self.attack_or_clear(unit, None);
            }
        } else if let Some(enemy) = &closest_enemy {
            self.layer.attack(unit, enemy.slot);
        }
    }

    fn find_closest_free_resource(
        &self,
        from: &Unit,
        player: i32,
        range: i32,
        pgs: &PhysicalGameState,
    ) -> Option<Unit> {
        let base_type = self.utt.index_of_name("Base").unwrap_or(1);
        let resource_type = self.params.resource;
        let enemy = 1 - player;
        let mut closest: Option<Unit> = None;
        let mut closest_distance = 0;
        for candidate in &pgs.units {
            if candidate.type_id != resource_type {
                continue;
            }
            let free = units_around(pgs, candidate.x, candidate.y, range)
                .iter()
                .all(|a| a.player != enemy && a.type_id != base_type);
            if !free {
                continue;
            }
            let d = (candidate.x - from.x).abs() + (candidate.y - from.y).abs();
            if closest.is_none() || d < closest_distance {
                closest = Some(candidate.clone());
                closest_distance = d;
            }
        }
        closest
    }

    fn harvest_closest(&mut self, unit: &Unit, player: i32, pgs: &PhysicalGameState) {
        let mut closest_base: Option<Unit> = None;
        let mut closest_resource: Option<Unit> = None;
        let mut closest_distance = 0;
        for u2 in &pgs.units {
            if self.is_resource(u2) {
                let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                if closest_resource.is_none() || d < closest_distance {
                    closest_resource = Some(u2.clone());
                    closest_distance = d;
                }
            }
        }
        closest_distance = 0;
        for u2 in &pgs.units {
            if self.is_stockpile(u2) && u2.player == player {
                let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                if closest_base.is_none() || d < closest_distance {
                    closest_base = Some(u2.clone());
                    closest_distance = d;
                }
            }
        }
        let (Some(resource), Some(base)) = (closest_resource, closest_base) else {
            return;
        };
        let unchanged = matches!(
            self.layer.get_abstract_action(unit.slot),
            Some(AbstractAction::Harvest { target, base: b, .. })
                if *target == Some(resource.slot) && *b == Some(base.slot)
        );
        if !unchanged {
            self.layer
                .harvest(unit, Some(resource.slot), Some(base.slot));
        }
    }

    fn workers_behavior(&mut self, workers: &[Unit], player: i32, gs: &GameState) {
        if workers.is_empty() {
            return;
        }
        let pgs = gs.pgs();
        let base_type = self.utt.index_of_name("Base").unwrap_or(1);
        let barracks_type = self.utt.index_of_name("Barracks").unwrap_or(2);
        let bases: Vec<Unit> = pgs
            .units
            .iter()
            .filter(|u| u.type_id == base_type && u.player == player)
            .cloned()
            .collect();
        let mut free_workers = workers.to_vec();
        let mut reserved_positions: Vec<usize> = Vec::new();
        let resources = gs.get_player(player).map(|p| p.resources).unwrap_or(0);

        // Build the first base.
        if self.nbases == 0 && !free_workers.is_empty() {
            let cost = self.cost(base_type);
            if resources >= cost + self.resources_used {
                let worker = free_workers.remove(0);
                if let Some(resource) = self.find_closest_free_resource(&worker, player, 10, pgs) {
                    self.layer.java_build_if_not_already_building(
                        &worker,
                        base_type,
                        resource.x,
                        resource.y,
                        &mut reserved_positions,
                        pgs,
                    );
                }
                self.resources_used += cost;
            } else {
                self.resources_used += cost;
            }
        }

        // Build the first barracks.
        if self.nbarracks == 0 {
            let cost = self.cost(barracks_type);
            if resources >= cost + self.resources_used
                && !free_workers.is_empty()
                && !bases.is_empty()
            {
                let worker = free_workers.remove(0);
                let base = &bases[0];
                let (x, y) = if player == 0 {
                    (base.x + 2, base.y + 2)
                } else {
                    (base.x, base.y)
                };
                self.layer.java_build_if_not_already_building(
                    &worker,
                    barracks_type,
                    x,
                    y,
                    &mut reserved_positions,
                    pgs,
                );
                self.resources_used += cost;
            }
        }

        // Expand bases.
        if self.choices[NBASESEXPAND] > 0
            && self.nbarracks >= 1
            && (self.nbases - self.abandonedbases) <= self.choices[NBASESEXPAND]
            && self.freeresources > 0
            && !free_workers.is_empty()
        {
            let cost = self.cost(base_type);
            if resources >= cost + self.resources_used {
                let worker = free_workers.remove(0);
                if let Some(resource) = self.find_closest_free_resource(&worker, player, 10, pgs) {
                    self.layer.java_build_if_not_already_building(
                        &worker,
                        base_type,
                        resource.x,
                        resource.y,
                        &mut reserved_positions,
                        pgs,
                    );
                }
                self.resources_used += cost;
            } else {
                self.resources_used += cost;
            }
        }

        // Expand barracks.
        if self.choices[NBARRACKSEXPAND] > 0
            && self.nbarracks <= self.choices[NBARRACKSEXPAND]
            && self.choices[UNITTYPE] != self.params.worker as i32
            && !free_workers.is_empty()
            && self.nbarracks > 0
            && !bases.is_empty()
        {
            let cost = self.cost(barracks_type);
            if resources >= cost + self.resources_used {
                let worker = free_workers.remove(0);
                let base = if bases.len() > self.nbarracks as usize {
                    &bases[self.nbarracks as usize]
                } else {
                    &bases[0]
                };
                let (x, y) = if player == 0 {
                    (base.x + 2, base.y + 2)
                } else {
                    (base.x, base.y)
                };
                self.layer.java_build_if_not_already_building(
                    &worker,
                    barracks_type,
                    x,
                    y,
                    &mut reserved_positions,
                    pgs,
                );
                self.resources_used += cost;
            }
        }

        if !self.contains_worker() {
            for worker in &free_workers {
                self.harvest_closest(worker, player, pgs);
            }
        } else {
            if !free_workers.is_empty() {
                let harvest_worker = free_workers.remove(0);
                self.harvest_closest(&harvest_worker, player, pgs);
            }
            for worker in &free_workers {
                self.melee_unit_behavior(worker, player, gs, true);
            }
        }
    }

    fn behavior_rush(&mut self, player: i32, gs: &GameState) {
        let pgs = gs.pgs();
        for u in pgs.units.clone() {
            if self.is_base(&u) && u.player == player && gs.get_action_assignment(&u).is_none() {
                self.base_behavior(&u, player, gs, true, true);
            }
        }
        for u in pgs.units.clone() {
            let can_attack = self
                .utt
                .get_unit_type(u.type_id)
                .map(|t| t.can_attack && !t.can_harvest)
                .unwrap_or(false);
            if can_attack && u.player == player && gs.get_action_assignment(&u).is_none() {
                self.melee_unit_behavior(&u, player, gs, true);
            }
        }
        let workers: Vec<Unit> = pgs
            .units
            .iter()
            .filter(|u| self.can_harvest(u.type_id) && u.player == player)
            .cloned()
            .collect();
        self.workers_behavior(&workers, player, gs);
        for u in pgs.units.clone() {
            if self.is_barracks(&u) && u.player == player && gs.get_action_assignment(&u).is_none()
            {
                self.barracks_behavior(&u, player, gs);
            }
        }
    }

    fn behavior_defense(&mut self, player: i32, gs: &GameState) {
        let pgs = gs.pgs();
        for u in pgs.units.clone() {
            if self.is_base(&u) && u.player == player && gs.get_action_assignment(&u).is_none() {
                self.base_behavior(&u, player, gs, false, false);
            }
        }
        for u in pgs.units.clone() {
            if self.is_barracks(&u) && u.player == player && gs.get_action_assignment(&u).is_none()
            {
                self.barracks_behavior(&u, player, gs);
            }
        }
        for u in pgs.units.clone() {
            let can_attack = self
                .utt
                .get_unit_type(u.type_id)
                .map(|t| t.can_attack && !t.can_harvest)
                .unwrap_or(false);
            if can_attack && u.player == player && gs.get_action_assignment(&u).is_none() {
                self.melee_unit_behavior(&u, player, gs, false);
            }
        }
        let workers: Vec<Unit> = pgs
            .units
            .iter()
            .filter(|u| self.can_harvest(u.type_id) && u.player == player)
            .cloned()
            .collect();
        self.workers_behavior(&workers, player, gs);
    }

    fn behavior_economy_rush_simple(&mut self, player: i32, gs: &GameState) {
        let pgs = gs.pgs();
        for u in pgs.units.clone() {
            if self.is_base(&u) && u.player == player && gs.get_action_assignment(&u).is_none() {
                // EconomyRushSimple has its own base loop (train up to
                // NUNITSHARVEST workers), reproduced here.
                let limit = self.choices[NUNITSHARVEST];
                let resources = gs.get_player(player).map(|p| p.resources).unwrap_or(0);
                let cost = self.cost(self.params.worker);
                if self.nworkers < limit && resources >= cost {
                    self.layer.train(&u, self.params.worker);
                }
            }
        }
        for u in pgs.units.clone() {
            if self.is_barracks(&u) && u.player == player && gs.get_action_assignment(&u).is_none()
            {
                self.economy_barracks_behavior(&u, player, gs);
            }
        }
        let workers: Vec<Unit> = pgs
            .units
            .iter()
            .filter(|u| u.type_id == self.params.worker && u.player == player)
            .cloned()
            .collect();
        self.workers_behavior(&workers, player, gs);
        for u in pgs.units.clone() {
            let can_attack = self
                .utt
                .get_unit_type(u.type_id)
                .map(|t| t.can_attack && !t.can_harvest)
                .unwrap_or(false);
            if can_attack && u.player == player && gs.get_action_assignment(&u).is_none() {
                self.melee_unit_behavior(&u, player, gs, true);
            }
        }
    }

    fn economy_barracks_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        let resources = gs.get_player(player).map(|p| p.resources).unwrap_or(0);
        if self.nlight == 0 && resources >= self.cost(self.params.light) {
            if self.unit_type_allowed(self.params.light) {
                self.layer.train(unit, self.params.light);
                return;
            }
        } else if self.nranged == 0 && resources >= self.cost(self.params.ranged) {
            if self.unit_type_allowed(self.params.ranged) {
                self.layer.train(unit, self.params.ranged);
                return;
            }
        } else if self.nheavy == 0 && resources >= self.cost(self.params.heavy) {
            if self.unit_type_allowed(self.params.heavy) {
                self.layer.train(unit, self.params.heavy);
                return;
            }
        }
        if self.unit_type_allowed(self.params.light)
            || self.unit_type_allowed(self.params.ranged)
            || self.unit_type_allowed(self.params.heavy)
        {
            if let Some(selected) = self.selected_less_present() {
                let cost = self.cost(selected);
                if resources >= cost {
                    self.layer.train(unit, selected);
                }
            }
        }
    }

    pub fn act(&mut self, player: i32, gs: &GameState) -> PlayerAction {
        self.count_state(gs, player);
        match self.choices[STRATEGY] {
            18 => self.behavior_rush(player, gs),
            19 => self.behavior_defense(player, gs),
            20 => self.behavior_economy_rush_simple(player, gs),
            _ => {}
        }
        self.layer.translate_actions(player, gs)
    }
}

impl AI for BasicExpandedConfigurableScript {
    fn reset(&mut self) {
        // Java ConfigurableScript.reset() is empty and overrides
        // AbstractionLayerAI.reset(); the abstract actions survive a reset.
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        Ok(self.act(player, gs))
    }

    fn clone_box(&self) -> Box<dyn AI> {
        let mut cloned =
            BasicExpandedConfigurableScript::from_config(self.utt.clone(), &self.config);
        // Java's clone passes the same PathFinding instance to the new script.
        cloned.layer = AbstractionLayerAI::with_shared_path_finder(self.layer.pf.clone());
        Box::new(cloned)
    }

    fn name(&self) -> &'static str {
        "BasicExpandedConfigurableScript"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![ParameterSpecification::new(
            "PathFinding",
            ParameterType::String,
            ParameterValue::String("AStar".to_string()),
        )]
    }
}

/// A script in an SSS/PGS/Capivara portfolio: either a configurable script or
/// one of the handful of explicitly added abstraction scripts (`POWorkerRush`).
pub fn make_portfolio_script(utt: &UnitTypeTable, config: &ScriptConfig) -> Box<dyn AI> {
    Box::new(BasicExpandedConfigurableScript::from_config(
        utt.clone(),
        config,
    ))
}

#[allow(dead_code)]
pub fn dummy_resource_usage() -> ResourceUsage {
    ResourceUsage::default()
}

#[allow(dead_code)]
pub fn none_action(duration: i32) -> UnitAction {
    UnitAction::none(duration)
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
