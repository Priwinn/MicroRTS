//! Script stack used by the Izanagi competition bot.
//!
//! This is a verbatim port of `ai.configurablescript` as shipped in
//! `lib/bots/Izanagi.jar` (upstream `rubensolv/IzanagiBot`, commit
//! `f7f44cd07db0b928d0e35e3b934b582f98d5596f`):
//!
//! * `Parameters`
//! * `ScriptsCreator`
//! * `BasicExpandedConfigurableScript`
//! * `BehaviorRush`
//! * `BehaviorDefense`
//! * `BehaviorEconomyRushSimple`
//!
//! The Java classes use package-private fields heavily (the behavior helper
//! classes read `bec.resourcesUsed`, `bec.nworkers`, etc.). The Rust port keeps
//! the same data on [`ConfigurableScript`] and the behaviors are methods on it.
//!
//! # Java quirks preserved
//!
//! * `ScriptsCreator` only fills the "mix reduced" set up to `tamMixSet`, in the
//!   exact nested-loop order: 100 rush, 100 defense, 100 economy scripts for
//!   `tamMixSet = 300`. Izanagi indexes this list with ids such as `48`, `281`.
//! * The composite unit-type choices are hard-coded ids `10`, `11`, `12`, `16`
//!   (from `Parameters`), while the four basic choices use the real unit type
//!   ids from the table.
//! * `freeresources` is actually "resources with an enemy or a base nearby"
//!   (the Java predicate is negated); `abandonedbases` is "bases with no
//!   resource within radius 8".
//! * `selectLessPresent` sorts only the three combat counts and then returns the
//!   first type whose count equals a sorted value, so ties are resolved by the
//!   sorted value rather than by unit-type order.
//! * `attack(u, null)` is queued in several fallback branches. Java's
//!   `Attack.completed` sees a target that is not in the unit list and drops the
//!   action immediately; [`NULL_UNIT_SLOT`] reproduces that.
//! * `resourcesUsed` is recomputed from the state's in-progress assignments at
//!   each `getAction` call. Rush base training reserves resources; defense and
//!   economy base/barracks training does not (except through worker builds).
//! * `ConfigurableScript.reset()` is a no-op, so abstract actions survive a
//!   reset. `clone()` (and our `clone_box`) creates a fresh action map.
//! * `BasicExpandedConfigurableScript.toString()` is used as the portfolio cache
//!   key. [`ConfigurableScript::config_string`] reproduces its exact shape and
//!   enum-map order.
//!
//! Safety deviations, all documented because Java would throw:
//! * a `null` target passed to the private `validationMove` helper would NPE in
//!   Java; the Rust helper returns `false`;
//! * `selectLessPresent` returning `-1` would index array `[-1]` in Java; the
//!   Rust code simply skips training;
//! * building when `bases` is empty would throw `IndexOutOfBoundsException` in
//!   Java; the Rust code skips the build.

use crate::action::PlayerAction;
use crate::ai::abstraction::{AbstractAction, AbstractionLayerAI};
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, AI};
use crate::error::Result;
use crate::pathfinding::AStarPathFinder;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};

/// Java's `attack(u, null)`: the target is not in the unit list, so
/// `Attack.completed` is true and `translateActions` removes it immediately.
pub const NULL_UNIT_SLOT: u64 = u64::MAX;

pub const RUSH_STRATEGY: i32 = 18;
pub const DEFENSE_STRATEGY: i32 = 19;
pub const ECONOMY_RUSH_SIMPLE_STRATEGY: i32 = 20;

/// Enum order is significant: `BasicExpandedConfigurableScript.toString()`
/// iterates an `EnumMap`, so this is also the order of the numbers in
/// [`ConfigurableScript::config_string`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BasicExpandedChoicePoint {
    UnitType,
    Strategy,
    NBasesExpand,
    NBarracksExpand,
    NUnitsAttack,
    FormationRadius,
    ReactiveRadius,
    DefenseRadius,
    NUnitsHarvest,
}

/// `ai.configurablescript.Parameters`.
#[derive(Clone, Debug)]
pub struct ScriptParameters {
    pub resource: i32,
    pub worker: i32,
    pub light: i32,
    pub heavy: i32,
    pub ranged: i32,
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
}

impl ScriptParameters {
    pub fn new(utt: &UnitTypeTable) -> Self {
        Self {
            resource: utt.index_of_name("Resource").unwrap_or(0) as i32,
            worker: utt.index_of_name("Worker").unwrap_or(0) as i32,
            light: utt.index_of_name("Light").unwrap_or(0) as i32,
            heavy: utt.index_of_name("Heavy").unwrap_or(0) as i32,
            ranged: utt.index_of_name("Ranged").unwrap_or(0) as i32,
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
            rush_strategy: RUSH_STRATEGY,
            defense_strategy: DEFENSE_STRATEGY,
            economy_rush_simple_strategy: ECONOMY_RUSH_SIMPLE_STRATEGY,
        }
    }

    /// `Parameters.getAvailableOptions().get(choice)`; the composite choices
    /// intentionally contain hard-coded ids that are not unit-type indexes.
    pub fn available_options(&self, choice: i32) -> Vec<i32> {
        match choice {
            x if x == self.worker => vec![self.worker],
            x if x == self.light => vec![self.light],
            x if x == self.heavy => vec![self.heavy],
            x if x == self.ranged => vec![self.ranged],
            x if x == self.worker_light => vec![self.worker, self.light],
            x if x == self.worker_heavy => vec![self.worker, self.heavy],
            x if x == self.worker_ranged => vec![self.worker, self.ranged],
            x if x == self.light_heavy => vec![self.light, self.heavy],
            x if x == self.light_ranged => vec![self.light, self.ranged],
            x if x == self.heavy_ranged => vec![self.heavy, self.ranged],
            x if x == self.worker_light_heavy => vec![self.worker, self.light, self.heavy],
            x if x == self.worker_light_ranged => vec![self.worker, self.light, self.ranged],
            x if x == self.worker_heavy_ranged => vec![self.worker, self.heavy, self.ranged],
            x if x == self.light_heavy_ranged => vec![self.light, self.heavy, self.ranged],
            x if x == self.all_types_units => {
                vec![self.worker, self.light, self.heavy, self.ranged]
            }
            _ => Vec::new(),
        }
    }
}

/// One concrete `BasicExpandedConfigurableScript`, including the per-call
/// counters copied from the Java package-private fields.
pub struct ConfigurableScript {
    layer: AbstractionLayerAI,
    pub utt: UnitTypeTable,
    pub parameters: ScriptParameters,

    pub strategy: i32,
    pub n_bases_expand: i32,
    pub n_barracks_expand: i32,
    pub n_units_attack: i32,
    pub formation_radius: i32,
    pub defense_radius: i32,
    pub reactive_radius: i32,
    pub n_units_harvest: i32,
    pub n_unit_type: i32,

    pub resources_used: i32,
    pub nbases: i32,
    pub nbarracks: i32,
    pub nresources: i32,
    pub ownresources: i32,
    pub abandonedbases: i32,
    pub freeresources: i32,
    pub nworkers: i32,
    pub nmelees: i32,
    pub nlight: i32,
    pub nheavy: i32,
    pub nranged: i32,
}

impl Clone for ConfigurableScript {
    fn clone(&self) -> Self {
        self.fresh_clone()
    }
}

impl ConfigurableScript {
    /// Java's 11-argument `BasicExpandedConfigurableScript` constructor.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        utt: &UnitTypeTable,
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
        Self {
            layer: AbstractionLayerAI::from_boxed(Box::new(AStarPathFinder::default())),
            utt: utt.clone(),
            parameters: ScriptParameters::new(utt),
            strategy,
            n_bases_expand,
            n_barracks_expand,
            n_units_attack,
            formation_radius,
            defense_radius,
            reactive_radius,
            n_units_harvest,
            n_unit_type,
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

    /// Equivalent to `BasicExpandedConfigurableScript.clone()`: fresh abstract
    /// actions and pathfinder, same choices.
    pub fn fresh_clone(&self) -> Self {
        let mut script = Self::new(
            &self.utt,
            self.strategy,
            self.n_bases_expand,
            self.n_barracks_expand,
            self.n_units_attack,
            self.formation_radius,
            self.defense_radius,
            self.reactive_radius,
            self.n_units_harvest,
            self.n_unit_type,
        );
        script.resources_used = 0;
        script
    }

    fn worker_type(&self) -> UnitTypeId {
        self.parameters.worker.max(0) as UnitTypeId
    }

    fn base_type(&self) -> UnitTypeId {
        self.utt.index_of_name("Base").unwrap_or(0)
    }

    fn barracks_type(&self) -> UnitTypeId {
        self.utt.index_of_name("Barracks").unwrap_or(0)
    }

    fn resource_type(&self) -> UnitTypeId {
        self.parameters.resource.max(0) as UnitTypeId
    }

    fn light_type(&self) -> UnitTypeId {
        self.parameters.light.max(0) as UnitTypeId
    }

    fn heavy_type(&self) -> UnitTypeId {
        self.parameters.heavy.max(0) as UnitTypeId
    }

    fn ranged_type(&self) -> UnitTypeId {
        self.parameters.ranged.max(0) as UnitTypeId
    }

    fn cost(&self, type_id: UnitTypeId) -> i32 {
        self.utt
            .get_unit_type(type_id)
            .map(|t| t.cost)
            .unwrap_or(i32::MAX)
    }

    /// `bec.parametersValues.getAvailableOptions().get(bec.choices.get(UNITTYPE))`.
    pub fn unit_type_choices(&self) -> Vec<i32> {
        self.parameters.available_options(self.n_unit_type)
    }

    /// Java's `BasicExpandedConfigurableScript.toString()`, used as the
    /// portfolio cache key.
    pub fn config_string(&self) -> String {
        let values = [
            self.n_unit_type,
            self.strategy,
            self.n_bases_expand,
            self.n_barracks_expand,
            self.n_units_attack,
            self.formation_radius,
            self.reactive_radius,
            self.defense_radius,
            self.n_units_harvest,
        ];
        let mut out = String::from("BasicExpandedConfigurableScript(");
        for value in values {
            out.push_str(&value.to_string());
            out.push(',');
        }
        out.push(')');
        out
    }

    pub fn get_parameters_script(&self) -> String {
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
            self.n_unit_type
        )
    }

    fn recount(&mut self, player: i32, gs: &GameState) {
        let unit_types = &gs.utt().unit_types;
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

        let worker = self.worker_type();
        let base = self.base_type();
        let barracks = self.barracks_type();
        let resource = self.resource_type();
        let light = self.light_type();
        let heavy = self.heavy_type();
        let ranged = self.ranged_type();
        let enemy = 1 - player;

        for u in &gs.pgs().units {
            if u.type_id == worker && u.player == player {
                self.nworkers += 1;
            }
        }
        for u in &gs.pgs().units {
            let unit_type = &unit_types[u.type_id];
            if unit_type.can_attack && !unit_type.can_harvest && u.player == player {
                self.nmelees += 1;
                if u.type_id == light {
                    self.nlight += 1;
                } else if u.type_id == heavy {
                    self.nheavy += 1;
                } else if u.type_id == ranged {
                    self.nranged += 1;
                }
            }
        }
        for u in &gs.pgs().units {
            if u.type_id == base && u.player == player {
                self.nbases += 1;
                let has_resource = gs
                    .pgs()
                    .get_units_around(u.x, u.y, 8)
                    .iter()
                    .any(|a| a.type_id == resource);
                if !has_resource {
                    self.abandonedbases += 1;
                }
            }
            if u.type_id == barracks && u.player == player {
                self.nbarracks += 1;
            }
            if u.type_id == resource {
                self.nresources += 1;
                let around = gs.pgs().get_units_around(u.x, u.y, 8);
                if around
                    .iter()
                    .any(|a| a.player == player && a.type_id == base)
                {
                    self.ownresources += 1;
                }
                // Java: !all(player != enemy && type != base)
                if around
                    .iter()
                    .any(|a| a.player == enemy || a.type_id == base)
                {
                    self.freeresources += 1;
                }
            }
        }
    }

    /// The Java behavior dispatch (`getAction`).
    pub fn get_action_internal(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let units = gs.pgs().units.clone();
        self.recount(player, gs);
        let choices = self.unit_type_choices();
        let player_resources = gs.get_player(player).map(|p| p.resources).unwrap_or(0);

        if self.strategy == RUSH_STRATEGY {
            self.behaviour_rush(player, gs, &units, &choices, player_resources);
        } else if self.strategy == DEFENSE_STRATEGY {
            self.behaviour_defense(player, gs, &units, &choices, player_resources);
        } else if self.strategy == ECONOMY_RUSH_SIMPLE_STRATEGY {
            self.behaviour_economy_rush_simple(player, gs, &units, &choices, player_resources);
        }

        Ok(self.layer.translate_actions(player, gs))
    }

    fn behaviour_rush(
        &mut self,
        player: i32,
        gs: &GameState,
        units: &[Unit],
        choices: &[i32],
        player_resources: i32,
    ) {
        let base = self.base_type();
        // Java's `BehaviorRush.doRush` order: bases, melee, workers, barracks.
        for unit in units {
            if unit.type_id == base
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.rush_base_behavior(unit, player_resources, choices);
            }
        }
        for unit in units {
            let unit_type = &gs.utt().unit_types[unit.type_id];
            if unit_type.can_attack
                && !unit_type.can_harvest
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.melee_unit_behavior(unit, player, gs, true);
            }
        }
        let workers: Vec<Unit> = units
            .iter()
            .filter(|u| gs.utt().unit_types[u.type_id].can_harvest && u.player == player)
            .cloned()
            .collect();
        self.workers_behavior_common(player, gs, &workers, choices, player_resources, true);
        let barracks = self.barracks_type();
        for unit in units {
            if unit.type_id == barracks
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.rush_defense_barracks_behavior(unit, player_resources, choices);
            }
        }
    }

    fn behaviour_defense(
        &mut self,
        player: i32,
        gs: &GameState,
        units: &[Unit],
        choices: &[i32],
        player_resources: i32,
    ) {
        let base = self.base_type();
        // Java's `BehaviorDefense.doDefense` order: bases, barracks, melee, workers.
        for unit in units {
            if unit.type_id == base
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.defense_base_behavior(unit, player_resources, choices);
            }
        }
        let barracks = self.barracks_type();
        for unit in units {
            if unit.type_id == barracks
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.rush_defense_barracks_behavior(unit, player_resources, choices);
            }
        }
        for unit in units {
            let unit_type = &gs.utt().unit_types[unit.type_id];
            if unit_type.can_attack
                && !unit_type.can_harvest
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.melee_unit_behavior(unit, player, gs, false);
            }
        }
        let workers: Vec<Unit> = units
            .iter()
            .filter(|u| gs.utt().unit_types[u.type_id].can_harvest && u.player == player)
            .cloned()
            .collect();
        self.workers_behavior_common(player, gs, &workers, choices, player_resources, false);
    }

    fn behaviour_economy_rush_simple(
        &mut self,
        player: i32,
        gs: &GameState,
        units: &[Unit],
        choices: &[i32],
        player_resources: i32,
    ) {
        let base = self.base_type();
        // Java's `BehaviorEconomyRushSimple.doEconomyRushSimple` order:
        // bases, barracks, workers, melee.
        for unit in units {
            if unit.type_id == base
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.economy_base_behavior(unit, player_resources);
            }
        }
        let barracks = self.barracks_type();
        for unit in units {
            if unit.type_id == barracks
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.economy_barracks_behavior(unit, player_resources, choices);
            }
        }
        let workers: Vec<Unit> = units
            .iter()
            .filter(|u| {
                gs.utt().unit_types[u.type_id].can_harvest
                    && u.player == player
                    && u.type_id == self.worker_type()
            })
            .cloned()
            .collect();
        self.workers_behavior_common(player, gs, &workers, choices, player_resources, true);
        for unit in units {
            let unit_type = &gs.utt().unit_types[unit.type_id];
            if unit_type.can_attack
                && !unit_type.can_harvest
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.melee_unit_behavior(unit, player, gs, true);
            }
        }
    }

    fn rush_base_behavior(&mut self, unit: &Unit, player_resources: i32, choices: &[i32]) {
        let worker = self.worker_type();
        let worker_cost = self.cost(worker);
        let contains_worker = choices.contains(&self.parameters.worker);
        if contains_worker && player_resources >= worker_cost + self.resources_used {
            self.layer.train(unit, worker);
            self.resources_used += worker_cost;
        } else if !contains_worker
            && player_resources >= worker_cost + self.resources_used
            && self.nworkers < 1
        {
            self.layer.train(unit, worker);
            self.resources_used += worker_cost;
        }
    }

    fn defense_base_behavior(&mut self, unit: &Unit, player_resources: i32, choices: &[i32]) {
        let worker = self.worker_type();
        let worker_cost = self.cost(worker);
        let contains_worker = choices.contains(&self.parameters.worker);
        // Defensive/economy bases intentionally ignore `resourcesUsed`.
        if contains_worker && player_resources >= worker_cost {
            self.layer.train(unit, worker);
        } else if !contains_worker && player_resources >= worker_cost && self.nworkers < 1 {
            self.layer.train(unit, worker);
        }
    }

    fn economy_base_behavior(&mut self, unit: &Unit, player_resources: i32) {
        let worker = self.worker_type();
        let worker_cost = self.cost(worker);
        if self.nworkers < self.n_units_harvest && player_resources >= worker_cost {
            self.layer.train(unit, worker);
        }
    }

    /// Shared by `BehaviorRush.barracksBehavior` and
    /// `BehaviorDefense.barracksBehavior` (the two classes are identical here).
    fn rush_defense_barracks_behavior(
        &mut self,
        unit: &Unit,
        player_resources: i32,
        choices: &[i32],
    ) {
        let to_build = if choices.len() > 1 {
            let selected = self.select_less_present(choices);
            if selected < 0 {
                None
            } else {
                self.utt.get_unit_type(selected as usize).cloned()
            }
        } else {
            self.utt.get_unit_type(self.n_unit_type as usize).cloned()
        };
        let Some(to_build) = to_build else {
            return;
        };
        if !to_build.can_harvest {
            if player_resources >= to_build.cost + self.resources_used {
                let type_id = self.utt.index_of_name(&to_build.name).unwrap_or(0);
                self.layer.train(unit, type_id);
                self.resources_used += to_build.cost;
            }
        }
    }

    fn economy_barracks_behavior(&mut self, unit: &Unit, player_resources: i32, choices: &[i32]) {
        let light = self.light_type();
        let ranged = self.ranged_type();
        let heavy = self.heavy_type();
        let light_cost = self.cost(light);
        let ranged_cost = self.cost(ranged);
        let heavy_cost = self.cost(heavy);

        if self.nlight == 0 && player_resources >= light_cost {
            if choices.contains(&self.parameters.light) {
                self.layer.train(unit, light);
                return;
            }
        } else if self.nranged == 0 && player_resources >= ranged_cost {
            if choices.contains(&self.parameters.ranged) {
                self.layer.train(unit, ranged);
                return;
            }
        } else if self.nheavy == 0 && player_resources >= heavy_cost {
            if choices.contains(&self.parameters.heavy) {
                self.layer.train(unit, heavy);
                return;
            }
        }

        let contains_combat = choices.contains(&self.parameters.light)
            || choices.contains(&self.parameters.ranged)
            || choices.contains(&self.parameters.heavy);
        if contains_combat {
            let selected = self.select_less_present(choices);
            if selected >= 0 {
                if let Some(to_build) = self.utt.get_unit_type(selected as usize).cloned() {
                    if player_resources >= to_build.cost {
                        let type_id = self.utt.index_of_name(&to_build.name).unwrap_or(0);
                        self.layer.train(unit, type_id);
                    }
                }
            }
        }
    }

    /// Java's `selectLessPresent`, including the sorted-count tie behavior.
    fn select_less_present(&self, choices: &[i32]) -> i32 {
        let mut quantities = [self.nlight, self.nheavy, self.nranged];
        quantities.sort_unstable();
        let light = self.parameters.light;
        let heavy = self.parameters.heavy;
        let ranged = self.parameters.ranged;
        for quantity in quantities {
            if quantity == self.nlight && choices.contains(&light) {
                return light;
            } else if quantity == self.nheavy && choices.contains(&heavy) {
                return heavy;
            } else if quantity == self.nranged && choices.contains(&ranged) {
                return ranged;
            }
        }
        -1
    }

    fn melee_unit_behavior(
        &mut self,
        unit: &Unit,
        player: i32,
        gs: &GameState,
        check_attack_count: bool,
    ) {
        let pgs = gs.pgs();
        let ratio_attack = if check_attack_count {
            self.formation_radius
        } else {
            self.defense_radius
        };
        let ratio_reactive = self.reactive_radius;

        let mut closest_enemy: Option<Unit> = None;
        let mut closest_distance = 0;
        let mut mybase = 0;
        for other in &pgs.units {
            if other.player >= 0 && other.player != player {
                let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                if closest_enemy.is_none() || d < closest_distance {
                    closest_enemy = Some(other.clone());
                    closest_distance = d;
                }
            } else if other.player == player && other.type_id == self.base_type() {
                mybase = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            }
        }

        let mut farthest_friend: Option<Unit> = None;
        let mut farthest_distance = 0;
        for other in &pgs.units {
            if other.player >= 0 && other.player == player {
                let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                if (farthest_friend.is_none() || d > farthest_distance)
                    && self.validation_move(unit, Some(other), gs)
                {
                    farthest_friend = Some(other.clone());
                    farthest_distance = d;
                }
            }
        }

        let attack_first = if check_attack_count {
            self.nmelees + self.nworkers < self.n_units_attack
        } else {
            true
        };
        if attack_first {
            if self.validation_move(unit, closest_enemy.as_ref(), gs) {
                let close_to_enemy = closest_enemy.is_some()
                    && (closest_distance < pgs.height() / ratio_reactive
                        || mybase < pgs.height() / ratio_attack);
                if close_to_enemy {
                    if let Some(enemy) = &closest_enemy {
                        self.layer.attack(unit, enemy.slot);
                    }
                } else {
                    self.layer.attack(unit, NULL_UNIT_SLOT);
                }
            } else if let Some(friend) = &farthest_friend {
                self.layer.move_to(unit, friend.x, friend.y);
            } else {
                self.layer.attack(unit, NULL_UNIT_SLOT);
            }
        } else if let Some(enemy) = &closest_enemy {
            self.layer.attack(unit, enemy.slot);
        }
    }

    fn validation_move(&self, unit: &Unit, target: Option<&Unit>, gs: &GameState) -> bool {
        // Java would NPE on a null closest enemy. Returning false keeps the
        // same "no valid move" branch without aborting the game.
        let Some(target) = target else {
            return false;
        };
        let position = target.x + target.y * gs.pgs().width();
        let attack_range = gs.utt().unit_types[unit.type_id].attack_range;
        let move_action = {
            let mut pf = self.layer.pf.borrow_mut();
            pf.find_path_to_position_in_range(
                unit,
                position.max(0) as usize,
                attack_range,
                gs,
                None,
            )
        };
        let allowed = move_action
            .as_ref()
            .is_some_and(|action| gs.is_unit_action_allowed(unit, action));
        allowed
    }

    fn find_closest_by_predicate<F>(
        &self,
        from: &Unit,
        predicate: F,
        pgs: &crate::pgs::PhysicalGameState,
    ) -> Option<Unit>
    where
        F: Fn(&Unit) -> bool,
    {
        let mut closest: Option<Unit> = None;
        let mut closest_distance = 0;
        for other in &pgs.units {
            if predicate(other) {
                let d = (other.x - from.x).abs() + (other.y - from.y).abs();
                if closest.is_none() || d < closest_distance {
                    closest = Some(other.clone());
                    closest_distance = d;
                }
            }
        }
        closest
    }

    fn harvest_closest(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        let pgs = gs.pgs();
        let mut closest_base: Option<Unit> = None;
        let mut closest_resource: Option<Unit> = None;
        let mut closest_distance = 0;
        for other in &pgs.units {
            if gs.utt().unit_types[other.type_id].is_resource {
                let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                if closest_resource.is_none() || d < closest_distance {
                    closest_resource = Some(other.clone());
                    closest_distance = d;
                }
            }
        }
        closest_distance = 0;
        for other in &pgs.units {
            if gs.utt().unit_types[other.type_id].is_stockpile && other.player == player {
                let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                if closest_base.is_none() || d < closest_distance {
                    closest_base = Some(other.clone());
                    closest_distance = d;
                }
            }
        }
        let (Some(closest_resource), Some(closest_base)) = (closest_resource, closest_base) else {
            return;
        };
        let same_action = matches!(
            self.layer.get_abstract_action(unit.slot),
            Some(AbstractAction::Harvest { target, base, .. })
                if *target == Some(closest_resource.slot) && *base == Some(closest_base.slot)
        );
        if !same_action {
            self.layer
                .harvest(unit, Some(closest_resource.slot), Some(closest_base.slot));
        }
    }

    /// Shared body of `BehaviorRush`, `BehaviorDefense` and
    /// `BehaviorEconomyRushSimple` `workersBehavior`.
    fn workers_behavior_common(
        &mut self,
        player: i32,
        gs: &GameState,
        workers: &[Unit],
        choices: &[i32],
        player_resources: i32,
        check_attack_count: bool,
    ) {
        if workers.is_empty() {
            return;
        }
        let pgs = gs.pgs();
        let base_type = self.base_type();
        let barracks_type = self.barracks_type();
        let resource_type = self.resource_type();
        let base_cost = self.cost(base_type);
        let barracks_cost = self.cost(barracks_type);

        let bases: Vec<Unit> = pgs
            .units
            .iter()
            .filter(|u| u.type_id == base_type && u.player == player)
            .cloned()
            .collect();
        let mut free_workers = workers.to_vec();
        let mut reserved_positions: Vec<usize> = Vec::new();

        if self.nbases == 0 && !free_workers.is_empty() {
            if player_resources >= base_cost + self.resources_used {
                let unit = free_workers.remove(0);
                let enemy = 1 - player;
                let closest_free_resource = self.find_closest_by_predicate(
                    &unit,
                    |candidate| {
                        candidate.type_id == resource_type
                            && pgs
                                .get_units_around(candidate.x, candidate.y, 10)
                                .iter()
                                .all(|a| a.player != enemy && a.type_id != base_type)
                    },
                    pgs,
                );
                if let Some(resource) = closest_free_resource {
                    self.layer.java_build_if_not_already_building(
                        &unit,
                        base_type,
                        resource.x,
                        resource.y,
                        &mut reserved_positions,
                        pgs,
                    );
                }
                self.resources_used += base_cost;
            } else {
                self.resources_used += base_cost;
            }
        }

        if self.nbarracks == 0 {
            if player_resources >= barracks_cost + self.resources_used
                && !free_workers.is_empty()
                && !bases.is_empty()
            {
                let unit = free_workers.remove(0);
                let base = &bases[self.nbarracks as usize];
                let (x, y) = if player == 0 {
                    (base.x + 2, base.y + 2)
                } else {
                    (base.x, base.y)
                };
                self.layer.java_build_if_not_already_building(
                    &unit,
                    barracks_type,
                    x,
                    y,
                    &mut reserved_positions,
                    pgs,
                );
                self.resources_used += barracks_cost;
            }
        }

        // Expanding bases.
        if self.n_bases_expand > 0
            && self.nbarracks >= 1
            && (self.nbases - self.abandonedbases) <= self.n_bases_expand
            && self.freeresources > 0
            && !free_workers.is_empty()
        {
            if player_resources >= base_cost + self.resources_used {
                let unit = free_workers.remove(0);
                let enemy = 1 - player;
                let closest_free_resource = self.find_closest_by_predicate(
                    &unit,
                    |candidate| {
                        candidate.type_id == resource_type
                            && pgs
                                .get_units_around(candidate.x, candidate.y, 10)
                                .iter()
                                .all(|a| a.player != enemy && a.type_id != base_type)
                    },
                    pgs,
                );
                if let Some(resource) = closest_free_resource {
                    self.layer.java_build_if_not_already_building(
                        &unit,
                        base_type,
                        resource.x,
                        resource.y,
                        &mut reserved_positions,
                        pgs,
                    );
                }
                self.resources_used += base_cost;
            } else {
                self.resources_used += base_cost;
            }
        }

        // Expanding barracks.
        if self.n_barracks_expand > 0
            && self.nbarracks <= self.n_barracks_expand
            && self.n_unit_type != self.parameters.worker
            && !free_workers.is_empty()
        {
            if self.nbarracks > 0
                && !free_workers.is_empty()
                && !bases.is_empty()
                && player_resources >= barracks_cost + self.resources_used
            {
                let unit = free_workers.remove(0);
                let mut base = &bases[0];
                if bases.len() >= (self.nbarracks + 1) as usize {
                    base = &bases[self.nbarracks as usize];
                }
                let (x, y) = if player == 0 {
                    (base.x + 2, base.y + 2)
                } else {
                    (base.x, base.y)
                };
                self.layer.java_build_if_not_already_building(
                    &unit,
                    barracks_type,
                    x,
                    y,
                    &mut reserved_positions,
                    pgs,
                );
                self.resources_used += barracks_cost;
            }
        }

        if !choices.contains(&self.parameters.worker) {
            for unit in &free_workers {
                self.harvest_closest(unit, player, gs);
            }
        } else {
            let harvest_worker = if !free_workers.is_empty() {
                Some(free_workers.remove(0))
            } else {
                None
            };
            if let Some(worker) = &harvest_worker {
                self.harvest_closest(worker, player, gs);
            }
            for unit in &free_workers {
                self.melee_unit_behavior(unit, player, gs, check_attack_count);
            }
        }
    }
}

impl AI for ConfigurableScript {
    fn reset(&mut self) {
        // Java `ConfigurableScript.reset()` is intentionally empty.
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.get_action_internal(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.fresh_clone())
    }

    fn name(&self) -> &'static str {
        "BasicExpandedConfigurableScript"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![ParameterSpecification::new(
            "PathFinding",
            ParameterType::String,
            ParameterValue::String("AStarPathFinding".to_string()),
        )]
    }
}

/// `ai.configurablescript.ScriptsCreator`.
#[derive(Clone)]
pub struct ScriptsCreator {
    pub complete_set: Vec<ConfigurableScript>,
    pub mix_reduced_set: Vec<ConfigurableScript>,
    tam_mix_set: i32,
}

impl ScriptsCreator {
    pub fn new(utt: &UnitTypeTable, tam_mix_set: i32) -> Self {
        let parameters = ScriptParameters::new(utt);
        let unit_types = [
            parameters.worker,
            parameters.light,
            parameters.heavy,
            parameters.ranged,
            parameters.light_heavy,
            parameters.light_ranged,
            parameters.heavy_ranged,
            parameters.light_heavy_ranged,
        ];
        let mut creator = Self {
            complete_set: Vec::new(),
            mix_reduced_set: Vec::new(),
            tam_mix_set,
        };

        let reduced_rush_limit = tam_mix_set / 3;
        for defense_radius in [-1] {
            for n_units_harvest in [-1] {
                for reactive_radius in [2, 4] {
                    for formation_radius in [2, 4] {
                        for n_barracks_expand in [0, 1] {
                            for n_bases_expand in [0] {
                                for n_units_attack in [1, 5, 7] {
                                    for unit_type in unit_types {
                                        let script = ConfigurableScript::new(
                                            utt,
                                            parameters.rush_strategy,
                                            n_bases_expand,
                                            n_barracks_expand,
                                            n_units_attack,
                                            formation_radius,
                                            defense_radius,
                                            reactive_radius,
                                            n_units_harvest,
                                            unit_type,
                                        );
                                        creator.complete_set.push(script.clone());
                                        if (creator.mix_reduced_set.len() as i32)
                                            < reduced_rush_limit
                                        {
                                            creator.mix_reduced_set.push(script);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let reduced_defense_limit = (tam_mix_set / 3) * 2;
        for n_units_harvest in [-1] {
            for formation_radius in [-1] {
                for n_units_attack in [-1] {
                    for reactive_radius in [2, 4] {
                        for n_barracks_expand in [0, 1] {
                            for n_bases_expand in [0, 1] {
                                for defense_radius in [2, 4] {
                                    for unit_type in unit_types {
                                        let script = ConfigurableScript::new(
                                            utt,
                                            parameters.defense_strategy,
                                            n_bases_expand,
                                            n_barracks_expand,
                                            n_units_attack,
                                            formation_radius,
                                            defense_radius,
                                            reactive_radius,
                                            n_units_harvest,
                                            unit_type,
                                        );
                                        creator.complete_set.push(script.clone());
                                        if (creator.mix_reduced_set.len() as i32)
                                            < reduced_defense_limit
                                        {
                                            creator.mix_reduced_set.push(script);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        for defense_radius in [-1] {
            for reactive_radius in [4] {
                for formation_radius in [4] {
                    for n_barracks_expand in [0, 1] {
                        for n_bases_expand in [0] {
                            for n_units_attack in [1, 5] {
                                for n_units_harvest in [2, 3, 4, 5] {
                                    for unit_type in unit_types {
                                        let script = ConfigurableScript::new(
                                            utt,
                                            parameters.economy_rush_simple_strategy,
                                            n_bases_expand,
                                            n_barracks_expand,
                                            n_units_attack,
                                            formation_radius,
                                            defense_radius,
                                            reactive_radius,
                                            n_units_harvest,
                                            unit_type,
                                        );
                                        creator.complete_set.push(script.clone());
                                        if (creator.mix_reduced_set.len() as i32) < tam_mix_set {
                                            creator.mix_reduced_set.push(script);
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

    pub fn get_scripts_complete_set(&self) -> &[ConfigurableScript] {
        &self.complete_set
    }

    pub fn get_scripts_mix_reduced_set(&self) -> &[ConfigurableScript] {
        &self.mix_reduced_set
    }

    pub fn get_tam_mix_set(&self) -> i32 {
        self.tam_mix_set
    }
}
