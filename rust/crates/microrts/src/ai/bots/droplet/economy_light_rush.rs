//! `GNS.EconomyLightRush`.
//!
//! This is the Droplet-specific economy script. It extends the GNS abstraction
//! layer (random-direction fallbacks and the GNS building-position scan order)
//! and keeps several Java quirks:
//!
//! * `getAction` tests `height <= 16` twice, so `nWorkerBase` becomes 3 for any
//!   map that is at most 16 cells tall, regardless of width;
//! * all workers are processed, including workers that already have an action
//!   assignment;
//! * the base behavior can queue a second worker with a stale `getResources()`
//!   snapshot (the later consistency check may drop it);
//! * excess workers (above `nWorkerBase`) attack; workers carrying resources
//!   are harvested instead;
//! * `barracksBehavior` counts units using the barracks' own player id, which
//!   makes the counters (currently unused) meaningless.

use std::collections::{BTreeMap, HashSet};

use crate::action::PlayerAction;
use crate::ai::bots::droplet::abstraction::GnsAbstractionLayer;
use crate::ai::bots::droplet::fixes::DropletFixes;
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, AI};
use crate::error::{Error, Result};
use crate::pathfinding::AStarPathFinder;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};

pub struct EconomyLightRush {
    layer: GnsAbstractionLayer,
    utt: UnitTypeTable,
    worker_type: UnitTypeId,
    base_type: UnitTypeId,
    barracks_type: UnitTypeId,
    ranged_type: UnitTypeId,
    light_type: UnitTypeId,
    heavy_type: UnitTypeId,
    n_worker_base: i32,
    resources_used: i32,
    seed: i64,
    fixes: DropletFixes,
}

impl EconomyLightRush {
    pub fn new(utt: UnitTypeTable, seed: i64) -> Self {
        Self::with_fixes(utt, seed, DropletFixes::NONE)
    }

    pub fn with_fixes(utt: UnitTypeTable, seed: i64, fixes: DropletFixes) -> Self {
        let mut ai = Self {
            layer: GnsAbstractionLayer::from_boxed_with_fixes(
                Box::new(AStarPathFinder::default()),
                seed,
                fixes,
            ),
            utt: utt.clone(),
            worker_type: 0,
            base_type: 0,
            barracks_type: 0,
            ranged_type: 0,
            light_type: 0,
            heavy_type: 0,
            n_worker_base: 6,
            resources_used: 0,
            seed,
            fixes,
        };
        ai.reset_unit_types(&utt);
        ai
    }

    fn reset_unit_types(&mut self, utt: &UnitTypeTable) {
        self.worker_type = utt.index_of_name("Worker").unwrap_or(0);
        self.base_type = utt.index_of_name("Base").unwrap_or(0);
        self.barracks_type = utt.index_of_name("Barracks").unwrap_or(0);
        self.ranged_type = utt.index_of_name("Ranged").unwrap_or(0);
        self.light_type = utt.index_of_name("Light").unwrap_or(0);
        self.heavy_type = utt.index_of_name("Heavy").unwrap_or(0);
    }

    fn cost(&self, type_id: UnitTypeId) -> i32 {
        self.utt
            .get_unit_type(type_id)
            .map(|t| t.cost)
            .unwrap_or(i32::MAX)
    }

    fn count(&self, gs: &GameState, player: i32, type_id: UnitTypeId) -> usize {
        gs.pgs()
            .units
            .iter()
            .filter(|u| u.player == player && u.type_id == type_id)
            .count()
    }

    fn base_behavior(&mut self, unit: &Unit, player: i32, resources: i32, gs: &GameState) {
        let nworkers = self.count(gs, player, self.worker_type);
        // Java also counts bases into `nBases`, but never reads it.
        let limit = self.n_worker_base;
        let worker_cost = self.cost(self.worker_type);

        if (nworkers as i32) < limit && resources >= worker_cost + self.resources_used {
            self.layer.train(unit, self.worker_type);
            self.resources_used += worker_cost;
        }
        // Note the stale `resources` snapshot: if the first branch trained a
        // worker, the second still compares against the pre-training value.
        if resources > worker_cost + self.resources_used + 5 {
            self.layer.train(unit, self.worker_type);
            self.resources_used += worker_cost;
        }
    }

    fn barracks_behavior(&mut self, unit: &Unit, player: i32, resources: i32, gs: &GameState) {
        // Java's counters use `u.getPlayer()` (the barracks) instead of the
        // iterated unit's player; they are dead in this version anyway.
        let _n_light = gs
            .pgs()
            .units
            .iter()
            .filter(|u2| u2.type_id == self.light_type && unit.player == player)
            .count();
        let _n_ranged = gs
            .pgs()
            .units
            .iter()
            .filter(|u2| u2.type_id == self.ranged_type && unit.player == player)
            .count();
        let _n_heavy = gs
            .pgs()
            .units
            .iter()
            .filter(|u2| u2.type_id == self.heavy_type && unit.player == player)
            .count();

        if resources >= self.cost(self.light_type) + self.resources_used {
            self.layer.train(unit, self.light_type);
            self.resources_used += self.cost(self.light_type);
        }
    }

    fn melee_unit_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        let mut closest_enemy = None;
        let mut closest_distance = 0;
        for other in &gs.pgs().units {
            if other.player >= 0 && other.player != player {
                let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                if closest_enemy.is_none() || d < closest_distance {
                    closest_enemy = Some(other.clone());
                    closest_distance = d;
                }
            }
        }
        if let Some(enemy) = closest_enemy {
            self.layer.attack(unit, &enemy);
        }
    }

    fn workers_behavior(&mut self, workers: Vec<Unit>, player: i32, gs: &GameState) {
        if workers.is_empty() {
            return;
        }
        let nbases = self.count(gs, player, self.base_type);
        let nbarracks = self.count(gs, player, self.barracks_type);
        let mut free_workers = workers;
        let resources = gs.get_player(player).map(|p| p.resources).unwrap_or(0);
        let base_cost = self.cost(self.base_type);
        let barracks_cost = self.cost(self.barracks_type);
        let mut reserved_positions = Vec::new();

        if nbases == 0 && !free_workers.is_empty() && resources >= base_cost + self.resources_used {
            let unit = free_workers.remove(0);
            self.layer.build_if_not_already_building(
                &unit,
                self.base_type,
                unit.x,
                unit.y,
                &mut reserved_positions,
                gs.pgs(),
            );
            self.resources_used += base_cost;
        }

        if nbarracks == 0
            && !free_workers.is_empty()
            && resources >= barracks_cost + self.resources_used
        {
            let unit = free_workers.remove(0);
            self.layer.build_if_not_already_building(
                &unit,
                self.barracks_type,
                unit.x,
                unit.y,
                &mut reserved_positions,
                gs.pgs(),
            );
            self.resources_used += barracks_cost;
        }

        if nbarracks != 0 {
            let other_resources = self.other_resource_point(player, gs);
            if !other_resources.is_empty()
                && !free_workers.is_empty()
                && resources >= base_cost + self.resources_used
            {
                let unit = free_workers.remove(0);
                let resource = &other_resources[0];
                self.layer.build_if_not_already_building(
                    &unit,
                    self.base_type,
                    resource.x - 1,
                    resource.y - 1,
                    &mut reserved_positions,
                    gs.pgs(),
                );
                self.resources_used += base_cost;
            }
        }

        let mut has_resource = Vec::new();
        while free_workers.len() > self.n_worker_base as usize {
            let unit = free_workers.remove(0);
            if unit.resources > 0 {
                has_resource.push(unit);
                continue;
            }
            if let Some(enemy) = closest_enemy(gs, &unit, player) {
                self.layer.attack(&unit, &enemy);
            }
        }

        self.harvest_workers(&free_workers, player, gs);
        self.harvest_workers(&has_resource, player, gs);
    }

    fn other_resource_point(&self, player: i32, gs: &GameState) -> Vec<Unit> {
        let bases = self.get_my_bases(player, gs);
        let mut my_resources: HashSet<u64> = HashSet::new();
        for base in &bases {
            for unit in gs.pgs().get_units_around(base.x, base.y, 10) {
                if gs
                    .utt()
                    .get_unit_type(unit.type_id)
                    .is_some_and(|t| t.is_resource)
                {
                    my_resources.insert(unit.slot);
                }
            }
        }
        let mut other_resources = Vec::new();
        for unit in &gs.pgs().units {
            if gs
                .utt()
                .get_unit_type(unit.type_id)
                .is_some_and(|t| t.is_resource)
                && !my_resources.contains(&unit.slot)
            {
                other_resources.push(unit.clone());
            }
        }
        if let Some(first_base) = bases.first() {
            self.get_ordered_resources(other_resources, first_base)
        } else {
            // Java iterates a HashSet here; scan order is used as the stable
            // equivalent.
            other_resources
        }
    }

    fn get_ordered_resources(&self, resources: Vec<Unit>, base: &Unit) -> Vec<Unit> {
        let mut map: BTreeMap<i32, Vec<Unit>> = BTreeMap::new();
        for resource in resources {
            let distance = (resource.x - base.x).abs() + (resource.y - base.y).abs();
            map.entry(distance).or_default().push(resource);
        }
        map.into_values().flatten().collect()
    }

    fn get_my_bases(&self, player: i32, gs: &GameState) -> Vec<Unit> {
        gs.pgs()
            .units
            .iter()
            .filter(|u| u.player == player && u.type_id == self.base_type)
            .cloned()
            .collect()
    }

    fn harvest_workers(&mut self, workers: &[Unit], player: i32, gs: &GameState) {
        for unit in workers {
            let mut closest_resource: Option<Unit> = None;
            let mut closest_distance = 0;
            for other in &gs.pgs().units {
                if gs
                    .utt()
                    .get_unit_type(other.type_id)
                    .is_some_and(|t| t.is_resource)
                {
                    let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                    if closest_resource.is_none() || d < closest_distance {
                        closest_resource = Some(other.clone());
                        closest_distance = d;
                    }
                }
            }

            closest_distance = 0;
            let mut closest_base: Option<Unit> = None;
            for other in &gs.pgs().units {
                if other.player == player
                    && gs
                        .utt()
                        .get_unit_type(other.type_id)
                        .is_some_and(|t| t.is_stockpile)
                {
                    let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                    if closest_base.is_none() || d < closest_distance {
                        closest_base = Some(other.clone());
                        closest_distance = d;
                    }
                }
            }

            if let (Some(resource), Some(base)) = (closest_resource, closest_base) {
                let unchanged = matches!(
                    self.layer.get_abstract_action(unit.slot),
                    Some(crate::ai::bots::droplet::abstraction::GnsAbstractAction::Harvest {
                        target,
                        base: existing_base,
                        ..
                    }) if target.slot == resource.slot && existing_base.slot == base.slot
                );
                if !unchanged {
                    self.layer.harvest(unit, &resource, &base);
                }
            }
        }
    }
}

fn closest_enemy(gs: &GameState, unit: &Unit, player: i32) -> Option<Unit> {
    let mut closest = None;
    let mut closest_distance = 0;
    for other in &gs.pgs().units {
        if other.player >= 0 && other.player != player {
            let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            if closest.is_none() || d < closest_distance {
                closest = Some(other.clone());
                closest_distance = d;
            }
        }
    }
    closest
}

impl AI for EconomyLightRush {
    fn reset(&mut self) {
        // Java only clears the action map; `nWorkerBase` and the random source
        // keep their current state.
        self.layer.reset();
    }

    fn reset_with_utt(&mut self, _utt: &UnitTypeTable) {
        // GNS.EconomyLightRush does not override AI.reset(UnitTypeTable), so the
        // unit-type pointers are not refreshed.
        self.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let p = gs
            .get_player(player)
            .cloned()
            .ok_or_else(|| Error::Invalid(format!("unknown player {player}")))?;
        self.resources_used = gs.get_resource_usage().get_resources_used(player as usize);
        // Java tests `height <= 16` twice. The fixed variant checks both axes,
        // which is what the repeated condition was clearly meant to do.
        let small_map = if self.fixes.economy_worker_limit {
            gs.pgs().width() <= 16 && gs.pgs().height() <= 16
        } else {
            gs.pgs().height() <= 16
        };
        if small_map {
            self.n_worker_base = 3;
        }

        for unit in &gs.pgs().units {
            if unit.type_id == self.base_type
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.base_behavior(unit, player, p.resources, gs);
            }
        }
        for unit in &gs.pgs().units {
            if unit.type_id == self.barracks_type
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.barracks_behavior(unit, player, p.resources, gs);
            }
        }

        let workers: Vec<Unit> = gs
            .pgs()
            .units
            .iter()
            .filter(|u| {
                u.player == player
                    && u.type_id == self.worker_type
                    && gs
                        .utt()
                        .get_unit_type(u.type_id)
                        .is_some_and(|t| t.can_harvest)
            })
            .cloned()
            .collect();
        self.workers_behavior(workers, player, gs);

        for unit in &gs.pgs().units {
            if unit.player == player
                && gs.get_action_assignment(unit).is_none()
                && gs
                    .utt()
                    .get_unit_type(unit.type_id)
                    .is_some_and(|t| t.can_attack && !t.can_harvest)
            {
                self.melee_unit_behavior(unit, player, gs);
            }
        }

        Ok(self.layer.translate_actions(player, gs))
    }

    fn clone_box(&self) -> Box<dyn AI> {
        // Java's clone creates a fresh layer (and its random source). The seed
        // is retained so the Rust port stays reproducible across clones.
        Box::new(EconomyLightRush::with_fixes(
            self.utt.clone(),
            self.seed,
            self.fixes,
        ))
    }

    fn name(&self) -> &'static str {
        "EconomyLightRush"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![ParameterSpecification::new(
            "PathFinding",
            ParameterType::String,
            ParameterValue::String("AStar".to_string()),
        )]
    }
}
