//! `ai.configurablescript.BehaviorRush`, `BehaviorDefense` and
//! `BehaviorEconomyRushSimple`.
//!
//! The three Java classes are deliberately kept as three entry points even
//! though their worker logic is equivalent.  The common worker block below is
//! the exact union of the three source copies; differences live in the base,
//! barracks and melee functions.

use crate::pgs::PhysicalGameState;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId};

use super::script::{
    BasicExpandedConfigurableScript, NBARRACKSEXPAND, NBASESEXPAND, NUNITSATTACK, NUNITSHARVEST,
    UNITTYPE,
};

fn player_resources(gs: &GameState, player: i32) -> i32 {
    gs.get_player(player)
        .map(|player| player.resources)
        .unwrap_or(0)
}

fn type_cost(script: &BasicExpandedConfigurableScript, type_id: UnitTypeId) -> i32 {
    script
        .utt
        .get_unit_type(type_id)
        .map(|unit_type| unit_type.cost)
        .unwrap_or(0)
}

fn can_attack(script: &BasicExpandedConfigurableScript, unit: &Unit) -> bool {
    script
        .utt
        .get_unit_type(unit.type_id)
        .is_some_and(|unit_type| unit_type.can_attack)
}

fn can_harvest(script: &BasicExpandedConfigurableScript, unit: &Unit) -> bool {
    script
        .utt
        .get_unit_type(unit.type_id)
        .is_some_and(|unit_type| unit_type.can_harvest)
}

fn is_resource(script: &BasicExpandedConfigurableScript, unit: &Unit) -> bool {
    script
        .utt
        .get_unit_type(unit.type_id)
        .is_some_and(|unit_type| unit_type.is_resource)
}

fn is_stockpile(script: &BasicExpandedConfigurableScript, unit: &Unit) -> bool {
    script
        .utt
        .get_unit_type(unit.type_id)
        .is_some_and(|unit_type| unit_type.is_stockpile)
}

/// Java integer division, but a zero divisor yields zero rather than throwing.
/// Generated Tiamat scripts always use 2 or 4 for these radii.
fn java_div(numerator: i32, denominator: i32) -> i32 {
    if denominator == 0 {
        0
    } else {
        numerator / denominator
    }
}

pub(super) fn behavior_rush(
    script: &mut BasicExpandedConfigurableScript,
    pgs: &PhysicalGameState,
    gs: &GameState,
    player: i32,
) {
    let units: Vec<Unit> = pgs.units.clone();

    for unit in &units {
        if unit.type_id == script.base_type
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            base_rush(script, unit, gs, player);
        }
    }

    for unit in &units {
        if can_attack(script, unit)
            && !can_harvest(script, unit)
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            melee_behavior(script, unit, gs, player, true);
        }
    }

    let workers: Vec<Unit> = units
        .iter()
        .filter(|unit| can_harvest(script, unit) && unit.player == player)
        .cloned()
        .collect();
    workers_behavior(script, &workers, pgs, gs, player);

    for unit in &units {
        if unit.type_id == script.barracks_type
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            barracks_rush_or_defense(script, unit, gs, player);
        }
    }
}

pub(super) fn behavior_defense(
    script: &mut BasicExpandedConfigurableScript,
    pgs: &PhysicalGameState,
    gs: &GameState,
    player: i32,
) {
    let units: Vec<Unit> = pgs.units.clone();

    for unit in &units {
        if unit.type_id == script.base_type
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            base_defense(script, unit, gs, player);
        }
    }

    for unit in &units {
        if unit.type_id == script.barracks_type
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            barracks_rush_or_defense(script, unit, gs, player);
        }
    }

    for unit in &units {
        if can_attack(script, unit)
            && !can_harvest(script, unit)
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            melee_behavior(script, unit, gs, player, false);
        }
    }

    let workers: Vec<Unit> = units
        .iter()
        .filter(|unit| can_harvest(script, unit) && unit.player == player)
        .cloned()
        .collect();
    workers_behavior(script, &workers, pgs, gs, player);
}

pub(super) fn behavior_economy_rush_simple(
    script: &mut BasicExpandedConfigurableScript,
    pgs: &PhysicalGameState,
    gs: &GameState,
    player: i32,
) {
    let units: Vec<Unit> = pgs.units.clone();

    for unit in &units {
        if unit.type_id == script.base_type
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            base_economy(script, unit, gs, player);
        }
    }

    for unit in &units {
        if unit.type_id == script.barracks_type
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            barracks_economy(script, unit, gs, player);
        }
    }

    let workers: Vec<Unit> = units
        .iter()
        .filter(|unit| {
            can_harvest(script, unit) && unit.player == player && unit.type_id == script.worker_type
        })
        .cloned()
        .collect();
    workers_behavior(script, &workers, pgs, gs, player);

    for unit in &units {
        if can_attack(script, unit)
            && !can_harvest(script, unit)
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            melee_behavior(script, unit, gs, player, true);
        }
    }
}

fn base_rush(
    script: &mut BasicExpandedConfigurableScript,
    unit: &Unit,
    gs: &GameState,
    player: i32,
) {
    let unit_types = script.unit_type_list();
    let worker = script.worker_type as i32;
    let cost = type_cost(script, script.worker_type);
    let resources = player_resources(gs, player);
    let has_worker_type = unit_types.contains(&worker);
    let should_train = (has_worker_type && resources >= cost + script.resources_used)
        || (!has_worker_type && resources >= cost + script.resources_used && script.nworkers < 1);
    if should_train {
        script.abstraction.train(unit, script.worker_type);
        script.resources_used += cost;
    }
}

fn base_defense(
    script: &mut BasicExpandedConfigurableScript,
    unit: &Unit,
    gs: &GameState,
    player: i32,
) {
    let unit_types = script.unit_type_list();
    let worker = script.worker_type as i32;
    let cost = type_cost(script, script.worker_type);
    let resources = player_resources(gs, player);
    if unit_types.contains(&worker) && resources >= cost {
        // Java defense does not add the cost to resourcesUsed here.
        script.abstraction.train(unit, script.worker_type);
    } else if !unit_types.contains(&worker) && resources >= cost && script.nworkers < 1 {
        script.abstraction.train(unit, script.worker_type);
    }
}

fn base_economy(
    script: &mut BasicExpandedConfigurableScript,
    unit: &Unit,
    gs: &GameState,
    player: i32,
) {
    let limit = script.choices[NUNITSHARVEST];
    let cost = type_cost(script, script.worker_type);
    if script.nworkers < limit && player_resources(gs, player) >= cost {
        script.abstraction.train(unit, script.worker_type);
    }
}

fn barracks_rush_or_defense(
    script: &mut BasicExpandedConfigurableScript,
    unit: &Unit,
    gs: &GameState,
    player: i32,
) {
    let unit_types = script.unit_type_list();
    let selected = if unit_types.len() > 1 {
        let selected = script.select_less_present();
        if selected < 0 {
            return;
        }
        selected as UnitTypeId
    } else {
        let selected = script.choices[UNITTYPE];
        if selected < 0 {
            return;
        }
        selected as UnitTypeId
    };
    let Some(unit_type) = script.utt.get_unit_type(selected) else {
        return;
    };
    let can_harvest = unit_type.can_harvest;
    let cost = unit_type.cost;
    if !can_harvest && player_resources(gs, player) >= cost + script.resources_used {
        script.abstraction.train(unit, selected);
        script.resources_used += cost;
    }
}

// The Java source uses an if/else-if chain whose outer conditions decide
// whether the fallback is reachable.  Collapsing these tests would change
// behavior when the unit-type list does not contain the requested type.
#[allow(clippy::collapsible_if)]
fn barracks_economy(
    script: &mut BasicExpandedConfigurableScript,
    unit: &Unit,
    gs: &GameState,
    player: i32,
) {
    let unit_types = script.unit_type_list();
    let resources = player_resources(gs, player);
    let light = script.light_type;
    let ranged = script.ranged_type;
    let heavy = script.heavy_type;

    if script.nlight == 0 && resources >= type_cost(script, light) {
        if unit_types.contains(&(light as i32)) {
            script.abstraction.train(unit, light);
            return;
        }
    } else if script.nranged == 0 && resources >= type_cost(script, ranged) {
        if unit_types.contains(&(ranged as i32)) {
            script.abstraction.train(unit, ranged);
            return;
        }
    } else if script.nheavy == 0 && resources >= type_cost(script, heavy) {
        if unit_types.contains(&(heavy as i32)) {
            script.abstraction.train(unit, heavy);
            return;
        }
    }

    if unit_types.contains(&(light as i32))
        || unit_types.contains(&(ranged as i32))
        || unit_types.contains(&(heavy as i32))
    {
        let selected = script.select_less_present();
        if selected < 0 {
            return;
        }
        let selected = selected as UnitTypeId;
        let Some(unit_type) = script.utt.get_unit_type(selected) else {
            return;
        };
        let cost = unit_type.cost;
        if resources >= cost {
            script.abstraction.train(unit, selected);
        }
    }
}

fn melee_behavior(
    script: &mut BasicExpandedConfigurableScript,
    unit: &Unit,
    gs: &GameState,
    player: i32,
    respect_attack_limit: bool,
) {
    let pgs = gs.pgs();
    let ratio_attack = script.choices[super::script::FORMATIONRADIUS];
    let ratio_reactive = script.choices[super::script::REACTIVERADIUS];

    let mut closest_enemy: Option<Unit> = None;
    let mut closest_distance = 0i32;
    let mut farthest_friend: Option<Unit> = None;
    let mut farthest_distance = 0i32;
    let mut mybase = 0i32;

    for other in &pgs.units {
        if other.player >= 0 && other.player != player {
            let distance = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            if closest_enemy.is_none() || distance < closest_distance {
                closest_enemy = Some(other.clone());
                closest_distance = distance;
            }
        } else if other.player == player && other.type_id == script.base_type {
            mybase = (other.x - unit.x).abs() + (other.y - unit.y).abs();
        }
    }

    for other in &pgs.units {
        if other.player >= 0 && other.player == player {
            let distance = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            if (farthest_friend.is_none() || distance > farthest_distance)
                && script.validation_move(unit, Some(other), gs)
            {
                farthest_friend = Some(other.clone());
                farthest_distance = distance;
            }
        }
    }

    let attack_phase =
        !respect_attack_limit || script.nmelees + script.nworkers < script.choices[NUNITSATTACK];

    if attack_phase {
        if script.validation_move(unit, closest_enemy.as_ref(), gs) {
            let enemy_close = closest_enemy.is_some()
                && (closest_distance < java_div(pgs.height(), ratio_reactive)
                    || mybase < java_div(pgs.height(), ratio_attack));
            if enemy_close {
                script.attack_or_null(unit, closest_enemy.as_ref());
            } else {
                script.attack_or_null(unit, None);
            }
        } else if let Some(friend) = &farthest_friend {
            script.abstraction.move_to(unit, friend.x, friend.y);
        } else {
            script.attack_or_null(unit, None);
        }
    } else if closest_enemy.is_some() {
        script.attack_or_null(unit, closest_enemy.as_ref());
    }
}

// Kept structurally close to the three Java copies, which nest the
// free-worker/base checks outside the resource checks.  The conditions are
// semantically equivalent but the nesting documents where each check lives.
#[allow(clippy::collapsible_if)]
fn workers_behavior(
    script: &mut BasicExpandedConfigurableScript,
    workers: &[Unit],
    pgs: &PhysicalGameState,
    gs: &GameState,
    player: i32,
) {
    if workers.is_empty() {
        return;
    }

    let mut free_workers: Vec<Unit> = workers.to_vec();
    let bases: Vec<Unit> = pgs
        .units
        .iter()
        .filter(|unit| unit.type_id == script.base_type && unit.player == player)
        .cloned()
        .collect();
    let mut reserved_positions: Vec<usize> = Vec::new();

    if script.nbases == 0 && !free_workers.is_empty() {
        if player_resources(gs, player)
            >= type_cost(script, script.base_type) + script.resources_used
        {
            let unit = free_workers.remove(0);
            let closest_free_resource = script.find_closest(&unit, pgs, |candidate| {
                candidate.type_id == script.resource_type
                    && pgs
                        .get_units_around(candidate.x, candidate.y, 10)
                        .iter()
                        .all(|near| near.player != (1 - player) && near.type_id != script.base_type)
            });
            if let Some(resource) = closest_free_resource {
                script.abstraction.java_build_if_not_already_building(
                    &unit,
                    script.base_type,
                    resource.x,
                    resource.y,
                    &mut reserved_positions,
                    pgs,
                );
            }
            script.resources_used += type_cost(script, script.base_type);
        } else {
            script.resources_used += type_cost(script, script.base_type);
        }
    }

    if script.nbarracks == 0 && !free_workers.is_empty() && !bases.is_empty() {
        if player_resources(gs, player)
            >= type_cost(script, script.barracks_type) + script.resources_used
        {
            let unit = free_workers.remove(0);
            let base = bases[0].clone();
            let (mut x, mut y) = (base.x, base.y);
            if player == 0 {
                x += 2;
                y += 2;
            }
            script.abstraction.java_build_if_not_already_building(
                &unit,
                script.barracks_type,
                x,
                y,
                &mut reserved_positions,
                pgs,
            );
            script.resources_used += type_cost(script, script.barracks_type);
        }
    }

    // Expanding bases.
    if script.choices[NBASESEXPAND] > 0
        && script.nbarracks >= 1
        && (script.nbases - script.abandonedbases) <= script.choices[NBASESEXPAND]
        && script.freeresources > 0
        && !free_workers.is_empty()
    {
        if player_resources(gs, player)
            >= type_cost(script, script.base_type) + script.resources_used
        {
            let unit = free_workers.remove(0);
            let closest_free_resource = script.find_closest(&unit, pgs, |candidate| {
                candidate.type_id == script.resource_type
                    && pgs
                        .get_units_around(candidate.x, candidate.y, 10)
                        .iter()
                        .all(|near| near.player != (1 - player) && near.type_id != script.base_type)
            });
            if let Some(resource) = closest_free_resource {
                script.abstraction.java_build_if_not_already_building(
                    &unit,
                    script.base_type,
                    resource.x,
                    resource.y,
                    &mut reserved_positions,
                    pgs,
                );
            }
            script.resources_used += type_cost(script, script.base_type);
        } else {
            script.resources_used += type_cost(script, script.base_type);
        }
    }

    // Expanding barracks.
    if script.choices[NBARRACKSEXPAND] > 0
        && script.nbarracks <= script.choices[NBARRACKSEXPAND]
        && script.choices[UNITTYPE] != script.worker_type as i32
        && !free_workers.is_empty()
    {
        if script.nbarracks > 0 && !free_workers.is_empty() && !bases.is_empty() {
            if player_resources(gs, player)
                >= type_cost(script, script.barracks_type) + script.resources_used
            {
                let unit = free_workers.remove(0);
                let mut base = bases[0].clone();
                if bases.len() > script.nbarracks as usize {
                    base = bases[script.nbarracks as usize].clone();
                }
                let (mut x, mut y) = (base.x, base.y);
                if player == 0 {
                    x += 2;
                    y += 2;
                }
                script.abstraction.java_build_if_not_already_building(
                    &unit,
                    script.barracks_type,
                    x,
                    y,
                    &mut reserved_positions,
                    pgs,
                );
                script.resources_used += type_cost(script, script.barracks_type);
            }
        }
    }

    let unit_types = script.unit_type_list();
    if !unit_types.contains(&(script.worker_type as i32)) {
        for unit in &free_workers {
            let closest_resource =
                script.find_closest(unit, pgs, |candidate| is_resource(script, candidate));
            let closest_base = script.find_closest(unit, pgs, |candidate| {
                is_stockpile(script, candidate) && candidate.player == player
            });
            if let (Some(resource), Some(base)) = (closest_resource, closest_base) {
                script.harvest_if_changed(unit, &resource, &base);
            }
        }
    } else {
        let harvest_worker = if free_workers.is_empty() {
            None
        } else {
            Some(free_workers.remove(0))
        };
        if let Some(harvest_worker) = &harvest_worker {
            let closest_resource = script.find_closest(harvest_worker, pgs, |candidate| {
                is_resource(script, candidate)
            });
            let closest_base = script.find_closest(harvest_worker, pgs, |candidate| {
                is_stockpile(script, candidate) && candidate.player == player
            });
            if let (Some(resource), Some(base)) = (closest_resource, closest_base) {
                script.harvest_if_changed(harvest_worker, &resource, &base);
            }
        }

        for unit in &free_workers {
            // Java reuses the melee behavior for leftover workers, including
            // its nUnitsAttack check.
            melee_behavior(script, unit, gs, player, true);
        }
    }
}
