//! `ai.configurablescript.BehaviorRush`, `BehaviorDefense` and
//! `BehaviorEconomyRushSimple`.
//!
//! The three Java classes are deliberately kept as three entry points even
//! though their worker logic is equivalent. The common worker block below is
//! the exact union of the three source copies; differences live in the base,
//! barracks and melee functions.
//!
//! `BehaviorDefense` uses `DEFENSERADIOUS` for its base-distance ratio in Java.
//! [`DefenseMeleeRatio`] preserves the older Tiamat/MixedBot port behavior
//! without changing Izanagi's Java-faithful one.

use crate::pgs::PhysicalGameState;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};

use super::script::{
    BasicExpandedConfigurableScript, DefenseMeleeRatio, NBARRACKSEXPAND, NBASESEXPAND,
    NUNITSATTACK, NUNITSHARVEST, UNITTYPE,
};

fn player_resources(gs: &GameState, player: i32) -> i32 {
    gs.get_player(player)
        .map(|player| player.resources)
        .unwrap_or(0)
}

fn type_cost(utt: &UnitTypeTable, type_id: UnitTypeId) -> i32 {
    utt.get_unit_type(type_id)
        .map(|unit_type| unit_type.cost)
        .unwrap_or(0)
}

fn can_attack(utt: &UnitTypeTable, unit: &Unit) -> bool {
    utt.get_unit_type(unit.type_id)
        .is_some_and(|unit_type| unit_type.can_attack)
}

fn can_harvest(utt: &UnitTypeTable, unit: &Unit) -> bool {
    utt.get_unit_type(unit.type_id)
        .is_some_and(|unit_type| unit_type.can_harvest)
}

fn is_resource(utt: &UnitTypeTable, unit: &Unit) -> bool {
    utt.get_unit_type(unit.type_id)
        .is_some_and(|unit_type| unit_type.is_resource)
}

fn is_stockpile(utt: &UnitTypeTable, unit: &Unit) -> bool {
    utt.get_unit_type(unit.type_id)
        .is_some_and(|unit_type| unit_type.is_stockpile)
}

/// Java integer division, but a zero divisor yields zero rather than throwing.
/// Generated scripts always use 2 or 4 for these radii.
fn java_div(numerator: i32, denominator: i32) -> i32 {
    if denominator == 0 {
        0
    } else {
        numerator / denominator
    }
}

pub(super) fn behavior_rush(
    script: &mut BasicExpandedConfigurableScript,
    gs: &GameState,
    player: i32,
) {
    let pgs = gs.pgs();
    let units: Vec<Unit> = pgs.units.clone();

    for unit in &units {
        if script.is_base(unit) && unit.player == player && gs.get_action_assignment(unit).is_none()
        {
            base_rush(script, unit, gs, player);
        }
    }

    for unit in &units {
        if can_attack(&script.utt, unit)
            && !can_harvest(&script.utt, unit)
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            melee_behavior(script, unit, gs, player, true);
        }
    }

    let workers: Vec<Unit> = units
        .iter()
        .filter(|unit| can_harvest(&script.utt, unit) && unit.player == player)
        .cloned()
        .collect();
    workers_behavior(script, &workers, pgs, gs, player);

    for unit in &units {
        if script.is_barracks(unit)
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            barracks_rush_or_defense(script, unit, gs, player);
        }
    }
}

pub(super) fn behavior_defense(
    script: &mut BasicExpandedConfigurableScript,
    gs: &GameState,
    player: i32,
) {
    let pgs = gs.pgs();
    let units: Vec<Unit> = pgs.units.clone();

    for unit in &units {
        if script.is_base(unit) && unit.player == player && gs.get_action_assignment(unit).is_none()
        {
            base_defense(script, unit, gs, player);
        }
    }

    for unit in &units {
        if script.is_barracks(unit)
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            barracks_rush_or_defense(script, unit, gs, player);
        }
    }

    for unit in &units {
        if can_attack(&script.utt, unit)
            && !can_harvest(&script.utt, unit)
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            melee_behavior(script, unit, gs, player, false);
        }
    }

    let workers: Vec<Unit> = units
        .iter()
        .filter(|unit| can_harvest(&script.utt, unit) && unit.player == player)
        .cloned()
        .collect();
    workers_behavior(script, &workers, pgs, gs, player);
}

pub(super) fn behavior_economy_rush_simple(
    script: &mut BasicExpandedConfigurableScript,
    gs: &GameState,
    player: i32,
) {
    let pgs = gs.pgs();
    let units: Vec<Unit> = pgs.units.clone();

    for unit in &units {
        if script.is_base(unit) && unit.player == player && gs.get_action_assignment(unit).is_none()
        {
            base_economy(script, unit, gs, player);
        }
    }

    for unit in &units {
        if script.is_barracks(unit)
            && unit.player == player
            && gs.get_action_assignment(unit).is_none()
        {
            barracks_economy(script, unit, gs, player);
        }
    }

    let workers: Vec<Unit> = units
        .iter()
        .filter(|unit| {
            can_harvest(&script.utt, unit)
                && unit.player == player
                && unit.type_id == script.params.worker
        })
        .cloned()
        .collect();
    workers_behavior(script, &workers, pgs, gs, player);

    for unit in &units {
        if can_attack(&script.utt, unit)
            && !can_harvest(&script.utt, unit)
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
    let worker = script.params.worker;
    let cost = type_cost(&script.utt, worker);
    let resources = player_resources(gs, player);
    let has_worker_type = unit_types.contains(&worker);
    let should_train = (has_worker_type && resources >= cost + script.resources_used)
        || (!has_worker_type && resources >= cost + script.resources_used && script.nworkers < 1);
    if should_train {
        script.layer.train(unit, worker);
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
    let worker = script.params.worker;
    let cost = type_cost(&script.utt, worker);
    let resources = player_resources(gs, player);
    if unit_types.contains(&worker) && resources >= cost {
        // Java defense does not add the cost to resourcesUsed here.
        script.layer.train(unit, worker);
    } else if !unit_types.contains(&worker) && resources >= cost && script.nworkers < 1 {
        script.layer.train(unit, worker);
    }
}

fn base_economy(
    script: &mut BasicExpandedConfigurableScript,
    unit: &Unit,
    gs: &GameState,
    player: i32,
) {
    let limit = script.choices[NUNITSHARVEST];
    let cost = type_cost(&script.utt, script.params.worker);
    if script.nworkers < limit && player_resources(gs, player) >= cost {
        script.layer.train(unit, script.params.worker);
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
        if selected.is_none() {
            return;
        }
        selected.unwrap()
    } else {
        let selected = script.choices[UNITTYPE];
        if selected < 0 || selected as usize >= script.utt.unit_types.len() {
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
        script.layer.train(unit, selected);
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
    let light = script.params.light;
    let ranged = script.params.ranged;
    let heavy = script.params.heavy;

    if script.nlight == 0 && resources >= type_cost(&script.utt, light) {
        if unit_types.contains(&light) {
            script.layer.train(unit, light);
            return;
        }
    } else if script.nranged == 0 && resources >= type_cost(&script.utt, ranged) {
        if unit_types.contains(&ranged) {
            script.layer.train(unit, ranged);
            return;
        }
    } else if script.nheavy == 0 && resources >= type_cost(&script.utt, heavy) {
        if unit_types.contains(&heavy) {
            script.layer.train(unit, heavy);
            return;
        }
    }

    if unit_types.contains(&light) || unit_types.contains(&ranged) || unit_types.contains(&heavy) {
        let selected = script.select_less_present();
        if selected.is_none() {
            return;
        }
        let selected = selected.unwrap();
        let Some(unit_type) = script.utt.get_unit_type(selected) else {
            return;
        };
        let cost = unit_type.cost;
        if resources >= cost {
            script.layer.train(unit, selected);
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
    let ratio_attack = if !respect_attack_limit
        && script.defense_melee_ratio == DefenseMeleeRatio::JavaDefenseRadius
    {
        script.choices[super::script::DEFENSERADIOUS]
    } else {
        script.choices[super::script::FORMATIONRADIUS]
    };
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
        } else if other.player == player && other.type_id == script.base_type() {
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
            script.layer.move_to(unit, friend.x, friend.y);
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

    let base_type = script.base_type();
    let barracks_type = script.barracks_type();
    let resource_type = script.params.resource;
    let enemy = 1 - player;

    let mut free_workers: Vec<Unit> = workers.to_vec();
    let bases: Vec<Unit> = pgs
        .units
        .iter()
        .filter(|unit| unit.type_id == base_type && unit.player == player)
        .cloned()
        .collect();
    let mut reserved_positions: Vec<usize> = Vec::new();

    if script.nbases == 0 && !free_workers.is_empty() {
        if player_resources(gs, player) >= type_cost(&script.utt, base_type) + script.resources_used
        {
            let unit = free_workers.remove(0);
            let closest_free_resource = script.find_closest(&unit, pgs, |candidate| {
                candidate.type_id == resource_type
                    && pgs
                        .get_units_around(candidate.x, candidate.y, 10)
                        .iter()
                        .all(|near| near.player != enemy && near.type_id != base_type)
            });
            if let Some(resource) = closest_free_resource {
                script.layer.java_build_if_not_already_building(
                    &unit,
                    base_type,
                    resource.x,
                    resource.y,
                    &mut reserved_positions,
                    pgs,
                );
            }
            script.resources_used += type_cost(&script.utt, base_type);
        } else {
            script.resources_used += type_cost(&script.utt, base_type);
        }
    }

    if script.nbarracks == 0 && !free_workers.is_empty() && !bases.is_empty() {
        if player_resources(gs, player)
            >= type_cost(&script.utt, barracks_type) + script.resources_used
        {
            let unit = free_workers.remove(0);
            let base = bases[0].clone();
            let (mut x, mut y) = (base.x, base.y);
            if player == 0 {
                x += 2;
                y += 2;
            }
            script.layer.java_build_if_not_already_building(
                &unit,
                barracks_type,
                x,
                y,
                &mut reserved_positions,
                pgs,
            );
            script.resources_used += type_cost(&script.utt, barracks_type);
        }
    }

    // Expanding bases.
    if script.choices[NBASESEXPAND] > 0
        && script.nbarracks >= 1
        && (script.nbases - script.abandonedbases) <= script.choices[NBASESEXPAND]
        && script.freeresources > 0
        && !free_workers.is_empty()
    {
        if player_resources(gs, player) >= type_cost(&script.utt, base_type) + script.resources_used
        {
            let unit = free_workers.remove(0);
            let closest_free_resource = script.find_closest(&unit, pgs, |candidate| {
                candidate.type_id == resource_type
                    && pgs
                        .get_units_around(candidate.x, candidate.y, 10)
                        .iter()
                        .all(|near| near.player != enemy && near.type_id != base_type)
            });
            if let Some(resource) = closest_free_resource {
                script.layer.java_build_if_not_already_building(
                    &unit,
                    base_type,
                    resource.x,
                    resource.y,
                    &mut reserved_positions,
                    pgs,
                );
            }
            script.resources_used += type_cost(&script.utt, base_type);
        } else {
            script.resources_used += type_cost(&script.utt, base_type);
        }
    }

    // Expanding barracks.
    if script.choices[NBARRACKSEXPAND] > 0
        && script.nbarracks <= script.choices[NBARRACKSEXPAND]
        && script.choices[UNITTYPE] != script.params.worker as i32
        && !free_workers.is_empty()
    {
        if script.nbarracks > 0 && !free_workers.is_empty() && !bases.is_empty() {
            if player_resources(gs, player)
                >= type_cost(&script.utt, barracks_type) + script.resources_used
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
                script.layer.java_build_if_not_already_building(
                    &unit,
                    barracks_type,
                    x,
                    y,
                    &mut reserved_positions,
                    pgs,
                );
                script.resources_used += type_cost(&script.utt, barracks_type);
            }
        }
    }

    if !script.contains_worker() {
        for unit in &free_workers {
            let closest_resource =
                script.find_closest(unit, pgs, |candidate| is_resource(&script.utt, candidate));
            let closest_base = script.find_closest(unit, pgs, |candidate| {
                is_stockpile(&script.utt, candidate) && candidate.player == player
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
                is_resource(&script.utt, candidate)
            });
            let closest_base = script.find_closest(harvest_worker, pgs, |candidate| {
                is_stockpile(&script.utt, candidate) && candidate.player == player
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
