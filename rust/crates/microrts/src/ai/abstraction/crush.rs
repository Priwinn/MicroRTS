//! `ai.abstraction.cRush`: `CRanged_Tactic`, `RangedAttack`, `CRush_V1` and
//! `CRush_V2`.
//!
//! These are verbatim ports, including the shared-distance bookkeeping bugs in
//! the Java target selection loops, the sticky `buildingRacks` flag, and the
//! null-target fallbacks of `CRanged_Tactic`.

use crate::action::{PlayerAction, ResourceUsage, UnitAction};
use crate::ai::abstraction::{AbstractAction, AbstractionLayerAI, SharedPathFinder, UnitMemory};
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, AI};
use crate::error::Result;
use crate::pathfinding::AStarPathFinder;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};

/// Java `CRanged_Tactic` action.
///
/// Java stores `Unit` references for the target, home, and enemy base. They
/// are kept as `UnitMemory` so a dead building keeps its last coordinates, as
/// the Java object does. `home` and `enemyBase` start null and are assigned on
/// the first `execute` (to the acting unit and the target respectively), which
/// mutates the action in place exactly like the Java fields.
///
/// Java quirks kept here: the enemy scans use `player != p.getID()`, so neutral
/// (player -1) bases count as enemy bases; `farthestRangedAlly` is unused and
/// not ported; and Java's `equals` tests `instanceof Attack` but then casts to
/// `CRanged_Tactic`, so comparing against a plain `Attack` throws
/// `ClassCastException` (the Rust action map does not use `equals`).
#[derive(Clone)]
pub struct CRangedTacticAction {
    pub unit: u64,
    pub target: UnitMemory,
    pub home: Option<UnitMemory>,
    pub enemy_base: Option<UnitMemory>,
    pub player: i32,
    pub pf: SharedPathFinder,
    /// `true` for `CRush_V2Fixed`: neutral (`player == -1`) units are not
    /// counted as enemies.
    pub fixed: bool,
}

struct RushTypes {
    worker: UnitTypeId,
    ranged: UnitTypeId,
    heavy: UnitTypeId,
    base: UnitTypeId,
    // Java resolves `barracksType` in the constructor but never uses it.
    #[allow(dead_code)]
    barracks: UnitTypeId,
    light: UnitTypeId,
}

fn rush_types(gs: &GameState) -> Option<RushTypes> {
    Some(RushTypes {
        worker: gs.utt().index_of_name("Worker")?,
        ranged: gs.utt().index_of_name("Ranged")?,
        heavy: gs.utt().index_of_name("Heavy")?,
        base: gs.utt().index_of_name("Base")?,
        barracks: gs.utt().index_of_name("Barracks")?,
        light: gs.utt().index_of_name("Light")?,
    })
}

fn distance(a: &Unit, b: &Unit) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    ((dx * dx + dy * dy) as f64).sqrt()
}

fn distance_without_units(xa: i32, ya: i32, xb: i32, yb: i32) -> f64 {
    let dx = xb - xa;
    let dy = yb - ya;
    ((dx * dx + dy * dy) as f64).sqrt()
}

fn path_to_range(
    pf: &SharedPathFinder,
    unit: &Unit,
    x: i32,
    y: i32,
    range: i32,
    gs: &GameState,
    ru: &mut ResourceUsage,
) -> Option<UnitAction> {
    let target_position = x + y * gs.pgs().width();
    pf.borrow_mut()
        .find_path_to_position_in_range_raw(unit, target_position, range, gs, Some(&*ru))
}

/// `GameState::is_unit_action_allowed` with an optional cached base usage.
fn allowed(gs: &GameState, unit: &Unit, action: &UnitAction, base: Option<&ResourceUsage>) -> bool {
    match base {
        Some(base) => crate::ai::abstraction::is_action_allowed_with(gs, unit, action, base),
        None => gs.is_unit_action_allowed(unit, action),
    }
}

fn path_to_position(
    pf: &SharedPathFinder,
    unit: &Unit,
    x: i32,
    y: i32,
    gs: &GameState,
    ru: &mut ResourceUsage,
) -> Option<UnitAction> {
    path_to_range(pf, unit, x, y, 0, gs, ru)
}

/// Java `CRanged_Tactic.nearestRangedAlly`.
fn nearest_ranged_ally(
    start: &Unit,
    units: &[Unit],
    player: i32,
    ranged_type: UnitTypeId,
) -> Option<UnitMemory> {
    let mut nearest: Option<UnitMemory> = None;
    let mut nearest_distance = -1.0f64;
    for unit in units {
        if unit.player != player || unit.type_id != ranged_type {
            continue;
        }
        let dx = start.x - unit.x;
        let dy = start.y - unit.y;
        let d = ((dx * dx + dy * dy) as f64).sqrt();
        if d < nearest_distance || nearest_distance == -1.0 {
            nearest_distance = d;
            nearest = Some(UnitMemory::new(unit));
        }
    }
    nearest
}

/// Java `CRanged_Tactic.squareMove`.
fn square_move(
    pf: &SharedPathFinder,
    unit: &Unit,
    ally: &Unit,
    enemy_base: &Unit,
    gs: &GameState,
    ru: &mut ResourceUsage,
    base: Option<&ResourceUsage>,
) -> Option<UnitAction> {
    let pgs = gs.pgs();
    let at_up = pgs.get_unit_at(ally.x, ally.y - 1).cloned();
    let at_up_left = pgs.get_unit_at(ally.x - 1, ally.y - 1).cloned();
    let at_left = pgs.get_unit_at(ally.x - 1, ally.y).cloned();
    let at_down = pgs.get_unit_at(ally.x, ally.y + 1).cloned();
    let at_down_right = pgs.get_unit_at(ally.x + 1, ally.y + 1).cloned();
    let at_right = pgs.get_unit_at(ally.x + 1, ally.y).cloned();

    if distance_without_units(ally.x, ally.y + 1, enemy_base.x, enemy_base.y)
        > distance(ally, enemy_base)
    {
        if [&at_down, &at_down_right, &at_right]
            .into_iter()
            .flatten()
            .any(|u| u.slot == unit.slot)
        {
            return None;
        }
        let mv = if at_down.is_none() {
            path_to_position(pf, unit, ally.x, ally.y + 1, gs, ru)
        } else if at_right.is_none() {
            path_to_position(pf, unit, ally.x + 1, ally.y, gs, ru)
        } else if at_down_right.is_none() {
            path_to_position(pf, unit, ally.x + 1, ally.y + 1, gs, ru)
        } else {
            None
        };
        if let Some(action) = mv {
            if allowed(gs, unit, &action, base) {
                return Some(action);
            }
        }
        None
    } else {
        if [&at_up, &at_up_left, &at_left]
            .into_iter()
            .flatten()
            .any(|u| u.slot == unit.slot)
        {
            return None;
        }
        let mv = if at_up.is_none() {
            path_to_position(pf, unit, ally.x, ally.y - 1, gs, ru)
        } else if at_left.is_none() {
            path_to_position(pf, unit, ally.x - 1, ally.y, gs, ru)
        } else if at_up_left.is_none() {
            path_to_position(pf, unit, ally.x - 1, ally.y - 1, gs, ru)
        } else {
            None
        };
        if let Some(action) = mv {
            if allowed(gs, unit, &action, base) {
                return Some(action);
            }
        }
        None
    }
}

impl CRangedTacticAction {
    pub fn completed(&self, gs: &GameState) -> bool {
        !self.target.is_alive(gs)
    }

    // The returns mirror Java's control flow one-for-one.
    #[allow(clippy::needless_return)]
    pub fn execute(&mut self, gs: &GameState, ru: &mut ResourceUsage) -> Option<UnitAction> {
        self.execute_with(gs, ru, None)
    }

    #[allow(clippy::needless_return)]
    pub fn execute_with(
        &mut self,
        gs: &GameState,
        ru: &mut ResourceUsage,
        base: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        let pgs = gs.pgs();
        let unit = pgs.get_unit_by_slot(self.unit)?.clone();

        // Java mutates these fields on first execution.
        if self.home.is_none() {
            self.home = Some(UnitMemory::new(&unit));
        }
        if self.enemy_base.is_none() {
            self.enemy_base = Some(self.target.clone());
        }
        let target = self.target.resolve(gs).clone();
        let home = self
            .home
            .as_ref()
            .expect("assigned above")
            .resolve(gs)
            .clone();
        let enemy_base = self
            .enemy_base
            .as_ref()
            .expect("assigned above")
            .resolve(gs)
            .clone();

        let types = rush_types(gs)?;

        let rd = distance(&unit, &home);
        let d = distance(&unit, &target);

        let mut n_enemy_bases = 0;
        let mut enemy_attack_units = 0;
        let mut enemy_workers = 0;
        let mut cutoff_time = 5000;
        if pgs.width() * pgs.height() > 3000 {
            cutoff_time = 15000;
        }
        for u2 in &pgs.units {
            // Java uses `player != p.getID()`, which also counts neutral units.
            // The fixed variant requires a real opponent.
            if self.fixed && u2.player < 0 {
                continue;
            }
            if u2.player != self.player && u2.type_id == types.base {
                n_enemy_bases += 1;
            }
            if u2.player != self.player
                && (u2.type_id == types.ranged
                    || u2.type_id == types.heavy
                    || u2.type_id == types.light)
            {
                enemy_attack_units += 1;
            }
            if u2.player != self.player && u2.type_id == types.worker {
                enemy_workers += 1;
            }
        }

        let mut time_to_attack =
            (enemy_workers < 2 * n_enemy_bases || n_enemy_bases == 0) && enemy_attack_units == 0;
        if gs.get_time() > cutoff_time {
            time_to_attack = true;
        }

        let ally = nearest_ranged_ally(&enemy_base, &pgs.units, self.player, types.ranged);
        let ad = ally
            .as_ref()
            .map(|a| distance(a.resolve(gs), &target))
            .unwrap_or(0.0);

        let attack_range = gs.utt().unit_types[unit.type_id].attack_range;

        // Action for workers.
        if unit.type_id == types.worker {
            let mut mv: Option<UnitAction>;
            if d <= attack_range as f64 {
                return Some(UnitAction::attack_location(target.x, target.y));
            } else if time_to_attack {
                mv = path_to_range(&self.pf, &unit, target.x, target.y, attack_range, gs, ru);
            } else if let Some(ally) = ally.as_ref() {
                let ally = ally.resolve(gs);
                if d > ad {
                    mv = path_to_range(&self.pf, &unit, target.x, target.y, attack_range, gs, ru);
                } else {
                    mv = path_to_range(&self.pf, &unit, ally.x, ally.y, attack_range, gs, ru);
                }
                if mv.is_none() {
                    mv = path_to_range(
                        &self.pf,
                        &unit,
                        ally.x - 1,
                        ally.y,
                        attack_range + 1,
                        gs,
                        ru,
                    );
                }
                if mv.is_none() {
                    mv = path_to_range(&self.pf, &unit, target.x, target.y, attack_range, gs, ru);
                }
            } else {
                mv = path_to_range(&self.pf, &unit, target.x, target.y, attack_range, gs, ru);
            }

            if let Some(action) = mv {
                if allowed(gs, &unit, &action, base) {
                    return Some(action);
                }
            }
            return None;
        }

        // Action for ranged units.
        if d <= attack_range as f64 {
            return Some(UnitAction::attack_location(target.x, target.y));
        } else if ally.as_ref().is_none_or(|a| a.resolve(gs).id == unit.id) {
            let mut mv = None;
            if time_to_attack && target.type_id == types.base {
                mv = path_to_range(&self.pf, &unit, target.x, target.y, attack_range, gs, ru);
            } else if rd < 5.0 || distance(&unit, &enemy_base) > distance(&home, &enemy_base) {
                mv = path_to_range(
                    &self.pf,
                    &unit,
                    enemy_base.x,
                    enemy_base.y,
                    attack_range,
                    gs,
                    ru,
                );
            }
            if let Some(action) = mv {
                if allowed(gs, &unit, &action, base) {
                    return Some(action);
                }
            }
            return None;
        } else if time_to_attack {
            // Attack behavior.
            if d <= (attack_range - 1) as f64
                && rd > 2.0
                && gs.utt().unit_types[unit.type_id].move_time
                    < gs.utt().unit_types[target.type_id].move_time
            {
                let mv = path_to_range(&self.pf, &unit, home.x, home.y, attack_range, gs, ru);
                if let Some(action) = mv {
                    if allowed(gs, &unit, &action, base) {
                        return Some(action);
                    }
                }
                return None;
            } else if d <= attack_range as f64 {
                return Some(UnitAction::attack_location(target.x, target.y));
            } else {
                let mv = path_to_range(&self.pf, &unit, target.x, target.y, attack_range, gs, ru);
                if let Some(action) = mv {
                    if allowed(gs, &unit, &action, base) {
                        return Some(action);
                    }
                }
                return None;
            }
        } else {
            // Move into the square formation around the leading ranged ally.
            let mut ally = ally.expect("checked above").resolve(gs).clone();

            let mut at_up = pgs.get_unit_at(ally.x, ally.y - 1).cloned();
            let mut at_up_left = pgs.get_unit_at(ally.x - 1, ally.y - 1).cloned();
            let mut at_left = pgs.get_unit_at(ally.x - 1, ally.y).cloned();
            let mut at_down = pgs.get_unit_at(ally.x, ally.y + 1).cloned();
            let mut at_down_right = pgs.get_unit_at(ally.x + 1, ally.y + 1).cloned();
            let mut at_right = pgs.get_unit_at(ally.x + 1, ally.y).cloned();

            let mut position_found = false;

            if distance_without_units(ally.x, ally.y + 1, enemy_base.x, enemy_base.y)
                > distance(&ally, &enemy_base)
            {
                while !position_found {
                    if at_down.as_ref().is_some_and(|u| u.slot != unit.slot)
                        && at_down_right.as_ref().is_some_and(|u| u.slot != unit.slot)
                        && at_right.as_ref().is_some_and(|u| u.slot != unit.slot)
                    {
                        ally = at_right.clone().expect("checked above");
                    } else {
                        position_found = true;
                    }

                    at_down = pgs.get_unit_at(ally.x, ally.y + 1).cloned();
                    at_down_right = pgs.get_unit_at(ally.x + 1, ally.y + 1).cloned();
                    at_right = pgs.get_unit_at(ally.x + 1, ally.y).cloned();

                    if at_down.is_none() || at_down_right.is_none() || at_right.is_none() {
                        position_found = true;
                    }
                }
            } else {
                while !position_found {
                    if at_up.as_ref().is_some_and(|u| u.slot != unit.slot)
                        && at_up_left.as_ref().is_some_and(|u| u.slot != unit.slot)
                        && at_left.as_ref().is_some_and(|u| u.slot != unit.slot)
                    {
                        ally = at_left.clone().expect("checked above");
                    } else {
                        position_found = true;
                    }

                    at_up = pgs.get_unit_at(ally.x, ally.y - 1).cloned();
                    at_up_left = pgs.get_unit_at(ally.x - 1, ally.y - 1).cloned();
                    at_left = pgs.get_unit_at(ally.x - 1, ally.y).cloned();

                    if at_up.is_none() || at_up_left.is_none() || at_left.is_none() {
                        position_found = true;
                    }
                }
            }
            return square_move(&self.pf, &unit, &ally, &enemy_base, gs, ru, base);
        }
    }
}

/// Java `RangedAttack` action.
///
/// A null `racks` is safe in `execute` (`rd` stays 0, so the branch that would
/// dereference the barracks is unreachable), but Java's `equals` dereferences
/// `racks` unconditionally and throws when it is null. The Rust action map does
/// not use `equals`.
#[derive(Clone)]
pub struct RangedAttackAction {
    pub unit: u64,
    pub target: UnitMemory,
    pub racks: Option<UnitMemory>,
    pub pf: SharedPathFinder,
}

impl RangedAttackAction {
    pub fn completed(&self, gs: &GameState) -> bool {
        !self.target.is_alive(gs)
    }

    // The returns mirror Java's control flow one-for-one.
    #[allow(clippy::needless_return)]
    pub fn execute(&mut self, gs: &GameState, ru: &mut ResourceUsage) -> Option<UnitAction> {
        self.execute_with(gs, ru, None)
    }

    #[allow(clippy::needless_return)]
    pub fn execute_with(
        &mut self,
        gs: &GameState,
        ru: &mut ResourceUsage,
        base: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        let unit = gs.pgs().get_unit_by_slot(self.unit)?.clone();
        let target = self.target.resolve(gs).clone();
        let racks = self.racks.as_ref().map(|r| r.resolve(gs).clone());

        let mut rd = 0.0;
        if let Some(racks) = racks.as_ref() {
            let rdx = racks.x - unit.x;
            let rdy = racks.y - unit.y;
            rd = ((rdx * rdx + rdy * rdy) as f64).sqrt();
        }
        let dx = target.x - unit.x;
        let dy = target.y - unit.y;
        let d = ((dx * dx + dy * dy) as f64).sqrt();
        let attack_range = gs.utt().unit_types[unit.type_id].attack_range;

        if d <= (attack_range - 1) as f64
            && rd > 2.0
            && gs.utt().unit_types[unit.type_id].move_time
                < gs.utt().unit_types[target.type_id].move_time
        {
            let racks = racks.as_ref().expect("rd > 2 implies racks");
            let mv = path_to_range(&self.pf, &unit, racks.x, racks.y, attack_range, gs, ru);
            if let Some(action) = mv {
                if allowed(gs, &unit, &action, base) {
                    return Some(action);
                }
            }
            return None;
        } else if d <= attack_range as f64 {
            return Some(UnitAction::attack_location(target.x, target.y));
        } else {
            let mv = path_to_range(&self.pf, &unit, target.x, target.y, attack_range, gs, ru);
            if let Some(action) = mv {
                if allowed(gs, &unit, &action, base) {
                    return Some(action);
                }
            }
            return None;
        }
    }
}

fn count_type(gs: &GameState, player: i32, type_id: UnitTypeId) -> usize {
    gs.pgs()
        .units
        .iter()
        .filter(|u| u.player == player && u.type_id == type_id)
        .count()
}

fn player_resources(gs: &GameState, player: i32) -> i32 {
    gs.get_player(player).map(|p| p.resources).unwrap_or(0)
}

fn unit_cost(gs: &GameState, type_id: UnitTypeId) -> i32 {
    gs.utt()
        .get_unit_type(type_id)
        .map(|t| t.cost)
        .unwrap_or(i32::MAX)
}

/// Closest enemy to `unit` using Java's Manhattan-distance loop.
fn nearest_enemy(gs: &GameState, unit: &Unit, player: i32) -> Option<Unit> {
    let mut closest = None;
    let mut closest_distance = 0;
    for u2 in &gs.pgs().units {
        if u2.player >= 0 && u2.player != player {
            let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
            if closest.is_none() || d < closest_distance {
                closest = Some(u2.clone());
                closest_distance = d;
            }
        }
    }
    closest
}

/// `CRush_V1` (`ai.abstraction.cRush.CRush_V1`).
#[allow(non_camel_case_types)]
pub struct CRush_V1 {
    layer: AbstractionLayerAI,
    utt: UnitTypeTable,
    worker_type: UnitTypeId,
    base_type: UnitTypeId,
    barracks_type: UnitTypeId,
    ranged_type: UnitTypeId,
    // Java declares `heavyType` but never assigns or uses it.
    #[allow(dead_code)]
    heavy_type: UnitTypeId,
    light_type: UnitTypeId,
    building_racks: bool,
    resources_used: i32,
    /// `true` for `CRush_V1Fixed`.
    fixed: bool,
}

impl CRush_V1 {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::with_fixed(utt, false)
    }

    pub fn new_fixed(utt: UnitTypeTable) -> Self {
        Self::with_fixed(utt, true)
    }

    fn with_fixed(utt: UnitTypeTable, fixed: bool) -> Self {
        let worker_type = utt.index_of_name("Worker").unwrap_or(0);
        let base_type = utt.index_of_name("Base").unwrap_or(0);
        let barracks_type = utt.index_of_name("Barracks").unwrap_or(0);
        let ranged_type = utt.index_of_name("Ranged").unwrap_or(0);
        let heavy_type = utt.index_of_name("Heavy").unwrap_or(0);
        let light_type = utt.index_of_name("Light").unwrap_or(0);
        Self {
            layer: AbstractionLayerAI::from_boxed(Box::new(AStarPathFinder::default())),
            utt,
            worker_type,
            base_type,
            barracks_type,
            ranged_type,
            heavy_type,
            light_type,
            building_racks: false,
            resources_used: 0,
            fixed,
        }
    }

    fn refresh_types(&mut self, utt: &UnitTypeTable) {
        self.worker_type = utt.index_of_name("Worker").unwrap_or(0);
        self.base_type = utt.index_of_name("Base").unwrap_or(0);
        self.barracks_type = utt.index_of_name("Barracks").unwrap_or(0);
        self.ranged_type = utt.index_of_name("Ranged").unwrap_or(0);
        self.heavy_type = utt.index_of_name("Heavy").unwrap_or(0);
        self.light_type = utt.index_of_name("Light").unwrap_or(0);
    }

    fn base_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        let nbases = count_type(gs, player, self.base_type);
        let nbarracks = count_type(gs, player, self.barracks_type);
        let nworkers = count_type(gs, player, self.worker_type);
        let mut resources = player_resources(gs, player);

        if nworkers < nbases + 1 && resources >= unit_cost(gs, self.worker_type) {
            self.layer.train(unit, self.worker_type);
        }

        // Java buffers the resources reserved for barracks.
        if self.resources_used != unit_cost(gs, self.barracks_type) * nbarracks as i32 {
            resources -= unit_cost(gs, self.barracks_type);
        }

        if self.building_racks
            && resources >= unit_cost(gs, self.worker_type) + unit_cost(gs, self.ranged_type)
        {
            self.layer.train(unit, self.worker_type);
        }
    }

    fn rush_base_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        if player_resources(gs, player) >= unit_cost(gs, self.worker_type) {
            self.layer.train(unit, self.worker_type);
        }
    }

    fn barracks_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        if player_resources(gs, player) >= unit_cost(gs, self.ranged_type) {
            self.layer.train(unit, self.ranged_type);
        }
    }

    fn melee_unit_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        if let Some(enemy) = nearest_enemy(gs, unit, player) {
            self.layer.attack(unit, enemy.slot);
        }
    }

    fn ranged_unit_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        let mut closest_enemy = None;
        let mut closest_racks = None;
        if self.fixed {
            // Corrected scans: each role keeps its own nearest distance.
            closest_enemy = nearest_enemy(gs, unit, player);
            let mut racks_distance = 0;
            for u2 in &gs.pgs().units {
                if u2.type_id == self.barracks_type && u2.player == player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_racks.is_none() || d < racks_distance {
                        closest_racks = Some(u2.clone());
                        racks_distance = d;
                    }
                }
            }
        } else {
            // Java shares one `closestDistance` between the enemy and barracks
            // scans, so a barracks only wins if it is closer than the current
            // closest enemy (and vice versa).
            let mut closest_distance = 0;
            for u2 in &gs.pgs().units {
                if u2.player >= 0 && u2.player != player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_enemy.is_none() || d < closest_distance {
                        closest_enemy = Some(u2.clone());
                        closest_distance = d;
                    }
                }
                if u2.type_id == self.barracks_type && u2.player == player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_racks.is_none() || d < closest_distance {
                        closest_racks = Some(u2.clone());
                        closest_distance = d;
                    }
                }
            }
        }
        if let Some(enemy) = closest_enemy {
            self.layer.put_action(
                unit.slot,
                AbstractAction::CRangedAttack(RangedAttackAction {
                    unit: unit.slot,
                    target: UnitMemory::new(&enemy),
                    racks: closest_racks.as_ref().map(UnitMemory::new),
                    pf: self.layer.pf.clone(),
                }),
            );
        }
    }

    fn harvest_with_free_workers(&mut self, free: &[Unit], player: i32, gs: &GameState) {
        for unit in free {
            let mut closest_base: Option<Unit> = None;
            let mut closest_resource: Option<Unit> = None;
            let mut closest_distance = 0;
            for u2 in &gs.pgs().units {
                if gs.utt().unit_types[u2.type_id].is_resource {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_resource.is_none() || d < closest_distance {
                        closest_resource = Some(u2.clone());
                        closest_distance = d;
                    }
                }
            }
            closest_distance = 0;
            for u2 in &gs.pgs().units {
                if gs.utt().unit_types[u2.type_id].is_stockpile && u2.player == player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_base.is_none() || d < closest_distance {
                        closest_base = Some(u2.clone());
                        closest_distance = d;
                    }
                }
            }
            if let (Some(resource), Some(base)) = (closest_resource, closest_base) {
                let matches_existing = match self.layer.get_abstract_action(unit.slot) {
                    Some(AbstractAction::Harvest {
                        target,
                        base: existing_base,
                        ..
                    }) => *target == Some(resource.slot) && *existing_base == Some(base.slot),
                    _ => false,
                };
                if !matches_existing {
                    self.layer
                        .harvest(unit, Some(resource.slot), Some(base.slot));
                }
            }
        }
    }

    #[allow(clippy::collapsible_if)]
    fn workers_behavior(&mut self, workers: &[Unit], player: i32, gs: &GameState) {
        let nbases = count_type(gs, player, self.base_type);
        let nbarracks = count_type(gs, player, self.barracks_type);
        let nworkers = count_type(gs, player, self.worker_type);
        self.resources_used = 0;

        // Java checks `workers.isEmpty()` after splitting, but the split only
        // consumes the list, so the check is equivalent to an empty input.
        if workers.is_empty() {
            return;
        }

        let mut workers = workers.to_vec();
        let mut free_workers: Vec<Unit> = Vec::new();
        let mut battle_workers: Vec<Unit> = Vec::new();

        if workers.len() > nbases + 1 {
            for _ in 0..(nbases + 1) {
                free_workers.push(workers.remove(0));
            }
            battle_workers.extend(workers);
        } else {
            free_workers.extend(workers);
        }

        let mut reserved_positions: Vec<usize> = Vec::new();
        if nbases == 0 && !free_workers.is_empty() {
            if player_resources(gs, player) >= unit_cost(gs, self.base_type) {
                let unit = free_workers.remove(0);
                if self.fixed {
                    self.layer.build_if_not_already_building_fixed(
                        &unit,
                        self.base_type,
                        unit.x,
                        unit.y,
                        &mut reserved_positions,
                        gs,
                    );
                } else {
                    self.layer.java_build_if_not_already_building(
                        &unit,
                        self.base_type,
                        unit.x,
                        unit.y,
                        &mut reserved_positions,
                        gs.pgs(),
                    );
                }
            }
        }
        if nbarracks == 0
            && !free_workers.is_empty()
            && nworkers > 1
            && player_resources(gs, player) >= unit_cost(gs, self.barracks_type)
        {
            let unit = free_workers.remove(0);
            let built = if self.fixed {
                self.layer.build_if_not_already_building_fixed(
                    &unit,
                    self.barracks_type,
                    unit.x,
                    unit.y,
                    &mut reserved_positions,
                    gs,
                )
            } else {
                self.layer.java_build_if_not_already_building(
                    &unit,
                    self.barracks_type,
                    unit.x,
                    unit.y,
                    &mut reserved_positions,
                    gs.pgs(),
                );
                true
            };
            if built {
                self.resources_used += unit_cost(gs, self.barracks_type);
                self.building_racks = true;
            }
        } else {
            self.resources_used = unit_cost(gs, self.barracks_type) * nbarracks as i32;
        }

        if nbarracks > 1 {
            self.building_racks = true;
        }

        for unit in &battle_workers {
            self.melee_unit_behavior(unit, player, gs);
        }
        self.harvest_with_free_workers(&free_workers, player, gs);
    }

    /// Rush behavior: on maps with at most 144 cells, workers rush and no
    /// barracks is ever built (so no ranged units are trained there).
    #[allow(clippy::collapsible_if)]
    fn rush_workers_behavior(&mut self, workers: &[Unit], player: i32, gs: &GameState) {
        let nbases = count_type(gs, player, self.base_type);
        let _nworkers = count_type(gs, player, self.worker_type);
        self.resources_used = 0;

        if workers.is_empty() {
            return;
        }

        let mut workers = workers.to_vec();
        let mut free_workers: Vec<Unit> = Vec::new();
        let mut battle_workers: Vec<Unit> = Vec::new();

        if player_resources(gs, player) == 0 {
            battle_workers.extend(workers);
        } else if workers.len() > nbases {
            for _ in 0..nbases {
                free_workers.push(workers.remove(0));
            }
            battle_workers.extend(workers);
        } else {
            free_workers.extend(workers);
        }

        let mut reserved_positions: Vec<usize> = Vec::new();
        if nbases == 0 && !free_workers.is_empty() {
            if player_resources(gs, player) >= unit_cost(gs, self.base_type) {
                let unit = free_workers.remove(0);
                if self.fixed {
                    self.layer.build_if_not_already_building_fixed(
                        &unit,
                        self.base_type,
                        unit.x,
                        unit.y,
                        &mut reserved_positions,
                        gs,
                    );
                } else {
                    self.layer.java_build_if_not_already_building(
                        &unit,
                        self.base_type,
                        unit.x,
                        unit.y,
                        &mut reserved_positions,
                        gs.pgs(),
                    );
                }
            }
        }

        for unit in &battle_workers {
            self.melee_unit_behavior(unit, player, gs);
        }
        self.harvest_with_free_workers(&free_workers, player, gs);
    }
}

impl AI for CRush_V1 {
    fn reset(&mut self) {
        self.layer.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.utt = utt.clone();
        self.refresh_types(utt);
        self.layer.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let units = gs.pgs().units.clone();
        let is_rush = gs.pgs().width() * gs.pgs().height() <= 144;

        let workers: Vec<Unit> = units
            .iter()
            .filter(|u| gs.utt().unit_types[u.type_id].can_harvest && u.player == player)
            .cloned()
            .collect();
        if is_rush {
            self.rush_workers_behavior(&workers, player, gs);
        } else {
            self.workers_behavior(&workers, player, gs);
        }

        for unit in &units {
            if unit.type_id == self.base_type
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                if is_rush {
                    self.rush_base_behavior(unit, player, gs);
                } else {
                    self.base_behavior(unit, player, gs);
                }
            }
        }

        for unit in &units {
            if unit.type_id == self.barracks_type
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.barracks_behavior(unit, player, gs);
            }
        }

        for unit in &units {
            if gs.utt().unit_types[unit.type_id].can_attack
                && !gs.utt().unit_types[unit.type_id].can_harvest
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                if unit.type_id == self.ranged_type {
                    self.ranged_unit_behavior(unit, player, gs);
                } else {
                    self.melee_unit_behavior(unit, player, gs);
                }
            }
        }

        Ok(self.layer.translate_actions(player, gs))
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            layer: AbstractionLayerAI::from_boxed(Box::new(AStarPathFinder::default())),
            utt: self.utt.clone(),
            worker_type: self.worker_type,
            base_type: self.base_type,
            barracks_type: self.barracks_type,
            ranged_type: self.ranged_type,
            heavy_type: self.heavy_type,
            light_type: self.light_type,
            building_racks: false,
            resources_used: 0,
            fixed: self.fixed,
        })
    }

    fn name(&self) -> &'static str {
        "CRush_V1"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![ParameterSpecification::new(
            "PathFinding",
            ParameterType::String,
            ParameterValue::String("AStar".to_string()),
        )]
    }
}

/// `CRush_V2` (`ai.abstraction.cRush.CRush_V2`).
#[allow(non_camel_case_types)]
pub struct CRush_V2 {
    layer: AbstractionLayerAI,
    utt: UnitTypeTable,
    worker_type: UnitTypeId,
    base_type: UnitTypeId,
    barracks_type: UnitTypeId,
    ranged_type: UnitTypeId,
    // Java declares `heavyType` and `lightType` but never assigns or uses them.
    #[allow(dead_code)]
    heavy_type: UnitTypeId,
    #[allow(dead_code)]
    light_type: UnitTypeId,
    building_racks: bool,
    resources_used: i32,
    is_rush: bool,
    /// `true` for `CRush_V2Fixed`.
    fixed: bool,
}

impl CRush_V2 {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::with_fixed(utt, false)
    }

    pub fn new_fixed(utt: UnitTypeTable) -> Self {
        Self::with_fixed(utt, true)
    }

    fn with_fixed(utt: UnitTypeTable, fixed: bool) -> Self {
        let worker_type = utt.index_of_name("Worker").unwrap_or(0);
        let base_type = utt.index_of_name("Base").unwrap_or(0);
        let barracks_type = utt.index_of_name("Barracks").unwrap_or(0);
        let ranged_type = utt.index_of_name("Ranged").unwrap_or(0);
        let heavy_type = utt.index_of_name("Heavy").unwrap_or(0);
        let light_type = utt.index_of_name("Light").unwrap_or(0);
        Self {
            layer: AbstractionLayerAI::from_boxed(Box::new(AStarPathFinder::default())),
            utt,
            worker_type,
            base_type,
            barracks_type,
            ranged_type,
            heavy_type,
            light_type,
            building_racks: false,
            resources_used: 0,
            is_rush: false,
            fixed,
        }
    }

    fn refresh_types(&mut self, utt: &UnitTypeTable) {
        self.worker_type = utt.index_of_name("Worker").unwrap_or(0);
        self.base_type = utt.index_of_name("Base").unwrap_or(0);
        self.barracks_type = utt.index_of_name("Barracks").unwrap_or(0);
        self.ranged_type = utt.index_of_name("Ranged").unwrap_or(0);
        self.heavy_type = utt.index_of_name("Heavy").unwrap_or(0);
        self.light_type = utt.index_of_name("Light").unwrap_or(0);
    }

    fn base_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        let nbases = count_type(gs, player, self.base_type);
        let nbarracks = count_type(gs, player, self.barracks_type);
        let nworkers = count_type(gs, player, self.worker_type);
        let nranged = count_type(gs, player, self.ranged_type);
        let mut resources = player_resources(gs, player);

        // Java's `nranged > 6` clause trains a worker regardless of the
        // current resource count; the produce action is only filtered later.
        if (nworkers < nbases + 1
            && player_resources(gs, player) >= unit_cost(gs, self.worker_type))
            || nranged > 6
        {
            self.layer.train(unit, self.worker_type);
        }

        // Java buffers the resources reserved for barracks.
        if self.resources_used != unit_cost(gs, self.barracks_type) * nbarracks as i32 {
            resources -= unit_cost(gs, self.barracks_type);
        }

        if self.building_racks
            && resources >= unit_cost(gs, self.worker_type) + unit_cost(gs, self.ranged_type)
        {
            self.layer.train(unit, self.worker_type);
        }
    }

    fn rush_base_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        if player_resources(gs, player) >= unit_cost(gs, self.worker_type) {
            self.layer.train(unit, self.worker_type);
        }
    }

    fn barracks_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        if player_resources(gs, player) >= unit_cost(gs, self.ranged_type) {
            self.layer.train(unit, self.ranged_type);
        }
    }

    fn ranged_tactic(
        &mut self,
        unit: &Unit,
        target: &Unit,
        home: Option<&Unit>,
        enemy_base: Option<&Unit>,
        player: i32,
    ) {
        self.layer.put_action(
            unit.slot,
            AbstractAction::CRangedTactic(CRangedTacticAction {
                unit: unit.slot,
                target: UnitMemory::new(target),
                home: home.map(UnitMemory::new),
                enemy_base: enemy_base.map(UnitMemory::new),
                player,
                pf: self.layer.pf.clone(),
                fixed: self.fixed,
            }),
        );
    }

    fn melee_unit_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        let mut closest_enemy = None;
        let mut closest_racks = None;
        let mut closest_base = None;
        let mut closest_enemy_base = None;
        if self.fixed {
            // Corrected scans: each role keeps its own nearest distance, and
            // neutral units never count as enemies.
            closest_enemy = nearest_enemy(gs, unit, player);
            let mut racks_distance = 0;
            let mut base_distance = 0;
            let mut enemy_base_distance = 0;
            for u2 in &gs.pgs().units {
                let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                if u2.type_id == self.barracks_type
                    && u2.player == player
                    && (closest_racks.is_none() || d < racks_distance)
                {
                    closest_racks = Some(u2.clone());
                    racks_distance = d;
                }
                if u2.type_id == self.base_type
                    && u2.player == player
                    && (closest_base.is_none() || d < base_distance)
                {
                    closest_base = Some(u2.clone());
                    base_distance = d;
                }
                if u2.type_id == self.base_type
                    && u2.player >= 0
                    && u2.player != player
                    && (closest_enemy_base.is_none() || d < enemy_base_distance)
                {
                    closest_enemy_base = Some(u2.clone());
                    enemy_base_distance = d;
                }
            }
        } else {
            // One shared distance across all four scans, exactly as in Java.
            let mut closest_distance = 0;
            for u2 in &gs.pgs().units {
                if u2.player >= 0 && u2.player != player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_enemy.is_none() || d < closest_distance {
                        closest_enemy = Some(u2.clone());
                        closest_distance = d;
                    }
                }
                if u2.type_id == self.barracks_type && u2.player == player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_racks.is_none() || d < closest_distance {
                        closest_racks = Some(u2.clone());
                        closest_distance = d;
                    }
                }
                if u2.type_id == self.base_type && u2.player == player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_base.is_none() || d < closest_distance {
                        closest_base = Some(u2.clone());
                        closest_distance = d;
                    }
                }
                if u2.type_id == self.base_type && u2.player != player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_enemy_base.is_none() || d < closest_distance {
                        closest_enemy_base = Some(u2.clone());
                        closest_distance = d;
                    }
                }
            }
        }
        if let Some(enemy) = closest_enemy {
            if gs.get_time() < 400 || self.is_rush {
                self.layer.attack(unit, enemy.slot);
            } else {
                self.ranged_tactic(
                    unit,
                    &enemy,
                    closest_base.as_ref(),
                    closest_enemy_base.as_ref(),
                    player,
                );
            }
        }
    }

    fn ranged_unit_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        let mut closest_enemy = None;
        let mut closest_racks = None;
        let mut closest_base = None;
        let mut closest_enemy_base = None;
        if self.fixed {
            // Corrected scans: each role keeps its own nearest distance, and
            // neutral units never count as enemies.
            closest_enemy = nearest_enemy(gs, unit, player);
            let mut racks_distance = 0;
            let mut base_distance = 0;
            let mut enemy_base_distance = 0;
            for u2 in &gs.pgs().units {
                let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                if u2.type_id == self.base_type
                    && u2.player == player
                    && (closest_base.is_none() || d < base_distance)
                {
                    closest_base = Some(u2.clone());
                    base_distance = d;
                }
                if u2.type_id == self.barracks_type
                    && u2.player == player
                    && (closest_racks.is_none() || d < racks_distance)
                {
                    closest_racks = Some(u2.clone());
                    racks_distance = d;
                }
                if u2.type_id == self.base_type
                    && u2.player >= 0
                    && u2.player != player
                    && (closest_enemy_base.is_none() || d < enemy_base_distance)
                {
                    closest_enemy_base = Some(u2.clone());
                    enemy_base_distance = d;
                }
            }
        } else {
            let mut closest_distance = 0;
            for u2 in &gs.pgs().units {
                if u2.player >= 0 && u2.player != player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_enemy.is_none() || d < closest_distance {
                        closest_enemy = Some(u2.clone());
                        closest_distance = d;
                    }
                }
                if u2.type_id == self.base_type && u2.player == player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_base.is_none() || d < closest_distance {
                        closest_base = Some(u2.clone());
                        closest_distance = d;
                    }
                }
                if u2.type_id == self.barracks_type && u2.player == player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_racks.is_none() || d < closest_distance {
                        closest_racks = Some(u2.clone());
                        closest_distance = d;
                    }
                }
                if u2.type_id == self.base_type && u2.player != player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_enemy_base.is_none() || d < closest_distance {
                        closest_enemy_base = Some(u2.clone());
                        closest_distance = d;
                    }
                }
            }
        }
        // Java records `closestRacks` here but `rangedTactic` does not take it;
        // keep the variable to preserve the shared-distance scan.
        let _ = closest_racks;
        if let Some(enemy) = closest_enemy {
            self.ranged_tactic(
                unit,
                &enemy,
                closest_base.as_ref(),
                closest_enemy_base.as_ref(),
                player,
            );
        }
    }

    #[allow(clippy::collapsible_if)]
    fn workers_behavior(&mut self, workers: &[Unit], player: i32, gs: &GameState) {
        let nbases = count_type(gs, player, self.base_type);
        let nbarracks = count_type(gs, player, self.barracks_type);
        let nworkers = count_type(gs, player, self.worker_type);
        self.resources_used = 0;

        // Java checks `workers.isEmpty()` after splitting, but the split only
        // consumes the list, so the check is equivalent to an empty input.
        if workers.is_empty() {
            return;
        }

        let mut workers = workers.to_vec();
        let mut free_workers: Vec<Unit> = Vec::new();
        let mut battle_workers: Vec<Unit> = Vec::new();

        if workers.len() > nbases + 1 {
            for _ in 0..(nbases + 1) {
                free_workers.push(workers.remove(0));
            }
            battle_workers.extend(workers);
        } else {
            free_workers.extend(workers);
        }

        let mut reserved_positions: Vec<usize> = Vec::new();
        if nbases == 0 && !free_workers.is_empty() {
            if player_resources(gs, player) >= unit_cost(gs, self.base_type) {
                let unit = free_workers.remove(0);
                if self.fixed {
                    self.layer.build_if_not_already_building_fixed(
                        &unit,
                        self.base_type,
                        unit.x,
                        unit.y,
                        &mut reserved_positions,
                        gs,
                    );
                } else {
                    self.layer.java_build_if_not_already_building(
                        &unit,
                        self.base_type,
                        unit.x,
                        unit.y,
                        &mut reserved_positions,
                        gs.pgs(),
                    );
                }
            }
        }
        if nbarracks == 0
            && !free_workers.is_empty()
            && nworkers > 1
            && player_resources(gs, player) >= unit_cost(gs, self.barracks_type)
        {
            let unit = free_workers.remove(0);
            let built = if self.fixed {
                self.layer.build_if_not_already_building_fixed(
                    &unit,
                    self.barracks_type,
                    unit.x,
                    unit.y,
                    &mut reserved_positions,
                    gs,
                )
            } else {
                self.layer.java_build_if_not_already_building(
                    &unit,
                    self.barracks_type,
                    unit.x,
                    unit.y,
                    &mut reserved_positions,
                    gs.pgs(),
                );
                true
            };
            if built {
                self.resources_used += unit_cost(gs, self.barracks_type);
                self.building_racks = true;
            }
        } else {
            self.resources_used = unit_cost(gs, self.barracks_type) * nbarracks as i32;
        }

        if nbarracks > 1 {
            self.building_racks = true;
        }

        for unit in &battle_workers {
            self.melee_unit_behavior(unit, player, gs);
        }

        // Java V2 stops harvesting when a resource is closer to an enemy base
        // than to the worker's own base, and (bug) also when there is no known
        // enemy base; it never falls back to combat here.
        for unit in &free_workers {
            let mut closest_base: Option<Unit> = None;
            let mut closest_resource: Option<Unit> = None;
            let mut closest_enemy_base: Option<Unit> = None;
            let mut closest_distance = 0;
            if self.fixed {
                let mut resource_distance = 0;
                let mut enemy_base_distance = 0;
                for u2 in &gs.pgs().units {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if gs.utt().unit_types[u2.type_id].is_resource
                        && (closest_resource.is_none() || d < resource_distance)
                    {
                        closest_resource = Some(u2.clone());
                        resource_distance = d;
                    }
                    if u2.type_id == self.base_type
                        && u2.player >= 0
                        && u2.player != player
                        && (closest_enemy_base.is_none() || d < enemy_base_distance)
                    {
                        closest_enemy_base = Some(u2.clone());
                        enemy_base_distance = d;
                    }
                }
            } else {
                for u2 in &gs.pgs().units {
                    if gs.utt().unit_types[u2.type_id].is_resource {
                        let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                        if closest_resource.is_none() || d < closest_distance {
                            closest_resource = Some(u2.clone());
                            closest_distance = d;
                        }
                    }
                    if u2.type_id == self.base_type && u2.player != player {
                        let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                        if closest_enemy_base.is_none() || d < closest_distance {
                            closest_enemy_base = Some(u2.clone());
                            closest_distance = d;
                        }
                    }
                }
            }
            closest_distance = 0;
            for u2 in &gs.pgs().units {
                if gs.utt().unit_types[u2.type_id].is_stockpile && u2.player == player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_base.is_none() || d < closest_distance {
                        closest_base = Some(u2.clone());
                        closest_distance = d;
                    }
                }
            }
            let resource_to_enemy_base = match (&closest_resource, &closest_enemy_base) {
                (Some(r), Some(b)) => distance(r, b),
                _ => 0.0,
            };
            let resource_to_base = match (&closest_resource, &closest_base) {
                (Some(r), Some(b)) => distance(r, b),
                _ => 0.0,
            };
            if closest_resource.is_none() || resource_to_enemy_base < resource_to_base {
                // Do nothing.
            } else if let (Some(resource), Some(base)) = (closest_resource, closest_base) {
                let matches_existing = match self.layer.get_abstract_action(unit.slot) {
                    Some(AbstractAction::Harvest {
                        target,
                        base: existing_base,
                        ..
                    }) => *target == Some(resource.slot) && *existing_base == Some(base.slot),
                    _ => false,
                };
                if !matches_existing {
                    self.layer
                        .harvest(unit, Some(resource.slot), Some(base.slot));
                }
            }
        }
    }

    /// Rush behavior: on maps with at most 144 cells, workers rush and no
    /// barracks is ever built (so no ranged units are trained there).
    #[allow(clippy::collapsible_if)]
    fn rush_workers_behavior(&mut self, workers: &[Unit], player: i32, gs: &GameState) {
        let nbases = count_type(gs, player, self.base_type);
        let _nworkers = count_type(gs, player, self.worker_type);
        self.resources_used = 0;

        if workers.is_empty() {
            return;
        }

        let mut workers = workers.to_vec();
        let mut free_workers: Vec<Unit> = Vec::new();
        let mut battle_workers: Vec<Unit> = Vec::new();

        if player_resources(gs, player) == 0 {
            battle_workers.extend(workers);
        } else if workers.len() > nbases {
            for _ in 0..nbases {
                free_workers.push(workers.remove(0));
            }
            battle_workers.extend(workers);
        } else {
            free_workers.extend(workers);
        }

        let mut reserved_positions: Vec<usize> = Vec::new();
        if nbases == 0 && !free_workers.is_empty() {
            if player_resources(gs, player) >= unit_cost(gs, self.base_type) {
                let unit = free_workers.remove(0);
                if self.fixed {
                    self.layer.build_if_not_already_building_fixed(
                        &unit,
                        self.base_type,
                        unit.x,
                        unit.y,
                        &mut reserved_positions,
                        gs,
                    );
                } else {
                    self.layer.java_build_if_not_already_building(
                        &unit,
                        self.base_type,
                        unit.x,
                        unit.y,
                        &mut reserved_positions,
                        gs.pgs(),
                    );
                }
            }
        }

        for unit in &battle_workers {
            self.melee_unit_behavior(unit, player, gs);
        }

        for unit in &free_workers {
            let mut closest_base: Option<Unit> = None;
            let mut closest_resource: Option<Unit> = None;
            let mut closest_distance = 0;
            for u2 in &gs.pgs().units {
                if gs.utt().unit_types[u2.type_id].is_resource {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_resource.is_none() || d < closest_distance {
                        closest_resource = Some(u2.clone());
                        closest_distance = d;
                    }
                }
            }
            closest_distance = 0;
            for u2 in &gs.pgs().units {
                if gs.utt().unit_types[u2.type_id].is_stockpile && u2.player == player {
                    let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                    if closest_base.is_none() || d < closest_distance {
                        closest_base = Some(u2.clone());
                        closest_distance = d;
                    }
                }
            }
            if let (Some(resource), Some(base)) = (closest_resource, closest_base) {
                let matches_existing = match self.layer.get_abstract_action(unit.slot) {
                    Some(AbstractAction::Harvest {
                        target,
                        base: existing_base,
                        ..
                    }) => *target == Some(resource.slot) && *existing_base == Some(base.slot),
                    _ => false,
                };
                if !matches_existing {
                    self.layer
                        .harvest(unit, Some(resource.slot), Some(base.slot));
                }
            }
        }
    }
}

impl AI for CRush_V2 {
    fn reset(&mut self) {
        self.layer.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.utt = utt.clone();
        self.refresh_types(utt);
        self.layer.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let units = gs.pgs().units.clone();

        // Java caches `isRush` in a field: it is sticky for the lifetime of the
        // AI and is not cleared by reset().
        if gs.pgs().width() * gs.pgs().height() <= 144 {
            self.is_rush = true;
        }

        let workers: Vec<Unit> = units
            .iter()
            .filter(|u| gs.utt().unit_types[u.type_id].can_harvest && u.player == player)
            .cloned()
            .collect();
        if self.is_rush {
            self.rush_workers_behavior(&workers, player, gs);
        } else {
            self.workers_behavior(&workers, player, gs);
        }

        for unit in &units {
            if unit.type_id == self.base_type
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                if self.is_rush {
                    self.rush_base_behavior(unit, player, gs);
                } else {
                    self.base_behavior(unit, player, gs);
                }
            }
        }

        for unit in &units {
            if unit.type_id == self.barracks_type
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.barracks_behavior(unit, player, gs);
            }
        }

        for unit in &units {
            if gs.utt().unit_types[unit.type_id].can_attack
                && !gs.utt().unit_types[unit.type_id].can_harvest
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                if unit.type_id == self.ranged_type {
                    self.ranged_unit_behavior(unit, player, gs);
                } else {
                    self.melee_unit_behavior(unit, player, gs);
                }
            }
        }

        Ok(self.layer.translate_actions(player, gs))
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            layer: AbstractionLayerAI::from_boxed(Box::new(AStarPathFinder::default())),
            utt: self.utt.clone(),
            worker_type: self.worker_type,
            base_type: self.base_type,
            barracks_type: self.barracks_type,
            ranged_type: self.ranged_type,
            heavy_type: self.heavy_type,
            light_type: self.light_type,
            building_racks: false,
            resources_used: 0,
            is_rush: false,
            fixed: self.fixed,
        })
    }

    fn name(&self) -> &'static str {
        "CRush_V2"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![ParameterSpecification::new(
            "PathFinding",
            ParameterType::String,
            ParameterValue::String("AStar".to_string()),
        )]
    }
}

macro_rules! crush_fixed_wrapper {
    ($name:ident, $inner:ident, $label:expr) => {
        /// Corrected `cRush` variant: separate nearest-distance bookkeeping,
        /// neutral units excluded from enemy scans, and the corrected
        /// building-position search.
        #[allow(non_camel_case_types)]
        pub struct $name {
            inner: $inner,
        }

        impl $name {
            pub fn new(utt: UnitTypeTable) -> Self {
                Self {
                    inner: $inner::new_fixed(utt),
                }
            }
        }

        impl AI for $name {
            fn reset(&mut self) {
                self.inner.reset();
            }
            fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
                self.inner.reset_with_utt(utt);
            }
            fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
                self.inner.get_action(player, gs)
            }
            fn clone_box(&self) -> Box<dyn AI> {
                Box::new(Self {
                    inner: $inner::new_fixed(self.inner.utt.clone()),
                })
            }
            fn name(&self) -> &'static str {
                $label
            }
            fn get_parameters(&self) -> Vec<ParameterSpecification> {
                self.inner.get_parameters()
            }
        }
    };
}

crush_fixed_wrapper!(CRush_V1Fixed, CRush_V1, "CRush_V1Fixed");
crush_fixed_wrapper!(CRush_V2Fixed, CRush_V2, "CRush_V2Fixed");
