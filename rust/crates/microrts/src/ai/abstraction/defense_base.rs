//! Verbatim `ai.abstraction` defense controllers: `WorkerDefense`,
//! `LightDefense`, `HeavyDefense` and `RangedDefense`.
//!
//! These are independent Java classes (not rush subclasses). They all form a
//! defense line at `mapHeight / 2`: a unit attacks only when the closest enemy
//! or its own base is within that distance, otherwise `attack(u, null)` is
//! queued and immediately completes. `WorkerDefense` uses one harvest worker
//! and sends all remaining workers to the defense behavior; the other three
//! build a barracks and use every free worker for harvesting, with no combat
//! fallback.
//!
//! The unit/base scans and the worker/harvest rules are reproduced literally,
//! including the `mybase` overwrite (last owned base wins) and the fact that
//! the workers' cargo is ignored when choosing a harvest target.

use crate::action::PlayerAction;
use crate::ai::abstraction::rush_base::{count_type, player_resources, unit_cost};
use crate::ai::abstraction::{AbstractAction, AbstractionLayerAI};
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue};
use crate::error::Result;
use crate::pathfinding::AStarPathFinder;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};

/// Java `attack(u, null)`: `Attack.completed` sees a target that is not in the
/// unit list, so the action is removed immediately by `translateActions`.
const NULL_UNIT_SLOT: u64 = u64::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DefenseKind {
    Worker,
    Light,
    Heavy,
    Ranged,
}

impl DefenseKind {
    fn combat_type(self) -> Option<&'static str> {
        match self {
            DefenseKind::Worker => None,
            DefenseKind::Light => Some("Light"),
            DefenseKind::Heavy => Some("Heavy"),
            DefenseKind::Ranged => Some("Ranged"),
        }
    }
}

pub(crate) struct DefenseBase {
    layer: AbstractionLayerAI,
    utt: UnitTypeTable,
    kind: DefenseKind,
    worker_type: UnitTypeId,
    base_type: UnitTypeId,
    barracks_type: UnitTypeId,
    combat_type: Option<UnitTypeId>,
    /// `true` for the `*Fixed` wrappers: corrected building-position search.
    fixed: bool,
}

impl DefenseBase {
    pub fn new(utt: UnitTypeTable, kind: DefenseKind) -> Self {
        Self::with_fixed(utt, kind, false)
    }

    pub fn new_fixed(utt: UnitTypeTable, kind: DefenseKind) -> Self {
        Self::with_fixed(utt, kind, true)
    }

    fn with_fixed(utt: UnitTypeTable, kind: DefenseKind, fixed: bool) -> Self {
        let worker_type = utt.index_of_name("Worker").unwrap_or(0);
        let base_type = utt.index_of_name("Base").unwrap_or(0);
        let barracks_type = utt.index_of_name("Barracks").unwrap_or(0);
        let combat_type = kind.combat_type().and_then(|n| utt.index_of_name(n));
        Self {
            layer: AbstractionLayerAI::from_boxed(Box::new(AStarPathFinder::default())),
            utt,
            kind,
            worker_type,
            base_type,
            barracks_type,
            combat_type,
            fixed,
        }
    }

    pub fn clone_base(&self) -> Self {
        Self {
            layer: AbstractionLayerAI::from_boxed(Box::new(AStarPathFinder::default())),
            utt: self.utt.clone(),
            kind: self.kind,
            worker_type: self.worker_type,
            base_type: self.base_type,
            barracks_type: self.barracks_type,
            combat_type: self.combat_type,
            fixed: self.fixed,
        }
    }

    pub fn reset(&mut self) {
        self.layer.reset();
    }

    pub fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.utt = utt.clone();
        self.refresh_types(utt);
        self.layer.reset();
    }

    pub fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![ParameterSpecification::new(
            "PathFinding",
            ParameterType::String,
            ParameterValue::String("AStar".to_string()),
        )]
    }

    fn refresh_types(&mut self, utt: &UnitTypeTable) {
        self.worker_type = utt.index_of_name("Worker").unwrap_or(0);
        self.base_type = utt.index_of_name("Base").unwrap_or(0);
        self.barracks_type = utt.index_of_name("Barracks").unwrap_or(0);
        self.combat_type = self.kind.combat_type().and_then(|n| utt.index_of_name(n));
    }

    fn base_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        match self.kind {
            // WorkerDefense.baseBehavior: train workers non-stop.
            DefenseKind::Worker => {
                if player_resources(gs, player) >= unit_cost(gs, self.worker_type) {
                    self.layer.train(unit, self.worker_type);
                }
            }
            // Light/Heavy/RangedDefense.baseBehavior: train until one.
            _ => {
                let nworkers = count_type(gs, player, self.worker_type);
                if nworkers < 1 && player_resources(gs, player) >= unit_cost(gs, self.worker_type) {
                    self.layer.train(unit, self.worker_type);
                }
            }
        }
    }

    fn barracks_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        let Some(combat_type) = self.combat_type else {
            return;
        };
        if player_resources(gs, player) >= unit_cost(gs, combat_type) {
            self.layer.train(unit, combat_type);
        }
    }

    /// Java `meleeUnitBehavior` shared by all four defense classes.
    fn melee_unit_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        let mut closest_enemy = None;
        // Java also declares unused `closestMeleeEnemy` and `enemyDistance`.
        let mut closest_distance = 0;
        let mut mybase = 0;
        for u2 in &gs.pgs().units {
            if u2.player >= 0 && u2.player != player {
                let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                if closest_enemy.is_none() || d < closest_distance {
                    closest_enemy = Some(u2.clone());
                    closest_distance = d;
                }
            } else if u2.player == player && u2.type_id == self.base_type {
                // Java assigns (does not minimize), so the last owned base
                // encountered wins when a player has several bases.
                mybase = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
            }
        }

        let half_height = gs.pgs().height() / 2;
        let attack_target =
            closest_enemy.filter(|_| closest_distance < half_height || mybase < half_height);
        if let Some(enemy) = attack_target {
            self.layer.attack(unit, enemy.slot);
        } else {
            // Java explicitly queues `attack(u, null)`, which is completed on
            // the next translateActions pass and therefore produces no action.
            self.layer.put_action(
                unit.slot,
                AbstractAction::Attack {
                    unit: unit.slot,
                    target: NULL_UNIT_SLOT,
                    pf: self.layer.pf.clone(),
                },
            );
        }
    }

    /// `WorkerDefense.workersBehavior`: one harvest worker, then defense.
    #[allow(clippy::collapsible_if)]
    fn worker_defense_workers_behavior(&mut self, workers: &[Unit], player: i32, gs: &GameState) {
        if workers.is_empty() {
            return;
        }
        let nbases = count_type(gs, player, self.base_type);
        let mut free_workers: Vec<Unit> = workers.to_vec();
        let resources_used = 0;

        let mut reserved_positions: Vec<usize> = Vec::new();
        if nbases == 0 && !free_workers.is_empty() {
            if player_resources(gs, player) >= unit_cost(gs, self.base_type) + resources_used {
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
                // Java increments `resourcesUsed` but never reads it again.
            }
        }

        let harvest_worker = if !free_workers.is_empty() {
            Some(free_workers.remove(0))
        } else {
            None
        };

        if let Some(harvest_worker) = harvest_worker {
            let mut closest_base: Option<Unit> = None;
            let mut closest_resource: Option<Unit> = None;
            let mut closest_distance = 0;
            for u2 in &gs.pgs().units {
                if gs.utt().unit_types[u2.type_id].is_resource {
                    let d = (u2.x - harvest_worker.x).abs() + (u2.y - harvest_worker.y).abs();
                    if closest_resource.is_none() || d < closest_distance {
                        closest_resource = Some(u2.clone());
                        closest_distance = d;
                    }
                }
            }
            closest_distance = 0;
            for u2 in &gs.pgs().units {
                if gs.utt().unit_types[u2.type_id].is_stockpile && u2.player == player {
                    let d = (u2.x - harvest_worker.x).abs() + (u2.y - harvest_worker.y).abs();
                    if closest_base.is_none() || d < closest_distance {
                        closest_base = Some(u2.clone());
                        closest_distance = d;
                    }
                }
            }

            if let (Some(resource), Some(base)) = (closest_resource.as_ref(), closest_base.as_ref())
            {
                let matches_existing = match self.layer.get_abstract_action(harvest_worker.slot) {
                    Some(AbstractAction::Harvest {
                        target,
                        base: existing_base,
                        ..
                    }) => *target == Some(resource.slot) && *existing_base == Some(base.slot),
                    _ => false,
                };
                if !matches_existing {
                    self.layer
                        .harvest(&harvest_worker, Some(resource.slot), Some(base.slot));
                }
            }
        }

        for unit in &free_workers {
            self.melee_unit_behavior(unit, player, gs);
        }
    }

    /// `LightDefense`/`HeavyDefense`/`RangedDefense.workersBehavior`: build a
    /// barracks and put every free worker on harvest duty, with no combat
    /// fallback.
    #[allow(clippy::collapsible_if)]
    fn standard_defense_workers_behavior(&mut self, workers: &[Unit], player: i32, gs: &GameState) {
        if workers.is_empty() {
            return;
        }
        let nbases = count_type(gs, player, self.base_type);
        let nbarracks = count_type(gs, player, self.barracks_type);
        let mut resources_used = 0;
        let mut free_workers: Vec<Unit> = workers.to_vec();

        let mut reserved_positions: Vec<usize> = Vec::new();
        if nbases == 0 && !free_workers.is_empty() {
            if player_resources(gs, player) >= unit_cost(gs, self.base_type) + resources_used {
                let unit = free_workers.remove(0);
                let built = if self.fixed {
                    self.layer.build_if_not_already_building_fixed(
                        &unit,
                        self.base_type,
                        unit.x,
                        unit.y,
                        &mut reserved_positions,
                        gs,
                    )
                } else {
                    self.layer.java_build_if_not_already_building(
                        &unit,
                        self.base_type,
                        unit.x,
                        unit.y,
                        &mut reserved_positions,
                        gs.pgs(),
                    );
                    true
                };
                if built {
                    resources_used += unit_cost(gs, self.base_type);
                }
            }
        }

        if nbarracks == 0 && !free_workers.is_empty() {
            if player_resources(gs, player) >= unit_cost(gs, self.barracks_type) + resources_used {
                let unit = free_workers.remove(0);
                if self.fixed {
                    self.layer.build_if_not_already_building_fixed(
                        &unit,
                        self.barracks_type,
                        unit.x,
                        unit.y,
                        &mut reserved_positions,
                        gs,
                    );
                } else {
                    self.layer.java_build_if_not_already_building(
                        &unit,
                        self.barracks_type,
                        unit.x,
                        unit.y,
                        &mut reserved_positions,
                        gs.pgs(),
                    );
                }
                // Java increments `resourcesUsed` but does not read it again.
            }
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
            if let (Some(resource), Some(base)) = (closest_resource.as_ref(), closest_base.as_ref())
            {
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

    pub fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let units = gs.pgs().units.clone();

        for unit in &units {
            if unit.type_id == self.base_type
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.base_behavior(unit, player, gs);
            }
        }

        if self.kind != DefenseKind::Worker {
            for unit in &units {
                if unit.type_id == self.barracks_type
                    && unit.player == player
                    && gs.get_action_assignment(unit).is_none()
                {
                    self.barracks_behavior(unit, player, gs);
                }
            }
        }

        for unit in &units {
            if gs.utt().unit_types[unit.type_id].can_attack
                && !gs.utt().unit_types[unit.type_id].can_harvest
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.melee_unit_behavior(unit, player, gs);
            }
        }

        let workers: Vec<Unit> = units
            .iter()
            .filter(|u| gs.utt().unit_types[u.type_id].can_harvest && u.player == player)
            .cloned()
            .collect();
        if self.kind == DefenseKind::Worker {
            self.worker_defense_workers_behavior(&workers, player, gs);
        } else {
            self.standard_defense_workers_behavior(&workers, player, gs);
        }

        Ok(self.layer.translate_actions(player, gs))
    }
}
