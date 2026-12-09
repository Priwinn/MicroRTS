//! Verbatim Java behavior shared by `WorkerRush`, `LightRush`, `HeavyRush`,
//! `RangedRush`, and their partial-observability subclasses.
//!
//! The four rush classes in `ai.abstraction` differ only in their combat unit
//! type and in whether the worker behavior uses a single harvest worker
//! (`WorkerRush`) or all free workers (`LightRush`/`HeavyRush`/`RangedRush`).
//! This module reproduces that logic exactly, including the `null`-target
//! attack fallbacks and the Java build-position bug. The `explore` flag turns
//! the `meleeUnitBehavior` override of the `partialobservability` package on or
//! off; with it off the behavior is the plain Java rush class.

use crate::action::PlayerAction;
use crate::ai::abstraction::{AbstractAction, AbstractionLayerAI};
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue};
use crate::error::Result;
use crate::pathfinding::AStarPathFinder;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RushKind {
    Worker,
    Light,
    Heavy,
    Ranged,
}

impl RushKind {
    fn combat_type(self) -> Option<&'static str> {
        match self {
            RushKind::Worker => None,
            RushKind::Light => Some("Light"),
            RushKind::Heavy => Some("Heavy"),
            RushKind::Ranged => Some("Ranged"),
        }
    }
}

pub(crate) fn count_type(gs: &GameState, player: i32, type_id: UnitTypeId) -> usize {
    gs.pgs()
        .units
        .iter()
        .filter(|u| u.player == player && u.type_id == type_id)
        .count()
}

pub(crate) fn player_resources(gs: &GameState, player: i32) -> i32 {
    gs.get_player(player).map(|p| p.resources).unwrap_or(0)
}

pub(crate) fn unit_cost(gs: &GameState, type_id: UnitTypeId) -> i32 {
    gs.utt()
        .get_unit_type(type_id)
        .map(|t| t.cost)
        .unwrap_or(i32::MAX)
}

fn closest_enemy(gs: &GameState, unit: &Unit, player: i32) -> Option<Unit> {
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

pub(crate) struct RushBase {
    layer: AbstractionLayerAI,
    utt: UnitTypeTable,
    kind: RushKind,
    worker_type: UnitTypeId,
    base_type: UnitTypeId,
    barracks_type: UnitTypeId,
    combat_type: Option<UnitTypeId>,
    /// `true` for the `*Fixed` wrappers: corrected building-position search.
    fixed: bool,
}

impl RushBase {
    pub fn new(utt: UnitTypeTable, kind: RushKind) -> Self {
        Self::with_fixed(utt, kind, false)
    }

    pub fn new_fixed(utt: UnitTypeTable, kind: RushKind) -> Self {
        Self::with_fixed(utt, kind, true)
    }

    fn with_fixed(utt: UnitTypeTable, kind: RushKind, fixed: bool) -> Self {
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
            // WorkerRush.baseBehavior: train workers non-stop.
            RushKind::Worker => {
                if player_resources(gs, player) >= unit_cost(gs, self.worker_type) {
                    self.layer.train(unit, self.worker_type);
                }
            }
            // LightRush/HeavyRush/RangedRush.baseBehavior: train until one.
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

    /// Java's `meleeUnitBehavior`. The PO subclasses override it to move to the
    /// nearest non-observable cell when no enemy is visible.
    fn melee_unit_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState, explore: bool) {
        if let Some(enemy) = closest_enemy(gs, unit, player) {
            self.layer.attack(unit, enemy.slot);
        } else if explore {
            if let Some(observer) = gs.partial_observer() {
                // Explore: nearest non-observable cell by squared Euclidean
                // distance, scanning rows (y) then columns (x) like Java.
                let mut closest_x = 0;
                let mut closest_y = 0;
                let mut closest_distance = -1;
                for i in 0..gs.pgs().height() {
                    for j in 0..gs.pgs().width() {
                        if !gs.observable_in_po(observer, j, i) {
                            let d = (unit.x - j) * (unit.x - j) + (unit.y - i) * (unit.y - i);
                            if closest_distance == -1 || d < closest_distance {
                                closest_x = j;
                                closest_y = i;
                                closest_distance = d;
                            }
                        }
                    }
                }
                if closest_distance != -1 {
                    self.layer.move_to(unit, closest_x, closest_y);
                }
            }
        }
    }

    fn harvest_with_free_workers(
        &mut self,
        free: &[Unit],
        player: i32,
        gs: &GameState,
        explore: bool,
    ) {
        let mut still_free_workers: Vec<Unit> = Vec::new();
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

            let mut worker_still_free = true;
            if unit.resources > 0 {
                if let Some(base) = closest_base.as_ref() {
                    let matches_existing = match self.layer.get_abstract_action(unit.slot) {
                        Some(AbstractAction::Harvest {
                            base: existing_base,
                            ..
                        }) => *existing_base == Some(base.slot),
                        _ => false,
                    };
                    if !matches_existing {
                        self.layer.harvest(unit, None, Some(base.slot));
                    }
                    worker_still_free = false;
                }
            } else if let (Some(resource), Some(base)) =
                (closest_resource.as_ref(), closest_base.as_ref())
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
                worker_still_free = false;
            }

            if worker_still_free {
                still_free_workers.push(unit.clone());
            }
        }

        for unit in &still_free_workers {
            self.melee_unit_behavior(unit, player, gs, explore);
        }
    }

    /// `WorkerRush.workersBehavior`: exactly one harvest worker.
    #[allow(clippy::collapsible_if)]
    fn worker_rush_workers_behavior(
        &mut self,
        workers: &[Unit],
        player: i32,
        gs: &GameState,
        explore: bool,
    ) {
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
                // Java increments `resourcesUsed` here but never reads it
                // again in WorkerRush.workersBehavior.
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

            let mut harvest_worker_free = true;
            if harvest_worker.resources > 0 {
                if let Some(base) = closest_base.as_ref() {
                    let matches_existing = match self.layer.get_abstract_action(harvest_worker.slot)
                    {
                        Some(AbstractAction::Harvest {
                            base: existing_base,
                            ..
                        }) => *existing_base == Some(base.slot),
                        _ => false,
                    };
                    if !matches_existing {
                        self.layer.harvest(&harvest_worker, None, Some(base.slot));
                    }
                    harvest_worker_free = false;
                }
            } else if let (Some(resource), Some(base)) =
                (closest_resource.as_ref(), closest_base.as_ref())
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
                harvest_worker_free = false;
            }

            if harvest_worker_free {
                free_workers.push(harvest_worker);
            }
        }

        for unit in &free_workers {
            self.melee_unit_behavior(unit, player, gs, explore);
        }
    }

    /// `LightRush`/`HeavyRush`/`RangedRush.workersBehavior`.
    #[allow(clippy::collapsible_if)]
    fn standard_workers_behavior(
        &mut self,
        workers: &[Unit],
        player: i32,
        gs: &GameState,
        explore: bool,
    ) {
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
                // Java increments `resourcesUsed` here but does not read it
                // again before returning.
            }
        }

        self.harvest_with_free_workers(&free_workers, player, gs, explore);
    }

    pub fn get_action(
        &mut self,
        player: i32,
        gs: &GameState,
        explore: bool,
    ) -> Result<PlayerAction> {
        let units = gs.pgs().units.clone();

        for unit in &units {
            if unit.type_id == self.base_type
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.base_behavior(unit, player, gs);
            }
        }

        if self.kind != RushKind::Worker {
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
                self.melee_unit_behavior(unit, player, gs, explore);
            }
        }

        let workers: Vec<Unit> = units
            .iter()
            .filter(|u| gs.utt().unit_types[u.type_id].can_harvest && u.player == player)
            .cloned()
            .collect();
        if self.kind == RushKind::Worker {
            self.worker_rush_workers_behavior(&workers, player, gs, explore);
        } else {
            self.standard_workers_behavior(&workers, player, gs, explore);
        }

        Ok(self.layer.translate_actions(player, gs))
    }
}
