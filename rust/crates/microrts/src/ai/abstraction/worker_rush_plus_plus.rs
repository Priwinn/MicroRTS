//! `ai.abstraction.WorkerRushPlusPlus`.
//!
//! Verbatim port of Cleyton's variant. The `resourse` flag is intentionally
//! spelled as in Java and is only cleared when a harvest worker finds no
//! resource, the player has no resources, and no free workers remain; after
//! that the worker never harvests again. `meleeUnitBehavior` calls
//! `attack(u, null)` when no enemy exists; Java's `Attack.completed` treats a
//! null target as already dead, so the action is immediately removed. The Rust
//! port reproduces that with a sentinel slot that can never exist.

use crate::action::PlayerAction;
use crate::ai::abstraction::{AbstractAction, AbstractionLayerAI};
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, AI};
use crate::error::Result;
use crate::pathfinding::AStarPathFinder;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};

/// Java's `attack(u, null)`: `completed` is true because the null target is not
/// in the unit list.
const NULL_UNIT_SLOT: u64 = u64::MAX;

pub struct WorkerRushPlusPlus {
    layer: AbstractionLayerAI,
    utt: UnitTypeTable,
    worker_type: UnitTypeId,
    base_type: UnitTypeId,
    // Java stores `barracks` and never uses it.
    #[allow(dead_code)]
    barracks_type: UnitTypeId,
    /// Java `resourse` (sic).
    resourse: bool,
    /// `true` for `WorkerRushPlusPlusFixed`.
    fixed: bool,
}

impl WorkerRushPlusPlus {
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
        Self {
            layer: AbstractionLayerAI::from_boxed(Box::new(AStarPathFinder::default())),
            utt,
            worker_type,
            base_type,
            barracks_type,
            resourse: true,
            fixed,
        }
    }

    fn base_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        let cost = gs
            .utt()
            .get_unit_type(self.worker_type)
            .map(|t| t.cost)
            .unwrap_or(i32::MAX);
        if gs.get_player(player).is_some_and(|p| p.resources >= cost) {
            self.layer.train(unit, self.worker_type);
        }
    }

    fn melee_unit_behavior(&mut self, unit: &Unit, player: i32, gs: &GameState) {
        let mut closest_enemy = None;
        let mut closest_distance = 0;
        // Java also computes `mybase` here and never uses it.
        for u2 in &gs.pgs().units {
            if u2.player >= 0 && u2.player != player {
                let d = (u2.x - unit.x).abs() + (u2.y - unit.y).abs();
                if closest_enemy.is_none() || d < closest_distance {
                    closest_enemy = Some(u2.clone());
                    closest_distance = d;
                }
            }
        }
        if let Some(enemy) = closest_enemy {
            self.layer.attack(unit, enemy.slot);
        } else {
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

    fn workers_behavior(&mut self, workers: &[Unit], player: i32, gs: &GameState) {
        if workers.is_empty() {
            return;
        }

        let nbases = gs
            .pgs()
            .units
            .iter()
            .filter(|u| u.type_id == self.base_type && u.player == player)
            .count();
        // Java declares `resourcesUsed` and increments it after the base build,
        // but never reads it again in this method.
        let mut free_workers: Vec<Unit> = workers.to_vec();

        let mut reserved_positions: Vec<usize> = Vec::new();
        if nbases == 0 && !free_workers.is_empty() && self.resourse {
            let cost = gs
                .utt()
                .get_unit_type(self.base_type)
                .map(|t| t.cost)
                .unwrap_or(i32::MAX);
            if gs.get_player(player).is_some_and(|p| p.resources >= cost) {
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

        let harvest_worker = if !free_workers.is_empty() && self.resourse {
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
            } else if closest_resource.is_none()
                && gs.get_player(player).map(|p| p.resources).unwrap_or(0) == 0
                && free_workers.is_empty()
            {
                free_workers.push(harvest_worker);
                self.resourse = false;
            }
        }

        for unit in &free_workers {
            self.melee_unit_behavior(unit, player, gs);
        }
    }
}

impl AI for WorkerRushPlusPlus {
    fn reset(&mut self) {
        self.layer.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.utt = utt.clone();
        self.worker_type = utt.index_of_name("Worker").unwrap_or(0);
        self.base_type = utt.index_of_name("Base").unwrap_or(0);
        self.barracks_type = utt.index_of_name("Barracks").unwrap_or(0);
        self.layer.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let units = gs.pgs().units.clone();

        for unit in &units {
            if unit.type_id == self.base_type
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.base_behavior(unit, player, gs);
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
        self.workers_behavior(&workers, player, gs);

        Ok(self.layer.translate_actions(player, gs))
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            layer: AbstractionLayerAI::from_boxed(Box::new(AStarPathFinder::default())),
            utt: self.utt.clone(),
            worker_type: self.worker_type,
            base_type: self.base_type,
            barracks_type: self.barracks_type,
            resourse: true,
            fixed: self.fixed,
        })
    }

    fn name(&self) -> &'static str {
        "WorkerRushPlusPlus"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![ParameterSpecification::new(
            "PathFinding",
            ParameterType::String,
            ParameterValue::String("AStar".to_string()),
        )]
    }
}

/// `WorkerRushPlusPlus` with the corrected building-position search; the
/// `resourse` strategy quirk is unchanged.
pub struct WorkerRushPlusPlusFixed {
    inner: WorkerRushPlusPlus,
}

impl WorkerRushPlusPlusFixed {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self {
            inner: WorkerRushPlusPlus::new_fixed(utt),
        }
    }
}

impl AI for WorkerRushPlusPlusFixed {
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
            inner: WorkerRushPlusPlus::with_fixed(self.inner.utt.clone(), true),
        })
    }

    fn name(&self) -> &'static str {
        "WorkerRushPlusPlusFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }
}
