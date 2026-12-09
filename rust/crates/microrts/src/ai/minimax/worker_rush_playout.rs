//! Faithful playout policy for `ABCD`/`IDABCD`.
//!
//! Java's ABCD constructor passes `new WorkerRush(utt, new AStarPathFinding())`
//! to the search and clones it for both players at every leaf. This module
//! ports that exact `WorkerRush` behavior locally so the minimax family does
//! not depend on the simplified strategic controllers in `ai.abstraction`.
//! The surrounding abstraction layer and A* are shared; the worker/free-worker
//! fallback below is the part that matters for long playouts.

use std::rc::Rc;
use std::sync::Arc;

use crate::action::{ResourceUsage, UnitAction};
use crate::ai::abstraction::{AbstractAction, AbstractionLayerAI};
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, AI};
use crate::error::Result;
use crate::pathfinding::PathFinderKind;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};
use crate::PlayerAction;

pub struct WorkerRushPlayout {
    layer: AbstractionLayerAI,
    /// Java stores a plain `UnitTypeTable` reference and shares it between
    /// clones. An `Arc` gives the same immutable sharing without copying the
    /// type table (and its seven `UnitType` strings/Vecs) per leaf.
    utt: Arc<UnitTypeTable>,
    worker_type: Option<UnitTypeId>,
    base_type: Option<UnitTypeId>,
    // Per-instance scratch reused across the (many) per-cycle get_action calls
    // of one playout. Java allocates temporary lists here; reusing them keeps
    // the policy allocation-light without changing the produced actions.
    worker_indices: Vec<usize>,
    free_worker_indices: Vec<usize>,
    reserved_positions: Vec<usize>,
    desires: Vec<(Unit, UnitAction)>,
    usage: ResourceUsage,
}

impl WorkerRushPlayout {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::from_arc(Arc::new(utt))
    }

    fn from_arc(utt: Arc<UnitTypeTable>) -> Self {
        let worker_type = utt.index_of_name("Worker");
        let base_type = utt.index_of_name("Base");
        Self {
            layer: AbstractionLayerAI::from_boxed(PathFinderKind::AStar.make()),
            utt,
            worker_type,
            base_type,
            worker_indices: Vec::new(),
            free_worker_indices: Vec::new(),
            reserved_positions: Vec::new(),
            desires: Vec::new(),
            usage: ResourceUsage::default(),
        }
    }

    /// Cheap independent playout controller: shares the immutable unit type
    /// table and the A* scratch (like Java's `WorkerRush.clone()`) and starts
    /// with an empty abstract-action map and scratch buffers.
    pub(crate) fn clone_playout(&self) -> Self {
        Self {
            layer: AbstractionLayerAI {
                actions: Vec::new(),
                pf: Rc::clone(&self.layer.pf),
            },
            utt: Arc::clone(&self.utt),
            worker_type: self.worker_type,
            base_type: self.base_type,
            worker_indices: Vec::new(),
            free_worker_indices: Vec::new(),
            reserved_positions: Vec::new(),
            desires: Vec::new(),
            usage: ResourceUsage::default(),
        }
    }

    fn type_is(&self, unit: &Unit, type_id: Option<UnitTypeId>) -> bool {
        type_id.is_some_and(|id| unit.type_id == id)
    }

    fn type_can_attack(&self, unit: &Unit) -> bool {
        self.utt
            .get_unit_type(unit.type_id)
            .is_some_and(|t| t.can_attack)
    }

    fn type_can_harvest(&self, unit: &Unit) -> bool {
        self.utt
            .get_unit_type(unit.type_id)
            .is_some_and(|t| t.can_harvest)
    }

    fn type_is_resource(&self, unit: &Unit) -> bool {
        self.utt
            .get_unit_type(unit.type_id)
            .is_some_and(|t| t.is_resource)
    }

    fn type_is_stockpile(&self, unit: &Unit) -> bool {
        self.utt
            .get_unit_type(unit.type_id)
            .is_some_and(|t| t.is_stockpile)
    }

    fn cost(&self, type_id: Option<UnitTypeId>) -> i32 {
        type_id
            .and_then(|id| self.utt.get_unit_type(id))
            .map(|t| t.cost)
            .unwrap_or(i32::MAX)
    }

    fn base_behavior(&mut self, unit: &Unit, resources: i32) {
        let Some(worker_type) = self.worker_type else {
            return;
        };
        if resources >= self.cost(self.worker_type) {
            self.layer.train(unit, worker_type);
        }
    }

    /// Returns the closest enemy by manhattan distance. Ties keep the first
    /// unit in `pgs.units` order, exactly like the value-returning version
    /// this replaces; only the needless `Unit` copy is gone.
    fn closest_enemy<'a>(gs: &'a GameState, unit: &Unit, player: i32) -> Option<&'a Unit> {
        let mut closest: Option<&Unit> = None;
        let mut closest_distance = 0;
        for other in &gs.pgs().units {
            if other.player >= 0 && other.player != player {
                let distance = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                if closest.is_none() || distance < closest_distance {
                    closest = Some(other);
                    closest_distance = distance;
                }
            }
        }
        closest
    }

    fn melee_behavior(&mut self, gs: &GameState, player: i32, unit: &Unit) {
        if let Some(enemy) = Self::closest_enemy(gs, unit, player) {
            self.layer.attack(unit, enemy.slot);
        }
    }

    fn workers_behavior(&mut self, gs: &GameState, player: i32, workers: &[usize]) {
        if workers.is_empty() {
            return;
        }
        let pgs = gs.pgs();
        let resources = gs.get_player(player).map(|p| p.resources).unwrap_or(0);
        self.free_worker_indices.clear();
        self.free_worker_indices.extend_from_slice(workers);
        self.reserved_positions.clear();

        let nbases = pgs
            .units
            .iter()
            .filter(|u| u.player == player && self.type_is(u, self.base_type))
            .count();

        if nbases == 0 && !self.free_worker_indices.is_empty() {
            let base_cost = self.cost(self.base_type);
            // `resourcesUsed` is always zero here: WorkerRush only builds a base.
            if resources >= base_cost {
                let unit_index = self.free_worker_indices.remove(0);
                if let Some(base_type) = self.base_type {
                    let unit = &pgs.units[unit_index];
                    self.layer.build_if_not_already_building(
                        unit,
                        base_type,
                        unit.x,
                        unit.y,
                        &mut self.reserved_positions,
                        pgs,
                    );
                }
            }
        }

        let harvest_index = if self.free_worker_indices.is_empty() {
            None
        } else {
            Some(self.free_worker_indices.remove(0))
        };

        if let Some(worker_index) = harvest_index {
            let worker = &pgs.units[worker_index];
            let mut closest_base: Option<&Unit> = None;
            let mut closest_resource: Option<&Unit> = None;
            let mut closest_distance = 0;
            for other in &pgs.units {
                if self.type_is_resource(other) {
                    let distance = (other.x - worker.x).abs() + (other.y - worker.y).abs();
                    if closest_resource.is_none() || distance < closest_distance {
                        closest_resource = Some(other);
                        closest_distance = distance;
                    }
                }
            }
            closest_distance = 0;
            for other in &pgs.units {
                if self.type_is_stockpile(other) && other.player == player {
                    let distance = (other.x - worker.x).abs() + (other.y - worker.y).abs();
                    if closest_base.is_none() || distance < closest_distance {
                        closest_base = Some(other);
                        closest_distance = distance;
                    }
                }
            }

            let mut harvest_worker_free = true;
            if worker.resources > 0 {
                if let Some(base) = closest_base {
                    let already = matches!(
                        self.layer.get_abstract_action(worker.slot),
                        Some(AbstractAction::Harvest { base: Some(slot), .. }) if *slot == base.slot
                    );
                    if !already {
                        self.layer.harvest(worker, None, Some(base.slot));
                    }
                    harvest_worker_free = false;
                }
            } else if let (Some(resource), Some(base)) = (closest_resource, closest_base) {
                let already = matches!(
                    self.layer.get_abstract_action(worker.slot),
                    Some(AbstractAction::Harvest { target: Some(target), base: Some(base_slot), .. })
                        if *target == resource.slot && *base_slot == base.slot
                );
                if !already {
                    self.layer
                        .harvest(worker, Some(resource.slot), Some(base.slot));
                }
                harvest_worker_free = false;
            }

            if harvest_worker_free {
                self.free_worker_indices.push(worker_index);
            }
        }

        let mut index = 0;
        while index < self.free_worker_indices.len() {
            let unit_index = self.free_worker_indices[index];
            let unit = &pgs.units[unit_index];
            self.melee_behavior(gs, player, unit);
            index += 1;
        }
    }

    /// Allocation-light equivalent of `AbstractionLayerAI::translate_actions`,
    /// writing into a caller-owned `PlayerAction` so its vectors can be reused.
    ///
    /// The abstract-action bookkeeping (completion, removal order, execution and
    /// resource usage accumulation) is identical; only the temporary
    /// `ResourceUsage`/desire vectors are reused and per-command resource usage
    /// is computed as an `ActionReservation` instead of allocating a
    /// `ResourceUsage` twice per command. The base resource usage is rebuilt
    /// in-place with the same assignment order as `GameState::get_resource_usage`.
    fn translate_actions_into(&mut self, player: i32, gs: &GameState, out: &mut PlayerAction) {
        let pgs = gs.pgs();
        self.usage.positions_used.clear();
        self.usage.resources_used = [0; 2];
        self.desires.clear();

        let mut index = 0;
        while index < self.layer.actions.len() {
            let slot = self.layer.actions[index].0;
            let Some(unit) = pgs.get_unit_by_slot(slot).cloned() else {
                self.layer.actions.remove(index);
                continue;
            };
            if self.layer.actions[index].1.completed(gs) {
                self.layer.actions.remove(index);
                continue;
            }
            if gs.get_action_assignment(&unit).is_none() {
                if let Some(action) = self.layer.actions[index].1.execute(gs, &mut self.usage) {
                    let reservation = action.reservation(&unit, pgs, gs.utt());
                    self.usage.merge_reservation(&reservation);
                    self.desires.push((unit, action));
                }
            }
            index += 1;
        }

        out.r.positions_used.clear();
        out.r.resources_used = [0; 2];
        for assignment in &gs.unit_actions {
            let Some(unit) = pgs.get_unit_by_slot(assignment.slot) else {
                continue;
            };
            let reservation = assignment.action.reservation(unit, pgs, gs.utt());
            out.r.merge_reservation(&reservation);
        }
        for (unit, action) in self.desires.drain(..) {
            let reservation = action.reservation(&unit, pgs, gs.utt());
            if out
                .resource_usage()
                .consistent_with_reservation(&reservation, pgs)
            {
                out.add_unit_action(unit, action);
                out.r.merge_reservation(&reservation);
            }
        }
        out.fill_with_nones(gs, player, 10);
    }

    /// Same actions as `AI::get_action`, but fills `out` and reuses its
    /// allocations. Used by the built-in ABCD/IDABCD playout loop, which
    /// issues (and then recycles) one `PlayerAction` per player per cycle.
    pub(crate) fn get_action_into(
        &mut self,
        player: i32,
        gs: &GameState,
        out: &mut PlayerAction,
    ) -> Result<()> {
        out.actions.clear();
        out.r.positions_used.clear();
        out.r.resources_used = [0; 2];

        let resources = gs.get_player(player).map(|p| p.resources).unwrap_or(0);
        for unit in &gs.pgs().units {
            if self.type_is(unit, self.base_type)
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.base_behavior(unit, resources);
            }
        }

        for unit in &gs.pgs().units {
            if self.type_can_attack(unit)
                && !self.type_can_harvest(unit)
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.melee_behavior(gs, player, unit);
            }
        }

        self.worker_indices.clear();
        for (unit_index, unit) in gs.pgs().units.iter().enumerate() {
            if unit.player == player && self.type_can_harvest(unit) {
                self.worker_indices.push(unit_index);
            }
        }
        let workers = std::mem::take(&mut self.worker_indices);
        self.workers_behavior(gs, player, &workers);
        self.worker_indices = workers;

        self.translate_actions_into(player, gs, out);
        Ok(())
    }
}

impl AI for WorkerRushPlayout {
    fn reset(&mut self) {
        self.layer.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.utt = Arc::new(utt.clone());
        self.worker_type = utt.index_of_name("Worker");
        self.base_type = utt.index_of_name("Base");
        self.layer.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let mut action = PlayerAction::new();
        self.get_action_into(player, gs, &mut action)?;
        Ok(action)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_playout())
    }

    fn name(&self) -> &'static str {
        "WorkerRush"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![ParameterSpecification::new(
            "PathFinding",
            ParameterType::String,
            ParameterValue::String("AStarPathFinding".to_string()),
        )]
    }
}
