//! Faithful `ai.abstraction.WorkerRush` used as AHTN's default playout AI.
//!
//! The crate's shared `RushAI` is a generalized port used by the external
//! controller registry. AHTN needs the exact Java WorkerRush behavior because
//! its search is only as faithful as the playout policy: in particular, Java
//! falls back to attacking with the reserved harvest worker when there is no
//! reachable base/resource. The shared port leaves a stale `Harvest` abstract
//! action in that situation, which changes AHTN's playout evaluations in late
//! games. This module keeps the correction local to AHTN.

use crate::ai::abstraction::{AbstractAction, AbstractionLayerAI};
use crate::ai::{ParameterSpecification, AI};
use crate::error::Result;
use crate::pathfinding::AStarPathFinder;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};
use crate::PlayerAction;

/// Java `ai.abstraction.WorkerRush`.
pub struct JavaWorkerRush {
    layer: AbstractionLayerAI,
    utt: UnitTypeTable,
    worker_type: UnitTypeId,
    base_type: UnitTypeId,
}

impl JavaWorkerRush {
    pub fn new(utt: UnitTypeTable) -> Self {
        let worker_type = utt.index_of_name("Worker").unwrap_or(0);
        let base_type = utt.index_of_name("Base").unwrap_or(0);
        JavaWorkerRush {
            layer: AbstractionLayerAI::from_boxed(Box::new(AStarPathFinder::default())),
            utt,
            worker_type,
            base_type,
        }
    }

    fn base_behavior(&mut self, gs: &GameState, player: i32, unit: &Unit) {
        let cost = self
            .utt
            .get_unit_type(self.worker_type)
            .map(|unit_type| unit_type.cost)
            .unwrap_or(i32::MAX);
        if gs
            .get_player(player)
            .is_some_and(|player| player.resources >= cost)
        {
            self.layer.train(unit, self.worker_type);
        }
    }

    fn closest_enemy<'a>(&self, gs: &'a GameState, unit: &Unit, player: i32) -> Option<&'a Unit> {
        let mut closest = None;
        let mut closest_distance = 0;
        for other in &gs.pgs().units {
            if other.player < 0 || other.player == player {
                continue;
            }
            let distance = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            if closest.is_none() || distance < closest_distance {
                closest = Some(other);
                closest_distance = distance;
            }
        }
        closest
    }

    fn melee_behavior(&mut self, gs: &GameState, player: i32, unit: &Unit) {
        if let Some(enemy) = self.closest_enemy(gs, unit, player) {
            self.layer.attack(unit, enemy.slot);
        }
    }

    fn closest_resource<'a>(&self, gs: &'a GameState, unit: &Unit) -> Option<&'a Unit> {
        let mut closest = None;
        let mut closest_distance = 0;
        for other in &gs.pgs().units {
            if !self
                .utt
                .get_unit_type(other.type_id)
                .is_some_and(|unit_type| unit_type.is_resource)
            {
                continue;
            }
            let distance = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            if closest.is_none() || distance < closest_distance {
                closest = Some(other);
                closest_distance = distance;
            }
        }
        closest
    }

    fn closest_base<'a>(&self, gs: &'a GameState, unit: &Unit, player: i32) -> Option<&'a Unit> {
        let mut closest = None;
        let mut closest_distance = 0;
        for other in &gs.pgs().units {
            if other.player != player {
                continue;
            }
            if !self
                .utt
                .get_unit_type(other.type_id)
                .is_some_and(|unit_type| unit_type.is_stockpile)
            {
                continue;
            }
            let distance = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            if closest.is_none() || distance < closest_distance {
                closest = Some(other);
                closest_distance = distance;
            }
        }
        closest
    }

    fn workers_behavior(&mut self, gs: &GameState, player: i32, workers: &[Unit]) {
        if workers.is_empty() {
            return;
        }
        let resources = gs.get_player(player).map(|p| p.resources).unwrap_or(0);
        let base_cost = self
            .utt
            .get_unit_type(self.base_type)
            .map(|unit_type| unit_type.cost)
            .unwrap_or(i32::MAX);
        let mut nbases = 0;
        for unit in &gs.pgs().units {
            if unit.player == player && unit.type_id == self.base_type {
                nbases += 1;
            }
        }
        let mut free = workers.to_vec();
        let mut reserved_positions = Vec::new();

        if nbases == 0 && !free.is_empty() && resources >= base_cost {
            let unit = free.remove(0);
            self.layer.build_if_not_already_building(
                &unit,
                self.base_type,
                unit.x,
                unit.y,
                &mut reserved_positions,
                gs.pgs(),
            );
        }

        let harvest_worker = if free.is_empty() {
            None
        } else {
            Some(free.remove(0))
        };

        if let Some(harvest_worker) = harvest_worker {
            let closest_base = self.closest_base(gs, &harvest_worker, player);
            let closest_resource = self.closest_resource(gs, &harvest_worker);
            let mut harvest_worker_free = true;

            if harvest_worker.resources > 0 {
                if let Some(base) = closest_base {
                    let already = matches!(
                        self.layer.get_abstract_action(harvest_worker.slot),
                        Some(AbstractAction::Harvest { base: Some(current), .. }) if *current == base.slot
                    );
                    if !already {
                        self.layer.harvest(&harvest_worker, None, Some(base.slot));
                    }
                    harvest_worker_free = false;
                }
            } else if let (Some(resource), Some(base)) = (closest_resource, closest_base) {
                let already = matches!(
                    self.layer.get_abstract_action(harvest_worker.slot),
                    Some(AbstractAction::Harvest {
                        target: Some(current_target),
                        base: Some(current_base),
                        ..
                    }) if *current_target == resource.slot && *current_base == base.slot
                );
                if !already {
                    self.layer
                        .harvest(&harvest_worker, Some(resource.slot), Some(base.slot));
                }
                harvest_worker_free = false;
            }

            if harvest_worker_free {
                // Java puts the reserved worker back in `freeWorkers` and
                // falls through to `meleeUnitBehavior`. This also replaces a
                // stale `Harvest` action after the base is destroyed.
                free.push(harvest_worker);
            }
        }

        for unit in free {
            self.melee_behavior(gs, player, &unit);
        }
    }
}

impl AI for JavaWorkerRush {
    fn reset(&mut self) {
        self.layer.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.utt = utt.clone();
        self.worker_type = self.utt.index_of_name("Worker").unwrap_or(0);
        self.base_type = self.utt.index_of_name("Base").unwrap_or(0);
        self.layer.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        // Iterate the live unit list; mutating `self` does not conflict with
        // borrowing `gs`, and this is called once per simulated game cycle.
        let units = &gs.pgs().units;
        for unit in units {
            if unit.type_id == self.base_type
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.base_behavior(gs, player, unit);
            }
        }
        for unit in units {
            let can_attack = self
                .utt
                .get_unit_type(unit.type_id)
                .is_some_and(|unit_type| unit_type.can_attack);
            let can_harvest = self
                .utt
                .get_unit_type(unit.type_id)
                .is_some_and(|unit_type| unit_type.can_harvest);
            if can_attack
                && !can_harvest
                && unit.player == player
                && gs.get_action_assignment(unit).is_none()
            {
                self.melee_behavior(gs, player, unit);
            }
        }
        let mut workers = Vec::new();
        for unit in units {
            let can_harvest = self
                .utt
                .get_unit_type(unit.type_id)
                .is_some_and(|unit_type| unit_type.can_harvest);
            if can_harvest && unit.player == player {
                workers.push(unit.clone());
            }
        }
        self.workers_behavior(gs, player, &workers);
        Ok(self.layer.translate_actions(player, gs))
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(JavaWorkerRush::new(self.utt.clone()))
    }

    fn name(&self) -> &'static str {
        "WorkerRush"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        Vec::new()
    }
}
