//! `ai.configurablescript.BasicExpandedConfigurableScript`.
//!
//! This is the configurable script used by Tiamat's 300-script portfolio.  It is
//! an abstraction-layer AI, but its `reset()` is the empty override from Java's
//! `ConfigurableScript` (it does *not* clear the abstraction action map).  That
//! detail matters because Tiamat calls `getAction` on the same script object
//! several times per decision.

use std::sync::Arc;

use crate::ai::abstraction::{
    shared_path_finder, AbstractAction, AbstractionLayerAI, SharedPathFinder,
};
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, AI};
use crate::error::{Error, Result};
use crate::pathfinding::AStarPathFinder;
use crate::pgs::PhysicalGameState;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};
use crate::PlayerAction;

use super::parameters::Parameters;

/// Enum order is significant: Java's `EnumMap` iterates in declaration order,
/// and `BasicExpandedConfigurableScript.toString()` (used as the SSS cache key)
/// follows that order.
pub(crate) const UNITTYPE: usize = 0;
pub(crate) const STRATEGY: usize = 1;
pub(crate) const NBASESEXPAND: usize = 2;
pub(crate) const NBARRACKSEXPAND: usize = 3;
pub(crate) const NUNITSATTACK: usize = 4;
pub(crate) const FORMATIONRADIUS: usize = 5;
pub(crate) const REACTIVERADIUS: usize = 6;
pub(crate) const DEFENSERADIOUS: usize = 7;
pub(crate) const NUNITSHARVEST: usize = 8;

pub(crate) const BASE_RESOURCE_RADIUS: i32 = 8;

pub struct BasicExpandedConfigurableScript {
    pub(crate) abstraction: AbstractionLayerAI,
    pub(crate) utt: Arc<UnitTypeTable>,
    pub(crate) parameters_values: Parameters,

    pub(crate) worker_type: UnitTypeId,
    pub(crate) light_type: UnitTypeId,
    pub(crate) heavy_type: UnitTypeId,
    pub(crate) ranged_type: UnitTypeId,
    pub(crate) resource_type: UnitTypeId,
    pub(crate) base_type: UnitTypeId,
    pub(crate) barracks_type: UnitTypeId,

    pub(crate) resources_used: i32,
    pub(crate) nbases: i32,
    pub(crate) nbarracks: i32,
    pub(crate) nresources: i32,
    pub(crate) ownresources: i32,
    pub(crate) abandonedbases: i32,
    pub(crate) freeresources: i32,
    pub(crate) nworkers: i32,
    pub(crate) nmelees: i32,
    pub(crate) nlight: i32,
    pub(crate) nheavy: i32,
    pub(crate) nranged: i32,

    /// Present on the Java object but never used for decisions.  Kept so the
    /// object layout documents the quirk.
    pub(crate) strategy: i32,
    pub(crate) n_bases_expand: i32,
    pub(crate) n_barracks_expand: i32,
    pub(crate) n_units_attack: i32,
    pub(crate) formation_radius: i32,
    pub(crate) defense_radius: i32,
    pub(crate) reactive_radius: i32,
    pub(crate) n_units_harvest: i32,
    pub(crate) n_unit_type: i32,

    pub(crate) choices: [i32; 9],
}

impl BasicExpandedConfigurableScript {
    pub fn new(utt: Arc<UnitTypeTable>) -> Self {
        Self::new_bare(utt, shared_path_finder(AStarPathFinder::default()))
            .expect("Tiamat requires the standard microRTS unit type table")
    }

    pub fn new_with_path_finder(utt: Arc<UnitTypeTable>, pf: SharedPathFinder) -> Self {
        Self::new_bare(utt, pf).expect("Tiamat requires the standard microRTS unit type table")
    }

    fn new_bare(utt: Arc<UnitTypeTable>, pf: SharedPathFinder) -> Result<Self> {
        let parameters_values = Parameters::new(&utt)?;
        Ok(BasicExpandedConfigurableScript {
            abstraction: AbstractionLayerAI::with_shared_path_finder(pf),
            worker_type: parameters_values.worker,
            light_type: parameters_values.light,
            heavy_type: parameters_values.heavy,
            ranged_type: parameters_values.ranged,
            resource_type: parameters_values.resource,
            base_type: parameters_values.base_type(&utt)?,
            barracks_type: parameters_values.barracks_type(&utt)?,
            utt,
            parameters_values,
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
            strategy: 0,
            n_bases_expand: 0,
            n_barracks_expand: 0,
            n_units_attack: 0,
            formation_radius: 0,
            defense_radius: 0,
            reactive_radius: 0,
            n_units_harvest: 0,
            n_unit_type: 0,
            choices: [0; 9],
        })
    }

    /// Java's 11-argument constructor.  Argument order is identical:
    /// strategy, bases, barracks, units-attack, formation, defense, reactive,
    /// harvest, unit-type-choice.
    #[allow(clippy::too_many_arguments)]
    pub fn with_config(
        utt: Arc<UnitTypeTable>,
        pf: SharedPathFinder,
        strategy: i32,
        n_bases_expand: i32,
        n_barracks_expand: i32,
        n_units_attack: i32,
        formation_radius: i32,
        defense_radius: i32,
        reactive_radius: i32,
        n_units_harvest: i32,
        n_unit_type: i32,
    ) -> Result<Self> {
        let mut script = Self::new_bare(utt, pf)?;
        script.strategy = strategy;
        script.n_bases_expand = n_bases_expand;
        script.n_barracks_expand = n_barracks_expand;
        script.n_units_attack = n_units_attack;
        script.formation_radius = formation_radius;
        script.defense_radius = defense_radius;
        script.reactive_radius = reactive_radius;
        script.n_units_harvest = n_units_harvest;
        script.n_unit_type = n_unit_type;

        script.choices[UNITTYPE] = n_unit_type;
        script.choices[STRATEGY] = strategy;
        script.choices[NBASESEXPAND] = n_bases_expand;
        script.choices[NBARRACKSEXPAND] = n_barracks_expand;
        script.choices[NUNITSATTACK] = n_units_attack;
        script.choices[FORMATIONRADIUS] = formation_radius;
        script.choices[REACTIVERADIUS] = reactive_radius;
        script.choices[DEFENSERADIOUS] = defense_radius;
        script.choices[NUNITSHARVEST] = n_units_harvest;
        Ok(script)
    }

    /// Exact `BasicExpandedConfigurableScript.toString()` rendering.  Tiamat's
    /// SSS layer keys its action cache by this string.
    pub fn java_to_string(&self) -> String {
        format!(
            "BasicExpandedConfigurableScript({},{},{},{},{},{},{},{},{},)",
            self.choices[UNITTYPE],
            self.choices[STRATEGY],
            self.choices[NBASESEXPAND],
            self.choices[NBARRACKSEXPAND],
            self.choices[NUNITSATTACK],
            self.choices[FORMATIONRADIUS],
            self.choices[REACTIVERADIUS],
            self.choices[DEFENSERADIOUS],
            self.choices[NUNITSHARVEST]
        )
    }

    pub(crate) fn unit_type_list(&self) -> Vec<i32> {
        self.parameters_values
            .options(self.choices[UNITTYPE])
            .map(|values| values.to_vec())
            .unwrap_or_default()
    }

    pub(crate) fn attack_range(&self, unit: &Unit) -> i32 {
        self.utt
            .get_unit_type(unit.type_id)
            .map(|unit_type| unit_type.attack_range)
            .unwrap_or(1)
    }

    pub(crate) fn validation_move(
        &mut self,
        unit: &Unit,
        target: Option<&Unit>,
        gs: &GameState,
    ) -> bool {
        let Some(target) = target else {
            // Java dereferences a null target here.  Returning false is the
            // safe equivalent used by this port (see README/header quirks).
            return false;
        };
        let target_position = target.x + target.y * gs.pgs().width();
        let range = self.attack_range(unit);
        let action = self
            .abstraction
            .pf
            .borrow_mut()
            .find_path_to_position_in_range(unit, target_position as usize, range, gs, None);
        action.is_some_and(|action| gs.is_unit_action_allowed(unit, &action))
    }

    /// Java `bec.attack(u, null)` creates an `Attack` with a null target and
    /// later throws a NullPointerException.  A sentinel slot lets
    /// `AbstractAction::Attack::completed` report the action as complete, so the
    /// port degrades to "no action" instead of panicking.
    pub(crate) fn attack_or_null(&mut self, unit: &Unit, target: Option<&Unit>) {
        let target_slot = target.map(|unit| unit.slot).unwrap_or(u64::MAX);
        self.abstraction.attack(unit, target_slot);
    }

    pub(crate) fn harvest_if_changed(&mut self, unit: &Unit, target: &Unit, base: &Unit) {
        let unchanged = matches!(
            self.abstraction.get_abstract_action(unit.slot),
            Some(AbstractAction::Harvest {
                target: current_target,
                base: current_base,
                ..
            }) if *current_target == Some(target.slot) && *current_base == Some(base.slot)
        );
        if !unchanged {
            self.abstraction
                .harvest(unit, Some(target.slot), Some(base.slot));
        }
    }

    pub(crate) fn find_closest<F>(
        &self,
        from: &Unit,
        pgs: &PhysicalGameState,
        predicate: F,
    ) -> Option<Unit>
    where
        F: Fn(&Unit) -> bool,
    {
        let mut closest: Option<Unit> = None;
        let mut closest_distance = 0i32;
        for candidate in &pgs.units {
            if !predicate(candidate) {
                continue;
            }
            let distance = (candidate.x - from.x).abs() + (candidate.y - from.y).abs();
            if closest.is_none() || distance < closest_distance {
                closest = Some(candidate.clone());
                closest_distance = distance;
            }
        }
        closest
    }

    /// Java's deliberately odd `selectLessPresent`: it sorts the three counts
    /// and then returns the first combat type whose count matches the sorted
    /// entry, with light before heavy before ranged on ties.
    pub(crate) fn select_less_present(&self) -> i32 {
        let mut quantities = [self.nlight, self.nheavy, self.nranged];
        quantities.sort_unstable();
        let unit_types = self.unit_type_list();
        for quantity in quantities {
            if quantity == self.nlight && unit_types.contains(&(self.light_type as i32)) {
                return self.light_type as i32;
            } else if quantity == self.nheavy && unit_types.contains(&(self.heavy_type as i32)) {
                return self.heavy_type as i32;
            } else if quantity == self.nranged && unit_types.contains(&(self.ranged_type as i32)) {
                return self.ranged_type as i32;
            }
        }
        -1
    }

    fn update_counters(&mut self, gs: &GameState, player: i32) {
        let pgs = gs.pgs();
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

        for unit in &pgs.units {
            if unit.type_id == self.worker_type && unit.player == player {
                self.nworkers += 1;
            }
        }

        for unit in &pgs.units {
            let Some(unit_type) = self.utt.get_unit_type(unit.type_id) else {
                continue;
            };
            if !unit_type.can_attack || unit_type.can_harvest || unit.player != player {
                continue;
            }
            self.nmelees += 1;
            if unit.type_id == self.light_type {
                self.nlight += 1;
            } else if unit.type_id == self.heavy_type {
                self.nheavy += 1;
            } else if unit.type_id == self.ranged_type {
                self.nranged += 1;
            }
        }

        for unit in &pgs.units {
            if unit.type_id == self.base_type && unit.player == player {
                self.nbases += 1;
                let has_resource = pgs
                    .get_units_around(unit.x, unit.y, BASE_RESOURCE_RADIUS)
                    .iter()
                    .any(|near| near.type_id == self.resource_type);
                if !has_resource {
                    self.abandonedbases += 1;
                }
            }
            if unit.type_id == self.barracks_type && unit.player == player {
                self.nbarracks += 1;
            }
            if unit.type_id == self.resource_type {
                self.nresources += 1;
                let around = pgs.get_units_around(unit.x, unit.y, BASE_RESOURCE_RADIUS);
                if around
                    .iter()
                    .any(|near| near.player == player && near.type_id == self.base_type)
                {
                    self.ownresources += 1;
                }
                // Java requires *every* unit in the square to be either ours
                // (more precisely, not the enemy) and not a base.
                if around
                    .iter()
                    .all(|near| near.player != (1 - player) && near.type_id != self.base_type)
                {
                    self.freeresources += 1;
                }
            }
        }
    }
}

impl Clone for BasicExpandedConfigurableScript {
    /// Mirrors Java's clone: construct a fresh script (empty action map) with
    /// the same pathfinder and then copy only the choices EnumMap.  The
    /// non-choice configuration fields stay at their constructor defaults, as
    /// they do in Java.
    fn clone(&self) -> Self {
        let mut script = Self::new_bare(
            Arc::clone(&self.utt),
            std::rc::Rc::clone(&self.abstraction.pf),
        )
        .expect("cloned Tiamat script has a valid unit type table");
        script.choices = self.choices;
        script
    }
}

impl AI for BasicExpandedConfigurableScript {
    fn reset(&mut self) {
        // Java ConfigurableScript.reset() is an empty override.  In particular
        // it does not clear the AbstractionLayerAI action map.
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let pgs = gs.pgs();
        self.update_counters(gs, player);

        let strategy = self.choices[STRATEGY];
        if strategy == self.parameters_values.rush_strategy {
            super::behavior::behavior_rush(self, pgs, gs, player);
        } else if strategy == self.parameters_values.defense_strategy {
            super::behavior::behavior_defense(self, pgs, gs, player);
        } else if strategy == self.parameters_values.economy_rush_simple_strategy {
            super::behavior::behavior_economy_rush_simple(self, pgs, gs, player);
        } else {
            return Err(Error::Invalid(format!(
                "Tiamat script has unknown strategy {strategy}"
            )));
        }

        Ok(self.abstraction.translate_actions(player, gs))
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone())
    }

    fn name(&self) -> &'static str {
        "BasicExpandedConfigurableScript"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![ParameterSpecification::new(
            "PathFinding",
            ParameterType::Custom("PathFinding"),
            ParameterValue::String("AStarPathFinding".to_string()),
        )]
    }
}
