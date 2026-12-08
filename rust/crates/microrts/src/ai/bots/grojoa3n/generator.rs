//! `ai.CMAB.A3NWithinGenerator`.
//!
//! The generator splits a player's units into two groups, exactly like the
//! Java class:
//! 1. units selected by the asymmetric manager (`ManagerClosestEnemy` here),
//!    which receive their full legal `Unit.getUnitActions` list;
//! 2. every other ready unit, which receives only the actions proposed by the
//!    script portfolio (Rojo).
//!
//! The generator's `getSize` is the product of the per-choice list sizes,
//! saturating at `i64::MAX` with Java's `<=` overflow test.

use std::cell::RefCell;
use std::rc::Rc;

use crate::action::UnitAction;
use crate::ai::bots::grojoa3n::manager::manager_by_name;
use crate::ai::AI;
use crate::error::{Error, Result};
use crate::state::GameState;
use crate::units::{Unit, UnitTypeTable};

pub type SharedScripts = Rc<RefCell<Vec<Box<dyn AI>>>>;

pub struct A3NWithinGenerator {
    pub choices: Vec<(Unit, Vec<UnitAction>)>,
    pub size: i64,
    /// Java keeps this field but only the node's sampling path recomputes the
    /// same usage from the game state. Kept for structural parity.
    pub base_ru: crate::action::ResourceUsage,
}

impl A3NWithinGenerator {
    pub fn new(
        gs: &GameState,
        player: i32,
        utt: &UnitTypeTable,
        behavior: &str,
        quantity_units: i32,
        scripts: &mut [Box<dyn AI>],
    ) -> Result<Self> {
        let mut generator = A3NWithinGenerator {
            choices: Vec::new(),
            size: 1,
            base_ru: crate::action::ResourceUsage::default(),
        };
        let mut manager = manager_by_name(behavior, player, quantity_units.max(0) as usize)
            .map_err(Error::Unsupported)?;
        let mut units_controlled = Vec::new();
        manager.control_units_for_ab(gs, &mut units_controlled);

        generator.generated_moves_asymmetric(gs, player, &units_controlled);
        generator.generated_moves_abstractic(gs, player, utt, scripts, &units_controlled)?;

        if generator.choices.is_empty() {
            return Err(Error::Invalid(format!(
                "Move generator for player {player} created with no units that can execute actions! (status: {}, {})",
                gs.can_execute_any_action(0),
                gs.can_execute_any_action(1)
            )));
        }
        Ok(generator)
    }

    fn multiply_size(&mut self, count: i64) {
        if i64::MAX / self.size <= count {
            self.size = i64::MAX;
        } else {
            self.size *= count;
        }
    }

    fn generated_moves_asymmetric(
        &mut self,
        gs: &GameState,
        player: i32,
        units_controlled: &[Unit],
    ) {
        self.base_ru = gs.get_resource_usage();
        for unit in units_controlled {
            if unit.player != player || gs.get_action_assignment(unit).is_some() {
                continue;
            }
            let actions = unit.get_unit_actions(gs.pgs(), gs.utt(), 10);
            self.multiply_size(actions.len() as i64);
            self.choices.push((unit.clone(), actions));
        }
    }

    fn generated_moves_abstractic(
        &mut self,
        gs: &GameState,
        player: i32,
        utt: &UnitTypeTable,
        scripts: &mut [Box<dyn AI>],
        units_controlled: &[Unit],
    ) -> Result<()> {
        let mut player_actions = Vec::with_capacity(scripts.len());
        for script in scripts.iter_mut() {
            player_actions.push(script.get_action(player, gs)?);
        }
        for unit in gs.get_units() {
            if unit.player != player
                || units_controlled.iter().any(|u| u.slot == unit.slot)
                || gs.get_action_assignment(unit).is_some()
            {
                continue;
            }
            let mut actions = Vec::new();
            for player_action in &player_actions {
                if let Some(action) = player_action.get_action(unit) {
                    if !actions
                        .iter()
                        .any(|existing: &UnitAction| existing.java_eq(action))
                    {
                        actions.push(action.clone());
                    }
                }
            }
            if actions.is_empty() {
                // Java appends a `null` when a script did not produce an action
                // for the unit. Rojo's `fillWithNones` normally prevents this;
                // fall back to the unit's first legal action instead of keeping
                // a null that would panic during sampling.
                if let Some(first) = unit.get_unit_actions(gs.pgs(), utt, 10).first() {
                    actions.push(first.clone());
                }
            }
            self.multiply_size(actions.len() as i64);
            self.choices.push((unit.clone(), actions));
        }
        Ok(())
    }

    pub fn get_size(&self) -> i64 {
        self.size
    }

    pub fn get_choices(&self) -> &[(Unit, Vec<UnitAction>)] {
        &self.choices
    }
}

impl std::fmt::Debug for A3NWithinGenerator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("A3NWithinGenerator")
            .field("choices", &self.choices.len())
            .field("size", &self.size)
            .finish()
    }
}
