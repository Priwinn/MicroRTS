//! Game state and simulation (`rts.GameState`, `rts.UnitActionAssignment`).

use crate::action::{PlayerAction, UnitAction};
use crate::error::Result;
use crate::pgs::PhysicalGameState;
use crate::units::{Unit, UnitTypeTable};
use std::sync::Arc;

/// An action assignment (`rts.UnitActionAssignment`).
#[derive(Clone, Debug)]
pub struct UnitActionAssignment {
    pub slot: u64,
    pub action: UnitAction,
    pub time: i32,
}

impl UnitActionAssignment {
    pub fn new(slot: u64, action: UnitAction, time: i32) -> Self {
        UnitActionAssignment { slot, action, time }
    }
}

/// A fully observable game state (`rts.GameState`).
///
/// `pgs` and `utt` are shared through `Arc`. A normal clone deep-copies the
/// physical state (like Java) while the unit type table stays shared.
#[derive(Clone, Debug)]
pub struct GameState {
    pub time: i32,
    pub pgs: Arc<PhysicalGameState>,
    pub utt: Arc<UnitTypeTable>,
    /// Insertion-ordered replacement for Java's LinkedHashMap<Unit, ...>.
    pub unit_actions: Vec<UnitActionAssignment>,
    pub unit_cancellation_counter: i32,
}

impl GameState {
    pub fn new(pgs: PhysicalGameState, utt: UnitTypeTable) -> Self {
        GameState {
            time: 0,
            pgs: Arc::new(pgs),
            utt: Arc::new(utt),
            unit_actions: Vec::new(),
            unit_cancellation_counter: 0,
        }
    }

    pub fn from_arcs(pgs: Arc<PhysicalGameState>, utt: Arc<UnitTypeTable>) -> Self {
        GameState {
            time: 0,
            pgs,
            utt,
            unit_actions: Vec::new(),
            unit_cancellation_counter: 0,
        }
    }

    pub fn get_time(&self) -> i32 {
        self.time
    }

    pub fn pgs(&self) -> &PhysicalGameState {
        &self.pgs
    }

    pub fn pgs_arc(&self) -> Arc<PhysicalGameState> {
        Arc::clone(&self.pgs)
    }

    pub fn pgs_mut(&mut self) -> &mut PhysicalGameState {
        Arc::make_mut(&mut self.pgs)
    }

    pub fn utt(&self) -> &UnitTypeTable {
        &self.utt
    }

    pub fn utt_arc(&self) -> Arc<UnitTypeTable> {
        Arc::clone(&self.utt)
    }

    pub fn get_units(&self) -> &[Unit] {
        &self.pgs.units
    }

    pub fn get_unit(&self, id: u64) -> Option<&Unit> {
        self.pgs.get_unit(id)
    }

    pub fn get_player(&self, id: i32) -> Option<&crate::units::Player> {
        self.pgs.get_player(id)
    }

    pub fn get_action_assignment(&self, u: &Unit) -> Option<&UnitActionAssignment> {
        self.unit_actions.iter().find(|a| a.slot == u.slot)
    }

    pub fn get_action_assignment_by_slot(&self, slot: u64) -> Option<&UnitActionAssignment> {
        self.unit_actions.iter().find(|a| a.slot == slot)
    }

    pub fn get_unit_action(&self, u: &Unit) -> Option<&UnitAction> {
        self.get_action_assignment(u).map(|a| &a.action)
    }

    pub fn get_unit_actions(&self, u: &Unit) -> Vec<UnitAction> {
        u.get_unit_actions(self.pgs(), self.utt(), 10)
    }

    pub fn is_complete(&self) -> bool {
        for u in &self.pgs.units {
            if u.player != -1 {
                let Some(assignment) = self.get_action_assignment(u) else {
                    return false;
                };
                let _ = assignment;
            }
        }
        true
    }

    pub fn winner(&self) -> i32 {
        self.pgs.winner()
    }

    pub fn gameover(&self) -> bool {
        self.pgs.gameover()
    }

    pub fn can_execute_any_action(&self, p_id: i32) -> bool {
        self.pgs
            .units
            .iter()
            .any(|u| u.player == p_id && self.get_action_assignment(u).is_none())
    }

    pub fn remove_unit(&mut self, slot: u64) {
        self.pgs_mut().remove_unit(slot);
        self.unit_actions.retain(|a| a.slot != slot);
    }

    pub fn integrity_check(&self) -> bool {
        let mut used: Vec<u64> = Vec::new();
        for a in &self.unit_actions {
            if self.pgs.index_of_slot(a.slot).is_none() {
                return false;
            }
            if used.contains(&a.slot) {
                return false;
            }
            used.push(a.slot);
        }
        true
    }

    /// Clones the state deeply, like `GameState.clone()`. The unit type table is
    /// shared; assignment slots stay aligned with the cloned units.
    pub fn deep_clone(&self) -> Self {
        GameState {
            time: self.time,
            pgs: Arc::new((*self.pgs).clone()),
            utt: Arc::clone(&self.utt),
            unit_actions: self.unit_actions.clone(),
            unit_cancellation_counter: self.unit_cancellation_counter,
        }
    }

    /// Placeholder used by phase 2 tests; the full `issue` implementation is in
    /// the simulation phase.
    pub fn issue(&mut self, _pa: &PlayerAction) -> bool {
        false
    }

    /// Placeholder used by phase 2 tests; the full implementation is in the
    /// simulation phase.
    pub fn issue_safe(&mut self, _pa: &mut PlayerAction) -> Result<bool> {
        Ok(false)
    }

    /// Placeholder used by phase 2 tests; the full implementation is in the
    /// simulation phase.
    pub fn cycle(&mut self) -> Result<bool> {
        self.time += 1;
        Ok(self.gameover())
    }
}

impl Default for GameState {
    fn default() -> Self {
        panic!("GameState::default is not supported");
    }
}
