//! Game state and simulation (`rts.GameState`, `rts.UnitActionAssignment`).
//!
//! The tricky parts are deliberate ports of the Java behavior: assignments are
//! kept in insertion order, ready actions are collected before execution, and a
//! unit killed earlier in a cycle still executes its already-collected action.

use crate::action::{
    PlayerAction, ResourceUsage, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_OFFSET_X,
    DIRECTION_OFFSET_Y, DIRECTION_RIGHT, DIRECTION_UP, TYPE_ATTACK_LOCATION, TYPE_HARVEST,
    TYPE_MOVE, TYPE_NONE, TYPE_PRODUCE, TYPE_RETURN,
};
use crate::error::{Error, Result};
use crate::pgs::{PhysicalGameState, TERRAIN_NONE, TERRAIN_WALL};
use crate::rng;
use crate::units::{Player, Unit, UnitTypeTable};
use std::cell::RefCell;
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

pub type ObservationCache = [RefCell<Option<Vec<Vec<Vec<i32>>>>>; 2];

/// Small open-addressed set used by `is_complete` / `can_execute_any_action`.
///
/// Those predicates are called every simulated cycle and the naive form scans
/// all assignments for every unit (O(units * assignments)). The slot ids are
/// unique `u64`s, so a 128-entry stack table gives expected O(1) membership
/// without allocating. States with more than 64 assignments fall back to the
/// original scan.
const SLOT_FILTER_CAP: usize = 128;
const SLOT_FILTER_MASK: usize = SLOT_FILTER_CAP - 1;

pub(crate) struct SlotFilter {
    slots: [u64; SLOT_FILTER_CAP],
}

impl SlotFilter {
    #[inline]
    pub(crate) fn build(assignments: &[UnitActionAssignment]) -> Option<Self> {
        Self::build_from_slots(assignments.iter().map(|a| a.slot), assignments.len())
    }

    pub(crate) fn build_from_slots(slots: impl Iterator<Item = u64>, count: usize) -> Option<Self> {
        if count * 2 > SLOT_FILTER_CAP {
            return None;
        }
        let mut table = [u64::MAX; SLOT_FILTER_CAP];
        for slot in slots {
            let mut index = slot as usize & SLOT_FILTER_MASK;
            while table[index] != u64::MAX && table[index] != slot {
                index = (index + 1) & SLOT_FILTER_MASK;
            }
            table[index] = slot;
        }
        Some(SlotFilter { slots: table })
    }

    #[inline]
    pub(crate) fn contains(&self, slot: u64) -> bool {
        let mut index = slot as usize & SLOT_FILTER_MASK;
        loop {
            let value = self.slots[index];
            if value == slot {
                return true;
            }
            if value == u64::MAX {
                return false;
            }
            index = (index + 1) & SLOT_FILTER_MASK;
        }
    }
}

/// Lazy stack map from unit slot to unit index for the larger maps.
///
/// The paths that iterate `unit_actions` and need each assignment's unit would
/// otherwise scan `pgs.units` per assignment (O(assignments * units)). The map
/// is only built when that product is large enough to pay for clearing the
/// 128-entry table, so the small 8x8 states keep using the plain linear scan.
const UNIT_SLOT_MAP_CAP: usize = 128;
const UNIT_SLOT_MAP_MASK: usize = UNIT_SLOT_MAP_CAP - 1;

#[derive(Clone, Copy)]
struct UnitSlotEntry {
    slot: u64,
    index: u32,
}

const EMPTY_UNIT_SLOT_ENTRY: UnitSlotEntry = UnitSlotEntry {
    slot: u64::MAX,
    index: 0,
};

struct UnitSlotMap {
    entries: [UnitSlotEntry; UNIT_SLOT_MAP_CAP],
}

impl UnitSlotMap {
    fn build(units: &[Unit]) -> Option<Self> {
        if units.len() * 2 > UNIT_SLOT_MAP_CAP {
            return None;
        }
        let mut entries = [EMPTY_UNIT_SLOT_ENTRY; UNIT_SLOT_MAP_CAP];
        for (index, unit) in units.iter().enumerate() {
            let mut slot_index = unit.slot as usize & UNIT_SLOT_MAP_MASK;
            while entries[slot_index].slot != u64::MAX && entries[slot_index].slot != unit.slot {
                slot_index = (slot_index + 1) & UNIT_SLOT_MAP_MASK;
            }
            // Keep the first occurrence, matching `get_unit_by_slot`.
            if entries[slot_index].slot == u64::MAX {
                entries[slot_index] = UnitSlotEntry {
                    slot: unit.slot,
                    index: index as u32,
                };
            }
        }
        Some(UnitSlotMap { entries })
    }

    #[inline]
    fn index_of(&self, slot: u64) -> Option<usize> {
        let mut slot_index = slot as usize & UNIT_SLOT_MAP_MASK;
        loop {
            let entry = self.entries[slot_index];
            if entry.slot == slot {
                return Some(entry.index as usize);
            }
            if entry.slot == u64::MAX {
                return None;
            }
            slot_index = (slot_index + 1) & UNIT_SLOT_MAP_MASK;
        }
    }
}

/// A fully observable game state (`rts.GameState`).
#[derive(Debug)]
pub struct GameState {
    pub time: i32,
    pub pgs: Arc<PhysicalGameState>,
    pub utt: Arc<UnitTypeTable>,
    /// Insertion-ordered replacement for Java's LinkedHashMap<Unit, ...>.
    pub unit_actions: Vec<UnitActionAssignment>,
    pub unit_cancellation_counter: i32,
    /// Mirrors Java's lazily allocated `vectorObservation` cache, one cell per
    /// player so both players' observations can be borrowed simultaneously.
    pub vector_observation: ObservationCache,
    /// `Some(player)` when this state is the filtered view inside a
    /// `PartiallyObservableGameState` (Java's subclass marker). This is what
    /// lets an AI detect `gs instanceof PartiallyObservableGameState` even
    /// though Rust passes `&GameState` through the `AI` interface.
    pub observer: Option<i32>,
}

impl Clone for GameState {
    /// Equivalent to `GameState.clone()`: deep-copy the physical state, share the
    /// immutable unit type table, and keep assignment order/slots aligned.
    fn clone(&self) -> Self {
        self.deep_clone()
    }

    /// Reuses this state's assignment vector and (when uniquely owned) the
    /// physical-state unit/player allocations. The MCTS rollout loop can keep
    /// one scratch `GameState` and `clone_from` the leaf state into it each
    /// iteration instead of allocating a new state graph.
    fn clone_from(&mut self, source: &Self) {
        self.time = source.time;
        if !Arc::ptr_eq(&self.pgs, &source.pgs) {
            Arc::make_mut(&mut self.pgs).clone_from(source.pgs.as_ref());
        }
        self.utt = Arc::clone(&source.utt);
        self.unit_actions.clone_from(&source.unit_actions);
        self.unit_cancellation_counter = source.unit_cancellation_counter;
        self.vector_observation = [RefCell::new(None), RefCell::new(None)];
        self.observer = source.observer;
    }
}

impl GameState {
    pub fn new(pgs: PhysicalGameState, utt: UnitTypeTable) -> Self {
        GameState {
            time: 0,
            pgs: Arc::new(pgs),
            utt: Arc::new(utt),
            unit_actions: Vec::new(),
            unit_cancellation_counter: 0,
            vector_observation: [RefCell::new(None), RefCell::new(None)],
            observer: None,
        }
    }

    pub fn from_arcs(pgs: Arc<PhysicalGameState>, utt: Arc<UnitTypeTable>) -> Self {
        GameState {
            time: 0,
            pgs,
            utt,
            unit_actions: Vec::new(),
            unit_cancellation_counter: 0,
            vector_observation: [RefCell::new(None), RefCell::new(None)],
            observer: None,
        }
    }

    /// Whether this state is a partial-observation view (Java's
    /// `PartiallyObservableGameState` marker).
    pub fn is_partially_observable(&self) -> bool {
        self.observer.is_some()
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

    /// Builds the slot→unit-index map only when the linear scans it replaces
    /// are larger than the fixed table clear. See [`UnitSlotMap`].
    #[inline]
    fn unit_slot_map(&self) -> Option<UnitSlotMap> {
        let unit_count = self.pgs.units.len();
        if unit_count >= 24 && unit_count.saturating_mul(self.unit_actions.len()) >= 512 {
            UnitSlotMap::build(&self.pgs.units)
        } else {
            None
        }
    }

    /// Assignment membership filter, but only when the scan it replaces is
    /// larger than the table clear. Used by the player-action generator.
    #[inline]
    pub(crate) fn assignment_slot_filter(&self) -> Option<SlotFilter> {
        let unit_count = self.pgs.units.len();
        if unit_count >= 24 && unit_count.saturating_mul(self.unit_actions.len()) >= 512 {
            SlotFilter::build(&self.unit_actions)
        } else {
            None
        }
    }

    pub fn get_unit(&self, id: u64) -> Option<&Unit> {
        self.pgs.get_unit(id)
    }

    pub fn get_player(&self, id: i32) -> Option<&Player> {
        self.pgs.get_player(id)
    }

    #[inline]
    pub fn get_action_assignment(&self, u: &Unit) -> Option<&UnitActionAssignment> {
        self.unit_actions.iter().find(|a| a.slot == u.slot)
    }

    #[inline]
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
        match self.assignment_slot_filter() {
            Some(assigned) => self
                .pgs
                .units
                .iter()
                .all(|u| u.player == -1 || assigned.contains(u.slot)),
            None => self.is_complete_by_scan(),
        }
    }

    fn is_complete_by_scan(&self) -> bool {
        for u in &self.pgs.units {
            if u.player != -1 && self.get_action_assignment(u).is_none() {
                return false;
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
        match self.assignment_slot_filter() {
            Some(assigned) => self
                .pgs
                .units
                .iter()
                .any(|u| u.player == p_id && !assigned.contains(u.slot)),
            None => self.can_execute_any_action_by_scan(p_id),
        }
    }

    fn can_execute_any_action_by_scan(&self, p_id: i32) -> bool {
        self.pgs
            .units
            .iter()
            .any(|u| u.player == p_id && self.get_action_assignment(u).is_none())
    }

    pub fn remove_unit(&mut self, slot: u64) {
        Arc::make_mut(&mut self.pgs).remove_unit(slot);
        self.unit_actions.retain(|a| a.slot != slot);
    }

    pub fn integrity_check(&self) -> bool {
        for (index, assignment) in self.unit_actions.iter().enumerate() {
            if self.pgs.index_of_slot(assignment.slot).is_none() {
                eprintln!("integrityCheck: unit does not exist!");
                return false;
            }
            if self.unit_actions[..index]
                .iter()
                .any(|previous| previous.slot == assignment.slot)
            {
                eprintln!("integrityCheck: two actions to the same unit!");
                return false;
            }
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
            vector_observation: [RefCell::new(None), RefCell::new(None)],
            observer: self.observer,
        }
    }

    fn put_assignment(&mut self, assignment: UnitActionAssignment) {
        if let Some(pos) = self
            .unit_actions
            .iter()
            .position(|a| a.slot == assignment.slot)
        {
            self.unit_actions[pos] = assignment;
        } else {
            self.unit_actions.push(assignment);
        }
    }

    fn remove_assignment(&mut self, slot: u64) {
        if let Some(pos) = self.unit_actions.iter().position(|a| a.slot == slot) {
            self.unit_actions.remove(pos);
        }
    }

    /// Issues a player action. Mutates `pa` when a move conflict cancels a newly
    /// issued action, matching Java's `issue(PlayerAction)`.
    pub fn issue(&mut self, pa: &mut PlayerAction) -> bool {
        let mut return_value = false;
        if pa.actions.is_empty() {
            return return_value;
        }
        let unit_map = self.unit_slot_map();

        for i in 0..pa.actions.len() {
            let stored_slot = pa.actions[i].0.slot;
            let mut new_action = pa.actions[i].1.clone();
            // Java uses the Unit reference from the action. If it is still in the
            // state, live fields are visible; otherwise the action's snapshot is
            // the best equivalent.
            let new_reservation = {
                let unit = match &unit_map {
                    Some(map) => map
                        .index_of(stored_slot)
                        .map(|index| &self.pgs.units[index]),
                    None => self.pgs.get_unit_by_slot(stored_slot),
                }
                .unwrap_or(&pa.actions[i].0);
                new_action.reservation(unit, &self.pgs, &self.utt)
            };

            // A non-move/produce action reserves nothing, so it is consistent
            // with every existing assignment. A move can only conflict through
            // its target cell, which non-move/produce assignments never reserve.
            // A produce must still be compared against *every* assignment: Java's
            // `consistentWith` checks the new action's resource cost against the
            // player balance even when the old usage is empty.
            if new_action.action_type == TYPE_MOVE || new_action.action_type == TYPE_PRODUCE {
                let skip_empty_old = new_action.action_type == TYPE_MOVE;
                let assignment_count = self.unit_actions.len();
                for j in 0..assignment_count {
                    if skip_empty_old
                        && self.unit_actions[j].action.action_type != TYPE_MOVE
                        && self.unit_actions[j].action.action_type != TYPE_PRODUCE
                    {
                        continue;
                    }
                    let old_slot = self.unit_actions[j].slot;
                    let old_time = self.unit_actions[j].time;
                    let old_unit = match &unit_map {
                        Some(map) => map.index_of(old_slot).map(|index| &self.pgs.units[index]),
                        None => self.pgs.get_unit_by_slot(old_slot),
                    };
                    let Some(old_unit) = old_unit else {
                        continue;
                    };
                    let old_reservation = self.unit_actions[j]
                        .action
                        .reservation(old_unit, &self.pgs, &self.utt);
                    if old_reservation.consistent_with(&new_reservation, &self.pgs) {
                        continue;
                    }

                    if old_time == self.time {
                        let mut cancel_old = false;
                        let mut cancel_new = false;
                        match self.utt.move_conflict_resolution_strategy {
                            crate::units::MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM => {
                                if rng::conflict_next_int(2) == 0 {
                                    cancel_new = true;
                                } else {
                                    cancel_old = true;
                                }
                            }
                            crate::units::MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING => {
                                if self.unit_cancellation_counter % 2 == 0 {
                                    cancel_new = true;
                                } else {
                                    cancel_old = true;
                                }
                                self.unit_cancellation_counter += 1;
                            }
                            // MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH and unknown values.
                            _ => {
                                cancel_old = true;
                                cancel_new = true;
                            }
                        }
                        let duration1 = self.unit_actions[j].action.eta(old_unit, &self.utt);
                        let duration2 = {
                            let unit = match &unit_map {
                                Some(map) => map
                                    .index_of(stored_slot)
                                    .map(|index| &self.pgs.units[index]),
                                None => self.pgs.get_unit_by_slot(stored_slot),
                            }
                            .unwrap_or(&pa.actions[i].0);
                            new_action.eta(unit, &self.utt)
                        };
                        let duration = duration1.min(duration2);
                        if cancel_old {
                            self.unit_actions[j].action = UnitAction::none(duration);
                        }
                        if cancel_new {
                            new_action = UnitAction::none(duration);
                        }
                    } else {
                        eprintln!("Inconsistent actions were executed!");
                        // Only the newly issued action is cancelled.
                        new_action = UnitAction::new(TYPE_NONE);
                    }
                }
            }

            if new_action.action_type != TYPE_NONE {
                return_value = true;
            }
            pa.actions[i].1 = new_action.clone();
            self.put_assignment(UnitActionAssignment::new(
                stored_slot,
                new_action,
                self.time,
            ));
        }
        return_value
    }

    /// Issues a player action with legality checks. Mutates `pa` exactly like
    /// `GameState.issueSafe`.
    pub fn issue_safe(&mut self, pa: &mut PlayerAction) -> Result<bool> {
        if !pa.integrity_check() {
            return Err(Error::Invalid(
                "PlayerAction inconsistent before 'issueSafe'".to_string(),
            ));
        }
        if !self.integrity_check() {
            return Err(Error::Invalid(
                "GameState inconsistent before 'issueSafe'".to_string(),
            ));
        }

        for i in 0..pa.actions.len() {
            let stored_unit = pa.actions[i].0.clone();

            // Java checks legality with the unit reference stored in the action.
            if !stored_unit.can_execute_action(&pa.actions[i].1, &self.pgs, &self.utt) {
                let l = pa.actions[i].1.eta(&stored_unit, &self.utt);
                pa.actions[i].1 = UnitAction::none(l);
            }

            // Find the real unit, or a substitute at the same coordinates.
            let mut found = false;
            let mut substitute: Option<Unit> = None;
            for u in &self.pgs.units {
                if u.slot == stored_unit.slot {
                    found = true;
                    break;
                }
                if substitute.is_none() && u.x == stored_unit.x && u.y == stored_unit.y {
                    substitute = Some(u.clone());
                }
            }
            let real_unit = if found {
                self.pgs
                    .get_unit_by_slot(stored_unit.slot)
                    .cloned()
                    .unwrap()
            } else if let Some(s) = substitute {
                s
            } else {
                return Err(Error::Invalid(format!(
                    "Inconsistent order: no unit for ID {}",
                    stored_unit.id
                )));
            };
            pa.actions[i].0 = real_unit.clone();

            // Check that all positions reserved by the action are free.
            let r = pa.actions[i]
                .1
                .resource_usage(&real_unit, &self.pgs, &self.utt);
            for position in &r.positions_used {
                let position = *position as i32;
                let y = position / self.pgs.width();
                let x = position % self.pgs.width();
                if self.pgs.get_terrain(x, y) != TERRAIN_NONE
                    || self.pgs.get_unit_at(x, y).is_some()
                {
                    let new_ua = UnitAction::none(pa.actions[i].1.eta(&real_unit, &self.utt));
                    eprintln!(
                        "Player {} issued an illegal move action (to {},{}) to unit {} at time {}, cancelling and replacing by {}",
                        real_unit.player, x, y, real_unit.id, self.time, new_ua
                    );
                    pa.actions[i].1 = new_ua;
                }
            }
        }

        let return_value = self.issue(pa);
        if !self.integrity_check() {
            return Err(Error::Invalid(
                "GameState inconsistent after 'issueSafe'".to_string(),
            ));
        }
        Ok(return_value)
    }

    /// Runs a game cycle, executing all actions whose ETA has arrived.
    pub fn cycle(&mut self) -> Result<bool> {
        self.time += 1;

        // Collect first, exactly like Java: actions are references, and a unit
        // killed by an earlier action still gets to execute its collected action.
        let unit_map = self.unit_slot_map();
        let mut ready: Vec<(u64, Unit, UnitAction)> = Vec::new();
        for a in &self.unit_actions {
            let unit = match &unit_map {
                Some(map) => map.index_of(a.slot).map(|index| &self.pgs.units[index]),
                None => self.pgs.get_unit_by_slot(a.slot),
            };
            if let Some(u) = unit {
                if a.action.eta(u, &self.utt) + a.time <= self.time {
                    ready.push((a.slot, u.clone(), a.action.clone()));
                }
            }
        }

        self.execute_ready(ready)?;
        Ok(self.gameover())
    }

    /// Forces execution of every assigned action, regardless of ETA.
    pub fn force_execute_all_actions(&mut self) -> Result<()> {
        let unit_map = self.unit_slot_map();
        let mut ready: Vec<(u64, Unit, UnitAction)> = Vec::new();
        for a in &self.unit_actions {
            let unit = match &unit_map {
                Some(map) => map.index_of(a.slot).map(|index| &self.pgs.units[index]),
                None => self.pgs.get_unit_by_slot(a.slot),
            };
            if let Some(u) = unit {
                ready.push((a.slot, u.clone(), a.action.clone()));
            }
        }
        self.execute_ready(ready)
    }

    fn execute_ready(&mut self, ready: Vec<(u64, Unit, UnitAction)>) -> Result<()> {
        let mut removed_any = false;
        let mut error = None;
        for (slot, fallback, action) in ready {
            self.remove_assignment(slot);
            match self.execute_one(slot, fallback, &action) {
                Ok(removed) => removed_any |= removed,
                Err(e) => {
                    error = Some(e);
                    break;
                }
            }
        }
        // Java's `UnitAction.execute` calls `GameState.removeUnit`, which drops
        // the assignment of a killed unit. `execute_in_place` only knows the
        // physical state, so clean up here once per batch: nothing executed
        // between actions reads assignments, and the ready list already holds
        // the actions that must still run for units killed earlier in the cycle.
        if removed_any || error.is_some() {
            let units = &self.pgs.units;
            let unit_filter = if units.len().saturating_mul(self.unit_actions.len()) >= 512 {
                SlotFilter::build_from_slots(units.iter().map(|u| u.slot), units.len())
            } else {
                None
            };
            match unit_filter {
                Some(filter) => self.unit_actions.retain(|a| filter.contains(a.slot)),
                None => {
                    let pgs = &self.pgs;
                    self.unit_actions
                        .retain(|a| pgs.index_of_slot(a.slot).is_some());
                }
            }
        }
        match error {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Executes one collected action. Returns whether a different unit was
    /// removed from the map (which invalidates its assignment).
    fn execute_one(&mut self, slot: u64, fallback: Unit, action: &UnitAction) -> Result<bool> {
        if self.pgs.index_of_slot(slot).is_some() {
            // A produce with an out-of-range direction targets the unit's own
            // cell. The historical code detached the source first, which let the
            // new unit occupy that cell, so keep the detached path for exactly
            // this edge case to avoid changing behavior.
            if action.action_type == TYPE_PRODUCE && !(0..4).contains(&action.parameter) {
                return self.execute_detached(slot, action);
            }
            // The acting unit is still in the map, so execute against it in
            // place. This avoids detaching/reinserting it for every action
            // (a Vec memmove of all units in the larger maps).
            let pgs = Arc::make_mut(&mut self.pgs);
            return Self::execute_in_place(pgs, slot, action, &self.utt);
        }

        // The unit was killed earlier in this cycle. Java still executes the
        // withheld object reference; do the same on its snapshot.
        let mut unit = fallback;
        let execution = {
            let pgs = Arc::make_mut(&mut self.pgs);
            action.execute_on(&mut unit, pgs, &self.utt)
        };
        match execution {
            Ok(removed) => Ok(removed.is_some()),
            Err(e) => Err(e),
        }
    }

    /// The pre-optimization detach/execute/reinsert path, kept for the
    /// out-of-range produce case described in `execute_one`.
    fn execute_detached(&mut self, slot: u64, action: &UnitAction) -> Result<bool> {
        let index = self
            .pgs
            .index_of_slot(slot)
            .expect("execute_detached requires a present unit");
        let units = &mut Arc::make_mut(&mut self.pgs).units;
        let mut unit = units.remove(index);
        let execution = {
            let pgs = Arc::make_mut(&mut self.pgs);
            action.execute_on(&mut unit, pgs, &self.utt)
        };
        let removed_index = execution.as_ref().ok().copied().flatten();
        let mut insert_at = index;
        if let Some(removed) = removed_index {
            if removed < insert_at {
                insert_at -= 1;
            }
        }
        let units = &mut Arc::make_mut(&mut self.pgs).units;
        units.insert(insert_at.min(units.len()), unit);
        match execution {
            Ok(removed) => Ok(removed.is_some()),
            Err(e) => Err(e),
        }
    }

    /// In-place equivalent of `UnitAction::execute_on` for a unit that is still
    /// present in `pgs`. Keeping the unit in the list preserves the final unit
    /// order and is what makes the hot cycle path allocation- and memmove-free.
    fn execute_in_place(
        pgs: &mut PhysicalGameState,
        slot: u64,
        action: &UnitAction,
        utt: &UnitTypeTable,
    ) -> Result<bool> {
        let Some(index) = pgs.index_of_slot(slot) else {
            return Ok(false);
        };
        match action.action_type {
            TYPE_NONE => {}
            TYPE_MOVE => {
                let unit = &mut pgs.units[index];
                match action.parameter {
                    DIRECTION_UP => unit.y -= 1,
                    DIRECTION_RIGHT => unit.x += 1,
                    DIRECTION_DOWN => unit.y += 1,
                    DIRECTION_LEFT => unit.x -= 1,
                    _ => {}
                }
            }
            TYPE_ATTACK_LOCATION => {
                let Some(target_slot) = pgs.get_unit_at(action.x, action.y).map(|u| u.slot) else {
                    return Ok(false);
                };
                if target_slot == slot {
                    // The detached path removes the source before looking up the
                    // target, so it can never hit the acting unit itself.
                    return Ok(false);
                }
                let source_type = &utt.unit_types[pgs.units[index].type_id];
                let damage = if source_type.min_damage == source_type.max_damage {
                    source_type.min_damage
                } else {
                    source_type.min_damage
                        + rng::damage_next_int(
                            1 + (source_type.max_damage - source_type.min_damage),
                        )
                };
                let target_index = pgs.index_of_slot(target_slot).unwrap();
                pgs.units[target_index].hitpoints -= damage;
                if pgs.units[target_index].hitpoints <= 0 {
                    pgs.remove_unit(target_slot);
                    return Ok(true);
                }
            }
            TYPE_HARVEST => {
                let (unit_x, unit_y, source_type_id, source_resources) = {
                    let unit = &pgs.units[index];
                    (unit.x, unit.y, unit.type_id, unit.resources)
                };
                let target_position = match action.parameter {
                    DIRECTION_UP => Some((unit_x, unit_y - 1)),
                    DIRECTION_RIGHT => Some((unit_x + 1, unit_y)),
                    DIRECTION_DOWN => Some((unit_x, unit_y + 1)),
                    DIRECTION_LEFT => Some((unit_x - 1, unit_y)),
                    _ => None,
                };
                let Some((x, y)) = target_position else {
                    return Ok(false);
                };
                let Some(target_slot) = pgs.get_unit_at(x, y).map(|u| u.slot) else {
                    return Ok(false);
                };
                if target_slot == slot {
                    return Ok(false);
                }
                let target_index = pgs.index_of_slot(target_slot).unwrap();
                let target_type_id = pgs.units[target_index].type_id;
                let target_is_resource = utt.unit_types[target_type_id].is_resource;
                let source_type = &utt.unit_types[source_type_id];
                if target_is_resource && source_type.can_harvest && source_resources == 0 {
                    let amount = source_type.harvest_amount;
                    pgs.units[target_index].resources -= amount;
                    if pgs.units[target_index].resources <= 0 {
                        pgs.remove_unit(target_slot);
                        let source_index = if target_index < index {
                            index - 1
                        } else {
                            index
                        };
                        pgs.units[source_index].resources = amount;
                        return Ok(true);
                    }
                    pgs.units[index].resources = amount;
                }
            }
            TYPE_RETURN => {
                let (unit_x, unit_y, source_resources, source_player) = {
                    let unit = &pgs.units[index];
                    (unit.x, unit.y, unit.resources, unit.player)
                };
                let base_position = match action.parameter {
                    DIRECTION_UP => Some((unit_x, unit_y - 1)),
                    DIRECTION_RIGHT => Some((unit_x + 1, unit_y)),
                    DIRECTION_DOWN => Some((unit_x, unit_y + 1)),
                    DIRECTION_LEFT => Some((unit_x - 1, unit_y)),
                    _ => None,
                };
                let Some((x, y)) = base_position else {
                    return Ok(false);
                };
                let Some(base_slot) = pgs.get_unit_at(x, y).map(|u| u.slot) else {
                    return Ok(false);
                };
                if base_slot == slot {
                    return Ok(false);
                }
                let base_index = pgs.index_of_slot(base_slot).unwrap();
                let is_stockpile = utt.unit_types[pgs.units[base_index].type_id].is_stockpile;
                if is_stockpile && source_resources > 0 {
                    if let Some(p) = pgs.get_player_mut(source_player) {
                        p.resources += source_resources;
                    }
                    pgs.units[index].resources = 0;
                }
            }
            TYPE_PRODUCE => {
                let tid = action.unit_type.expect("produce action without unit type");
                let (unit_x, unit_y, player) = {
                    let unit = &pgs.units[index];
                    (unit.x, unit.y, unit.player)
                };
                let mut target_x = unit_x;
                let mut target_y = unit_y;
                match action.parameter {
                    DIRECTION_UP => target_y -= 1,
                    DIRECTION_RIGHT => target_x += 1,
                    DIRECTION_DOWN => target_y += 1,
                    DIRECTION_LEFT => target_x -= 1,
                    _ => {}
                }
                let type_hp = utt.unit_types[tid].hp;
                // Java constructs the unit first, which consumes an ID even when
                // the production is rejected.
                let new_unit = Unit::new(player, tid, type_hp, target_x, target_y, 0);
                let cost = utt.unit_types[new_unit.type_id].cost;
                let player_resources = pgs.get_player(player).map(|p| p.resources).unwrap_or(0);
                if player_resources - cost >= 0 {
                    pgs.add_unit(new_unit)?;
                    if let Some(p) = pgs.get_player_mut(player) {
                        p.resources -= cost;
                    }
                } else {
                    // Java prints to stderr and leaves the state untouched.
                    eprintln!(
                        "Illegal action attempted ({action})! Resources of player {player} would have been negative!"
                    );
                }
            }
            _ => {}
        }
        Ok(false)
    }

    /// Java's `cloneIssue`: share the physical state and copy only assignments,
    /// then issue one action.
    ///
    /// Mutating the clone later triggers copy-on-write instead of Java's accidental
    /// aliasing of the shared map. The evaluate-only use cases are identical.
    pub fn clone_issue(&self, pa: &mut PlayerAction) -> Self {
        let mut gs = GameState {
            time: self.time,
            pgs: Arc::clone(&self.pgs),
            utt: Arc::clone(&self.utt),
            unit_actions: self.unit_actions.clone(),
            unit_cancellation_counter: self.unit_cancellation_counter,
            vector_observation: [RefCell::new(None), RefCell::new(None)],
            // Java's cloneIssue constructs a plain GameState, dropping the POGS
            // subclass, so the observer marker is intentionally not copied.
            observer: None,
        };
        gs.issue(pa);
        gs
    }

    /// Java's `cloneChangingUTT`, including the hit-point adjustment rule.
    pub fn clone_changing_utt(&self, new_utt: UnitTypeTable) -> Option<GameState> {
        let old_utt = Arc::clone(&self.utt);
        let mut gs = self.deep_clone();
        gs.utt = Arc::new(new_utt);
        let new_utt = Arc::clone(&gs.utt);
        let pgs = Arc::make_mut(&mut gs.pgs);
        for u in &mut pgs.units {
            let old_type = &old_utt.unit_types[u.type_id];
            let new_id = new_utt.index_of_name(&old_type.name)?;
            if u.hitpoints == old_type.hp {
                u.hitpoints = new_utt.unit_types[new_id].hp;
            }
            u.type_id = new_id;
        }
        Some(gs)
    }

    pub fn get_resource_usage(&self) -> ResourceUsage {
        let mut base = ResourceUsage::default();
        let unit_map = self.unit_slot_map();
        for assignment in &self.unit_actions {
            let unit = match &unit_map {
                Some(map) => map
                    .index_of(assignment.slot)
                    .map(|index| &self.pgs.units[index]),
                None => self.pgs.get_unit_by_slot(assignment.slot),
            };
            let Some(unit) = unit else {
                continue;
            };
            base.merge_reservation(&assignment.action.reservation(unit, &self.pgs, &self.utt));
        }
        base
    }

    pub fn get_next_change_time(&self) -> i32 {
        for p in &self.pgs.players {
            if self.can_execute_any_action(p.id) {
                return self.time;
            }
        }
        let unit_map = self.unit_slot_map();
        let mut next = -1;
        for a in &self.unit_actions {
            let unit = match &unit_map {
                Some(map) => map.index_of(a.slot).map(|index| &self.pgs.units[index]),
                None => self.pgs.get_unit_by_slot(a.slot),
            };
            if let Some(u) = unit {
                let t = a.time + a.action.eta(u, &self.utt);
                if next == -1 || t < next {
                    next = t;
                }
            }
        }
        if next == -1 {
            self.time
        } else {
            next
        }
    }

    /// Java's `GameState.free(x, y)`: terrain is clear, no unit occupies the
    /// cell, and no pending move/produce targets it.
    pub fn free(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || x >= self.pgs.width() || y >= self.pgs.height() {
            return false;
        }
        if self.pgs.get_terrain(x, y) != TERRAIN_NONE {
            return false;
        }
        if self.pgs.get_unit_at(x, y).is_some() {
            return false;
        }
        let unit_map = self.unit_slot_map();
        for assignment in &self.unit_actions {
            if assignment.action.action_type != TYPE_MOVE
                && assignment.action.action_type != TYPE_PRODUCE
            {
                continue;
            }
            let direction = assignment.action.parameter;
            if !(0..4).contains(&direction) {
                continue;
            }
            let unit = match &unit_map {
                Some(map) => map
                    .index_of(assignment.slot)
                    .map(|index| &self.pgs.units[index]),
                None => self.pgs.get_unit_by_slot(assignment.slot),
            };
            let Some(unit) = unit else {
                continue;
            };
            let target_x = unit.x + DIRECTION_OFFSET_X[direction as usize];
            let target_y = unit.y + DIRECTION_OFFSET_Y[direction as usize];
            if target_x == x && target_y == y {
                return false;
            }
        }
        true
    }

    /// Fills a flat row-major free-cell buffer, including terrain, units, and
    /// pending move/produce reservations. Matches Java's `GameState.free`.
    pub fn fill_all_free(&self, free: &mut [bool]) -> Result<()> {
        self.pgs.fill_all_free(free)?;
        let width = self.pgs.width();
        let height = self.pgs.height();
        let unit_map = self.unit_slot_map();
        for assignment in &self.unit_actions {
            if assignment.action.action_type != TYPE_MOVE
                && assignment.action.action_type != TYPE_PRODUCE
            {
                continue;
            }
            let direction = assignment.action.parameter;
            if !(0..4).contains(&direction) {
                continue;
            }
            let unit = match &unit_map {
                Some(map) => map
                    .index_of(assignment.slot)
                    .map(|index| &self.pgs.units[index]),
                None => self.pgs.get_unit_by_slot(assignment.slot),
            };
            let Some(unit) = unit else {
                continue;
            };
            let x = unit.x + DIRECTION_OFFSET_X[direction as usize];
            let y = unit.y + DIRECTION_OFFSET_Y[direction as usize];
            if x >= 0 && y >= 0 && x < width && y < height {
                free[(x + y * width) as usize] = false;
            }
        }
        Ok(())
    }

    pub fn get_all_free(&self) -> Vec<Vec<bool>> {
        let mut free = self.pgs.get_all_free();
        let unit_map = self.unit_slot_map();
        for a in &self.unit_actions {
            if a.action.action_type == TYPE_MOVE || a.action.action_type == TYPE_PRODUCE {
                let unit = match &unit_map {
                    Some(map) => map.index_of(a.slot).map(|index| &self.pgs.units[index]),
                    None => self.pgs.get_unit_by_slot(a.slot),
                };
                let Some(u) = unit else {
                    continue;
                };
                match a.action.parameter {
                    DIRECTION_UP => free[u.x as usize][(u.y - 1) as usize] = false,
                    DIRECTION_RIGHT => free[(u.x + 1) as usize][u.y as usize] = false,
                    DIRECTION_DOWN => free[u.x as usize][(u.y + 1) as usize] = false,
                    DIRECTION_LEFT => free[(u.x - 1) as usize][u.y as usize] = false,
                    _ => {}
                }
            }
        }
        free
    }

    pub fn is_unit_action_allowed(&self, u: &Unit, ua: &UnitAction) -> bool {
        if ua.action_type == TYPE_MOVE {
            let x2 = u.x + crate::action::DIRECTION_OFFSET_X[ua.parameter as usize];
            let y2 = u.y + crate::action::DIRECTION_OFFSET_Y[ua.parameter as usize];
            if x2 < 0
                || y2 < 0
                || x2 >= self.pgs.width()
                || y2 >= self.pgs.height()
                || self.pgs.get_terrain(x2, y2) == TERRAIN_WALL
                || self.pgs.get_unit_at(x2, y2).is_some()
            {
                return false;
            }
        }
        let empty = self.get_resource_usage();
        ua.reservation(u, &self.pgs, &self.utt)
            .consistent_with_usage(&empty, &self.pgs)
    }

    pub fn get_player_actions_single_unit(&self, unit: &Unit) -> Vec<PlayerAction> {
        let mut empty = PlayerAction::new();
        empty.r = self.get_resource_usage();
        if self.get_action_assignment(unit).is_some() {
            return vec![empty];
        }
        let actions = unit.get_unit_actions(&self.pgs, &self.utt, 10);
        empty.cartesian_product(&actions, unit, &self.pgs, &self.utt)
    }

    pub fn get_player_actions(&self, player_id: i32) -> Vec<PlayerAction> {
        let mut empty = PlayerAction::new();
        empty.r = self.get_resource_usage();
        let assigned = self.assignment_slot_filter();
        let mut l = vec![empty];
        for u in &self.pgs.units {
            let is_assigned = match &assigned {
                Some(filter) => filter.contains(u.slot),
                None => self.get_action_assignment(u).is_some(),
            };
            if u.player == player_id && !is_assigned {
                let actions = u.get_unit_actions(&self.pgs, &self.utt, 10);
                let mut l2 = Vec::with_capacity(l.len().saturating_mul(actions.len()));
                for pa in &l {
                    pa.cartesian_product_into(&actions, u, &self.pgs, &self.utt, &mut l2);
                }
                l = l2;
            }
        }
        l
    }

    pub fn observable(&self, x: i32, y: i32) -> bool {
        match self.observer {
            Some(observer) => self.observable_in_po(observer, x, y),
            None => true,
        }
    }

    /// Observer of the partial view wrapping this state, if any. This is the
    /// Rust equivalent of Java's `gs instanceof PartiallyObservableGameState`.
    pub fn partial_observer(&self) -> Option<i32> {
        self.observer
    }

    pub fn dump_action_assignments(&self) {
        for u in &self.pgs.units {
            if u.player >= 0 {
                match self.get_action_assignment(u) {
                    None => println!("unit({}) : -", u.id),
                    Some(a) => println!("unit({}) : {} at {}", u.id, a.action, a.time),
                }
            }
        }
    }

    pub fn to_xml(&self, include_constants: bool, compress_terrain: bool) -> String {
        let mut w = crate::xml::XmlWriter::new();
        self.write_xml(&mut w, include_constants, compress_terrain);
        w.into_string()
    }

    pub fn write_xml(
        &self,
        w: &mut crate::xml::XmlWriter,
        include_constants: bool,
        compress_terrain: bool,
    ) {
        w.open_attrs("rts.GameState", &format!("time=\"{}\"", self.time));
        self.pgs
            .write_xml(w, &self.utt, include_constants, compress_terrain);
        w.open("actions");
        for a in &self.unit_actions {
            let unit_id = self.pgs.get_unit_by_slot(a.slot).map(|u| u.id).unwrap_or(0);
            w.open_attrs(
                "unitAction",
                &format!("ID=\"{}\" time=\"{}\"", unit_id, a.time),
            );
            a.action.to_xml_named(w, &self.utt);
            w.close("unitAction");
        }
        w.close("actions");
        w.close("rts.GameState");
    }

    pub fn to_json(&self, include_constants: bool, compress_terrain: bool) -> String {
        let mut s = String::new();
        s.push_str("{\"time\":");
        s.push_str(&self.time.to_string());
        s.push_str(",\"pgs\":");
        self.pgs
            .write_json(&mut s, &self.utt, include_constants, compress_terrain);
        s.push_str(",\"actions\":[");
        for (i, a) in self.unit_actions.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let unit_id = self.pgs.get_unit_by_slot(a.slot).map(|u| u.id).unwrap_or(0);
            s.push_str("{\"ID\":");
            s.push_str(&unit_id.to_string());
            s.push_str(", \"time\":");
            s.push_str(&a.time.to_string());
            s.push_str(", \"action\":");
            a.action.to_json(&mut s, &self.utt);
            s.push('}');
        }
        s.push_str("]}");
        s
    }

    pub fn from_xml_str(s: &str, utt: &UnitTypeTable) -> Result<Self> {
        let doc = crate::xml::parse(s)?;
        Self::from_xml_node(crate::xml::root(&doc), utt)
    }

    pub fn from_xml_node(n: roxmltree::Node<'_, '_>, utt: &UnitTypeTable) -> Result<Self> {
        let pgs_node = crate::xml::req_child(n, "rts.PhysicalGameState")?;
        let pgs = PhysicalGameState::from_xml_node(pgs_node, utt)?;
        let mut gs = GameState::new(pgs, utt.clone());
        gs.time = crate::xml::attr_i32(n, "time")?;
        let actions_node = crate::xml::req_child(n, "actions")?;
        for action_node in crate::xml::element_children(actions_node) {
            let id = crate::xml::attr_i64(action_node, "ID")? as u64;
            let time = crate::xml::attr_i32(action_node, "time")?;
            let ua_node = crate::xml::req_child(action_node, "UnitAction")?;
            let action = UnitAction::from_xml_node(ua_node, utt)?;
            let unit = gs
                .get_unit(id)
                .ok_or_else(|| Error::Invalid(format!("unknown unit ID {id}")))?
                .clone();
            gs.put_assignment(UnitActionAssignment::new(unit.slot, action, time));
        }
        Ok(gs)
    }

    pub fn from_json_value(v: &serde_json::Value, utt: &UnitTypeTable) -> Result<Self> {
        let pgs_value = v
            .get("pgs")
            .ok_or_else(|| Error::Json("missing pgs".to_string()))?;
        let pgs = PhysicalGameState::from_json_value(pgs_value, utt)?;
        let mut gs = GameState::new(pgs, utt.clone());
        gs.time = crate::json::get_i32(v, "time", 0)?;
        let actions = crate::json::get_array(v, "actions")?;
        for item in actions {
            let id = crate::json::get_i64(item, "ID", -1)? as u64;
            let time = crate::json::get_i32(item, "time", 0)?;
            let action_value = item
                .get("action")
                .ok_or_else(|| Error::Json("missing action".to_string()))?;
            let action = UnitAction::from_json_value(action_value, utt)?;
            let unit = gs
                .get_unit(id)
                .ok_or_else(|| Error::Invalid(format!("unknown unit ID {id}")))?
                .clone();
            gs.put_assignment(UnitActionAssignment::new(unit.slot, action, time));
        }
        Ok(gs)
    }

    pub fn from_json_str(s: &str, utt: &UnitTypeTable) -> Result<Self> {
        let v = crate::json::parse(s)?;
        Self::from_json_value(&v, utt)
    }

    /// Java's `GameState.equals(Object)`.
    pub fn equals(&self, other: &GameState) -> bool {
        if self.time != other.time {
            return false;
        }
        if !self.pgs.equivalents(&other.pgs) {
            return false;
        }
        for (u, v) in self.pgs.units.iter().zip(other.pgs.units.iter()) {
            let a = self.get_action_assignment(u);
            let b = other.get_action_assignment(v);
            match (a, b) {
                (None, None) => {}
                (Some(a), Some(b)) => {
                    if a.time != b.time || !a.action.java_eq(&b.action) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }
}

impl PlayerAction {
    /// Constructs a player action from the vector representation used by RL
    /// environments. See `PlayerAction.fromVectorAction` in Java.
    pub fn from_vector_action(
        actions: &[Vec<i32>],
        gs: &GameState,
        utt: &UnitTypeTable,
        current_player: i32,
        max_attack_radius: i32,
    ) -> PlayerAction {
        let mut pa = PlayerAction::new();
        pa.set_resource_usage(gs.get_resource_usage());

        for action in actions {
            let pos = action[0];
            let x = pos % gs.pgs.width();
            let y = pos / gs.pgs.width();
            let Some(u) = gs.pgs.get_unit_at(x, y).cloned() else {
                continue;
            };
            if u.player != current_player || gs.get_action_assignment(&u).is_some() {
                continue;
            }
            let ua = UnitAction::from_vector_action(action, utt, &u, max_attack_radius);
            let reservation = ua.reservation(&u, &gs.pgs, utt);
            if reservation.consistent_with_usage(pa.resource_usage(), &gs.pgs) {
                pa.r.merge_reservation(&reservation);
                pa.add_unit_action(u, ua);
            }
        }
        pa
    }
}

impl std::fmt::Display for GameState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "ObservableGameState: {}", self.time)?;
        for p in &self.pgs.players {
            writeln!(f, "player {}: {}", p.id, p.resources)?;
        }
        for a in &self.unit_actions {
            writeln!(f, "    unit({}) -> {} {}", a.slot, a.time, a.action)?;
        }
        write!(f, "{}", self.pgs)
    }
}
