//! Game state and simulation (`rts.GameState`, `rts.UnitActionAssignment`).
//!
//! The tricky parts are deliberate ports of the Java behavior: assignments are
//! kept in insertion order, ready actions are collected before execution, and a
//! unit killed earlier in a cycle still executes its already-collected action.

use crate::action::{
    PlayerAction, ResourceUsage, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_OFFSET_X,
    DIRECTION_OFFSET_Y, DIRECTION_RIGHT, DIRECTION_UP, TYPE_MOVE, TYPE_NONE, TYPE_PRODUCE,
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

    pub fn get_unit(&self, id: u64) -> Option<&Unit> {
        self.pgs.get_unit(id)
    }

    pub fn get_player(&self, id: i32) -> Option<&Player> {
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
        let mut used: Vec<u64> = Vec::new();
        for a in &self.unit_actions {
            if self.pgs.index_of_slot(a.slot).is_none() {
                eprintln!("integrityCheck: unit does not exist!");
                return false;
            }
            if used.contains(&a.slot) {
                eprintln!("integrityCheck: two actions to the same unit!");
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

        for i in 0..pa.actions.len() {
            let stored_unit = pa.actions[i].0.clone();
            let mut new_action = pa.actions[i].1.clone();
            // Java uses the Unit reference from the action. If it is still in the
            // state, live fields are visible; otherwise the action's snapshot is
            // the best equivalent.
            let unit = self
                .pgs
                .get_unit_by_slot(stored_unit.slot)
                .cloned()
                .unwrap_or_else(|| stored_unit.clone());
            let ru = new_action.resource_usage(&unit, &self.pgs, &self.utt);

            let assignment_count = self.unit_actions.len();
            for j in 0..assignment_count {
                let (old_slot, old_time) = {
                    let a = &self.unit_actions[j];
                    (a.slot, a.time)
                };
                let Some(old_unit) = self.pgs.get_unit_by_slot(old_slot).cloned() else {
                    continue;
                };
                let old_action = self.unit_actions[j].action.clone();
                let old_ru = old_action.resource_usage(&old_unit, &self.pgs, &self.utt);
                if old_ru.consistent_with(&ru, &self.pgs) {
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
                    let duration1 = old_action.eta(&old_unit, &self.utt);
                    let duration2 = new_action.eta(&unit, &self.utt);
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

            pa.actions[i].1 = new_action.clone();
            if new_action.action_type != TYPE_NONE {
                return_value = true;
            }
            self.put_assignment(UnitActionAssignment::new(
                stored_unit.slot,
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
        let mut ready: Vec<(u64, Unit, UnitAction)> = Vec::new();
        for a in &self.unit_actions {
            if let Some(u) = self.pgs.get_unit_by_slot(a.slot) {
                if a.action.eta(u, &self.utt) + a.time <= self.time {
                    ready.push((a.slot, u.clone(), a.action.clone()));
                }
            }
        }

        for (slot, fallback, action) in ready {
            self.remove_assignment(slot);
            self.execute_one(slot, fallback, &action)?;
        }
        Ok(self.gameover())
    }

    /// Forces execution of every assigned action, regardless of ETA.
    pub fn force_execute_all_actions(&mut self) -> Result<()> {
        let mut ready: Vec<(u64, Unit, UnitAction)> = Vec::new();
        for a in &self.unit_actions {
            if let Some(u) = self.pgs.get_unit_by_slot(a.slot) {
                ready.push((a.slot, u.clone(), a.action.clone()));
            }
        }
        for (slot, fallback, action) in ready {
            self.remove_assignment(slot);
            self.execute_one(slot, fallback, &action)?;
        }
        Ok(())
    }

    fn execute_one(&mut self, slot: u64, fallback: Unit, action: &UnitAction) -> Result<()> {
        let active_index = self.pgs.index_of_slot(slot);
        let mut unit = if let Some(index) = active_index {
            Arc::make_mut(&mut self.pgs).units.remove(index)
        } else {
            fallback
        };

        let execution = {
            let pgs = Arc::make_mut(&mut self.pgs);
            action.execute_on(&mut unit, pgs, &self.utt)
        };
        let result = match &execution {
            Ok(_) => Ok(()),
            Err(e) => Err(e.clone()),
        };
        let removed_index = execution.ok().flatten();

        if let Some(index) = active_index {
            // Removing the source before executing shifts the list. Compensate if
            // the executed action removed a unit that was before the source.
            let mut insert_at = index;
            if let Some(removed) = removed_index {
                if removed < insert_at {
                    insert_at -= 1;
                }
            }
            let units = &mut Arc::make_mut(&mut self.pgs).units;
            units.insert(insert_at.min(units.len()), unit);
        }

        // Java's UnitAction.execute calls GameState.removeUnit, which drops the
        // assignment of a killed unit. execute_on only knows the physical state,
        // so clean up the corresponding assignments here. Actions that were
        // already collected for this cycle still execute from the ready list.
        let pgs = &self.pgs;
        self.unit_actions
            .retain(|a| pgs.index_of_slot(a.slot).is_some());
        result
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
        for u in &self.pgs.units {
            if let Some(a) = self.get_action_assignment(u) {
                let ru = a.action.resource_usage(u, &self.pgs, &self.utt);
                base.merge(&ru);
            }
        }
        base
    }

    pub fn get_next_change_time(&self) -> i32 {
        for p in &self.pgs.players {
            if self.can_execute_any_action(p.id) {
                return self.time;
            }
        }
        let mut next = -1;
        for a in &self.unit_actions {
            if let Some(u) = self.pgs.get_unit_by_slot(a.slot) {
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
            let Some(unit) = self.pgs.get_unit_by_slot(assignment.slot) else {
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
            let Some(unit) = self.pgs.get_unit_by_slot(assignment.slot) else {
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
        for a in &self.unit_actions {
            if a.action.action_type == TYPE_MOVE || a.action.action_type == TYPE_PRODUCE {
                let Some(u) = self.pgs.get_unit_by_slot(a.slot) else {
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
        let mut empty = PlayerAction::new();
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
        for u2 in &self.pgs.units {
            if let Some(a) = self.get_action_assignment(u2) {
                let ru = a.action.resource_usage(u2, &self.pgs, &self.utt);
                empty.r.merge(&ru);
            }
        }
        ua.resource_usage(u, &self.pgs, &self.utt)
            .consistent_with(&empty.r, &self.pgs)
    }

    pub fn get_player_actions_single_unit(&self, unit: &Unit) -> Vec<PlayerAction> {
        let mut empty = PlayerAction::new();
        for u in &self.pgs.units {
            if let Some(a) = self.get_action_assignment(u) {
                let ru = a.action.resource_usage(u, &self.pgs, &self.utt);
                empty.r.merge(&ru);
            }
        }
        if self.get_action_assignment(unit).is_some() {
            return vec![empty];
        }
        let actions = unit.get_unit_actions(&self.pgs, &self.utt, 10);
        empty.cartesian_product(&actions, unit, &self.pgs, &self.utt)
    }

    pub fn get_player_actions(&self, player_id: i32) -> Vec<PlayerAction> {
        let mut empty = PlayerAction::new();
        for u in &self.pgs.units {
            if let Some(a) = self.get_action_assignment(u) {
                let ru = a.action.resource_usage(u, &self.pgs, &self.utt);
                empty.r.merge(&ru);
            }
        }
        let mut l = vec![empty];
        for u in &self.pgs.units {
            if u.player == player_id && self.get_action_assignment(u).is_none() {
                let actions = u.get_unit_actions(&self.pgs, &self.utt, 10);
                let mut l2 = Vec::new();
                for pa in &l {
                    l2.extend(pa.cartesian_product(&actions, u, &self.pgs, &self.utt));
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
        let mut base_ru = ResourceUsage::default();
        for u in &gs.pgs.units {
            if let Some(a) = gs.get_action_assignment(u) {
                let ru = a.action.resource_usage(u, &gs.pgs, utt);
                base_ru.merge(&ru);
            }
        }
        pa.set_resource_usage(base_ru);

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
            let ru = ua.resource_usage(&u, &gs.pgs, utt);
            if ru.consistent_with(pa.resource_usage(), &gs.pgs) {
                pa.r.merge(&ru);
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
