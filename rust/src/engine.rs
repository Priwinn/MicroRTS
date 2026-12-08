//! Core simulation state: `Unit`, `Player`, `PhysicalGameState` and `GameState`.
//!
//! Units live in stable slots; `order` preserves the Java `LinkedList<Unit>` scan
//! order and `occupancy` gives O(1) coordinate lookups. Pending actions are kept
//! in a slot-indexed array plus an insertion-order list, mirroring Java's
//! `LinkedHashMap<Unit, UnitActionAssignment>`.

use crate::actions::{PlayerAction, TYPE_MOVE, TYPE_NONE, TYPE_PRODUCE};
use crate::map::{MapData, UnitData};
use crate::types::{JavaRandom, UnitTypeTable, CANCEL_ALTERNATING, CANCEL_BOTH, CANCEL_RANDOM};
use std::collections::HashSet;

pub const TERRAIN_NONE: u8 = 0;
pub const TERRAIN_WALL: u8 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Player {
    pub id: i32,
    pub resources: i32,
}

/// Mirrors `rts.units.Unit`. Timings are cached because the `UnitTypeTable` is
/// immutable for the lifetime of a game; `type_id` is its table index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub id: i64,
    pub player: i32,
    pub type_id: usize,
    pub x: i32,
    pub y: i32,
    pub resources: i32,
    pub hitpoints: i32,
    pub move_time: i32,
    pub attack_time: i32,
    pub harvest_time: i32,
}

impl Unit {
    pub fn from_data(data: &UnitData, utt: &UnitTypeTable) -> Self {
        let t = &utt.unit_types[utt.type_by_name_or_panic(&data.unit_type)];
        Self {
            id: data.id,
            player: data.player,
            type_id: t.id,
            x: data.x,
            y: data.y,
            resources: data.resources,
            hitpoints: data.hitpoints,
            move_time: t.move_time,
            attack_time: t.attack_time,
            harvest_time: t.harvest_time,
        }
    }

    pub fn new_auto(player: i32, type_id: usize, x: i32, y: i32, utt: &UnitTypeTable, id: i64) -> Self {
        let t = &utt.unit_types[type_id];
        Self {
            id,
            player,
            type_id,
            x,
            y,
            resources: 0,
            hitpoints: t.hp,
            move_time: t.move_time,
            attack_time: t.attack_time,
            harvest_time: t.harvest_time,
        }
    }
}

/// Mirrors `rts.PhysicalGameState`.
#[derive(Clone, Debug)]
pub struct PhysicalGameState {
    pub width: i32,
    pub height: i32,
    pub terrain: Vec<u8>,
    pub players: Vec<Player>,
    pub units: Vec<Unit>,
    pub alive: Vec<bool>,
    /// Java's `LinkedList<Unit>` iteration order, as stable slot indices.
    pub order: Vec<usize>,
    free_slots: Vec<usize>,
    occupancy: Vec<Option<usize>>,
    /// Java's static `Unit.next_ID`, held per environment so games are isolated.
    pub next_id: i64,
}

impl PhysicalGameState {
    pub fn new(width: i32, height: i32) -> Self {
        let cells = (width * height) as usize;
        Self {
            width,
            height,
            terrain: vec![TERRAIN_NONE; cells],
            players: Vec::new(),
            units: Vec::new(),
            alive: Vec::new(),
            order: Vec::new(),
            free_slots: Vec::new(),
            occupancy: vec![None; cells],
            next_id: 0,
        }
    }

    pub fn from_map(map: &MapData, utt: &UnitTypeTable) -> Self {
        let mut pgs = Self::new(map.width, map.height);
        pgs.terrain = map.terrain.clone();
        for player in &map.players {
            pgs.add_player(Player {
                id: player.id,
                resources: player.resources,
            });
        }
        for data in &map.units {
            let unit = Unit::from_data(data, utt);
            // Unit.fromXML advances next_ID, then the explicit-ID constructor
            // sets it to ID+1; the net effect is max(ID)+1.
            if unit.id >= pgs.next_id {
                pgs.next_id = unit.id + 1;
            }
            pgs.add_unit(unit);
        }
        pgs
    }

    pub fn add_player(&mut self, player: Player) {
        assert_eq!(player.id as usize, self.players.len(), "players must be added in ID order");
        self.players.push(player);
    }

    /// Java `addUnit`: throws when a unit is already at the target position and
    /// appends the new unit to the end of the unit list.
    pub fn add_unit(&mut self, unit: Unit) {
        if self.unit_at(unit.x, unit.y).is_some() {
            panic!("added two units in position: ({}, {})", unit.x, unit.y);
        }
        let slot = if let Some(slot) = self.free_slots.pop() {
            self.units[slot] = unit;
            self.alive[slot] = true;
            slot
        } else {
            let slot = self.units.len();
            self.units.push(unit);
            self.alive.push(true);
            slot
        };
        self.order.push(slot);
        let cell = self.cell(slot);
        self.occupancy[cell] = Some(slot);
    }

    pub fn remove_unit(&mut self, slot: usize) {
        if !self.alive[slot] {
            return;
        }
        let cell = self.cell(slot);
        if self.occupancy[cell] == Some(slot) {
            self.occupancy[cell] = None;
        }
        self.alive[slot] = false;
        self.order.retain(|&s| s != slot);
        self.free_slots.push(slot);
    }

    pub fn move_unit(&mut self, slot: usize, x: i32, y: i32) {
        let old_cell = self.cell(slot);
        if self.occupancy[old_cell] == Some(slot) {
            self.occupancy[old_cell] = None;
        }
        self.units[slot].x = x;
        self.units[slot].y = y;
        if x >= 0 && y >= 0 && x < self.width && y < self.height {
            self.occupancy[(x + y * self.width) as usize] = Some(slot);
        }
    }

    fn cell(&self, slot: usize) -> usize {
        let u = &self.units[slot];
        (u.x + u.y * self.width) as usize
    }

    pub fn get_terrain(&self, x: i32, y: i32) -> u8 {
        self.terrain[(x + y * self.width) as usize]
    }

    pub fn set_terrain(&mut self, x: i32, y: i32, value: u8) {
        let cell = (x + y * self.width) as usize;
        self.terrain[cell] = value;
    }

    pub fn unit_at(&self, x: i32, y: i32) -> Option<usize> {
        if x < 0 || y < 0 || x >= self.width || y >= self.height {
            return None;
        }
        self.occupancy[(x + y * self.width) as usize]
    }

    pub fn unit_by_id(&self, id: i64) -> Option<usize> {
        self.order.iter().copied().find(|&slot| self.units[slot].id == id)
    }

    pub fn player(&self, id: i32) -> &Player {
        &self.players[id as usize]
    }

    pub fn winner(&self) -> i32 {
        let mut counts = vec![0i32; self.players.len()];
        for &slot in &self.order {
            let player = self.units[slot].player;
            if player >= 0 {
                counts[player as usize] += 1;
            }
        }
        let mut winner = -1;
        for (i, &count) in counts.iter().enumerate() {
            if count > 0 {
                if winner == -1 {
                    winner = i as i32;
                } else {
                    return -1;
                }
            }
        }
        winner
    }

    pub fn gameover(&self) -> bool {
        let mut counts = vec![0i32; self.players.len()];
        let mut total = 0;
        for &slot in &self.order {
            let player = self.units[slot].player;
            if player >= 0 {
                counts[player as usize] += 1;
                total += 1;
            }
        }
        if total == 0 {
            return true;
        }
        let mut winner = -1;
        for (i, &count) in counts.iter().enumerate() {
            if count > 0 {
                if winner == -1 {
                    winner = i as i32;
                } else {
                    return false;
                }
            }
        }
        winner != -1
    }

    pub fn get_all_free(&self) -> Vec<Vec<bool>> {
        let mut free = vec![vec![true; self.height as usize]; self.width as usize];
        for x in 0..self.width {
            for y in 0..self.height {
                free[x as usize][y as usize] = self.get_terrain(x, y) == TERRAIN_NONE;
            }
        }
        for &slot in &self.order {
            let u = &self.units[slot];
            free[u.x as usize][u.y as usize] = false;
        }
        free
    }

    pub fn reset_all_units_hp(&mut self, utt: &UnitTypeTable) {
        for &slot in &self.order {
            let hp = utt.unit_types[self.units[slot].type_id].hp;
            self.units[slot].hitpoints = hp;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitActionAssignment {
    pub action: crate::actions::UnitAction,
    pub time: i32,
}

/// Mirrors `rts.GameState`.
#[derive(Clone, Debug)]
pub struct GameState {
    pub pgs: PhysicalGameState,
    pub utt: UnitTypeTable,
    pub time: i32,
    pub unit_cancelation_counter: i32,
    pub assignments: Vec<Option<UnitActionAssignment>>,
    /// `LinkedHashMap` insertion order of pending assignments.
    pub assignment_order: Vec<usize>,
    /// Seedable replacement for Java's static `UnitAction.r` / `GameState.r`.
    pub damage_rng: JavaRandom,
    pub conflict_rng: JavaRandom,
}

impl GameState {
    pub fn new(pgs: PhysicalGameState, utt: UnitTypeTable) -> Self {
        Self::with_seeds(pgs, utt, 0, 0)
    }

    pub fn with_seeds(pgs: PhysicalGameState, utt: UnitTypeTable, damage_seed: i64, conflict_seed: i64) -> Self {
        let assignments = vec![None; pgs.units.len()];
        Self {
            pgs,
            utt,
            time: 0,
            unit_cancelation_counter: 0,
            assignments,
            assignment_order: Vec::new(),
            damage_rng: JavaRandom::new(damage_seed),
            conflict_rng: JavaRandom::new(conflict_seed),
        }
    }

    pub fn get_unit_action(&self, slot: usize) -> Option<&crate::actions::UnitAction> {
        self.assignments[slot].as_ref().map(|a| &a.action)
    }

    pub fn get_assignment(&self, slot: usize) -> Option<&UnitActionAssignment> {
        self.assignments[slot].as_ref()
    }

    fn set_assignment(&mut self, slot: usize, assignment: UnitActionAssignment) {
        if self.assignments[slot].is_none() {
            self.assignment_order.push(slot);
        }
        self.assignments[slot] = Some(assignment);
    }

    fn remove_assignment(&mut self, slot: usize) {
        self.assignments[slot] = None;
        self.assignment_order.retain(|&s| s != slot);
    }

    /// Produced units get new stable slots; grow the assignment table to match.
    fn sync_slots(&mut self) {
        if self.assignments.len() < self.pgs.units.len() {
            self.assignments.resize(self.pgs.units.len(), None);
        }
    }

    pub fn remove_unit(&mut self, slot: usize) {
        self.pgs.remove_unit(slot);
        self.remove_assignment(slot);
    }

    pub fn winner(&self) -> i32 {
        self.pgs.winner()
    }

    pub fn gameover(&self) -> bool {
        self.pgs.gameover()
    }

    pub fn is_complete(&self) -> bool {
        for &slot in &self.pgs.order {
            if self.pgs.units[slot].player != -1 && self.get_unit_action(slot).is_none() {
                return false;
            }
        }
        true
    }

    pub fn can_execute_any_action(&self, player: i32) -> bool {
        for &slot in &self.pgs.order {
            if self.pgs.units[slot].player == player && self.assignments[slot].is_none() {
                return true;
            }
        }
        false
    }

    pub fn free(&self, x: i32, y: i32) -> bool {
        if self.pgs.get_terrain(x, y) != TERRAIN_NONE || self.pgs.unit_at(x, y).is_some() {
            return false;
        }
        for &slot in &self.assignment_order {
            let action = &self.assignments[slot].as_ref().unwrap().action;
            if action.type_ == TYPE_MOVE || action.type_ == TYPE_PRODUCE {
                let u = &self.pgs.units[slot];
                let occupied = match action.parameter {
                    0 => u.x == x && u.y == y + 1,
                    1 => u.x == x - 1 && u.y == y,
                    2 => u.x == x && u.y == y - 1,
                    3 => u.x == x + 1 && u.y == y,
                    _ => false,
                };
                if occupied {
                    return false;
                }
            }
        }
        true
    }

    pub fn get_all_free(&self) -> Vec<Vec<bool>> {
        let mut free = self.pgs.get_all_free();
        for &slot in &self.assignment_order {
            let action = &self.assignments[slot].as_ref().unwrap().action;
            if action.type_ == TYPE_MOVE || action.type_ == TYPE_PRODUCE {
                let u = &self.pgs.units[slot];
                match action.parameter {
                    0 => free[u.x as usize][(u.y - 1) as usize] = false,
                    1 => free[(u.x + 1) as usize][u.y as usize] = false,
                    2 => free[u.x as usize][(u.y + 1) as usize] = false,
                    3 => free[(u.x - 1) as usize][u.y as usize] = false,
                    _ => {}
                }
            }
        }
        free
    }

    pub fn observable(&self, _x: i32, _y: i32) -> bool {
        true
    }

    /// `GameState.issue(PlayerAction)`. Takes the action by value (Java mutates
    /// its pairs when conflicts cancel them).
    pub fn issue(&mut self, pa: &mut PlayerAction) -> bool {
        self.sync_slots();
        let mut issued = false;
        for i in 0..pa.entries.len() {
            let unit_slot = pa.entries[i].unit;
            let new_usage = pa.entries[i]
                .action
                .resource_usage(&self.pgs.units[unit_slot], &self.pgs);

            let mut index = 0;
            while index < self.assignment_order.len() {
                let other_slot = self.assignment_order[index];
                let (conflict, other_time, other_duration) = {
                    let assignment = self.assignments[other_slot].as_ref().unwrap();
                    let other_usage = assignment
                        .action
                        .resource_usage(&self.pgs.units[other_slot], &self.pgs);
                    (
                        !other_usage.consistent_with(&new_usage, self),
                        assignment.time,
                        assignment.action.eta(&self.pgs.units[other_slot]),
                    )
                };
                if conflict {
                    let new_duration = pa.entries[i].action.eta(&self.pgs.units[unit_slot]);
                    let min_duration = other_duration.min(new_duration);
                    let mut cancel_old = false;
                    let mut cancel_new = false;
                    if other_time == self.time {
                        match self.utt.move_conflict_resolution_strategy {
                            CANCEL_BOTH => {
                                cancel_old = true;
                                cancel_new = true;
                            }
                            CANCEL_RANDOM => {
                                if self.conflict_rng.next_int_bound(2) == 0 {
                                    cancel_new = true;
                                } else {
                                    cancel_old = true;
                                }
                            }
                            CANCEL_ALTERNATING => {
                                if self.unit_cancelation_counter % 2 == 0 {
                                    cancel_new = true;
                                } else {
                                    cancel_old = true;
                                }
                                self.unit_cancelation_counter += 1;
                            }
                            other => panic!("unknown move conflict resolution strategy: {other}"),
                        }
                    } else {
                        // Inconsistent actions from different cycles: only the
                        // new one is cancelled, with UnitAction's default -1 duration.
                        cancel_new = true;
                        min_duration_reset(&mut pa.entries[i].action);
                    }
                    if cancel_old {
                        self.assignments[other_slot].as_mut().unwrap().action =
                            crate::actions::UnitAction::none_with_duration(min_duration);
                    }
                    if cancel_new && other_time == self.time {
                        pa.entries[i].action =
                            crate::actions::UnitAction::none_with_duration(min_duration);
                    }
                }
                index += 1;
            }

            self.set_assignment(
                unit_slot,
                UnitActionAssignment {
                    action: pa.entries[i].action.clone(),
                    time: self.time,
                },
            );
            if pa.entries[i].action.type_ != TYPE_NONE {
                issued = true;
            }
        }
        issued
    }

    /// `GameState.issueSafe(PlayerAction)` — slower validation path used by the
    /// main loop. The Java diagnostics are not part of the behavioural contract.
    pub fn issue_safe(&mut self, pa: &mut PlayerAction) -> bool {
        self.sync_slots();
        assert!(self.integrity_check(), "GameState inconsistent before issueSafe");
        let mut pa_player = -1;
        for entry in &pa.entries {
            let player = self.pgs.units[entry.unit].player;
            if pa_player == -1 {
                pa_player = player;
            } else {
                assert_eq!(pa_player, player, "PlayerAction has units from more than one player");
            }
        }

        for i in 0..pa.entries.len() {
            let mut unit_slot = pa.entries[i].unit;
            let duration = pa.entries[i].action.eta(&self.pgs.units[unit_slot]);
            if !crate::generator::can_execute_action(unit_slot, &pa.entries[i].action, self) {
                pa.entries[i].action = crate::actions::UnitAction::none_with_duration(duration);
            }
            // Java substitutes a unit at the same coordinates when the action
            // refers to a unit from a cloned state. Stable slots normally match.
            if !self.pgs.alive[unit_slot] {
                let (x, y) = (self.pgs.units[unit_slot].x, self.pgs.units[unit_slot].y);
                unit_slot = self
                    .pgs
                    .order
                    .iter()
                    .copied()
                    .find(|&slot| self.pgs.units[slot].x == x && self.pgs.units[slot].y == y)
                    .expect("issueSafe: no substitute unit found");
                pa.entries[i].unit = unit_slot;
            }

            let usage = pa.entries[i].action.resource_usage(&self.pgs.units[unit_slot], &self.pgs);
            let width = self.pgs.width;
            let mut illegal = false;
            for position in usage.positions_used {
                let y = position / width;
                let x = position % width;
                if x < 0
                    || y < 0
                    || x >= width
                    || y >= self.pgs.height
                    || self.pgs.get_terrain(x, y) != TERRAIN_NONE
                    || self.pgs.unit_at(x, y).is_some()
                {
                    illegal = true;
                }
            }
            if illegal {
                pa.entries[i].action = crate::actions::UnitAction::none_with_duration(duration);
            }
        }

        let result = self.issue(pa);
        assert!(self.integrity_check(), "GameState inconsistent after issueSafe");
        result
    }

    pub fn force_execute_all_actions(&mut self) {
        let ready = self.assignment_order.clone();
        for slot in ready {
            let action = match self.assignments[slot].take() {
                Some(a) => a.action,
                None => continue,
            };
            self.assignment_order.retain(|&s| s != slot);
            action.execute(slot, self);
            self.sync_slots();
        }
    }

    /// `GameState.cycle()`: increments time, executes all actions whose ETA has
    /// elapsed, and returns `gameover()`.
    pub fn cycle(&mut self) -> bool {
        self.time += 1;
        let ready: Vec<usize> = self
            .assignment_order
            .iter()
            .copied()
            .filter(|&slot| {
                let a = self.assignments[slot].as_ref().unwrap();
                a.time + a.action.eta(&self.pgs.units[slot]) <= self.time
            })
            .collect();
        for slot in ready {
            let action = self.assignments[slot].take().unwrap().action;
            self.assignment_order.retain(|&s| s != slot);
            action.execute(slot, self);
            self.sync_slots();
        }
        self.gameover()
    }

    pub fn get_next_change_time(&self) -> i32 {
        for i in 0..self.pgs.players.len() {
            if self.can_execute_any_action(i as i32) {
                return self.time;
            }
        }
        let mut next = -1;
        for &slot in &self.assignment_order {
            let a = self.assignments[slot].as_ref().unwrap();
            let t = a.time + a.action.eta(&self.pgs.units[slot]);
            if next == -1 || t < next {
                next = t;
            }
        }
        if next == -1 {
            self.time
        } else {
            next
        }
    }

    pub fn get_resource_usage(&self) -> crate::actions::ResourceUsage {
        let mut usage = crate::actions::ResourceUsage::default();
        for &slot in &self.assignment_order {
            let a = self.assignments[slot].as_ref().unwrap();
            let ru = a.action.resource_usage(&self.pgs.units[slot], &self.pgs);
            usage.merge(&ru);
        }
        usage
    }

    pub fn integrity_check(&self) -> bool {
        let mut seen = HashSet::new();
        for &slot in &self.assignment_order {
            if !self.pgs.alive[slot] || !seen.insert(slot) {
                return false;
            }
        }
        true
    }

    /// Six [player][feature][y][x] planes, flattened as `Vec<i32>` per feature.
    pub fn vector_observation(&self, player: usize) -> [Vec<i32>; 6] {
        let size = (self.pgs.width * self.pgs.height) as usize;
        let mut planes: [Vec<i32>; 6] = std::array::from_fn(|_| vec![0; size]);
        for &slot in &self.pgs.order {
            let u = &self.pgs.units[slot];
            let index = (u.x + u.y * self.pgs.width) as usize;
            planes[0][index] = u.hitpoints;
            planes[1][index] = u.resources;
            if u.player >= 0 {
                planes[2][index] = ((u.player + player as i32) % 2) + 1;
            }
            planes[3][index] = u.type_id as i32 + 1;
            if let Some(action) = self.get_unit_action(slot) {
                planes[4][index] = action.type_;
            }
        }
        planes[5].copy_from_slice(
            &self.pgs.terrain[..size].iter().map(|&v| v as i32).collect::<Vec<_>>(),
        );
        planes
    }
}

fn min_duration_reset(action: &mut crate::actions::UnitAction) {
    *action = crate::actions::UnitAction::none();
}
