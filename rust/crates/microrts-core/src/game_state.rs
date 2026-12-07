//! Fully observable game state, action assignment and simulation loop.

use crate::action::{UnitAction, TYPE_MOVE, TYPE_NONE, TYPE_PRODUCE};
use crate::error::{Error, Result};
use crate::map::{PhysicalGameState, TERRAIN_NONE, TERRAIN_WALL};
use crate::player::Player;
use crate::player_action::PlayerAction;
use crate::random::JavaRandom;
use crate::resource_usage::ResourceUsage;
use crate::unit::Unit;
use crate::unit_type::{
    UnitTypeTable, MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING,
    MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH, MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM,
};
use crate::xml::{XmlNode, XmlOut};
use indexmap::IndexMap;
use serde_json::{json, Value};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct UnitActionAssignment {
    pub unit_id: i64,
    pub action: UnitAction,
    pub time: i32,
}

#[derive(Clone, Debug)]
pub struct GameState {
    time: i32,
    pgs: PhysicalGameState,
    utt: Arc<UnitTypeTable>,
    unit_actions: IndexMap<i64, UnitActionAssignment>,
    unit_cancelation_counter: i32,
    damage_rng: JavaRandom,
    conflict_rng: JavaRandom,
    /// `None` for a fully observable state; `Some(player)` for a
    /// `PartiallyObservableGameState` observer.
    observer: Option<i32>,
}

/// Reusable storage for feature-major vector observations.
///
/// Layout is `[feature][y][x]`, exactly like Java's `vectorObservation[player]`.
/// Reusing a buffer avoids the per-call allocation that dominates observation
/// extraction on large maps.
#[derive(Clone, Debug, Default)]
pub struct ObservationBuffer {
    features: usize,
    height: usize,
    width: usize,
    data: Vec<i32>,
}

impl ObservationBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    fn resize(&mut self, features: usize, height: usize, width: usize) {
        if self.features == features && self.height == height && self.width == width {
            return;
        }
        self.features = features;
        self.height = height;
        self.width = width;
        self.data = vec![0; features * height * width];
    }

    pub fn shape(&self) -> (usize, usize, usize) {
        (self.features, self.height, self.width)
    }

    pub fn as_slice(&self) -> &[i32] {
        &self.data
    }

    pub fn get(&self, feature: usize, y: usize, x: usize) -> i32 {
        self.data[(feature * self.height + y) * self.width + x]
    }

    /// Convert to the nested shape used by the legacy Java-facing API.
    pub fn to_nested(&self) -> Vec<Vec<Vec<i32>>> {
        (0..self.features)
            .map(|feature| {
                (0..self.height)
                    .map(|y| {
                        let start = (feature * self.height + y) * self.width;
                        self.data[start..start + self.width].to_vec()
                    })
                    .collect()
            })
            .collect()
    }
}

impl GameState {
    pub fn new(pgs: PhysicalGameState, utt: UnitTypeTable) -> Self {
        Self::with_shared_utt(pgs, Arc::new(utt))
    }

    pub fn with_shared_utt(pgs: PhysicalGameState, utt: Arc<UnitTypeTable>) -> Self {
        Self {
            time: 0,
            pgs,
            utt,
            unit_actions: IndexMap::new(),
            unit_cancelation_counter: 0,
            damage_rng: JavaRandom::new(0),
            conflict_rng: JavaRandom::new(0),
            observer: None,
        }
    }

    /// Create a partially observable view for `observer`.
    ///
    /// Mirrors `PartiallyObservableGameState`: the state is cloned, then
    /// units owned by another player are removed unless a friendly unit can
    /// see their cell.
    pub fn new_partially_observable(gs: &GameState, observer: i32) -> GameState {
        let mut state = gs.clone_state();
        state.observer = Some(observer);
        let to_delete: Vec<i64> = state
            .pgs
            .get_units()
            .iter()
            .filter(|unit| unit.player != observer && !state.observable(unit.x, unit.y))
            .map(|unit| unit.id)
            .collect();
        for id in to_delete {
            state.remove_unit(id);
        }
        state
    }

    pub fn is_partially_observable(&self) -> bool {
        self.observer.is_some()
    }

    pub fn observer(&self) -> Option<i32> {
        self.observer
    }

    pub fn with_seeds(
        pgs: PhysicalGameState,
        utt: UnitTypeTable,
        damage_seed: i64,
        conflict_seed: i64,
    ) -> Self {
        let mut state = Self::new(pgs, utt);
        state.damage_rng = JavaRandom::new(damage_seed);
        state.conflict_rng = JavaRandom::new(conflict_seed);
        state
    }

    pub fn get_time(&self) -> i32 {
        self.time
    }

    pub fn unit_cancelation_counter(&self) -> i32 {
        self.unit_cancelation_counter
    }

    pub fn time(&self) -> i32 {
        self.time
    }

    pub fn get_physical_game_state(&self) -> &PhysicalGameState {
        &self.pgs
    }

    pub fn get_physical_game_state_mut(&mut self) -> &mut PhysicalGameState {
        &mut self.pgs
    }

    pub fn physical_game_state(&self) -> &PhysicalGameState {
        &self.pgs
    }

    pub fn physical_game_state_mut(&mut self) -> &mut PhysicalGameState {
        &mut self.pgs
    }

    pub fn get_unit_type_table(&self) -> &UnitTypeTable {
        &self.utt
    }

    pub fn get_unit_type_table_arc(&self) -> Arc<UnitTypeTable> {
        Arc::clone(&self.utt)
    }

    pub fn get_unit_actions_map(&self) -> &IndexMap<i64, UnitActionAssignment> {
        &self.unit_actions
    }

    pub fn get_unit(&self, id: i64) -> Option<&Unit> {
        self.pgs.get_unit(id)
    }

    pub fn get_units(&self) -> &[Unit] {
        self.pgs.get_units()
    }

    pub fn get_player(&self, id: i32) -> &Player {
        self.pgs.get_player(id)
    }

    pub fn get_unit_action(&self, unit_id: i64) -> Option<&UnitAction> {
        self.unit_actions
            .get(&unit_id)
            .map(|assignment| &assignment.action)
    }

    pub fn get_action_assignment(&self, unit_id: i64) -> Option<&UnitActionAssignment> {
        self.unit_actions.get(&unit_id)
    }

    pub fn has_assignment(&self, unit_id: i64) -> bool {
        self.unit_actions.contains_key(&unit_id)
    }

    pub fn remove_unit(&mut self, unit_id: i64) {
        self.pgs.remove_unit(unit_id);
        self.unit_actions.shift_remove(&unit_id);
    }

    pub(crate) fn damage_rng_mut(&mut self) -> &mut JavaRandom {
        &mut self.damage_rng
    }

    pub(crate) fn next_unit_id_for_production(&mut self) -> i64 {
        let id = self.pgs.next_unit_id();
        self.pgs.set_next_unit_id(id + 1);
        id
    }

    pub fn is_complete(&self) -> bool {
        for unit in self.pgs.get_units() {
            if unit.player != -1 {
                match self.unit_actions.get(&unit.id) {
                    None => return false,
                    Some(assignment) => {
                        // The action is never null in our representation.
                        let _ = assignment;
                    }
                }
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

    pub fn can_execute_any_action(&self, player_id: i32) -> bool {
        self.pgs
            .get_units()
            .iter()
            .any(|unit| unit.player == player_id && !self.unit_actions.contains_key(&unit.id))
    }

    pub fn observable(&self, x: i32, y: i32) -> bool {
        let Some(observer) = self.observer else {
            return true;
        };
        for unit in self.pgs.get_units() {
            if unit.player == observer {
                let unit_type = unit.unit_type(&self.utt);
                let dx = unit.x - x;
                let dy = unit.y - y;
                if dx * dx + dy * dy <= unit_type.sight_radius * unit_type.sight_radius {
                    return true;
                }
            }
        }
        false
    }

    pub fn free(&self, x: i32, y: i32) -> bool {
        if self.pgs.get_terrain(x, y) != TERRAIN_NONE {
            return false;
        }
        if self.pgs.get_unit_at(x, y).is_some() {
            return false;
        }
        for assignment in self.unit_actions.values() {
            if assignment.action.action_type == TYPE_MOVE
                || assignment.action.action_type == TYPE_PRODUCE
            {
                let Some(unit) = self.pgs.get_unit_any(assignment.unit_id) else {
                    continue;
                };
                let direction = assignment.action.get_direction();
                if direction == crate::action::DIRECTION_UP && unit.x == x && unit.y == y + 1 {
                    return false;
                }
                if direction == crate::action::DIRECTION_RIGHT && unit.x == x - 1 && unit.y == y {
                    return false;
                }
                if direction == crate::action::DIRECTION_DOWN && unit.x == x && unit.y == y - 1 {
                    return false;
                }
                if direction == crate::action::DIRECTION_LEFT && unit.x == x + 1 && unit.y == y {
                    return false;
                }
            }
        }
        true
    }

    pub fn get_all_free(&self) -> Vec<Vec<bool>> {
        let mut free = self.pgs.get_all_free();
        for assignment in self.unit_actions.values() {
            if assignment.action.action_type == TYPE_MOVE
                || assignment.action.action_type == TYPE_PRODUCE
            {
                let Some(unit) = self.pgs.get_unit_any(assignment.unit_id) else {
                    continue;
                };
                let direction = assignment.action.get_direction();
                let (x, y) = match direction {
                    crate::action::DIRECTION_UP => (unit.x, unit.y - 1),
                    crate::action::DIRECTION_RIGHT => (unit.x + 1, unit.y),
                    crate::action::DIRECTION_DOWN => (unit.x, unit.y + 1),
                    crate::action::DIRECTION_LEFT => (unit.x - 1, unit.y),
                    _ => continue,
                };
                if x >= 0 && y >= 0 && x < self.pgs.get_width() && y < self.pgs.get_height() {
                    free[x as usize][y as usize] = false;
                }
            }
        }
        free
    }

    /// Java's `getNextChangeTime`.
    pub fn get_next_change_time(&self) -> i32 {
        let mut next_change_time = -1;
        for player in self.pgs.get_players() {
            if self.can_execute_any_action(player.id) {
                return self.time;
            }
        }
        for assignment in self.unit_actions.values() {
            let Some(unit) = self.pgs.get_unit_any(assignment.unit_id) else {
                continue;
            };
            let t = assignment.time + assignment.action.eta(unit, &self.utt);
            if next_change_time == -1 || t < next_change_time {
                next_change_time = t;
            }
        }
        if next_change_time == -1 {
            self.time
        } else {
            next_change_time
        }
    }

    /// Issue a player action without validity checks.
    pub fn issue(&mut self, player_action: &PlayerAction) -> bool {
        let mut return_value = false;

        for entry in &player_action.actions {
            let mut action = entry.action.clone();
            let ru = action.resource_usage(&entry.unit, &self.pgs, &self.utt);
            let keys: Vec<i64> = self.unit_actions.keys().copied().collect();

            for key in keys {
                let old_time = self
                    .unit_actions
                    .get(&key)
                    .map(|assignment| assignment.time);
                let Some(old_time) = old_time else {
                    continue;
                };
                let conflict = {
                    let assignment = self.unit_actions.get(&key).unwrap();
                    let Some(old_unit) = self.pgs.get_unit_any(assignment.unit_id) else {
                        continue;
                    };
                    let old_usage = assignment
                        .action
                        .resource_usage(old_unit, &self.pgs, &self.utt);
                    !old_usage.consistent_with(&ru, self)
                };
                if !conflict {
                    continue;
                }

                if old_time == self.time {
                    let mut cancel_old = false;
                    let mut cancel_new = false;
                    match self.utt.move_conflict_resolution_strategy {
                        MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM => {
                            if self.conflict_rng.next_int_bound(2) == 0 {
                                cancel_new = true;
                            } else {
                                cancel_old = true;
                            }
                        }
                        MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING => {
                            if self.unit_cancelation_counter % 2 == 0 {
                                cancel_new = true;
                            } else {
                                cancel_old = true;
                            }
                            self.unit_cancelation_counter += 1;
                        }
                        MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH => {
                            cancel_old = true;
                            cancel_new = true;
                        }
                        _ => {
                            eprintln!(
                                "Unknown move conflict resolution strategy in the UnitTypeTable!: {}",
                                self.utt.move_conflict_resolution_strategy
                            );
                            eprintln!("Defaulting to MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH");
                            cancel_old = true;
                            cancel_new = true;
                        }
                    }

                    let assignment = self.unit_actions.get(&key).unwrap();
                    let duration1 = self
                        .pgs
                        .get_unit_any(assignment.unit_id)
                        .map(|unit| assignment.action.eta(unit, &self.utt))
                        .unwrap_or(0);
                    let duration2 = action.eta(&entry.unit, &self.utt);
                    if cancel_old {
                        if let Some(assignment) = self.unit_actions.get_mut(&key) {
                            assignment.action =
                                UnitAction::with_parameter(TYPE_NONE, duration1.min(duration2));
                        }
                    }
                    if cancel_new {
                        action = UnitAction::with_parameter(TYPE_NONE, duration1.min(duration2));
                    }
                } else {
                    eprintln!("Inconsistent actions were executed!");
                    action = UnitAction::new(TYPE_NONE);
                }
            }

            let final_non_none = action.action_type != TYPE_NONE;
            self.unit_actions.insert(
                entry.unit.id,
                UnitActionAssignment {
                    unit_id: entry.unit.id,
                    action,
                    time: self.time,
                },
            );
            if final_non_none {
                return_value = true;
            }
        }

        return_value
    }

    /// Issue a player action with validity checks.
    pub fn issue_safe(&mut self, player_action: &mut PlayerAction) -> bool {
        assert!(
            player_action.integrity_check(),
            "PlayerAction inconsistent before 'issueSafe'"
        );
        assert!(
            self.integrity_check(),
            "GameState inconsistent before 'issueSafe'"
        );

        for entry in &mut player_action.actions {
            if !entry.unit.can_execute_action(&entry.action, self) {
                let duration = entry.action.eta(&entry.unit, &self.utt);
                entry.action = UnitAction::with_parameter(TYPE_NONE, duration);
            }

            let found = self.pgs.get_unit(entry.unit.id).is_some();
            if !found {
                if let Some(substitute) = self
                    .pgs
                    .get_units()
                    .iter()
                    .find(|unit| unit.x == entry.unit.x && unit.y == entry.unit.y)
                {
                    entry.unit = substitute.clone();
                } else {
                    eprintln!(
                        "Inconsistent order: unit {} not found and no substitute at ({}, {})",
                        entry.unit.id, entry.unit.x, entry.unit.y
                    );
                }
            }

            let usage = entry
                .action
                .resource_usage(&entry.unit, &self.pgs, &self.utt);
            let positions = usage.positions_used.clone();
            for position in positions {
                let y = position / self.pgs.get_width();
                let x = position % self.pgs.get_width();
                let illegal = x < 0
                    || y < 0
                    || x >= self.pgs.get_width()
                    || y >= self.pgs.get_height()
                    || self.pgs.get_terrain(x, y) != TERRAIN_NONE
                    || self.pgs.get_unit_at(x, y).is_some();
                if illegal {
                    let duration = entry.action.eta(&entry.unit, &self.utt);
                    let new_action = UnitAction::with_parameter(TYPE_NONE, duration);
                    eprintln!(
                        "Player {} issued an illegal move action to unit {} at time {}, cancelling and replacing by {}",
                        entry.unit.player, entry.unit.id, self.time, new_action
                    );
                    entry.action = new_action;
                }
            }
        }

        let return_value = self.issue(player_action);
        assert!(
            self.integrity_check(),
            "GameState inconsistent after 'issueSafe'"
        );
        return_value
    }

    /// Run one game cycle.
    pub fn cycle(&mut self) -> bool {
        self.time += 1;

        let ready: Vec<(i64, UnitAction)> = self
            .unit_actions
            .values()
            .filter(|assignment| {
                self.pgs
                    .get_unit_any(assignment.unit_id)
                    .map(|unit| {
                        assignment.action.eta(unit, &self.utt) + assignment.time <= self.time
                    })
                    .unwrap_or(false)
            })
            .map(|assignment| (assignment.unit_id, assignment.action.clone()))
            .collect();

        for (unit_id, action) in ready {
            self.unit_actions.shift_remove(&unit_id);
            action.execute(unit_id, self);
        }

        self.gameover()
    }

    pub fn force_execute_all_actions(&mut self) {
        let ready: Vec<(i64, UnitAction)> = self
            .unit_actions
            .values()
            .map(|assignment| (assignment.unit_id, assignment.action.clone()))
            .collect();
        for (unit_id, action) in ready {
            self.unit_actions.shift_remove(&unit_id);
            action.execute(unit_id, self);
        }
    }

    /// Explicit alias for `Clone::clone`, kept for parity with the Java API.
    pub fn clone_state(&self) -> GameState {
        self.clone()
    }

    /// A "quick clone" in Java shares the PGS. We clone it so that the Rust
    /// API is safe; `issue` itself never mutates the PGS.
    pub fn clone_issue(&self, player_action: &PlayerAction) -> GameState {
        let mut state = GameState {
            time: self.time,
            pgs: self.pgs.clone(),
            utt: Arc::clone(&self.utt),
            unit_actions: self.unit_actions.clone(),
            unit_cancelation_counter: self.unit_cancelation_counter,
            damage_rng: self.damage_rng.clone(),
            conflict_rng: self.conflict_rng.clone(),
            observer: self.observer,
        };
        state.issue(player_action);
        state
    }

    pub fn clone_changing_utt(&self, new_utt: UnitTypeTable) -> Option<GameState> {
        let new_utt = Arc::new(new_utt);
        let mut state = self.clone();
        for unit in state.pgs.get_units_mut() {
            let old_type = self.utt.get_unit_type(unit.unit_type)?;
            let new_index = new_utt.index_of(&old_type.name)?;
            let new_type = new_utt.get_unit_type(new_index)?;
            if unit.hitpoints == old_type.hp {
                unit.hitpoints = new_type.hp;
            }
            unit.unit_type = new_index;
        }
        state.utt = new_utt;
        Some(state)
    }

    pub fn get_resource_usage(&self) -> ResourceUsage {
        let mut usage = ResourceUsage::new();
        for unit in self.pgs.get_units() {
            if let Some(assignment) = self.unit_actions.get(&unit.id) {
                let ru = assignment.action.resource_usage(unit, &self.pgs, &self.utt);
                usage.merge(&ru);
            }
        }
        usage
    }

    pub fn equals(&self, other: &GameState) -> bool {
        if self.time != other.time || !self.pgs.equivalents(&other.pgs) {
            return false;
        }
        for (index, unit) in self.pgs.get_units().iter().enumerate() {
            let assignment = self.unit_actions.get(&unit.id);
            let other_unit = &other.pgs.get_units()[index];
            let other_assignment = other.unit_actions.get(&other_unit.id);
            match (assignment, other_assignment) {
                (None, None) => {}
                (Some(_), None) | (None, Some(_)) => return false,
                (Some(a), Some(b)) => {
                    if a.time != b.time || a.action != b.action {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub fn integrity_check(&self) -> bool {
        for assignment in self.unit_actions.values() {
            if self.pgs.get_unit(assignment.unit_id).is_none() {
                eprintln!("integrityCheck: unit does not exist!");
                return false;
            }
        }
        true
    }

    pub fn dump_action_assignments(&self) {
        for unit in self.pgs.get_units() {
            if unit.player >= 0 {
                match self.unit_actions.get(&unit.id) {
                    None => println!("{unit:?} : -"),
                    Some(assignment) => {
                        println!("{unit:?} : {} at {}", assignment.action, assignment.time)
                    }
                }
            }
        }
    }

    pub fn get_player_actions_single_unit(&self, unit: &Unit) -> Vec<PlayerAction> {
        let mut empty = PlayerAction::new();
        let mut result = vec![empty.clone()];

        for other in self.pgs.get_units() {
            if let Some(assignment) = self.unit_actions.get(&other.id) {
                let ru = assignment
                    .action
                    .resource_usage(other, &self.pgs, &self.utt);
                empty.r.merge(&ru);
            }
        }

        if self.unit_actions.get(&unit.id).is_none() {
            let actions = unit.get_unit_actions(self);
            result = empty.cartesian_product(&actions, unit, self);
        }
        result
    }

    pub fn get_player_actions(&self, player_id: i32) -> Vec<PlayerAction> {
        let mut empty = PlayerAction::new();
        let mut result = vec![empty.clone()];

        for unit in self.pgs.get_units() {
            if let Some(assignment) = self.unit_actions.get(&unit.id) {
                let ru = assignment.action.resource_usage(unit, &self.pgs, &self.utt);
                empty.r.merge(&ru);
            }
        }

        for unit in self.pgs.get_units() {
            if unit.player == player_id && self.unit_actions.get(&unit.id).is_none() {
                let actions = unit.get_unit_actions(self);
                let mut expanded = Vec::new();
                for player_action in &result {
                    expanded.extend(player_action.cartesian_product(&actions, unit, self));
                }
                result = expanded;
            }
        }
        result
    }

    pub fn is_unit_action_allowed(&self, unit: &Unit, action: &UnitAction) -> bool {
        if action.action_type == TYPE_MOVE {
            let x2 = unit.x + crate::action::DIRECTION_OFFSET_X[action.get_direction() as usize];
            let y2 = unit.y + crate::action::DIRECTION_OFFSET_Y[action.get_direction() as usize];
            if x2 < 0
                || y2 < 0
                || x2 >= self.pgs.get_width()
                || y2 >= self.pgs.get_height()
                || self.pgs.get_terrain(x2, y2) == TERRAIN_WALL
                || self.pgs.get_unit_at(x2, y2).is_some()
            {
                return false;
            }
        }

        let mut reserved = ResourceUsage::new();
        for other in self.pgs.get_units() {
            if let Some(assignment) = self.unit_actions.get(&other.id) {
                let ru = assignment
                    .action
                    .resource_usage(other, &self.pgs, &self.utt);
                reserved.merge(&ru);
            }
        }
        action
            .resource_usage(unit, &self.pgs, &self.utt)
            .consistent_with(&reserved, self)
    }

    /// Vector observation: `[feature][y][x]`.
    ///
    /// Fully observable states produce the six Java feature maps. Partially
    /// observable states produce the eight-map layout, including friendly and
    /// opponent visibility.
    pub fn get_vector_observation(&self, player: i32) -> Vec<Vec<Vec<i32>>> {
        let mut buffer = ObservationBuffer::new();
        self.fill_vector_observation(player, &mut buffer);
        buffer.to_nested()
    }

    /// Reusable-buffer variant of [`GameState::get_vector_observation`].
    ///
    /// Java caches the observation array per state (`vectorObservation`). The
    /// buffer plays the same role without requiring interior mutability: call
    /// it repeatedly with the same `ObservationBuffer` to avoid allocations.
    pub fn fill_vector_observation(&self, player: i32, buffer: &mut ObservationBuffer) {
        let width = self.pgs.get_width() as usize;
        let height = self.pgs.get_height() as usize;
        let feature_count = if self.observer.is_some() { 8 } else { 6 };
        buffer.resize(feature_count, height, width);
        let data = &mut buffer.data;
        // Features 0-4 are accumulated from units, feature 5 is fully
        // overwritten with terrain, and partial-observation planes 6-7 are
        // fully overwritten below. Only the accumulated planes need clearing.
        data[..5 * height * width].fill(0);

        let mut friendly_units: Vec<(i32, i32, i32)> = Vec::new();
        let mut enemy_units: Vec<(i32, i32, i32)> = Vec::new();
        let index = |feature: usize, y: usize, x: usize| (feature * height + y) * width + x;

        for unit in self.pgs.get_units() {
            let x = unit.x as usize;
            let y = unit.y as usize;
            data[index(0, y, x)] = unit.hitpoints;
            data[index(1, y, x)] = unit.resources;
            if unit.player >= 0 {
                data[index(2, y, x)] = ((unit.player + player) % 2) + 1;
            }
            let unit_type = unit.unit_type(&self.utt);
            data[index(3, y, x)] = unit_type.id as i32 + 1;
            if let Some(assignment) = self.unit_actions.get(&unit.id) {
                data[index(4, y, x)] = assignment.action.action_type;
            }
            if self.observer.is_some() && unit.player >= 0 {
                if unit.player == player {
                    friendly_units.push((unit.x, unit.y, unit_type.sight_radius));
                } else {
                    enemy_units.push((unit.x, unit.y, unit_type.sight_radius));
                }
            }
        }

        let terrain = self.pgs.terrain();
        let terrain_feature = 5 * height * width;
        data[terrain_feature..terrain_feature + height * width]
            .copy_from_slice(&terrain[..height * width]);

        if self.observer.is_some() {
            let friendly_visibility =
                calculate_visibility(&friendly_units, width as i32, height as i32);
            let enemy_visibility = calculate_visibility(&enemy_units, width as i32, height as i32);
            for y in 0..height {
                for x in 0..width {
                    data[index(6, y, x)] = friendly_visibility[y][x];
                    data[index(7, y, x)] = enemy_visibility[y][x];
                }
            }
        }
    }

    pub fn to_xml(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("<rts.GameState time=\"{}\">\n", self.time));
        out.push_str(&self.pgs.to_xml(&self.utt));
        out.push_str("<actions>\n");
        for assignment in self.unit_actions.values() {
            out.push_str(&format!(
                "<unitAction ID=\"{}\" time=\"{}\">\n",
                assignment.unit_id, assignment.time
            ));
            let mut action_out = XmlOut::new();
            assignment.action.to_xml(&mut action_out, &self.utt);
            out.push_str(&action_out.into_string());
            out.push_str("</unitAction>\n");
        }
        out.push_str("</actions>\n");
        out.push_str("</rts.GameState>\n");
        out
    }

    pub fn from_xml_node(node: &XmlNode, utt: &UnitTypeTable) -> Result<Self> {
        let pgs_node = node
            .child("rts.PhysicalGameState")
            .ok_or_else(|| Error::Xml("GameState missing PhysicalGameState".to_string()))?;
        let pgs = PhysicalGameState::from_xml_node(pgs_node, utt)?;
        let mut state = GameState::new(pgs, utt.clone());
        state.time = node.int_attr("time")?;
        if let Some(actions_node) = node.child("actions") {
            for action_node in actions_node.children_named("unitAction") {
                let id = action_node.i64_attr("ID")?;
                let time = action_node.int_attr("time")?;
                let action_node = action_node.required_child("UnitAction")?;
                let action = UnitAction::from_xml_node(action_node, utt)?;
                let unit = state
                    .pgs
                    .get_unit(id)
                    .ok_or_else(|| Error::Invalid(format!("unknown unit ID {id} in actions")))?;
                let _ = unit;
                state.unit_actions.insert(
                    id,
                    UnitActionAssignment {
                        unit_id: id,
                        action,
                        time,
                    },
                );
            }
        }
        Ok(state)
    }

    pub fn from_xml_str(xml: &str, utt: &UnitTypeTable) -> Result<Self> {
        let node = crate::xml::parse_xml(xml.as_bytes())?;
        Self::from_xml_node(&node, utt)
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "time": self.time,
            "pgs": self.pgs.to_json_value(&self.utt),
            "actions": self.unit_actions.values().map(|assignment| json!({
                "ID": assignment.unit_id,
                "time": assignment.time,
                "action": assignment.action.to_json_value(&self.utt),
            })).collect::<Vec<_>>(),
        })
    }

    pub fn from_json_value(value: &Value, utt: &UnitTypeTable) -> Result<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| Error::Json("GameState must be an object".to_string()))?;
        let pgs = PhysicalGameState::from_json_value(
            object
                .get("pgs")
                .ok_or_else(|| Error::Json("GameState missing pgs".to_string()))?,
            utt,
        )?;
        let mut state = GameState::new(pgs, utt.clone());
        state.time = object.get("time").and_then(Value::as_i64).unwrap_or(0) as i32;
        if let Some(actions) = object.get("actions").and_then(Value::as_array) {
            for value in actions {
                let entry = value.as_object().ok_or_else(|| {
                    Error::Json("action assignment must be an object".to_string())
                })?;
                let id = entry.get("ID").and_then(Value::as_i64).unwrap_or(-1);
                let time = entry.get("time").and_then(Value::as_i64).unwrap_or(0) as i32;
                let action = UnitAction::from_json_value(
                    entry.get("action").ok_or_else(|| {
                        Error::Json("action assignment missing action".to_string())
                    })?,
                    utt,
                )?;
                state
                    .pgs
                    .get_unit(id)
                    .ok_or_else(|| Error::Invalid(format!("unknown unit ID {id} in actions")))?;
                state.unit_actions.insert(
                    id,
                    UnitActionAssignment {
                        unit_id: id,
                        action,
                        time,
                    },
                );
            }
        }
        Ok(state)
    }
}

/// Visibility raster used by the partial-observation feature maps.
fn calculate_visibility(units: &[(i32, i32, i32)], width: i32, height: i32) -> Vec<Vec<i32>> {
    let mut visibility = vec![vec![0i32; width.max(0) as usize]; height.max(0) as usize];
    for &(ux, uy, sight_radius) in units {
        let sight_radius_squared = sight_radius * sight_radius;
        for dy in -sight_radius..=sight_radius {
            for dx in -sight_radius..=sight_radius {
                let x = ux + dx;
                let y = uy + dy;
                if x >= 0
                    && x < width
                    && y >= 0
                    && y < height
                    && dx * dx + dy * dy <= sight_radius_squared
                {
                    visibility[y as usize][x as usize] = 1;
                }
            }
        }
    }
    visibility
}
