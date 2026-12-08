use std::collections::HashMap;

use crate::{
    action::{Direction, TYPE_NONE},
    random::JavaRandom,
    EngineError, PhysicalGameState, PlayerAction, ResourceUsage, Result, Unit, UnitAction, UnitId,
    UnitTypeTable, MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING,
    MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH, MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM, TERRAIN_NONE,
    TERRAIN_WALL,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitActionAssignment {
    pub unit_id: UnitId,
    pub action: UnitAction,
    pub time: i32,
}

/// Fully observable deterministic MicroRTS state and scheduled unit actions.
#[derive(Clone, Debug)]
pub struct GameState {
    physical_state: PhysicalGameState,
    unit_types: UnitTypeTable,
    time: i32,
    unit_actions: Vec<UnitActionAssignment>,
    assignment_indices: HashMap<UnitId, usize>,
    ready_scratch: Vec<(UnitActionAssignment, Option<Unit>)>,
    unit_cancelation_counter: i32,
    conflict_rng: JavaRandom,
    damage_rng: JavaRandom,
}

impl GameState {
    pub fn new(physical_state: PhysicalGameState, unit_types: UnitTypeTable) -> Self {
        Self::with_seed(physical_state, unit_types, 0)
    }

    /// Creates a state with explicit Java-compatible RNG seed for stochastic rules.
    pub fn with_seed(
        physical_state: PhysicalGameState,
        unit_types: UnitTypeTable,
        seed: u64,
    ) -> Self {
        let unit_capacity = physical_state.units().len();
        Self {
            physical_state,
            unit_types,
            time: 0,
            unit_actions: Vec::with_capacity(unit_capacity),
            assignment_indices: HashMap::with_capacity(unit_capacity),
            ready_scratch: Vec::with_capacity(unit_capacity),
            unit_cancelation_counter: 0,
            conflict_rng: JavaRandom::new(seed),
            damage_rng: JavaRandom::new(seed.wrapping_add(1)),
        }
    }

    pub fn time(&self) -> i32 {
        self.time
    }

    pub fn physical_game_state(&self) -> &PhysicalGameState {
        &self.physical_state
    }

    pub fn physical_game_state_mut(&mut self) -> &mut PhysicalGameState {
        &mut self.physical_state
    }

    pub fn unit_type_table(&self) -> &UnitTypeTable {
        &self.unit_types
    }

    pub fn units(&self) -> &[Unit] {
        self.physical_state.units()
    }

    pub fn unit(&self, unit_id: UnitId) -> Option<&Unit> {
        self.physical_state.unit(unit_id)
    }

    pub fn unit_action(&self, unit_id: UnitId) -> Option<&UnitAction> {
        self.action_assignment(unit_id)
            .map(|assignment| &assignment.action)
    }

    pub fn action_assignment(&self, unit_id: UnitId) -> Option<&UnitActionAssignment> {
        self.assignment_indices
            .get(&unit_id)
            .and_then(|index| self.unit_actions.get(*index))
    }

    pub fn unit_action_assignments(&self) -> &[UnitActionAssignment] {
        &self.unit_actions
    }

    pub fn is_complete(&self) -> bool {
        self.physical_state
            .units()
            .iter()
            .all(|unit| unit.player < 0 || self.action_assignment(unit.id).is_some())
    }

    pub fn winner(&self) -> i32 {
        self.physical_state.winner()
    }

    pub fn gameover(&self) -> bool {
        self.physical_state.gameover()
    }

    pub fn remove_unit(&mut self, unit_id: UnitId) -> bool {
        self.remove_assignment(unit_id);
        self.physical_state.remove_unit(unit_id).is_some()
    }

    pub fn can_execute_any_action(&self, player: i32) -> bool {
        self.physical_state
            .units()
            .iter()
            .any(|unit| unit.player == player && self.action_assignment(unit.id).is_none())
    }

    /// True if the cell is empty and no active move/production reserves it.
    pub fn free(&self, x: usize, y: usize) -> bool {
        if !self.physical_state.free(x, y) {
            return false;
        }
        let Some(position) = self.physical_state.position(x, y) else {
            return false;
        };
        let Ok(position) = i32::try_from(position) else {
            return false;
        };
        !self.unit_actions.iter().any(|assignment| {
            let Some(unit) = self.physical_state.unit(assignment.unit_id) else {
                return false;
            };
            match assignment.action {
                UnitAction::Move { direction } | UnitAction::Produce { direction, .. } => {
                    destination_position(unit, direction, self.physical_state.width()) == position
                }
                _ => false,
            }
        })
    }

    /// Returns flat row-major free-cell data, including pending move/build targets.
    pub fn all_free(&self) -> Vec<bool> {
        let mut free = vec![false; self.physical_state.terrain().len()];
        self.fill_all_free(&mut free)
            .expect("new free-cell buffer has the correct map size");
        free
    }

    pub fn fill_all_free(&self, free: &mut [bool]) -> Result<()> {
        self.physical_state.fill_all_free(free)?;
        let width = self.physical_state.width();
        for assignment in &self.unit_actions {
            let Some(unit) = self.physical_state.unit(assignment.unit_id) else {
                continue;
            };
            if let UnitAction::Move { direction } | UnitAction::Produce { direction, .. } =
                assignment.action
            {
                let (dx, dy) = direction.offset();
                let x = unit.x as isize + dx;
                let y = unit.y as isize + dy;
                if x >= 0
                    && y >= 0
                    && x < width as isize
                    && y < self.physical_state.height() as isize
                {
                    free[x as usize + y as usize * width] = false;
                }
            }
        }
        Ok(())
    }

    /// Generate legal unit actions in Java's stable order.
    pub fn legal_unit_actions(
        &self,
        unit_id: UnitId,
        none_duration: i32,
    ) -> Result<Vec<UnitAction>> {
        let unit = self
            .physical_state
            .unit(unit_id)
            .ok_or_else(|| EngineError::new(format!("unit {unit_id} is not in this state")))?;
        if self.physical_state.player(unit.player).is_none() {
            return Err(EngineError::new(format!("unknown player {}", unit.player)));
        }
        let unit_type = self
            .unit_types
            .unit_type(unit.unit_type)
            .ok_or_else(|| EngineError::new(format!("unknown unit type id {}", unit.unit_type)))?;
        let width = self.physical_state.width();
        let height = self.physical_state.height();
        let mut adjacent: [Option<&Unit>; 4] = [None; 4];

        for other in self.physical_state.units() {
            if other.x == unit.x {
                if other.y as isize == unit.y as isize - 1 {
                    adjacent[Direction::Up as usize] = Some(other);
                } else if other.y == unit.y + 1 {
                    adjacent[Direction::Down as usize] = Some(other);
                }
            } else if other.y == unit.y {
                if other.x as isize == unit.x as isize - 1 {
                    adjacent[Direction::Left as usize] = Some(other);
                } else if other.x == unit.x + 1 {
                    adjacent[Direction::Right as usize] = Some(other);
                }
            }
        }

        let mut actions = Vec::new();
        if unit_type.can_attack {
            if unit_type.attack_range == 1 {
                for direction in Direction::ALL {
                    let Some(target) = adjacent[direction as usize] else {
                        continue;
                    };
                    let in_bounds =
                        UnitAction::destination(unit, direction, width, height).is_some();
                    if in_bounds && target.player >= 0 && target.player != unit.player {
                        actions.push(UnitAction::AttackLocation {
                            x: target.x,
                            y: target.y,
                        });
                    }
                }
            } else {
                let squared_range = unit_type.attack_range * unit_type.attack_range;
                for target in self.physical_state.units() {
                    if target.player < 0 || target.player == unit.player {
                        continue;
                    }
                    let dx = target.x as i64 - unit.x as i64;
                    let dy = target.y as i64 - unit.y as i64;
                    if dx * dx + dy * dy <= squared_range as i64 {
                        actions.push(UnitAction::AttackLocation {
                            x: target.x,
                            y: target.y,
                        });
                    }
                }
            }
        }

        if unit_type.can_harvest {
            if unit.resources == 0 {
                for direction in Direction::ALL {
                    if let Some(target) = adjacent[direction as usize] {
                        let is_resource = self
                            .unit_types
                            .unit_type(target.unit_type)
                            .is_some_and(|target_type| target_type.is_resource);
                        if is_resource
                            && UnitAction::destination(unit, direction, width, height).is_some()
                        {
                            actions.push(UnitAction::Harvest { direction });
                        }
                    }
                }
            } else {
                for direction in Direction::ALL {
                    if let Some(target) = adjacent[direction as usize] {
                        let is_stockpile = self
                            .unit_types
                            .unit_type(target.unit_type)
                            .is_some_and(|target_type| target_type.is_stockpile);
                        if is_stockpile
                            && target.player == unit.player
                            && UnitAction::destination(unit, direction, width, height).is_some()
                        {
                            actions.push(UnitAction::Return { direction });
                        }
                    }
                }
            }
        }

        let player_resources = self
            .physical_state
            .player(unit.player)
            .map(|player| player.resources)
            .unwrap_or(0);
        for produced_type in &unit_type.produces {
            let Some(produced) = self.unit_types.unit_type(*produced_type) else {
                continue;
            };
            if player_resources < produced.cost {
                continue;
            }
            for direction in Direction::ALL {
                let Some((x, y)) = UnitAction::destination(unit, direction, width, height) else {
                    continue;
                };
                if self.physical_state.terrain_at(x, y) == Some(TERRAIN_NONE)
                    && self.physical_state.unit_at(x, y).is_none()
                {
                    actions.push(UnitAction::Produce {
                        direction,
                        unit_type: *produced_type,
                    });
                }
            }
        }

        if unit_type.can_move {
            for direction in Direction::ALL {
                let Some((x, y)) = UnitAction::destination(unit, direction, width, height) else {
                    continue;
                };
                if self.physical_state.terrain_at(x, y) == Some(TERRAIN_NONE)
                    && self.physical_state.unit_at(x, y).is_none()
                {
                    actions.push(UnitAction::Move { direction });
                }
            }
        }

        actions.push(UnitAction::None {
            duration: none_duration,
        });
        Ok(actions)
    }

    pub fn can_execute_action(&self, unit_id: UnitId, action: &UnitAction) -> Result<bool> {
        let unit = self
            .physical_state
            .unit(unit_id)
            .ok_or_else(|| EngineError::new(format!("unit {unit_id} is not in this state")))?;
        if self.physical_state.player(unit.player).is_none() {
            return Err(EngineError::new(format!("unknown player {}", unit.player)));
        }
        if matches!(action, UnitAction::None { .. }) {
            // Java always appends a NONE action with the requested ETA.
            return Ok(true);
        }
        let eta = action.eta(unit, &self.unit_types)?;
        Ok(self
            .legal_unit_actions(unit_id, eta)?
            .iter()
            .any(|candidate| candidate == action))
    }

    /// Check action resource reservations against all currently active actions.
    pub fn is_unit_action_allowed(&self, unit_id: UnitId, action: &UnitAction) -> Result<bool> {
        let unit = self
            .physical_state
            .unit(unit_id)
            .ok_or_else(|| EngineError::new(format!("unit {unit_id} is not in this state")))?;
        if let UnitAction::Move { direction } = action {
            let Some((x, y)) = UnitAction::destination(
                unit,
                *direction,
                self.physical_state.width(),
                self.physical_state.height(),
            ) else {
                return Ok(false);
            };
            if self.physical_state.terrain_at(x, y) == Some(TERRAIN_WALL)
                || self.physical_state.unit_at(x, y).is_some()
            {
                return Ok(false);
            }
        }

        let mut reserved = ResourceUsage::default();
        for assignment in &self.unit_actions {
            let assigned_unit = self
                .physical_state
                .unit(assignment.unit_id)
                .ok_or_else(|| EngineError::new("action assigned to a missing unit"))?;
            reserved.merge(&assignment.action.resource_usage(
                assigned_unit,
                &self.physical_state,
                &self.unit_types,
            )?);
        }
        let candidate = action.resource_usage(unit, &self.physical_state, &self.unit_types)?;
        Ok(candidate.consistent_with(&reserved, self))
    }

    pub fn get_resource_usage(&self) -> Result<ResourceUsage> {
        let mut usage = ResourceUsage::default();
        for assignment in &self.unit_actions {
            let unit = self
                .physical_state
                .unit(assignment.unit_id)
                .ok_or_else(|| EngineError::new("action assigned to a missing unit"))?;
            usage.merge(&assignment.action.resource_usage(
                unit,
                &self.physical_state,
                &self.unit_types,
            )?);
        }
        Ok(usage)
    }

    /// Builds the Java-compatible six-layer full-state feature tensor.
    pub fn vector_observation(&self, player: usize) -> Result<Vec<Vec<Vec<i32>>>> {
        if player > 1 {
            return Err(EngineError::new(
                "vector observations support the two-player rules table",
            ));
        }
        let width = self.physical_state.width();
        let height = self.physical_state.height();
        let mut observation = vec![vec![vec![0; width]; height]; 6];
        for unit in self.physical_state.units() {
            if self.unit_types.unit_type(unit.unit_type).is_none() {
                return Err(EngineError::new("unit has an unknown type"));
            }
            observation[0][unit.y][unit.x] = unit.hit_points;
            observation[1][unit.y][unit.x] = unit.resources;
            if unit.player >= 0 {
                observation[2][unit.y][unit.x] = ((unit.player + player as i32) % 2) + 1;
            }
            observation[3][unit.y][unit.x] = unit.unit_type as i32 + 1;
            if let Some(action) = self.unit_action(unit.id) {
                observation[4][unit.y][unit.x] = action.action_type();
            }
        }
        for (y, row) in observation[5].iter_mut().enumerate() {
            for (x, cell) in row.iter_mut().enumerate() {
                *cell = self.physical_state.terrain()[y * width + x] as i32;
            }
        }
        Ok(observation)
    }

    /// Issue actions using the configured simultaneous-move conflict policy.
    pub fn issue(&mut self, player_action: &PlayerAction) -> Result<bool> {
        let mut issued_non_none = false;
        for (unit_id, input_action) in &player_action.actions {
            let mut action = input_action.clone();
            let unit = self.physical_state.unit(*unit_id).ok_or_else(|| {
                EngineError::new(format!("cannot issue an action to missing unit {unit_id}"))
            })?;
            let new_usage = action.resource_usage(unit, &self.physical_state, &self.unit_types)?;
            if !new_usage.is_empty() {
                let existing_count = self.unit_actions.len();
                for existing_index in 0..existing_count {
                    let assignment = self.unit_actions[existing_index].clone();
                    let Some(old_unit) = self.physical_state.unit(assignment.unit_id) else {
                        continue;
                    };
                    let old_usage = assignment.action.resource_usage(
                        old_unit,
                        &self.physical_state,
                        &self.unit_types,
                    )?;
                    if old_usage.consistent_with(&new_usage, self) {
                        continue;
                    }

                    if assignment.time == self.time {
                        let (cancel_old, cancel_new) =
                            match self.unit_types.move_conflict_resolution_strategy() {
                                MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM => {
                                    if self.conflict_rng.next_int(2) == 0 {
                                        (false, true)
                                    } else {
                                        (true, false)
                                    }
                                }
                                MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING => {
                                    let cancel_new = self.unit_cancelation_counter % 2 == 0;
                                    self.unit_cancelation_counter += 1;
                                    (!cancel_new, cancel_new)
                                }
                                MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH => (true, true),
                                _ => (true, true),
                            };
                        let old_eta = assignment.action.eta(old_unit, &self.unit_types)?;
                        let new_eta = action.eta(unit, &self.unit_types)?;
                        let duration = old_eta.min(new_eta);
                        if cancel_old {
                            self.unit_actions[existing_index].action =
                                UnitAction::None { duration };
                        }
                        if cancel_new {
                            action = UnitAction::None { duration };
                        }
                    } else {
                        // This matches the legacy fallback for a conflict spanning frames.
                        action = UnitAction::None { duration: -1 };
                    }
                }
            }

            self.set_assignment(UnitActionAssignment {
                unit_id: *unit_id,
                action: action.clone(),
                time: self.time,
            });
            if action.action_type() != TYPE_NONE {
                issued_non_none = true;
            }
        }
        Ok(issued_non_none)
    }

    /// Validates actions before issuing them; invalid orders become a no-op with the same ETA.
    pub fn issue_safe(&mut self, player_action: &mut PlayerAction) -> Result<bool> {
        if !player_action.integrity_check(&self.physical_state) {
            return Err(EngineError::new("player action failed its integrity check"));
        }
        if !self.integrity_check() {
            return Err(EngineError::new("game state failed its integrity check"));
        }

        if player_action
            .actions
            .iter()
            .all(|(_, action)| matches!(action, UnitAction::None { .. }))
        {
            for (unit_id, action) in &player_action.actions {
                self.set_assignment(UnitActionAssignment {
                    unit_id: *unit_id,
                    action: action.clone(),
                    time: self.time,
                });
            }
            return Ok(false);
        }

        for (unit_id, action) in &mut player_action.actions {
            let unit = self.physical_state.unit(*unit_id).ok_or_else(|| {
                EngineError::new(format!("action references missing unit {unit_id}"))
            })?;
            if self.physical_state.player(unit.player).is_none() {
                return Err(EngineError::new(format!("unknown player {}", unit.player)));
            }
            if matches!(action, UnitAction::None { .. }) {
                continue;
            }

            if !self.can_execute_action(*unit_id, action)? {
                let duration = action.eta(unit, &self.unit_types)?;
                *action = UnitAction::None { duration };
            }

            let usage = action.resource_usage(unit, &self.physical_state, &self.unit_types)?;
            for position in usage.positions_used() {
                let position = usize::try_from(*position).ok();
                let Some((x, y)) =
                    position.and_then(|position| self.physical_state.coordinates(position))
                else {
                    let duration = action.eta(unit, &self.unit_types)?;
                    *action = UnitAction::None { duration };
                    break;
                };
                if self.physical_state.terrain_at(x, y) != Some(TERRAIN_NONE)
                    || self.physical_state.unit_at(x, y).is_some()
                {
                    let duration = action.eta(unit, &self.unit_types)?;
                    *action = UnitAction::None { duration };
                    break;
                }
            }
        }

        let result = self.issue(player_action)?;
        if !self.integrity_check() {
            return Err(EngineError::new(
                "game state became inconsistent after issuing actions",
            ));
        }
        Ok(result)
    }

    pub fn next_change_time(&self) -> i32 {
        if self
            .physical_state
            .players()
            .iter()
            .any(|player| self.can_execute_any_action(player.id))
        {
            return self.time;
        }

        self.unit_actions
            .iter()
            .filter_map(|assignment| {
                self.physical_state
                    .unit(assignment.unit_id)
                    .and_then(|unit| assignment.action.eta(unit, &self.unit_types).ok())
                    .map(|eta| assignment.time.saturating_add(eta))
            })
            .min()
            .unwrap_or(self.time)
    }

    /// Advance one frame and execute all actions whose ETA has elapsed.
    pub fn cycle(&mut self) -> Result<bool> {
        self.time = self.time.saturating_add(1);
        self.ready_scratch.clear();
        for assignment in &self.unit_actions {
            let Some(unit) = self.physical_state.unit(assignment.unit_id) else {
                continue;
            };
            let eta = assignment.action.eta(unit, &self.unit_types)?;
            if assignment.time.saturating_add(eta) <= self.time {
                let unit = if matches!(&assignment.action, UnitAction::None { .. }) {
                    None
                } else {
                    Some(unit.clone())
                };
                self.ready_scratch.push((assignment.clone(), unit));
            }
        }

        if self.ready_scratch.len() == self.unit_actions.len() {
            self.unit_actions.clear();
            self.assignment_indices.clear();
        } else {
            for index in 0..self.ready_scratch.len() {
                let unit_id = self.ready_scratch[index].0.unit_id;
                self.remove_assignment(unit_id);
            }
        }
        let mut ready = std::mem::take(&mut self.ready_scratch);
        for index in 0..ready.len() {
            let (assignment, unit) = &ready[index];
            let Some(unit) = unit else {
                continue;
            };
            if let Err(error) = self.execute_action(unit, &assignment.action) {
                ready.clear();
                self.ready_scratch = ready;
                return Err(error);
            }
        }
        ready.clear();
        self.ready_scratch = ready;
        Ok(self.gameover())
    }

    pub fn force_execute_all_actions(&mut self) -> Result<()> {
        self.ready_scratch.clear();
        for assignment in &self.unit_actions {
            if let Some(unit) = self.physical_state.unit(assignment.unit_id) {
                let unit = if matches!(&assignment.action, UnitAction::None { .. }) {
                    None
                } else {
                    Some(unit.clone())
                };
                self.ready_scratch.push((assignment.clone(), unit));
            }
        }
        self.unit_actions.clear();
        self.assignment_indices.clear();
        let mut ready = std::mem::take(&mut self.ready_scratch);
        for index in 0..ready.len() {
            let (assignment, unit) = &ready[index];
            let Some(unit) = unit else {
                continue;
            };
            if let Err(error) = self.execute_action(unit, &assignment.action) {
                ready.clear();
                self.ready_scratch = ready;
                return Err(error);
            }
        }
        ready.clear();
        self.ready_scratch = ready;
        Ok(())
    }

    pub fn clone_issue(&self, player_action: &PlayerAction) -> Result<Self> {
        let mut cloned = self.clone();
        cloned.issue(player_action)?;
        Ok(cloned)
    }

    pub fn integrity_check(&self) -> bool {
        self.unit_actions
            .iter()
            .enumerate()
            .all(|(index, assignment)| {
                self.physical_state.unit(assignment.unit_id).is_some()
                    && self.assignment_indices.get(&assignment.unit_id) == Some(&index)
            })
            && self.assignment_indices.len() == self.unit_actions.len()
    }

    pub fn equivalent(&self, other: &Self) -> bool {
        self.time == other.time
            && self.physical_state.equivalent(&other.physical_state)
            && self.unit_actions == other.unit_actions
    }

    /// Stable text snapshot used by the Java/Rust replay parity fixture.
    pub fn canonical_snapshot(&self) -> String {
        use std::fmt::Write;

        let mut snapshot = String::new();
        let _ = write!(snapshot, "{}|P=", self.time);
        for (index, player) in self.physical_state.players().iter().enumerate() {
            if index > 0 {
                snapshot.push(',');
            }
            let _ = write!(snapshot, "{}:{}", player.id, player.resources);
        }

        snapshot.push_str("|T=");
        for terrain in self.physical_state.terrain() {
            let _ = write!(snapshot, "{terrain}");
        }

        snapshot.push_str("|U=");
        for (index, unit) in self.physical_state.units().iter().enumerate() {
            if index > 0 {
                snapshot.push(',');
            }
            let type_name = self
                .unit_types
                .unit_type(unit.unit_type)
                .map(|unit_type| unit_type.name.as_str())
                .unwrap_or("?");
            let _ = write!(
                snapshot,
                "{}:{}:{}:{}:{}:{}:{}",
                unit.id, unit.player, type_name, unit.x, unit.y, unit.resources, unit.hit_points
            );
        }

        snapshot.push_str("|A=");
        let mut first_action = true;
        for unit in self.physical_state.units() {
            let Some(assignment) = self.action_assignment(unit.id) else {
                continue;
            };
            if !first_action {
                snapshot.push(',');
            }
            first_action = false;
            let (arg1, arg2) = match &assignment.action {
                UnitAction::None { duration } => (*duration, -1),
                UnitAction::Move { direction }
                | UnitAction::Harvest { direction }
                | UnitAction::Return { direction } => (direction.java_value(), -1),
                UnitAction::Produce {
                    direction,
                    unit_type,
                } => (direction.java_value(), *unit_type as i32),
                UnitAction::AttackLocation { x, y } => (*x as i32, *y as i32),
            };
            let _ = write!(
                snapshot,
                "{}:{}:{}:{}:{}",
                unit.id,
                assignment.action.action_type(),
                arg1,
                arg2,
                assignment.time
            );
        }
        let _ = write!(
            snapshot,
            "|W={}|O={}",
            self.winner(),
            i32::from(self.gameover())
        );
        snapshot
    }

    fn set_assignment(&mut self, assignment: UnitActionAssignment) {
        if let Some(index) = self.assignment_indices.get(&assignment.unit_id).copied() {
            self.unit_actions[index] = assignment;
        } else {
            self.assignment_indices
                .insert(assignment.unit_id, self.unit_actions.len());
            self.unit_actions.push(assignment);
        }
    }

    fn remove_assignment(&mut self, unit_id: UnitId) -> bool {
        let Some(index) = self.assignment_indices.remove(&unit_id) else {
            return false;
        };
        self.unit_actions.remove(index);
        for shifted in index..self.unit_actions.len() {
            self.assignment_indices
                .insert(self.unit_actions[shifted].unit_id, shifted);
        }
        true
    }

    pub(crate) fn set_time_for_loading(&mut self, time: i32) {
        self.time = time;
    }

    pub(crate) fn add_assignment_for_loading(
        &mut self,
        assignment: UnitActionAssignment,
    ) -> Result<()> {
        if self.physical_state.unit(assignment.unit_id).is_none() {
            return Err(EngineError::new(format!(
                "serialized action references missing unit {}",
                assignment.unit_id
            )));
        }
        self.set_assignment(assignment);
        Ok(())
    }

    fn execute_action(&mut self, actor: &Unit, action: &UnitAction) -> Result<()> {
        match action {
            UnitAction::None { .. } => {}
            UnitAction::Move { direction } => {
                if let Some((x, y)) = UnitAction::destination(
                    actor,
                    *direction,
                    self.physical_state.width(),
                    self.physical_state.height(),
                ) {
                    if let Some(unit) = self.physical_state.unit_mut(actor.id) {
                        unit.x = x;
                        unit.y = y;
                    }
                }
            }
            UnitAction::AttackLocation { x, y } => {
                if let Some(target_id) = self.physical_state.unit_at(*x, *y).map(|target| target.id)
                {
                    let actor_type = self
                        .unit_types
                        .unit_type(actor.unit_type)
                        .ok_or_else(|| EngineError::new("attacking unit has unknown type"))?;
                    let damage = if actor_type.min_damage == actor_type.max_damage {
                        actor_type.min_damage
                    } else {
                        let width = actor_type.max_damage - actor_type.min_damage + 1;
                        actor_type.min_damage + self.damage_rng.next_int(width)
                    };
                    let killed = if let Some(target) = self.physical_state.unit_mut(target_id) {
                        target.hit_points = target.hit_points.saturating_sub(damage);
                        target.hit_points <= 0
                    } else {
                        false
                    };
                    if killed {
                        self.remove_unit(target_id);
                    }
                }
            }
            UnitAction::Harvest { direction } => {
                if let Some((x, y)) = UnitAction::destination(
                    actor,
                    *direction,
                    self.physical_state.width(),
                    self.physical_state.height(),
                ) {
                    if let Some(target_id) = self
                        .physical_state
                        .unit_at(x, y)
                        .filter(|target| {
                            self.unit_types
                                .unit_type(target.unit_type)
                                .is_some_and(|unit_type| unit_type.is_resource)
                        })
                        .map(|target| target.id)
                    {
                        let worker_can_harvest = self
                            .unit_types
                            .unit_type(actor.unit_type)
                            .is_some_and(|unit_type| unit_type.can_harvest);
                        if worker_can_harvest && actor.resources == 0 {
                            let amount = self
                                .unit_types
                                .unit_type(actor.unit_type)
                                .map(|unit_type| unit_type.harvest_amount)
                                .unwrap_or(0);
                            let exhausted =
                                if let Some(resource) = self.physical_state.unit_mut(target_id) {
                                    resource.resources = resource.resources.saturating_sub(amount);
                                    resource.resources <= 0
                                } else {
                                    false
                                };
                            if exhausted {
                                self.remove_unit(target_id);
                            }
                            if let Some(worker) = self.physical_state.unit_mut(actor.id) {
                                worker.resources = amount;
                            }
                        }
                    }
                }
            }
            UnitAction::Return { direction } => {
                if let Some((x, y)) = UnitAction::destination(
                    actor,
                    *direction,
                    self.physical_state.width(),
                    self.physical_state.height(),
                ) {
                    let base = self.physical_state.unit_at(x, y).and_then(|unit| {
                        self.unit_types
                            .unit_type(unit.unit_type)
                            .filter(|unit_type| unit_type.is_stockpile)
                            .map(|_| unit.id)
                    });
                    if base.is_some() && actor.resources > 0 {
                        let player =
                            self.physical_state
                                .player_mut(actor.player)
                                .ok_or_else(|| {
                                    EngineError::new(format!("unknown player {}", actor.player))
                                })?;
                        player.resources = player.resources.saturating_add(actor.resources);
                        if let Some(worker) = self.physical_state.unit_mut(actor.id) {
                            worker.resources = 0;
                        }
                    }
                }
            }
            UnitAction::Produce {
                direction,
                unit_type,
            } => {
                let (dx, dy) = direction.offset();
                let target_x = actor.x as isize + dx;
                let target_y = actor.y as isize + dy;
                let target_x = usize::try_from(target_x)
                    .map_err(|_| EngineError::new("production target is outside the map"))?;
                let target_y = usize::try_from(target_y)
                    .map_err(|_| EngineError::new("production target is outside the map"))?;
                let product_type = self
                    .unit_types
                    .unit_type(*unit_type)
                    .ok_or_else(|| EngineError::new(format!("unknown unit type id {unit_type}")))?;
                let cost = product_type.cost;
                let hit_points = product_type.hp;
                let owner_resources = self
                    .physical_state
                    .player(actor.player)
                    .ok_or_else(|| EngineError::new(format!("unknown player {}", actor.player)))?
                    .resources;
                if owner_resources >= cost {
                    let unit_id = self.physical_state.allocate_unit_id();
                    let mut product =
                        Unit::new(unit_id, actor.player, product_type, target_x, target_y, 0);
                    product.hit_points = hit_points;
                    self.physical_state.add_unit(product)?;
                    let owner = self
                        .physical_state
                        .player_mut(actor.player)
                        .ok_or_else(|| {
                            EngineError::new(format!("unknown player {}", actor.player))
                        })?;
                    owner.resources -= cost;
                }
            }
        }
        Ok(())
    }
}

fn destination_position(unit: &Unit, direction: Direction, width: usize) -> i32 {
    let (dx, dy) = direction.offset();
    (unit.x as isize + dx + (unit.y as isize + dy) * width as isize) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn basic_state(width: usize, height: usize) -> GameState {
        let unit_types = UnitTypeTable::new();
        let mut physical_state = PhysicalGameState::new(width, height).unwrap();
        physical_state
            .add_player(crate::Player::new(0, 10))
            .unwrap();
        physical_state.add_player(crate::Player::new(1, 0)).unwrap();
        GameState::new(physical_state, unit_types)
    }

    fn add_unit(state: &mut GameState, id: u64, player: i32, name: &str, x: usize, y: usize) {
        let type_id = state.unit_types.unit_type_id_by_name(name).unwrap();
        let unit_type = state.unit_types.unit_type(type_id).unwrap();
        state
            .physical_state
            .add_unit(Unit::new(id, player, unit_type, x, y, 0))
            .unwrap();
    }

    #[test]
    fn move_executes_on_exact_java_frame() {
        let mut state = basic_state(4, 3);
        add_unit(&mut state, 1, 0, "Worker", 1, 1);
        let mut action = PlayerAction::new();
        action.add_unit_action(
            1,
            UnitAction::Move {
                direction: Direction::Right,
            },
        );
        assert!(state.issue_safe(&mut action).unwrap());

        for _ in 0..9 {
            state.cycle().unwrap();
        }
        assert_eq!((state.unit(1).unwrap().x, state.unit(1).unwrap().y), (1, 1));
        state.cycle().unwrap();
        assert_eq!((state.unit(1).unwrap().x, state.unit(1).unwrap().y), (2, 1));
        assert!(state.unit_action(1).is_none());
    }

    #[test]
    fn harvest_then_return_updates_resources_at_java_et_as() {
        let mut state = basic_state(4, 3);
        add_unit(&mut state, 1, 0, "Base", 0, 1);
        add_unit(&mut state, 2, -1, "Resource", 2, 1);
        add_unit(&mut state, 3, 0, "Worker", 1, 1);
        state.physical_state.unit_mut(2).unwrap().resources = 20;

        let mut harvest = PlayerAction::new();
        harvest.add_unit_action(
            3,
            UnitAction::Harvest {
                direction: Direction::Right,
            },
        );
        state.issue_safe(&mut harvest).unwrap();
        for _ in 0..20 {
            state.cycle().unwrap();
        }
        assert_eq!(state.unit(2).unwrap().resources, 19);
        assert_eq!(state.unit(3).unwrap().resources, 1);

        let mut return_action = PlayerAction::new();
        return_action.add_unit_action(
            3,
            UnitAction::Return {
                direction: Direction::Left,
            },
        );
        state.issue_safe(&mut return_action).unwrap();
        for _ in 0..10 {
            state.cycle().unwrap();
        }
        assert_eq!(state.physical_state.player(0).unwrap().resources, 11);
        assert_eq!(state.unit(3).unwrap().resources, 0);
    }

    #[test]
    fn production_spends_resources_and_allocates_the_next_unit_id() {
        let mut state = basic_state(4, 4);
        state.physical_state.player_mut(0).unwrap().resources = 10;
        add_unit(&mut state, 7, 0, "Worker", 1, 1);

        let mut action = PlayerAction::new();
        action.add_unit_action(
            7,
            UnitAction::Produce {
                direction: Direction::Up,
                unit_type: state.unit_types.unit_type_id_by_name("Base").unwrap(),
            },
        );
        state.issue_safe(&mut action).unwrap();
        for _ in 0..250 {
            state.cycle().unwrap();
        }

        let produced = state.physical_state.unit_at(1, 0).unwrap();
        assert_eq!(produced.id, 8);
        assert_eq!(state.physical_state.player(0).unwrap().resources, 0);
    }

    #[test]
    fn combat_removes_a_dead_unit_and_declares_the_winner() {
        let mut state = basic_state(4, 3);
        add_unit(&mut state, 1, 0, "Worker", 1, 1);
        add_unit(&mut state, 2, 1, "Worker", 2, 1);
        let mut action = PlayerAction::new();
        action.add_unit_action(1, UnitAction::AttackLocation { x: 2, y: 1 });
        state.issue_safe(&mut action).unwrap();
        for _ in 0..5 {
            state.cycle().unwrap();
        }
        assert!(state.unit(2).is_none());
        assert_eq!(state.winner(), 0);
        assert!(state.gameover());
    }

    #[test]
    fn same_frame_move_conflict_cancels_both_and_reserves_destination() {
        let mut state = basic_state(3, 3);
        add_unit(&mut state, 1, 0, "Worker", 0, 1);
        add_unit(&mut state, 2, 1, "Worker", 2, 1);
        let mut first = PlayerAction::new();
        first.add_unit_action(
            1,
            UnitAction::Move {
                direction: Direction::Right,
            },
        );
        state.issue_safe(&mut first).unwrap();
        assert!(!state.free(1, 1));

        let mut second = PlayerAction::new();
        second.add_unit_action(
            2,
            UnitAction::Move {
                direction: Direction::Left,
            },
        );
        state.issue_safe(&mut second).unwrap();
        assert!(matches!(
            state.unit_action(1),
            Some(UnitAction::None { duration: 10 })
        ));
        assert!(matches!(
            state.unit_action(2),
            Some(UnitAction::None { duration: 10 })
        ));
    }

    #[test]
    fn safe_issue_converts_a_wall_move_to_an_equal_duration_noop() {
        let mut state = basic_state(3, 3);
        add_unit(&mut state, 1, 0, "Worker", 1, 1);
        state
            .physical_state
            .set_terrain(1, 0, TERRAIN_WALL)
            .unwrap();
        let mut action = PlayerAction::new();
        action.add_unit_action(
            1,
            UnitAction::Move {
                direction: Direction::Up,
            },
        );
        assert!(!state.issue_safe(&mut action).unwrap());
        assert!(matches!(
            action.actions[0].1,
            UnitAction::None { duration: 10 }
        ));
        assert!(matches!(
            state.unit_action(1),
            Some(UnitAction::None { duration: 10 })
        ));
    }

    #[test]
    fn full_vector_observation_exposes_java_feature_layers_and_active_action_type() {
        let mut state = basic_state(4, 3);
        add_unit(&mut state, 1, 0, "Worker", 1, 1);
        add_unit(&mut state, 2, -1, "Resource", 2, 1);
        state.physical_state.unit_mut(2).unwrap().resources = 10;
        state
            .physical_state
            .set_terrain(3, 2, TERRAIN_WALL)
            .unwrap();

        let initial = state.vector_observation(0).unwrap();
        assert_eq!(initial.len(), 6);
        assert_eq!(initial[0][1][1], 1);
        assert_eq!(initial[2][1][1], 1);
        assert_eq!(initial[3][1][1], 4);
        assert_eq!(initial[5][2][3], 1);

        let mut action = PlayerAction::new();
        action.add_unit_action(
            1,
            UnitAction::Harvest {
                direction: Direction::Right,
            },
        );
        state.issue_safe(&mut action).unwrap();
        assert_eq!(state.vector_observation(0).unwrap()[4][1][1], 2);
    }

    fn four_way_conflict_state(policy: i32) -> GameState {
        let unit_types = UnitTypeTable::with_version_and_conflict(1, policy);
        let worker = unit_types.unit_type_by_name("Worker").unwrap();
        let mut pgs = PhysicalGameState::new(3, 3).unwrap();
        pgs.add_player(crate::Player::new(0, 0)).unwrap();
        pgs.add_player(crate::Player::new(1, 0)).unwrap();
        pgs.add_unit(Unit::new(1, 0, worker, 0, 1, 0)).unwrap();
        pgs.add_unit(Unit::new(2, 0, worker, 2, 1, 0)).unwrap();
        pgs.add_unit(Unit::new(3, 0, worker, 1, 0, 0)).unwrap();
        pgs.add_unit(Unit::new(4, 0, worker, 1, 2, 0)).unwrap();
        GameState::with_seed(pgs, unit_types, 0)
    }

    #[test]
    fn alternating_conflicts_switch_which_move_is_cancelled() {
        let mut state = four_way_conflict_state(MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING);
        let mut actions = PlayerAction::new();
        actions.add_unit_action(
            1,
            UnitAction::Move {
                direction: Direction::Right,
            },
        );
        actions.add_unit_action(
            2,
            UnitAction::Move {
                direction: Direction::Left,
            },
        );
        actions.add_unit_action(
            3,
            UnitAction::Move {
                direction: Direction::Down,
            },
        );
        actions.add_unit_action(
            4,
            UnitAction::Move {
                direction: Direction::Up,
            },
        );
        state.issue_safe(&mut actions).unwrap();

        assert!(matches!(
            state.unit_action(1),
            Some(UnitAction::None { .. })
        ));
        assert!(matches!(
            state.unit_action(2),
            Some(UnitAction::None { .. })
        ));
        assert!(matches!(
            state.unit_action(3),
            Some(UnitAction::Move {
                direction: Direction::Down
            })
        ));
        assert!(matches!(
            state.unit_action(4),
            Some(UnitAction::None { .. })
        ));
        assert!(state.integrity_check());
    }

    #[test]
    fn seeded_random_conflicts_use_java_random_stream() {
        let mut state = four_way_conflict_state(MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM);
        let mut first = PlayerAction::new();
        first.add_unit_action(
            1,
            UnitAction::Move {
                direction: Direction::Right,
            },
        );
        state.issue_safe(&mut first).unwrap();
        let mut second = PlayerAction::new();
        second.add_unit_action(
            2,
            UnitAction::Move {
                direction: Direction::Left,
            },
        );
        state.issue_safe(&mut second).unwrap();

        assert!(matches!(
            state.unit_action(1),
            Some(UnitAction::None { .. })
        ));
        assert!(matches!(
            state.unit_action(2),
            Some(UnitAction::Move {
                direction: Direction::Left
            })
        ));
    }
}
