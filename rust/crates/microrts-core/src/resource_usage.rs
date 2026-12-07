//! Resource reservations used for conflict detection.

use crate::game_state::GameState;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResourceUsage {
    pub positions_used: Vec<i32>,
    /// microRTS hard-codes two players here, exactly like the Java code.
    pub resources_used: [i32; 2],
}

impl ResourceUsage {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn positions_used(&self) -> &[i32] {
        &self.positions_used
    }

    pub fn get_positions_used(&self) -> &[i32] {
        &self.positions_used
    }

    pub fn get_resources_used(&self, player: usize) -> i32 {
        self.resources_used[player]
    }

    pub fn add_position(&mut self, position: i32) {
        self.positions_used.push(position);
    }

    pub fn add_resources(&mut self, player: usize, amount: i32) {
        self.resources_used[player] += amount;
    }

    /// The reference implementation's asymmetric consistency check.
    pub fn consistent_with(&self, another_usage: &ResourceUsage, gs: &GameState) -> bool {
        for pos in &another_usage.positions_used {
            if self.positions_used.contains(pos) {
                return false;
            }
        }

        for i in 0..self.resources_used.len() {
            if another_usage.resources_used[i] == 0 {
                continue;
            }
            if self.resources_used[i] + another_usage.resources_used[i] > 0
                && self.resources_used[i] + another_usage.resources_used[i]
                    > gs.get_player(i as i32).get_resources()
            {
                return false;
            }
        }
        true
    }

    pub fn merge_into_new(&self, other: &ResourceUsage) -> ResourceUsage {
        let mut merged = ResourceUsage::new();
        merged
            .positions_used
            .extend_from_slice(&self.positions_used);
        merged
            .positions_used
            .extend_from_slice(&other.positions_used);
        for i in 0..self.resources_used.len() {
            merged.resources_used[i] = self.resources_used[i] + other.resources_used[i];
        }
        merged
    }

    pub fn merge(&mut self, other: &ResourceUsage) {
        self.positions_used.extend_from_slice(&other.positions_used);
        for i in 0..self.resources_used.len() {
            self.resources_used[i] += other.resources_used[i];
        }
    }
}
