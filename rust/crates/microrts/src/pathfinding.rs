//! Java-compatible pathfinding (`ai.abstraction.pathfinding`).
//!
//! The implementation keeps GPT6Luna-OC's Java-parity details: neighbour order
//! is up, right, down, left; A* uses a Manhattan heuristic, Java's open-list
//! insertion rule, and Java's first-step tie-breaking. Free cells include units
//! and pending move/produce reservations.

use std::collections::VecDeque;

use crate::action::{
    ResourceUsage, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_RIGHT, DIRECTION_UP,
    TYPE_MOVE,
};
use crate::state::GameState;
use crate::units::Unit;

pub trait PathFinder {
    fn find_path_to_position_in_range(
        &mut self,
        unit: &Unit,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction>;

    fn find_path(
        &mut self,
        unit: &Unit,
        target_position: usize,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        self.find_path_to_position_in_range(unit, target_position, 0, game_state, resource_usage)
    }

    fn find_path_to_adjacent_position(
        &mut self,
        unit: &Unit,
        target_position: usize,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        self.find_path_to_position_in_range(unit, target_position, 1, game_state, resource_usage)
    }

    fn path_exists(
        &mut self,
        unit: &Unit,
        target_position: usize,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> bool {
        unit.get_position(game_state.pgs().width()) as usize == target_position
            || self
                .find_path(unit, target_position, game_state, resource_usage)
                .is_some()
    }

    fn path_to_position_in_range_exists(
        &mut self,
        unit: &Unit,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> bool {
        let pgs = game_state.pgs();
        let width = pgs.width();
        if target_position >= (width * pgs.height()) as usize {
            return false;
        }
        let target_x = target_position as i32 % width;
        let target_y = target_position as i32 / width;
        let dx = target_x - unit.x;
        let dy = target_y - unit.y;
        dx * dx + dy * dy <= range * range
            || self
                .find_path_to_position_in_range(
                    unit,
                    target_position,
                    range,
                    game_state,
                    resource_usage,
                )
                .is_some()
    }
}

#[derive(Clone, Debug, Default)]
pub struct BfsPathFinder {
    queue: VecDeque<usize>,
    parents: Vec<usize>,
    visited: Vec<bool>,
    free: Vec<bool>,
}

impl BfsPathFinder {
    fn search(
        &mut self,
        unit: &Unit,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<usize> {
        let pgs = game_state.pgs();
        let width = pgs.width() as usize;
        let height = pgs.height() as usize;
        let cell_count = width.checked_mul(height)?;
        if target_position >= cell_count {
            return None;
        }
        let start = unit.get_position(pgs.width()) as usize;
        if start >= cell_count {
            return None;
        }
        let target_x = (target_position % width) as i32;
        let target_y = (target_position / width) as i32;

        self.queue.clear();
        self.parents.resize(cell_count, usize::MAX);
        self.parents.fill(usize::MAX);
        self.visited.resize(cell_count, false);
        self.visited.fill(false);
        self.free.resize(cell_count, false);
        game_state.fill_all_free(&mut self.free).ok()?;
        if let Some(usage) = resource_usage {
            for position in &usage.positions_used {
                if *position < cell_count {
                    self.free[*position] = false;
                }
            }
        }

        self.queue.push_back(start);
        self.parents[start] = start;
        self.visited[start] = true;
        let squared_range = (range as i64) * (range as i64);

        while let Some(position) = self.queue.pop_front() {
            let x = (position % width) as i32;
            let y = (position / width) as i32;
            let dx = (x - target_x) as i64;
            let dy = (y - target_y) as i64;
            if dx * dx + dy * dy <= squared_range {
                return Some(position);
            }
            for next in neighbours(x, y, width, height) {
                if self.visited[next] || !self.free[next] {
                    continue;
                }
                self.visited[next] = true;
                self.parents[next] = position;
                self.queue.push_back(next);
            }
        }
        None
    }
}

impl PathFinder for BfsPathFinder {
    fn find_path_to_position_in_range(
        &mut self,
        unit: &Unit,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        let start = unit.get_position(game_state.pgs().width()) as usize;
        let goal = self.search(unit, target_position, range, game_state, resource_usage)?;
        first_step_action(
            start,
            goal,
            &self.parents,
            game_state.pgs().width() as usize,
        )
    }
}

#[derive(Clone, Debug, Default)]
pub struct AStarPathFinder {
    scratch: SearchScratch,
}

impl AStarPathFinder {
    pub fn find_distance_to_position_in_range(
        &mut self,
        unit: &Unit,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<usize> {
        self.run_astar(unit, target_position, range, game_state, resource_usage)
            .map(|result| result.distance)
    }

    fn run_astar(
        &mut self,
        unit: &Unit,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<SearchResult> {
        let pgs = game_state.pgs();
        let width = pgs.width() as usize;
        let height = pgs.height() as usize;
        let cell_count = width.checked_mul(height)?;
        if target_position >= cell_count {
            return None;
        }
        let start_position = unit.get_position(pgs.width()) as usize;
        if start_position >= cell_count {
            return None;
        }
        let target_x = (target_position % width) as i32;
        let target_y = (target_position / width) as i32;

        self.scratch.reset(cell_count);
        game_state.fill_all_free(&mut self.scratch.free).ok()?;
        if let Some(usage) = resource_usage {
            for position in &usage.positions_used {
                if *position < cell_count {
                    self.scratch.free[*position] = false;
                }
            }
        }

        self.scratch.open.push(start_position);
        self.scratch
            .heuristic
            .push(manhattan(unit.x, unit.y, target_x, target_y));
        self.scratch.parents.push(start_position);
        self.scratch.queued[start_position] = true;
        self.scratch.cost[start_position] = 0;

        let squared_range = (range as i64) * (range as i64);
        while let Some(position) = self.scratch.open.pop() {
            let parent = self.scratch.parents.pop().expect("parent slot is aligned");
            let _priority = self
                .scratch
                .heuristic
                .pop()
                .expect("heuristic slot is aligned");
            if self.scratch.closed[position] != usize::MAX {
                continue;
            }
            self.scratch.closed[position] = parent;

            let x = (position % width) as i32;
            let y = (position / width) as i32;
            let dx = (x - target_x) as i64;
            let dy = (y - target_y) as i64;
            if dx * dx + dy * dy <= squared_range {
                let mut current = position;
                let mut current_parent = parent;
                let mut distance = 0usize;
                let mut last_step = position;
                while current_parent != current {
                    last_step = current;
                    current = current_parent;
                    current_parent = self.scratch.closed[current];
                    distance += 1;
                }
                return Some(SearchResult {
                    distance,
                    first_direction: direction_between(current, last_step, width),
                });
            }

            for next in neighbours(x, y, width, height) {
                if self.scratch.queued[next] || !self.scratch.free[next] {
                    continue;
                }
                let next_x = (next % width) as i32;
                let next_y = (next / width) as i32;
                let heuristic = manhattan(next_x, next_y, target_x, target_y);
                self.scratch.add_to_open(next, position, heuristic);
            }

            debug_assert_eq!(self.scratch.open.len(), self.scratch.heuristic.len());
            debug_assert_eq!(self.scratch.open.len(), self.scratch.parents.len());
        }
        None
    }
}

impl PathFinder for AStarPathFinder {
    fn find_path_to_position_in_range(
        &mut self,
        unit: &Unit,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        let result = self.run_astar(unit, target_position, range, game_state, resource_usage)?;
        result
            .first_direction
            .map(|direction| UnitAction::with_parameter(TYPE_MOVE, direction))
    }
}

#[derive(Clone, Debug, Default)]
struct SearchScratch {
    free: Vec<bool>,
    closed: Vec<usize>,
    open: Vec<usize>,
    heuristic: Vec<i32>,
    parents: Vec<usize>,
    cost: Vec<i32>,
    queued: Vec<bool>,
}

impl SearchScratch {
    fn reset(&mut self, size: usize) {
        self.free.resize(size, false);
        self.free.fill(false);
        self.closed.resize(size, usize::MAX);
        self.closed.fill(usize::MAX);
        self.cost.resize(size, 0);
        self.cost.fill(0);
        self.queued.resize(size, false);
        self.queued.fill(false);
        self.open.clear();
        self.heuristic.clear();
        self.parents.clear();
    }

    fn add_to_open(&mut self, new_position: usize, old_position: usize, heuristic: i32) {
        self.cost[new_position] = self.cost[old_position].saturating_add(1);
        let new_score = heuristic.saturating_add(self.cost[new_position]);
        let insertion = (0..self.open.len())
            .rev()
            .find(|&index| {
                self.heuristic[index].saturating_add(self.cost[self.open[index]]) >= new_score
            })
            .map(|index| index + 1)
            .unwrap_or(0);

        self.open.insert(insertion, new_position);
        self.heuristic.insert(insertion, heuristic);
        self.parents.insert(insertion, old_position);
        self.queued[new_position] = true;
    }
}

#[derive(Clone, Copy, Debug)]
struct SearchResult {
    distance: usize,
    first_direction: Option<i32>,
}

fn first_step_action(
    start: usize,
    destination: usize,
    parents: &[usize],
    width: usize,
) -> Option<UnitAction> {
    if start == destination {
        return None;
    }
    let mut current = destination;
    let mut previous = *parents.get(current)?;
    while previous != start {
        current = previous;
        previous = *parents.get(current)?;
    }
    direction_between(start, current, width)
        .map(|direction| UnitAction::with_parameter(TYPE_MOVE, direction))
}

fn direction_between(start: usize, destination: usize, width: usize) -> Option<i32> {
    if destination == start + width {
        Some(DIRECTION_DOWN)
    } else if start > 0 && destination == start - 1 && start / width == destination / width {
        Some(DIRECTION_LEFT)
    } else if start >= width && destination == start - width {
        Some(DIRECTION_UP)
    } else if destination == start + 1 && start / width == destination / width {
        Some(DIRECTION_RIGHT)
    } else {
        None
    }
}

fn neighbours(x: i32, y: i32, width: usize, height: usize) -> impl Iterator<Item = usize> {
    let mut result = [usize::MAX; 4];
    let mut count = 0;
    // Java order: up, right, down, left.
    for (dx, dy) in [(0, -1), (1, 0), (0, 1), (-1, 0)] {
        let nx = x + dx;
        let ny = y + dy;
        if nx >= 0 && ny >= 0 && (nx as usize) < width && (ny as usize) < height {
            result[count] = nx as usize + ny as usize * width;
            count += 1;
        }
    }
    result.into_iter().take(count)
}

fn manhattan(x: i32, y: i32, target_x: i32, target_y: i32) -> i32 {
    (x - target_x).abs() + (y - target_y).abs()
}
