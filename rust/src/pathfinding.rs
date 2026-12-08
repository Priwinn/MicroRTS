use std::collections::VecDeque;

use crate::{Direction, GameState, ResourceUsage, UnitAction, UnitId};

pub trait PathFinder {
    fn find_path_to_position_in_range(
        &mut self,
        unit_id: UnitId,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction>;

    fn find_path(
        &mut self,
        unit_id: UnitId,
        target_position: usize,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        self.find_path_to_position_in_range(unit_id, target_position, 0, game_state, resource_usage)
    }

    fn find_path_to_adjacent_position(
        &mut self,
        unit_id: UnitId,
        target_position: usize,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        self.find_path_to_position_in_range(unit_id, target_position, 1, game_state, resource_usage)
    }

    fn path_exists(
        &mut self,
        unit_id: UnitId,
        target_position: usize,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> bool {
        game_state.unit(unit_id).is_some_and(|unit| {
            unit.position(game_state.physical_game_state().width()) == target_position
        }) || self
            .find_path(unit_id, target_position, game_state, resource_usage)
            .is_some()
    }

    fn path_to_position_in_range_exists(
        &mut self,
        unit_id: UnitId,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> bool {
        let pgs = game_state.physical_game_state();
        let Some(unit) = game_state.unit(unit_id) else {
            return false;
        };
        let Some((target_x, target_y)) = pgs.coordinates(target_position) else {
            return false;
        };
        let dx = target_x as i64 - unit.x as i64;
        let dy = target_y as i64 - unit.y as i64;
        let squared_range = (range as i64) * (range as i64);
        dx * dx + dy * dy <= squared_range
            || self
                .find_path_to_position_in_range(
                    unit_id,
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
}

impl PathFinder for BfsPathFinder {
    fn find_path_to_position_in_range(
        &mut self,
        unit_id: UnitId,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        let pgs = game_state.physical_game_state();
        let width = pgs.width();
        let height = pgs.height();
        let cell_count = width.checked_mul(height)?;
        let unit = game_state.unit(unit_id)?;
        let start = unit.position(width);
        let (target_x, target_y) = pgs.coordinates(target_position)?;
        if start >= cell_count {
            return None;
        }

        self.queue.clear();
        self.parents.resize(cell_count, usize::MAX);
        self.parents.fill(usize::MAX);
        self.visited.resize(cell_count, false);
        self.visited.fill(false);
        self.queue.push_back(start);
        self.parents[start] = start;
        self.visited[start] = true;

        let squared_range = (range as i64) * (range as i64);
        while let Some(position) = self.queue.pop_front() {
            let x = position % width;
            let y = position / width;
            let dx = x as i64 - target_x as i64;
            let dy = y as i64 - target_y as i64;
            if dx * dx + dy * dy <= squared_range {
                return first_step_action(start, position, &self.parents, width);
            }

            for direction in Direction::ALL {
                let Some((next_x, next_y)) = step(x, y, direction, width, height) else {
                    continue;
                };
                let next_position = next_x + next_y * width;
                if self.visited[next_position]
                    || !cell_is_free(next_x, next_y, game_state, resource_usage)
                {
                    continue;
                }
                self.visited[next_position] = true;
                self.parents[next_position] = position;
                self.queue.push_back(next_position);
            }
        }
        None
    }
}

#[derive(Clone, Debug, Default)]
pub struct AStarPathFinder {
    scratch: SearchScratch,
}

impl AStarPathFinder {
    pub fn find_distance_to_position_in_range(
        &mut self,
        unit_id: UnitId,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<usize> {
        self.run_astar(unit_id, target_position, range, game_state, resource_usage)
            .map(|result| result.distance)
    }

    fn run_astar(
        &mut self,
        unit_id: UnitId,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<SearchResult> {
        let pgs = game_state.physical_game_state();
        let width = pgs.width();
        let height = pgs.height();
        let cell_count = width.checked_mul(height)?;
        let unit = game_state.unit(unit_id)?;
        let start_position = unit.position(width);
        if start_position >= cell_count {
            return None;
        }
        let (target_x, target_y) = pgs.coordinates(target_position)?;
        let start_x = unit.x;
        let start_y = unit.y;

        self.scratch.reset(cell_count);
        if let Some(usage) = resource_usage {
            for position in usage.positions_used() {
                if let Ok(position) = usize::try_from(*position) {
                    if position < cell_count {
                        self.scratch.free[position] = 0;
                    }
                }
            }
        }

        self.scratch.open.push(start_position);
        self.scratch
            .heuristic
            .push(manhattan(start_x, start_y, target_x, target_y));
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

            let x = position % width;
            let y = position / width;
            let dx = x as i64 - target_x as i64;
            let dy = y as i64 - target_y as i64;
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

            for direction in Direction::ALL {
                let Some((next_x, next_y)) = step(x, y, direction, width, height) else {
                    continue;
                };
                let next_position = next_x + next_y * width;
                if self.scratch.queued[next_position]
                    || !self.scratch.is_free(
                        next_position,
                        next_x,
                        next_y,
                        game_state,
                        resource_usage,
                    )
                {
                    continue;
                }
                let heuristic = manhattan(next_x, next_y, target_x, target_y);
                self.scratch.add_to_open(next_position, position, heuristic);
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
        unit_id: UnitId,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        let result = self.run_astar(unit_id, target_position, range, game_state, resource_usage)?;
        result
            .first_direction
            .map(|direction| UnitAction::Move { direction })
    }
}

#[derive(Clone, Debug, Default)]
struct SearchScratch {
    free: Vec<i8>,
    closed: Vec<usize>,
    open: Vec<usize>,
    heuristic: Vec<i32>,
    parents: Vec<usize>,
    cost: Vec<i32>,
    queued: Vec<bool>,
}

impl SearchScratch {
    fn reset(&mut self, size: usize) {
        self.free.resize(size, -1);
        self.free.fill(-1);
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

    fn is_free(
        &mut self,
        position: usize,
        x: usize,
        y: usize,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> bool {
        if self.free[position] == -1 {
            let reserved = resource_usage.is_some_and(|usage| {
                i32::try_from(position)
                    .ok()
                    .is_some_and(|position| usage.positions_used().contains(&position))
            });
            self.free[position] = i8::from(!reserved && game_state.free(x, y));
        }
        self.free[position] == 1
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
    first_direction: Option<Direction>,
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
    direction_between(start, current, width).map(|direction| UnitAction::Move { direction })
}

fn direction_between(start: usize, destination: usize, width: usize) -> Option<Direction> {
    if destination == start + width {
        Some(Direction::Down)
    } else if start > 0 && destination == start - 1 && start / width == destination / width {
        Some(Direction::Left)
    } else if start >= width && destination == start - width {
        Some(Direction::Up)
    } else if destination == start + 1 && start / width == destination / width {
        Some(Direction::Right)
    } else {
        None
    }
}

fn cell_is_free(
    x: usize,
    y: usize,
    game_state: &GameState,
    resource_usage: Option<&ResourceUsage>,
) -> bool {
    let position = y * game_state.physical_game_state().width() + x;
    !resource_usage.is_some_and(|usage| {
        i32::try_from(position)
            .ok()
            .is_some_and(|position| usage.positions_used().contains(&position))
    }) && game_state.free(x, y)
}

fn step(
    x: usize,
    y: usize,
    direction: Direction,
    width: usize,
    height: usize,
) -> Option<(usize, usize)> {
    let (dx, dy) = direction.offset();
    let next_x = (x as isize).checked_add(dx)?;
    let next_y = (y as isize).checked_add(dy)?;
    if next_x < 0 || next_y < 0 || next_x >= width as isize || next_y >= height as isize {
        return None;
    }
    Some((next_x as usize, next_y as usize))
}

fn manhattan(x: usize, y: usize, target_x: usize, target_y: usize) -> i32 {
    (x.abs_diff(target_x) + y.abs_diff(target_y)) as i32
}

#[cfg(test)]
mod tests {
    use crate::{
        Direction, GameState, PhysicalGameState, Player, ResourceUsage, Unit, UnitAction,
        UnitTypeTable, TERRAIN_WALL,
    };

    use super::{AStarPathFinder, BfsPathFinder, PathFinder};

    fn path_state() -> GameState {
        let unit_types = UnitTypeTable::new();
        let worker = unit_types.unit_type_by_name("Worker").unwrap();
        let mut pgs = PhysicalGameState::new(5, 5).unwrap();
        pgs.add_player(Player::new(0, 0)).unwrap();
        pgs.add_player(Player::new(1, 0)).unwrap();
        pgs.add_unit(Unit::new(0, 0, worker, 0, 2, 0)).unwrap();
        for y in 0..5 {
            if y != 1 {
                pgs.set_terrain(2, y, TERRAIN_WALL).unwrap();
            }
        }
        GameState::new(pgs, unit_types)
    }

    #[test]
    fn bfs_and_astar_find_equal_distances_through_a_corridor() {
        let state = path_state();
        let target = 4 + 2 * state.physical_game_state().width();
        let mut astar = AStarPathFinder::default();
        let mut bfs = BfsPathFinder::default();
        assert_eq!(
            astar.find_distance_to_position_in_range(0, target, 0, &state, None),
            Some(6)
        );
        assert!(astar.find_path(0, target, &state, None).is_some());
        assert!(bfs.find_path(0, target, &state, None).is_some());
    }

    #[test]
    fn resource_usage_blocks_reserved_route_cells() {
        let state = path_state();
        let target = 4 + 2 * state.physical_game_state().width();
        let mut usage = ResourceUsage::default();
        usage
            .positions_used
            .push(i32::try_from(2 + state.physical_game_state().width()).unwrap());
        let mut finder = AStarPathFinder::default();
        assert_eq!(finder.find_path(0, target, &state, Some(&usage)), None);
    }

    #[test]
    fn paths_keep_java_direction_values_and_in_range_behavior() {
        let state = path_state();
        let mut finder = AStarPathFinder::default();
        let adjacent = 1 + 2 * state.physical_game_state().width();
        assert_eq!(
            finder.find_path(0, adjacent, &state, None),
            Some(UnitAction::Move {
                direction: Direction::Right
            })
        );
        assert!(finder.path_to_position_in_range_exists(0, adjacent, 1, &state, None));
        assert_eq!(
            finder.find_path_to_adjacent_position(0, adjacent, &state, None),
            None
        );
    }
}
