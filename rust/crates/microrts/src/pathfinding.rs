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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PathFinderKind {
    #[default]
    AStar,
    Bfs,
    Greedy,
    FloodFill,
    OldAStar,
}

impl PathFinderKind {
    pub fn make(self) -> Box<dyn PathFinder> {
        match self {
            PathFinderKind::AStar => Box::new(AStarPathFinder::default()),
            PathFinderKind::Bfs => Box::new(BfsPathFinder::default()),
            PathFinderKind::Greedy => Box::new(GreedyPathFinder),
            PathFinderKind::FloodFill => Box::new(FloodFillPathFinder::default()),
            PathFinderKind::OldAStar => Box::new(OldAStarPathFinder::default()),
        }
    }
}

pub trait PathFinder {
    fn find_path_to_position_in_range(
        &mut self,
        unit: &Unit,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction>;

    /// Java lets callers pass a raw `x + y * width` position that may be
    /// negative (e.g. the `CRanged_Tactic` formation paths). Java's A* then
    /// computes `targetposition % width` / `targetposition / width` with Java's
    /// truncating arithmetic. The default keeps the unsigned contract; A*
    /// overrides it with the exact signed behavior.
    fn find_path_to_position_in_range_raw(
        &mut self,
        unit: &Unit,
        target_position: i32,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        if target_position < 0 {
            return None;
        }
        self.find_path_to_position_in_range(
            unit,
            target_position as usize,
            range,
            game_state,
            resource_usage,
        )
    }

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

/// Java's `GreedyPathFinding`: one step toward the target using squared
/// Euclidean distance and Java's up/right/down/left neighbor order.
#[derive(Clone, Debug, Default)]
pub struct GreedyPathFinder;

impl GreedyPathFinder {
    fn step(
        &self,
        unit: &Unit,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        let pgs = game_state.pgs();
        let width = pgs.width();
        let height = pgs.height();
        if target_position >= (width * height) as usize {
            return None;
        }
        let target_x = target_position as i32 % width;
        let target_y = target_position as i32 / width;
        let min_distance =
            (target_x - unit.x) * (target_x - unit.x) + (target_y - unit.y) * (target_y - unit.y);
        if min_distance <= range * range {
            return None;
        }
        let mut best_direction = -1;
        let mut best_distance = min_distance;
        // Java order is up, right, down, left.
        for (direction, &(dx, dy)) in [(0, -1), (1, 0), (0, 1), (-1, 0)].iter().enumerate() {
            let x = unit.x + dx;
            let y = unit.y + dy;
            if x < 0 || y < 0 || x >= width || y >= height {
                continue;
            }
            if !game_state.free(x, y) {
                continue;
            }
            if let Some(usage) = resource_usage {
                if usage.positions_used.contains(&((x + y * width) as usize)) {
                    continue;
                }
            }
            let distance = (target_x - x) * (target_x - x) + (target_y - y) * (target_y - y);
            if best_direction == -1 || distance < best_distance {
                best_distance = distance;
                best_direction = direction as i32;
            }
        }
        (best_direction >= 0).then_some(UnitAction::with_parameter(TYPE_MOVE, best_direction))
    }
}

impl PathFinder for GreedyPathFinder {
    fn find_path_to_position_in_range(
        &mut self,
        unit: &Unit,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        self.step(unit, target_position, range, game_state, resource_usage)
    }
}

/// Java's `FloodFillPathFinding`: BFS distance field from the target, then pick
/// the adjacent cell with the smallest distance. The cache is intentionally
/// per-query here; one extra BFS is cheaper than the Java cache invalidation
/// logic for the maps used by the port.
#[derive(Clone, Debug, Default)]
pub struct FloodFillPathFinder {
    free: Vec<bool>,
    distances: Vec<i32>,
}

impl FloodFillPathFinder {
    fn action_from_distances(
        &self,
        unit: &Unit,
        width: usize,
        height: usize,
    ) -> Option<UnitAction> {
        let x = unit.x as usize;
        let y = unit.y as usize;
        let candidates = [
            (x.checked_sub(1), Some(y), DIRECTION_LEFT),
            (Some(x), y.checked_sub(1), DIRECTION_UP),
            ((x + 1 < width).then_some(x + 1), Some(y), DIRECTION_RIGHT),
            (Some(x), (y + 1 < height).then_some(y + 1), DIRECTION_DOWN),
        ];
        let mut best = i32::MAX;
        let mut direction = None;
        for (nx, ny, candidate_direction) in candidates {
            let (Some(nx), Some(ny)) = (nx, ny) else {
                continue;
            };
            let distance = self.distances[nx + ny * width];
            if distance < best {
                best = distance;
                direction = Some(candidate_direction);
            }
        }
        (best != i32::MAX)
            .then_some(direction)
            .flatten()
            .map(|d| UnitAction::with_parameter(TYPE_MOVE, d))
    }
}

impl PathFinder for FloodFillPathFinder {
    fn find_path_to_position_in_range(
        &mut self,
        unit: &Unit,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        let pgs = game_state.pgs();
        let width = pgs.width() as usize;
        let height = pgs.height() as usize;
        let cell_count = width.checked_mul(height)?;
        if target_position >= cell_count {
            return None;
        }
        let target_x = (target_position % width) as i32;
        let target_y = (target_position / width) as i32;
        let dx = target_x - unit.x;
        let dy = target_y - unit.y;
        if dx * dx + dy * dy <= range * range {
            return None;
        }

        self.free.resize(cell_count, false);
        game_state.fill_all_free(&mut self.free).ok()?;
        if let Some(usage) = resource_usage {
            for position in &usage.positions_used {
                if *position < cell_count {
                    self.free[*position] = false;
                }
            }
        }
        self.distances.resize(cell_count, i32::MAX);
        self.distances.fill(i32::MAX);
        self.distances[target_position] = 0;
        let mut queue = VecDeque::new();
        queue.push_back(target_position);
        while let Some(position) = queue.pop_front() {
            let x = position % width;
            let y = position / width;
            // Java flood-fill order: left, up, right, down.
            for next in neighbours_ordered(
                x as i32,
                y as i32,
                width,
                height,
                [(-1, 0), (0, -1), (1, 0), (0, 1)],
            ) {
                if self.distances[next] == i32::MAX && self.free[next] {
                    self.distances[next] = self.distances[position] + 1;
                    queue.push_back(next);
                }
            }
        }
        self.action_from_distances(unit, width, height)
    }
}

/// Deprecated Java A* kept for API compatibility. It uses the same search and
/// tie-breaking as `AStarPathFinder`.
#[derive(Clone, Debug, Default)]
pub struct OldAStarPathFinder {
    inner: AStarPathFinder,
}

impl PathFinder for OldAStarPathFinder {
    fn find_path_to_position_in_range(
        &mut self,
        unit: &Unit,
        target_position: usize,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        self.inner.find_path_to_position_in_range(
            unit,
            target_position,
            range,
            game_state,
            resource_usage,
        )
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
        self.run_astar_raw(
            unit,
            target_position as i32,
            range,
            game_state,
            resource_usage,
        )
    }

    /// Java `AStarPathFinding.runAStar` accepts any `targetpos`; it derives
    /// `targetx = targetpos % width` and `targety = targetpos / width` with
    /// Java's truncating integer arithmetic, so negative or off-map positions
    /// remain usable as heuristic/range goals. This is called by
    /// `find_path_to_position_in_range_raw`.
    fn run_astar_raw(
        &mut self,
        unit: &Unit,
        target_position: i32,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<SearchResult> {
        let pgs = game_state.pgs();
        let width = pgs.width() as usize;
        let height = pgs.height() as usize;
        let cell_count = width.checked_mul(height)?;
        let start_position = unit.get_position(pgs.width()) as usize;
        if start_position >= cell_count {
            return None;
        }
        // Java's `%` and `/` truncate toward zero; Rust's do the same.
        let target_x = target_position % pgs.width();
        let target_y = target_position / pgs.width();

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

    fn find_path_to_position_in_range_raw(
        &mut self,
        unit: &Unit,
        target_position: i32,
        range: i32,
        game_state: &GameState,
        resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        let result =
            self.run_astar_raw(unit, target_position, range, game_state, resource_usage)?;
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

fn neighbours_ordered(
    x: i32,
    y: i32,
    width: usize,
    height: usize,
    offsets: [(i32, i32); 4],
) -> impl Iterator<Item = usize> {
    let mut result = [usize::MAX; 4];
    let mut count = 0;
    for (dx, dy) in offsets {
        let nx = x + dx;
        let ny = y + dy;
        if nx >= 0 && ny >= 0 && (nx as usize) < width && (ny as usize) < height {
            result[count] = nx as usize + ny as usize * width;
            count += 1;
        }
    }
    result.into_iter().take(count)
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
