//! Port of the `mayariBot` controller (`mayariBot.mayari`, version 2.0).
//!
//! The Java original is a third-party jar for the microRTS competition. It is a
//! hand-written rule controller with a flood-fill path planner, an explicit
//! barracks/heavy production plan, a persistent harvester memory, and several
//! unusual details that this port preserves deliberately:
//!
//! * `_pa`'s `ResourceUsage` is never updated (`PlayerAction.addUnitAction`
//!   does not merge it), so `fullResourceUse()`'s merge of `_pa` is a no-op.
//! * `fullResourceUse()` creates a throw-away `Unit` for every locked position
//!   in `_locationsTaken`. Those constructions advance the JVM-global
//!   `Unit.next_ID`, so they are reproduced here by advancing the Rust unit-ID
//!   counter; otherwise produced unit IDs (and state hashes) diverge from Java.
//! * `tryMoveAway` validates the move against the *pursuer* (`b`), not the
//!   moving unit (`a`).
//! * `(int) 1.2*ePower` in `overPowering()` casts 1.2 to 1 before the
//!   multiplication.
//! * `soonInAttackRange`/`inAttackRange` compare Euclidean distance against
//!   `attackRange` without squaring it.
//! * `bestBuildWorkerDir` tests `posFree(neighbour, dir)`, applying the
//!   direction twice.
//! * The `_dirs` list is ordered up, down, left, right (not the direction
//!   constant order).
//! * `buildBracks` keeps the first maximum on ties, and removes only the
//!   selected list element (duplicate positions from overlapping base ranges
//!   remain in the candidate list).
//!
//! One Java behavior is not reproducible: `tryMoveAway` and `moveInDirection`
//! call `Collections.shuffle` with a freshly time-seeded `Random`, so their
//! direction choice changes from run to run. The Rust port performs the same
//! Fisher-Yates shuffle with a fixed seed (`JavaRandom(0)`), which keeps the
//! controller deterministic. On maps/games that never reach those two methods
//! the port matches the Java stream exactly; on the maps used by the tests
//! (basesWorkers8x8 and basesWorkers16x16) neither method is called.
//!
//! Reference source: <https://github.com/barvazkrav/mayariBot>, commit
//! `df5de837032e251323d11a2113d2e0179f83fe90`. The local
//! `lib/bots/mayariBot.jar` was treated as authoritative.

use std::collections::HashMap;
use std::time::Instant;

use crate::action::{
    ResourceUsage, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_RIGHT, DIRECTION_UP,
    TYPE_ATTACK_LOCATION, TYPE_HARVEST, TYPE_MOVE, TYPE_PRODUCE, TYPE_RETURN,
};
use crate::ai::abstraction::is_action_allowed_with;
use crate::ai::{ParameterSpecification, AI};
use crate::error::Result;
use crate::pathfinding::{AStarPathFinder, PathFinder};
use crate::pgs::{TERRAIN_NONE, TERRAIN_WALL};
use crate::rng::{self, JavaRandom};
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};
use crate::PlayerAction;

const NO_DIRECTION: i32 = 100;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pos {
    x: i32,
    y: i32,
}

impl Pos {
    fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

/// `mayariBot.mayari`.
pub struct Mayari {
    utt: UnitTypeTable,
    astar: AStarPathFinder,
    mem_harvesters: Vec<u64>,
    worker_type: UnitTypeId,
    base_type: UnitTypeId,
    barracks_type: UnitTypeId,
    heavy_type: UnitTypeId,
    ranged_type: UnitTypeId,
    light_type: Option<UnitTypeId>,
    /// `true` for `MayariFixed`: corrected move validation, build-direction
    /// occupancy check, over-power threshold and planned attack damage.
    fixed: bool,
}

impl Mayari {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::with_fixed(utt, false)
    }

    pub fn new_fixed(utt: UnitTypeTable) -> Self {
        Self::with_fixed(utt, true)
    }

    fn with_fixed(utt: UnitTypeTable, fixed: bool) -> Self {
        let worker_type = utt.index_of_name("Worker").unwrap_or(0);
        let base_type = utt.index_of_name("Base").unwrap_or(0);
        let barracks_type = utt.index_of_name("Barracks").unwrap_or(0);
        let heavy_type = utt.index_of_name("Heavy").unwrap_or(0);
        let ranged_type = utt.index_of_name("Ranged").unwrap_or(0);
        let light_type = utt.index_of_name("Light");
        Self {
            utt,
            astar: AStarPathFinder::default(),
            mem_harvesters: Vec::new(),
            worker_type,
            base_type,
            barracks_type,
            heavy_type,
            ranged_type,
            light_type,
            fixed,
        }
    }

    fn start_turn<'a>(&'a mut self, player: i32, gs: &'a GameState) -> Turn<'a> {
        Turn {
            utt: &self.utt,
            gs,
            astar: &mut self.astar,
            mem_harvesters: &mut self.mem_harvesters,
            worker_type: self.worker_type,
            base_type: self.base_type,
            barracks_type: self.barracks_type,
            heavy_type: self.heavy_type,
            ranged_type: self.ranged_type,
            light_type: self.light_type,
            fixed: self.fixed,
            player,
            enemy_player: if player == 0 { 1 } else { 0 },
            player_resources: 0,
            enemy_resources: 0,
            pa: PlayerAction::new(),
            dirs: vec![
                DIRECTION_UP,
                DIRECTION_DOWN,
                DIRECTION_LEFT,
                DIRECTION_RIGHT,
            ],
            locations_taken: Vec::new(),
            resources_used: 0,
            future_barracks: Vec::new(),
            future_heavies: 0,
            enemy_future_heavy: 0,
            resources: Vec::new(),
            bases: Vec::new(),
            barracks: Vec::new(),
            workers: Vec::new(),
            heavies: Vec::new(),
            archers: Vec::new(),
            lights: Vec::new(),
            ally_units: Vec::new(),
            ally_combat: Vec::new(),
            enemy_bases: Vec::new(),
            enemy_barracks: Vec::new(),
            enemy_workers: Vec::new(),
            enemy_heavies: Vec::new(),
            enemy_archers: Vec::new(),
            enemy_lights: Vec::new(),
            enemies: Vec::new(),
            enemies_combat: Vec::new(),
            all: Vec::new(),
            new_dmgs: HashMap::new(),
            start_cycle_milli: None,
            latest_ts_milli: None,
            base_usage: ResourceUsage::default(),
            scratch_usage: ResourceUsage::default(),
            proximity: Vec::new(),
            blocked: Vec::new(),
            occupied: Vec::new(),
            frontier: Vec::new(),
            next_frontier: Vec::new(),
            scores: Vec::new(),
            used: Vec::new(),
            enemy_positions: Vec::new(),
            enemy_base_positions: Vec::new(),
            resource_positions: Vec::new(),
        }
    }
}

impl AI for Mayari {
    fn reset(&mut self) {
        self.mem_harvesters = Vec::new();
        self.astar = AStarPathFinder::default();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let mut turn = self.start_turn(player, gs);
        Ok(turn.run())
    }

    fn clone_box(&self) -> Box<dyn AI> {
        // Java's clone() returns `new mayari(_utt)`: no harvester memory and a
        // fresh A* instance.
        Box::new(Mayari::with_fixed(self.utt.clone(), self.fixed))
    }

    fn name(&self) -> &'static str {
        "mayari"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        Vec::new()
    }
}

struct Turn<'a> {
    utt: &'a UnitTypeTable,
    gs: &'a GameState,
    astar: &'a mut AStarPathFinder,
    mem_harvesters: &'a mut Vec<u64>,
    worker_type: UnitTypeId,
    base_type: UnitTypeId,
    barracks_type: UnitTypeId,
    heavy_type: UnitTypeId,
    ranged_type: UnitTypeId,
    light_type: Option<UnitTypeId>,
    fixed: bool,
    player: i32,
    enemy_player: i32,
    player_resources: i32,
    enemy_resources: i32,
    pa: PlayerAction,
    dirs: Vec<i32>,
    locations_taken: Vec<i32>,
    resources_used: i32,
    future_barracks: Vec<Pos>,
    future_heavies: i32,
    enemy_future_heavy: i32,
    resources: Vec<Unit>,
    bases: Vec<Unit>,
    barracks: Vec<Unit>,
    workers: Vec<Unit>,
    heavies: Vec<Unit>,
    archers: Vec<Unit>,
    lights: Vec<Unit>,
    ally_units: Vec<Unit>,
    ally_combat: Vec<Unit>,
    enemy_bases: Vec<Unit>,
    enemy_barracks: Vec<Unit>,
    enemy_workers: Vec<Unit>,
    enemy_heavies: Vec<Unit>,
    enemy_archers: Vec<Unit>,
    enemy_lights: Vec<Unit>,
    enemies: Vec<Unit>,
    enemies_combat: Vec<Unit>,
    all: Vec<Unit>,
    new_dmgs: HashMap<u64, i32>,
    start_cycle_milli: Option<Instant>,
    latest_ts_milli: Option<Instant>,
    /// `gs.get_resource_usage()` for this (immutable) decision, computed once.
    base_usage: ResourceUsage,
    /// Reusable buffer for `full_resource_use`.
    scratch_usage: ResourceUsage,
    /// Reusable flood-fill scratch for `find_path`.
    proximity: Vec<i32>,
    blocked: Vec<bool>,
    occupied: Vec<bool>,
    frontier: Vec<Pos>,
    next_frontier: Vec<Pos>,
    /// Reusable combat candidate scratch.
    scores: Vec<i32>,
    used: Vec<bool>,
    /// Enemies/allied unit positions, computed once per decision.
    enemy_positions: Vec<Pos>,
    enemy_base_positions: Vec<Pos>,
    resource_positions: Vec<Pos>,
}

/// Corrected `mayari` variant (`MayariFixed`).
///
/// Corrected clear bugs:
///
/// - `tryMoveAway` validates the move for the unit that moves (`a`), not the
///   pursuer (`b`);
/// - `bestBuildWorkerDir` checks the candidate cell once instead of applying
///   the direction a second time;
/// - `overPowering` uses the intended `power > 1.2 * enemyPower` threshold
///   instead of truncating `1.2` to `1` before multiplying;
/// - planned attacks book their max damage (like attacks already in flight)
///   instead of the attacker's max hit points.
///
/// Strategy quirks (first-maximum ties, the `soonInAttackRange` distance
/// convention, duplicate build candidates and the fixed-seed shuffle fallback)
/// are retained.
pub struct MayariFixed {
    inner: Mayari,
}

impl MayariFixed {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self {
            inner: Mayari::new_fixed(utt),
        }
    }
}

impl AI for MayariFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            inner: Mayari::with_fixed(self.inner.utt.clone(), true),
        })
    }

    fn name(&self) -> &'static str {
        "MayariFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }
}

impl Turn<'_> {
    fn run(&mut self) -> PlayerAction {
        self.player_resources = self
            .gs
            .get_player(self.player)
            .map(|p| p.resources)
            .unwrap_or(0);
        self.enemy_resources = self
            .gs
            .get_player(self.enemy_player)
            .map(|p| p.resources)
            .unwrap_or(0);
        self.pa = PlayerAction::new();

        self.init();

        self.attack_nearby_all();

        self.build_bracks();
        self.build_base();
        self.barracks_action();
        self.bases_action();

        self.worker_action();

        let workers = self.workers.clone();
        if self.should_workers_attack() {
            self.go_combat(&workers, 35);
        } else {
            self.free_blocks(&workers);
        }

        let heavies = self.heavies.clone();
        self.go_combat(&heavies, 30);
        let archers = self.archers.clone();
        self.go_combat(&archers, 15);
        let lights = self.lights.clone();
        self.go_combat(&lights, 5);

        let mut pa = std::mem::take(&mut self.pa);
        pa.fill_with_nones(self.gs, self.player, 1);
        pa
    }

    // ------------------------------------------------------------------
    // Unit type helpers
    // ------------------------------------------------------------------

    fn type_of(&self, unit: &Unit) -> &crate::units::UnitType {
        &self.utt.unit_types[unit.type_id]
    }

    fn cost(&self, type_id: UnitTypeId) -> i32 {
        self.utt
            .unit_types
            .get(type_id)
            .map(|t| t.cost)
            .unwrap_or(0)
    }

    fn max_hit_points(&self, unit: &Unit) -> i32 {
        self.type_of(unit).hp
    }

    fn max_damage(&self, unit: &Unit) -> i32 {
        self.type_of(unit).max_damage
    }

    fn attack_range(&self, unit: &Unit) -> i32 {
        self.type_of(unit).attack_range
    }

    fn attack_time(&self, unit: &Unit) -> i32 {
        self.type_of(unit).attack_time
    }

    fn produce_time(&self, type_id: UnitTypeId) -> i32 {
        self.utt
            .unit_types
            .get(type_id)
            .map(|t| t.produce_time)
            .unwrap_or(0)
    }

    fn move_time(&self, type_id: UnitTypeId) -> i32 {
        self.utt
            .unit_types
            .get(type_id)
            .map(|t| t.move_time)
            .unwrap_or(0)
    }

    // ------------------------------------------------------------------
    // Geometry and unit predicates
    // ------------------------------------------------------------------

    fn to_pos(&self, unit: &Unit) -> Pos {
        Pos::new(unit.x, unit.y)
    }

    fn to_positions(&self, units: &[Unit]) -> Vec<Pos> {
        units.iter().map(|u| self.to_pos(u)).collect()
    }

    fn out_of_bound(&self, p: Pos) -> bool {
        let pgs = self.gs.pgs();
        p.x < 0 || p.y < 0 || p.x >= pgs.width() || p.y >= pgs.height()
    }

    fn future_pos_xy(&self, x: i32, y: i32, direction: i32) -> Pos {
        let pgs = self.gs.pgs();
        let mut nx = x;
        let mut ny = y;
        match direction {
            DIRECTION_DOWN => ny = (ny + 1).min(pgs.height() - 1),
            DIRECTION_UP => ny = (ny - 1).max(0),
            DIRECTION_RIGHT => nx = (nx + 1).min(pgs.width() - 1),
            DIRECTION_LEFT => nx = (nx - 1).max(0),
            _ => {}
        }
        Pos::new(nx, ny)
    }

    fn future_pos_unit(&self, unit: &Unit) -> Pos {
        if let Some(assignment) = self.gs.get_action_assignment(unit) {
            if assignment.action.action_type == TYPE_MOVE {
                return self.future_pos_xy(unit.x, unit.y, assignment.action.parameter);
            }
        }
        self.to_pos(unit)
    }

    fn is_enemy_unit(&self, unit: &Unit) -> bool {
        unit.player >= 0 && unit.player != self.player
    }

    fn distance(&self, a: Pos, b: Pos) -> i32 {
        (a.x - b.x).abs() + (a.y - b.y).abs()
    }

    fn square_dist(&self, a: Pos, b: Pos) -> f64 {
        let dx = a.x - b.x;
        let dy = a.y - b.y;
        (((dx * dx) + (dy * dy)) as f64).sqrt()
    }

    fn to_dir(&self, src: Pos, dst: Pos) -> i32 {
        let dx = dst.x - src.x;
        let dy = dst.y - src.y;
        let dir_x = if dx > 0 {
            DIRECTION_RIGHT
        } else {
            DIRECTION_LEFT
        };
        let dir_y = if dy > 0 { DIRECTION_DOWN } else { DIRECTION_UP };
        if dx.abs() > dy.abs() {
            dir_x
        } else {
            dir_y
        }
    }

    fn all_pos_dist(&self, src: Pos, dist: i32) -> Vec<Pos> {
        let mut positions = Vec::new();
        for x in -dist..=dist {
            let y = dist - x.abs();
            positions.push(Pos::new(src.x + x, src.y + y));
            if y != 0 {
                positions.push(Pos::new(src.x + x, src.y - y));
            }
        }
        positions
    }

    fn all_pos_range(&self, src: Pos, range: i32) -> Vec<Pos> {
        let mut positions = Vec::new();
        for r in 0..=range {
            positions.extend(self.all_pos_dist(src, r));
        }
        positions
    }

    fn closest(&self, src: Pos, units: &[Unit]) -> Option<Unit> {
        let mut best: Option<Unit> = None;
        let mut best_distance = i32::MAX;
        for unit in units {
            let distance = self.distance(src, self.to_pos(unit));
            if distance < best_distance {
                best_distance = distance;
                best = Some(unit.clone());
            }
        }
        best
    }

    fn min_distance(&self, p: Pos, poses: &[Pos]) -> i32 {
        let mut min_distance = i32::MAX;
        for pose in poses {
            let distance = self.distance(p, *pose);
            min_distance = if min_distance < distance {
                min_distance
            } else {
                distance
            };
        }
        min_distance
    }

    fn busy(&self, unit: &Unit) -> bool {
        if self
            .pa
            .actions
            .iter()
            .any(|(assigned, _)| assigned.slot == unit.slot)
        {
            return true;
        }
        self.gs.get_action_assignment(unit).is_some()
    }

    /// `GameState::is_unit_action_allowed` against the cached base usage.
    fn allowed(&self, unit: &Unit, action: &UnitAction) -> bool {
        is_action_allowed_with(self.gs, unit, action, &self.base_usage)
    }

    fn dying(&self, unit: &Unit) -> bool {
        unit.hitpoints <= *self.new_dmgs.get(&unit.slot).unwrap_or(&0)
    }

    fn will_escape_attack(&self, attacker: &Unit, runner: &Unit) -> bool {
        let Some(assignment) = self.gs.get_action_assignment(runner) else {
            return false;
        };
        if assignment.action.action_type != TYPE_MOVE {
            return false;
        }
        let eta = assignment
            .action
            .eta(runner, self.utt)
            .wrapping_sub(self.gs.get_time() - assignment.time);
        eta <= self.attack_time(attacker)
    }

    fn soon_in_attack_range(&self, attacker: &Unit, runner: &Unit) -> bool {
        self.square_dist(self.to_pos(attacker), self.future_pos_unit(runner))
            <= self.attack_range(attacker) as f64
    }

    fn in_attack_range(&self, attacker: &Unit, runner: &Unit) -> bool {
        self.square_dist(self.to_pos(attacker), self.to_pos(runner))
            <= self.attack_range(attacker) as f64
    }

    fn pos_free(&self, x: i32, y: i32, direction: i32) -> bool {
        let pos = self.future_pos_xy(x, y, direction);
        let raster = pos.x + pos.y * self.gs.pgs().width();
        if self.locations_taken.contains(&raster) {
            return false;
        }
        // Unit occupancy is constant during a decision; `occupied` is built
        // once in `init` instead of rescanning the unit list per query.
        let index = raster as usize;
        if index < self.occupied.len() && self.occupied[index] {
            return false;
        }
        if self.gs.pgs().get_terrain(pos.x, pos.y) == TERRAIN_WALL {
            return false;
        }
        true
    }

    fn lock_pos(&mut self, x: i32, y: i32, direction: i32) {
        let pos = self.future_pos_xy(x, y, direction);
        let raster = pos.x + pos.y * self.gs.pgs().width();
        self.locations_taken.push(raster);
    }

    // ------------------------------------------------------------------
    // Resource usage and pathfinding
    // ------------------------------------------------------------------

    /// Rebuild `scratch_usage` = Java's `fullResourceUse()`.
    ///
    /// Java constructs a throw-away `Unit` for every locked position on every
    /// call, advancing the JVM-global unit-ID counter; the `next_unit_id()`
    /// call per locked position keeps the Rust counter in sync. The base
    /// resource usage is cached because the state cannot change during a turn.
    fn refresh_resource_usage(&mut self) {
        let ru = &mut self.scratch_usage;
        ru.positions_used.clear();
        ru.positions_used
            .extend_from_slice(&self.base_usage.positions_used);
        ru.positions_used
            .extend_from_slice(&self.pa.r.positions_used);
        ru.resources_used = self.base_usage.resources_used;
        for i in 0..2 {
            ru.resources_used[i] += self.pa.r.resources_used[i];
        }
        for &position in &self.locations_taken {
            // Java creates `new Unit(0, Worker, x, y)` here. That constructor
            // advances `Unit.next_ID`; keep the global counter in sync.
            let _ = rng::next_unit_id();
            // `UnitAction(TYPE_MOVE, NoDirection).resourceUsage` reports the
            // unit's own raster position regardless of the direction.
            if position >= 0 {
                ru.positions_used.push(position as usize);
            }
        }
    }

    /// `mayari`'s custom flood fill.
    ///
    /// Same expansion order and scoring as the original, but the blocked-cell
    /// grid is built once per call and the proximity/frontier buffers are
    /// reused. The original scanned the unit list for every visited cell and
    /// heap-allocated a neighbour vector per expansion.
    fn find_path(&mut self, unit: &Unit, dst: Pos, max_dist: i32) -> Option<UnitAction> {
        let (width, height) = {
            let pgs = self.gs.pgs();
            (pgs.width(), pgs.height())
        };
        if dst.x < 0 || dst.y < 0 || dst.x >= width || dst.y >= height {
            return None;
        }
        let cell_count = (width * height) as usize;
        let index = |p: Pos| (p.x + p.y * width) as usize;

        // Java's `isBlocked` rejects out-of-bounds cells, non-`TERRAIN_NONE`
        // terrain, locked positions and every occupied cell. The unit-type
        // tests that follow its `posFree` check are unreachable, because
        // `posFree` already rejects occupied cells, so they are omitted here.
        self.blocked.clear();
        self.blocked.resize(cell_count, false);
        {
            let terrain = self.gs.pgs().terrain();
            for index in 0..cell_count {
                self.blocked[index] = terrain[index] != TERRAIN_NONE || self.occupied[index];
            }
        }
        for &position in &self.locations_taken {
            if position >= 0 && (position as usize) < cell_count {
                self.blocked[position as usize] = true;
            }
        }

        self.proximity.clear();
        self.proximity.resize(cell_count, i32::MAX);
        self.proximity[index(dst)] = 0;

        // Java `allPosDist(p, 1)`: left, down, up, right.
        let neighbours = |p: Pos| {
            [
                Pos::new(p.x - 1, p.y),
                Pos::new(p.x, p.y + 1),
                Pos::new(p.x, p.y - 1),
                Pos::new(p.x + 1, p.y),
            ]
        };

        self.frontier.clear();
        self.frontier.extend(neighbours(dst));
        let mut dist = 1i32;
        while !self.frontier.is_empty() && dist <= max_dist {
            self.next_frontier.clear();
            for i in 0..self.frontier.len() {
                let p = self.frontier[i];
                if p.x < 0 || p.y < 0 || p.x >= width || p.y >= height {
                    continue;
                }
                let pi = index(p);
                if self.blocked[pi] || self.proximity[pi] != i32::MAX {
                    continue;
                }
                self.proximity[pi] = dist;
                for n in neighbours(p) {
                    if n.x < 0 || n.y < 0 || n.x >= width || n.y >= height {
                        continue;
                    }
                    let ni = index(n);
                    if self.blocked[ni] || self.proximity[ni] != i32::MAX {
                        continue;
                    }
                    if self.next_frontier.iter().any(|q| q.x == n.x && q.y == n.y) {
                        continue;
                    }
                    self.next_frontier.push(n);
                }
            }
            if self.proximity[index(self.to_pos(unit))] != i32::MAX {
                break;
            }
            dist += 1;
            std::mem::swap(&mut self.frontier, &mut self.next_frontier);
        }

        let unit_pos = self.to_pos(unit);
        let mut best_fit = i32::MIN;
        let mut best_pos: Option<Pos> = None;
        for p in neighbours(unit_pos) {
            if self.out_of_bound(p) || self.gs.pgs().get_terrain(p.x, p.y) == TERRAIN_WALL {
                continue;
            }
            if self.proximity[index(p)] == i32::MAX {
                continue;
            }
            if self.occupied[index(p)] {
                continue;
            }
            let fit = -1000 * self.proximity[index(p)] - (self.square_dist(p, dst) as i32);
            if fit > best_fit {
                best_fit = fit;
                best_pos = Some(p);
            }
        }

        let best_pos = best_pos?;
        let direction = self.to_dir(unit_pos, best_pos);
        Some(UnitAction::with_parameter(TYPE_MOVE, direction))
    }

    fn find_path_adjacent(&mut self, src: &Unit, dst: i32) -> Option<UnitAction> {
        let width = self.gs.pgs().width();
        let x = dst % width;
        let y = dst / width;
        let dst_pos = Pos::new(x, y);

        self.refresh_resource_usage();
        let astar_move = self.astar.find_path_to_adjacent_position(
            src,
            dst as usize,
            self.gs,
            Some(&self.scratch_usage),
        );
        let astar_move = astar_move?;
        if self.time_remaining(false) <= 35 {
            return Some(astar_move);
        }

        let radius = if self.gs.pgs().units.len() > 32 {
            42
        } else {
            64
        };
        if let Some(action) = self.find_path(src, dst_pos, radius) {
            return Some(action);
        }
        Some(astar_move)
    }

    fn is_separated(&mut self, base: &Unit) -> bool {
        let width = self.gs.pgs().width();
        let count = self.enemies.len();
        for index in 0..count {
            let raster = {
                let unit = &self.enemies[index];
                unit.x + unit.y * width
            };
            self.refresh_resource_usage();
            if self
                .astar
                .find_path_to_adjacent_position(
                    base,
                    raster as usize,
                    self.gs,
                    Some(&self.scratch_usage),
                )
                .is_some()
            {
                return false;
            }
        }
        true
    }

    // ------------------------------------------------------------------
    // Actions
    // ------------------------------------------------------------------

    fn move_towards(&mut self, unit: &Unit, dst: Pos) -> bool {
        let position = dst.x + dst.y * self.gs.pgs().width();
        let Some(move_action) = self.find_path_adjacent(unit, position) else {
            return false;
        };
        if !self.allowed(unit, &move_action) {
            return false;
        }
        let future_position = self.future_pos_xy(unit.x, unit.y, move_action.parameter);
        let future_raster = future_position.x + future_position.y * self.gs.pgs().width();
        if self.locations_taken.contains(&future_raster) {
            return false;
        }
        self.pa.add_unit_action(unit.clone(), move_action);
        self.locations_taken.push(future_raster);
        true
    }

    fn shuffled_dirs(&self) -> Vec<i32> {
        // Java: `new ArrayList<>(_dirs)` + `Collections.shuffle`, with an
        // unseeded Random. A fixed-seed Fisher-Yates keeps this deterministic.
        let mut dirs = self.dirs.clone();
        let mut random = JavaRandom::new(0);
        for i in (1..dirs.len()).rev() {
            let j = random.next_int((i + 1) as i32) as usize;
            dirs.swap(i, j);
        }
        dirs
    }

    fn try_move_away(&mut self, a: &Unit, b: &Unit) -> bool {
        let start_dist = self.distance(self.to_pos(a), self.to_pos(b));
        for direction in self.shuffled_dirs() {
            let new_pos = self.future_pos_xy(a.x, a.y, direction);
            if self.distance(new_pos, self.to_pos(b)) <= start_dist {
                continue;
            }
            if !self.pos_free(new_pos.x, new_pos.y, NO_DIRECTION) {
                continue;
            }
            let action = UnitAction::with_parameter(TYPE_MOVE, direction);
            // Java quirk: validates the move for `b`, not `a`. The fixed
            // variant validates the unit that actually moves.
            let valid = if self.fixed {
                self.allowed(a, &action)
            } else {
                self.allowed(b, &action)
            };
            if valid {
                self.pa.add_unit_action(a.clone(), action);
                self.lock_pos(new_pos.x, new_pos.y, NO_DIRECTION);
                return true;
            }
        }
        false
    }

    fn move_in_direction(&mut self, a: &Unit, b: &Unit) -> bool {
        let start_dist = self.distance(self.to_pos(a), self.to_pos(b));
        for direction in self.shuffled_dirs() {
            let new_pos = self.future_pos_xy(a.x, a.y, direction);
            if self.distance(new_pos, self.to_pos(b)) >= start_dist {
                continue;
            }
            if !self.pos_free(new_pos.x, new_pos.y, NO_DIRECTION) {
                continue;
            }
            let action = UnitAction::with_parameter(TYPE_MOVE, direction);
            if self.allowed(a, &action) {
                self.pa.add_unit_action(a.clone(), action);
                self.lock_pos(new_pos.x, new_pos.y, NO_DIRECTION);
                return true;
            }
        }
        false
    }

    fn produce(&mut self, unit: &Unit, direction: i32, type_id: UnitTypeId) -> bool {
        if self.busy(unit) {
            return false;
        }
        let cost = self.cost(type_id);
        if self.player_resources - self.resources_used < cost {
            return false;
        }
        if !self.pos_free(unit.x, unit.y, direction) {
            return false;
        }
        let action = UnitAction::with_unit_type(TYPE_PRODUCE, direction, type_id);
        if !self.allowed(unit, &action) {
            return false;
        }
        self.pa.add_unit_action(unit.clone(), action);
        self.lock_pos(unit.x, unit.y, direction);
        if type_id == self.barracks_type {
            self.future_barracks
                .push(self.future_pos_xy(unit.x, unit.y, direction));
        } else if type_id == self.heavy_type {
            self.future_heavies += 1;
        }
        self.resources_used += cost;
        true
    }

    fn produce_wherever(&mut self, unit: &Unit, type_id: UnitTypeId) -> bool {
        for direction in self.dirs.clone() {
            if self.produce(unit, direction, type_id) {
                return true;
            }
        }
        false
    }

    fn harvest(&mut self, worker: &Unit, resource: &Unit) -> bool {
        if self.busy(worker) {
            return false;
        }
        if self.distance(self.to_pos(worker), self.to_pos(resource)) != 1 {
            return false;
        }
        let direction = self.to_dir(self.to_pos(worker), self.to_pos(resource));
        let action = UnitAction::with_parameter(TYPE_HARVEST, direction);
        if !self.allowed(worker, &action) {
            return false;
        }
        self.pa.add_unit_action(worker.clone(), action);
        true
    }

    fn return_harvest(&mut self, worker: &Unit, base: &Unit) -> bool {
        if self.busy(worker) {
            return false;
        }
        if self.distance(self.to_pos(worker), self.to_pos(base)) != 1 {
            return false;
        }
        let direction = self.to_dir(self.to_pos(worker), self.to_pos(base));
        let action = UnitAction::with_parameter(TYPE_RETURN, direction);
        if !self.allowed(worker, &action) {
            return false;
        }
        self.pa.add_unit_action(worker.clone(), action);
        true
    }

    fn attack_now(&mut self, attacker: &Unit, enemy: &Unit) -> bool {
        let action = UnitAction::attack_location(enemy.x, enemy.y);
        if !self.allowed(attacker, &action) {
            return false;
        }
        self.pa.add_unit_action(attacker.clone(), action);
        // Java adds max *hit points*, not max damage, for newly planned
        // attacks. The fixed variant uses the same max-damage estimate as
        // `init` does for attacks already in flight.
        let damage = if self.fixed {
            self.max_damage(attacker)
        } else {
            self.max_hit_points(attacker)
        };
        *self.new_dmgs.entry(enemy.slot).or_insert(0) += damage;
        true
    }

    fn do_nothing(&mut self, unit: &Unit) -> bool {
        self.pa.add_unit_action(unit.clone(), UnitAction::none(1));
        true
    }

    // ------------------------------------------------------------------
    // Initialisation
    // ------------------------------------------------------------------

    fn init(&mut self) {
        // The game state cannot change while the controller decides, so the
        // resource usage of already-issued actions is computed once here.
        self.base_usage = self.gs.get_resource_usage();
        let units = self.gs.pgs().units.clone();
        for unit in &units {
            let type_id = unit.type_id;
            if self.type_of(unit).is_resource {
                self.resources.push(unit.clone());
            } else if type_id == self.base_type && self.is_enemy_unit(unit) {
                self.enemy_bases.push(unit.clone());
            } else if type_id == self.base_type {
                self.bases.push(unit.clone());
            } else if type_id == self.barracks_type && self.is_enemy_unit(unit) {
                self.enemy_barracks.push(unit.clone());
            } else if type_id == self.barracks_type {
                self.barracks.push(unit.clone());
            } else if type_id == self.worker_type && self.is_enemy_unit(unit) {
                self.enemy_workers.push(unit.clone());
            } else if type_id == self.worker_type {
                self.workers.push(unit.clone());
            } else if type_id == self.ranged_type && self.is_enemy_unit(unit) {
                self.enemy_archers.push(unit.clone());
            } else if type_id == self.ranged_type {
                self.archers.push(unit.clone());
            } else if type_id == self.heavy_type && self.is_enemy_unit(unit) {
                self.enemy_heavies.push(unit.clone());
            } else if type_id == self.heavy_type {
                self.heavies.push(unit.clone());
            } else if self.light_type == Some(type_id) && self.is_enemy_unit(unit) {
                self.enemy_lights.push(unit.clone());
            } else if self.light_type == Some(type_id) {
                self.lights.push(unit.clone());
            }
        }

        for unit in &units {
            if self.type_of(unit).is_resource {
                continue;
            }
            self.all.push(unit.clone());
            let enemy = self.is_enemy_unit(unit);
            if enemy {
                self.enemies.push(unit.clone());
            } else {
                self.ally_units.push(unit.clone());
            }
            if enemy && self.type_of(unit).can_attack {
                self.enemies_combat.push(unit.clone());
            } else if self.type_of(unit).can_attack {
                self.ally_combat.push(unit.clone());
            }
        }

        for index in 0..self.all.len() {
            let unit = self.all[index].clone();
            let Some(assignment) = self.gs.get_action_assignment(&unit) else {
                continue;
            };
            if assignment.action.action_type != TYPE_PRODUCE {
                continue;
            }
            let direction = assignment.action.parameter;
            self.lock_pos(unit.x, unit.y, direction);
            let produced = assignment.action.unit_type;
            let enemy = self.is_enemy_unit(&unit);
            if !enemy {
                if let Some(type_id) = produced {
                    self.resources_used += self.cost(type_id);
                }
            }
            if !enemy && produced == Some(self.barracks_type) {
                self.future_barracks
                    .push(self.future_pos_xy(unit.x, unit.y, direction));
            }
            if !enemy && produced == Some(self.heavy_type) {
                self.future_heavies += 1;
            }
            if enemy && produced == Some(self.heavy_type) {
                self.enemy_future_heavy += 1;
            }
        }

        for index in 0..self.all.len() {
            let unit = self.all[index].clone();
            let Some(assignment) = self.gs.get_action_assignment(&unit) else {
                continue;
            };
            if assignment.action.action_type != TYPE_ATTACK_LOCATION {
                continue;
            }
            let Some(target) = self
                .gs
                .pgs()
                .get_unit_at(assignment.action.x, assignment.action.y)
            else {
                continue;
            };
            let damage = self.max_damage(&unit);
            *self.new_dmgs.entry(target.slot).or_insert(0) += damage;
        }

        if self.bases.is_empty() {
            self.mem_harvesters.clear();
        }
        self.mem_harvesters
            .retain(|id| self.gs.pgs().get_unit(*id).is_some());

        self.enemy_positions.clear();
        self.enemy_positions
            .extend(self.enemies.iter().map(|u| Pos::new(u.x, u.y)));
        self.enemy_base_positions.clear();
        self.enemy_base_positions
            .extend(self.enemy_bases.iter().map(|u| Pos::new(u.x, u.y)));
        self.resource_positions.clear();
        self.resource_positions
            .extend(self.resources.iter().map(|u| Pos::new(u.x, u.y)));

        // Unit occupancy is constant during the decision.
        let (width, height) = {
            let pgs = self.gs.pgs();
            (pgs.width(), pgs.height())
        };
        self.occupied.clear();
        self.occupied.resize((width * height) as usize, false);
        for unit in &self.gs.pgs().units {
            self.occupied[(unit.x + unit.y * width) as usize] = true;
        }

        self.init_time_limit();
    }

    fn init_time_limit(&mut self) {
        self.start_cycle_milli = None;
        self.latest_ts_milli = None;
        if self.gs.pgs().width() < 24 || self.gs.pgs().units.len() < 24 {
            return;
        }
        let now = Instant::now();
        self.start_cycle_milli = Some(now);
        self.latest_ts_milli = Some(now);
    }

    fn time_remaining(&mut self, update_timestamp: bool) -> i64 {
        let per_cycle_time = 100;
        let Some(start) = self.start_cycle_milli else {
            return per_cycle_time;
        };
        if update_timestamp {
            self.latest_ts_milli = Some(Instant::now());
        }
        let latest = self.latest_ts_milli.unwrap_or(start);
        let elapsed = latest.saturating_duration_since(start).as_millis() as i64;
        per_cycle_time - elapsed
    }

    // ------------------------------------------------------------------
    // Combat
    // ------------------------------------------------------------------

    fn over_powering(&self) -> bool {
        let mut power = 0;
        for unit in &self.ally_combat {
            power += self.max_damage(unit);
        }
        let mut enemy_power = 0;
        for unit in &self.enemies_combat {
            enemy_power += self.max_damage(unit);
        }
        if self.fixed {
            // Intended threshold: `power > 1.2 * enemyPower`.
            (power as f64) - 1.2 * (enemy_power as f64) > 0.0
        } else {
            // Java: `(power - (int) 1.2*ePower) > 0`, i.e. the cast applies to
            // 1.2, reducing the threshold to `power > enemyPower`.
            let factor = 1.2_f64 as i32;
            power - factor * enemy_power > 0
        }
    }

    fn combat_score(&self, unit: &Unit, enemy: &Unit) -> i32 {
        let mut score = -self.distance(self.to_pos(unit), self.to_pos(enemy));

        if unit.type_id == self.ranged_type
            && enemy.type_id == self.ranged_type
            && self.gs.pgs().width() > 9
        {
            score += 2;
        }

        if self.gs.pgs().width() >= 16
            && (unit.type_id == self.heavy_type || unit.type_id == self.ranged_type)
            && enemy.type_id == self.barracks_type
        {
            score += self.gs.pgs().width();
        }

        score
    }

    fn go_combat(&mut self, units: &[Unit], time_to_save: i64) {
        for unit in units {
            if self.busy(unit) || !self.type_of(unit).can_attack {
                continue;
            }

            self.scores.clear();
            for index in 0..self.enemies.len() {
                let score = self.combat_score(unit, &self.enemies[index]);
                self.scores.push(score);
            }
            // Java sorts the indices by descending score with a stable sort,
            // so the k-th candidate tried is the k-th maximum with ties in list
            // order. Selecting the maximum repeatedly is equivalent and avoids
            // the sort plus index list on the common first-candidate hit.
            self.used.clear();
            self.used.resize(self.enemies.len(), false);
            let mut remaining = self.enemies.len();

            let mut counter = 0usize;
            let cut_off = if self.enemies_combat.len() > 24 {
                12
            } else {
                24
            };
            let time_remaining = self.time_remaining(true);

            while remaining > 0 && counter < cut_off && time_remaining > time_to_save {
                let mut best_index = usize::MAX;
                let mut best_score = i32::MIN;
                for index in 0..self.enemies.len() {
                    if self.used[index] {
                        continue;
                    }
                    let score = self.scores[index];
                    if best_index == usize::MAX || score > best_score {
                        best_score = score;
                        best_index = index;
                    }
                }
                self.used[best_index] = true;
                remaining -= 1;
                let enemy = self.enemies[best_index].clone();
                let target = self.future_pos_unit(&enemy);
                if self.move_towards(unit, target) {
                    break;
                }
                counter += 1;
            }
            if counter < self.enemies.len() {
                continue;
            }
            if unit.type_id != self.ranged_type {
                continue;
            }
            let Some(enemy) = self.enemies.first().cloned() else {
                continue;
            };
            if self.over_powering() {
                // Java passes the same unit as both arguments here.
                self.try_move_away(unit, unit);
            }
            self.move_in_direction(unit, &enemy);
        }
    }

    fn should_workers_attack(&self) -> bool {
        if self.gs.pgs().width() <= 12 {
            return true;
        }
        self.enemy_heavies_weak()
            && self.enemy_archers.is_empty()
            && self.heavies.is_empty()
            && self.future_heavies == 0
            && self.archers.is_empty()
    }

    fn combat_nearby_score(&self, attacker: &Unit, defender: &Unit) -> i32 {
        if self.dying(defender) {
            return i32::MIN;
        }
        if self.square_dist(self.to_pos(attacker), self.to_pos(defender))
            > (self.attack_range_by_type(self.ranged_type) + 3) as f64
        {
            return i32::MIN;
        }

        let in_range = self.in_attack_range(attacker, defender);
        let attack_success = in_range && !self.will_escape_attack(attacker, defender);
        let attack_success = if attack_success { 1 } else { 0 };
        let threatened = if self.in_attack_range(defender, attacker) {
            1
        } else {
            0
        };
        let will_kill = if self.max_damage(attacker) > defender.hitpoints {
            1
        } else {
            0
        };
        let enemy_power = self.max_damage(defender);
        let archer_to_worker =
            if attacker.type_id == self.ranged_type && defender.type_id == self.worker_type {
                1
            } else {
                0
            };

        1000 * attack_success + 100 * will_kill + (archer_to_worker + enemy_power) * 10 + threatened
    }

    fn attack_range_by_type(&self, type_id: UnitTypeId) -> i32 {
        self.utt
            .unit_types
            .get(type_id)
            .map(|t| t.attack_range)
            .unwrap_or(0)
    }

    fn attack_nearby_pair(&mut self, unit: &Unit, enemy: &Unit) -> bool {
        let in_range = self.in_attack_range(unit, enemy);
        let attack_success = in_range && !self.will_escape_attack(unit, enemy);
        if attack_success {
            return self.attack_now(unit, enemy);
        }
        if self.soon_in_attack_range(unit, enemy) {
            self.do_nothing(unit);
            return true;
        }
        let threatened = self.in_attack_range(enemy, unit);
        if threatened {
            return self.move_towards(unit, self.to_pos(enemy));
        }
        false
    }

    fn attack_nearby_unit(&mut self, unit: &Unit) {
        let cut_off = if self.enemies_combat.len() > 24 {
            12
        } else {
            24
        };
        // Java repeatedly removes the maximum-scoring candidate (first on
        // ties) from a copy of the enemy list. Selecting the maximum among the
        // not-yet-tried entries in list order is equivalent and clone-free.
        self.used.clear();
        self.used.resize(self.enemies.len(), false);
        let mut remaining = self.enemies.len();

        let mut counter = 0usize;
        while remaining > 0 && counter < cut_off {
            let mut best_index = usize::MAX;
            let mut best_score = i32::MIN;
            for (index, candidate) in self.enemies.iter().enumerate() {
                if self.used[index] {
                    continue;
                }
                let score = self.combat_nearby_score(unit, candidate);
                if best_index == usize::MAX || score > best_score {
                    best_score = score;
                    best_index = index;
                }
            }
            if best_index == usize::MAX {
                best_index = match self.used.iter().position(|used| !*used) {
                    Some(index) => index,
                    None => break,
                };
            }
            self.used[best_index] = true;
            remaining -= 1;
            let candidate = self.enemies[best_index].clone();
            if self.attack_nearby_pair(unit, &candidate) {
                break;
            }
            counter += 1;
        }
    }

    fn attack_nearby_all(&mut self) {
        for index in 0..self.ally_units.len() {
            let unit = self.ally_units[index].clone();
            if self.busy(&unit) || !self.type_of(&unit).can_attack {
                continue;
            }
            self.attack_nearby_unit(&unit);
        }
    }

    fn free_blocks(&mut self, units: &[Unit]) {
        for unit in units {
            if self.busy(unit) {
                continue;
            }
            let poses = self.all_pos_dist(self.to_pos(unit), 1);
            let somebody_near = poses
                .iter()
                .any(|p| self.gs.pgs().get_unit_at(p.x, p.y).is_some());
            if somebody_near {
                self.try_move_away(unit, unit);
            }
        }
    }

    // ------------------------------------------------------------------
    // Economy
    // ------------------------------------------------------------------

    fn harvest_score(&self, worker: &Unit, bases_remaining: &[Unit]) -> i32 {
        if self.busy(worker) || worker.resources > 0 {
            return i32::MAX;
        }
        let Some(closest_resource) = self.closest(self.to_pos(worker), &self.resources) else {
            return i32::MAX;
        };
        let Some(closest_base) = self.closest(self.to_pos(worker), bases_remaining) else {
            return i32::MAX;
        };
        self.distance(self.to_pos(worker), self.to_pos(&closest_base))
            + self.distance(self.to_pos(worker), self.to_pos(&closest_resource))
    }

    fn go_harvesting(&mut self, worker: &Unit) -> bool {
        let Some(closest_resource) = self.closest(self.to_pos(worker), &self.resources) else {
            return false;
        };
        let distance = self.distance(self.to_pos(worker), self.to_pos(&closest_resource));
        if distance == 1 {
            self.harvest(worker, &closest_resource);
            return true;
        }
        if !self.move_towards(worker, self.to_pos(&closest_resource)) {
            self.try_move_away(worker, worker);
        }
        true
    }

    fn harvester_per_base(&self) -> i32 {
        let total_workers = self.workers.len() + self.enemy_workers.len();
        let total_combat = self.ally_combat.len() + self.enemies_combat.len();
        let total_resource = self.resources.len();
        let base_total = self.enemy_bases.len() + self.bases.len();
        let barracks = self.barracks.len() + self.enemy_barracks.len();
        let area = self.gs.pgs().width() * self.gs.pgs().height();

        let total_occurrences =
            total_workers + total_combat + base_total + barracks + total_resource;
        let dense_threshold = (area as f64 / 2.9) as i32;
        if self.gs.pgs().width() <= 12 && total_occurrences as i32 > dense_threshold {
            return 1;
        }
        2
    }

    fn worker_action(&mut self) {
        let mut ws = self.workers.clone();
        let mut bs = self.bases.clone();
        let mut base_har_count: HashMap<u64, i32> = HashMap::new();
        let per_base = self.harvester_per_base();

        let memorized = self.mem_harvesters.clone();
        for harvester_id in memorized {
            let Some(harvester) = self.gs.pgs().get_unit(harvester_id).cloned() else {
                continue;
            };
            let base = self.closest(self.to_pos(&harvester), &bs);
            if !self.busy(&harvester) && harvester.resources == 0 {
                self.go_harvesting(&harvester);
            }
            ws.retain(|worker| worker.slot != harvester.slot);
            if let Some(base) = base {
                *base_har_count.entry(base.slot).or_insert(0) += 1;
            }
        }

        let full_bases: Vec<u64> = base_har_count
            .iter()
            .filter(|(_, count)| **count >= per_base)
            .map(|(slot, _)| *slot)
            .collect();
        bs.retain(|base| !full_bases.contains(&base.slot));

        while !bs.is_empty() && !ws.is_empty() {
            let mut best_index = 0usize;
            let mut best_score = i32::MAX;
            for (index, worker) in ws.iter().enumerate() {
                let score = self.harvest_score(worker, &bs);
                if score < best_score {
                    best_score = score;
                    best_index = index;
                }
            }
            if best_score == i32::MAX {
                break;
            }
            let worker = ws[best_index].clone();
            let base = self.closest(self.to_pos(&worker), &bs);
            self.go_harvesting(&worker);
            self.mem_harvesters.push(worker.id);
            ws.remove(best_index);
            if let Some(base) = base {
                // Java only inserts when the base is absent; it does not
                // increment a count that is already present.
                let count = base_har_count.entry(base.slot).or_insert(0);
                if *count == 0 {
                    *count = 1;
                }
                if *count >= per_base {
                    bs.retain(|candidate| candidate.slot != base.slot);
                }
            }
        }

        let workers = self.workers.clone();
        for worker in &workers {
            if self.busy(worker) {
                continue;
            }
            if worker.resources <= 0 {
                continue;
            }
            let Some(base) = self.closest(self.to_pos(worker), &self.bases) else {
                return;
            };
            if self.distance(self.to_pos(worker), self.to_pos(&base)) <= 1 {
                self.return_harvest(worker, &base);
            } else {
                self.move_towards(worker, self.to_pos(&base));
            }
        }
    }

    fn best_build_worker_dir(&self, base: &Unit) -> i32 {
        let mut best_score = -i32::MAX;
        let mut best_direction = 0;
        for direction in self.dirs.clone() {
            let neighbour = self.future_pos_xy(base.x, base.y, direction);
            if self.out_of_bound(neighbour)
                || self.gs.pgs().get_terrain(neighbour.x, neighbour.y) == TERRAIN_WALL
            {
                continue;
            }
            if self
                .gs
                .pgs()
                .get_unit_at(neighbour.x, neighbour.y)
                .is_some()
            {
                continue;
            }
            if self.fixed {
                // The candidate cell was already checked above; only its
                // reservation state remains.
                if !self.pos_free(neighbour.x, neighbour.y, NO_DIRECTION) {
                    continue;
                }
            } else {
                // Java quirk: applies `direction` a second time.
                if !self.pos_free(neighbour.x, neighbour.y, direction) {
                    continue;
                }
            }
            let Some(enemy) = self.closest(self.to_pos(base), &self.enemies) else {
                continue;
            };
            let resource = self.closest(self.to_pos(base), &self.resources);
            let score = match resource {
                Some(resource) if self.workers.len() < 2 * self.bases.len() => {
                    -self.distance(neighbour, self.to_pos(&resource))
                }
                _ => -self.distance(neighbour, self.to_pos(&enemy)),
            };
            if score > best_score {
                best_score = score;
                best_direction = direction;
            }
        }
        best_direction
    }

    fn worker_per_base(&mut self, base: &Unit) -> i32 {
        if self.gs.pgs().width() < 9 {
            return 15;
        }
        if self.gs.pgs().width() > 16 {
            return 2;
        }
        if self.is_separated(base) || self.gs.get_time() > 1000 {
            return 2;
        }
        let divisor = self.enemy_bases.len().max(1) as i32;
        let enemy_from_below = self.enemy_workers.len() as i32 / divisor;
        enemy_from_below.max(2)
    }

    fn bases_action(&mut self) {
        let mut producing_worker = 0i32;
        let producing_count = self
            .bases
            .iter()
            .filter(|base| self.gs.get_action_assignment(base).is_some())
            .count() as i64;

        let bases = self.bases.clone();
        for base in &bases {
            if self.busy(base) {
                continue;
            }
            let worker_per_base = self.worker_per_base(base);
            let only_option =
                self.resources.is_empty() && (self.player_resources - self.resources_used) == 1;
            if only_option {
                self.produce_wherever(base, self.worker_type);
                continue;
            }
            if self.gs.pgs().width() >= 9
                && (self.workers.len() as i64 + producing_worker as i64 + producing_count)
                    >= worker_per_base as i64 * self.bases.len() as i64
            {
                continue;
            }
            let direction = self.best_build_worker_dir(base);
            let mut success = self.produce(base, direction, self.worker_type);
            if !success {
                success = self.produce_wherever(base, self.worker_type);
            }
            producing_worker += if success { 1 } else { 0 };
        }
    }

    fn produce_combat(&mut self, barracks: &Unit, type_id: UnitTypeId) -> bool {
        let mut directions_left = self.dirs.clone();
        while !directions_left.is_empty() {
            let mut best_score = -i32::MAX;
            let mut best_direction = -i32::MAX;
            for &direction in &directions_left {
                let position = self.future_pos_xy(barracks.x, barracks.y, direction);
                let score = -self.min_distance(position, &self.enemy_positions);
                if score > best_score {
                    best_score = score;
                    best_direction = direction;
                }
            }
            if self.produce(barracks, best_direction, type_id) {
                return true;
            }
            if let Some(index) = directions_left
                .iter()
                .position(|direction| *direction == best_direction)
            {
                directions_left.remove(index);
            }
        }
        false
    }

    fn enemy_heavies_weak(&self) -> bool {
        if self.enemy_future_heavy > 0 {
            return false;
        }
        if self.enemy_heavies.len() > 1 {
            return false;
        }
        if self.enemy_heavies.len() == 1 && self.enemy_heavies[0].hitpoints > 3 {
            return false;
        }

        let mut total_enemy_resources = self.enemy_resources;
        for worker in &self.enemy_workers {
            let position = self.to_pos(worker);
            let base_distance = self.min_distance(position, &self.enemy_base_positions);
            let resource_distance = if worker.resources > 0 {
                0
            } else {
                self.min_distance(position, &self.resource_positions)
            };
            // Java int arithmetic; two Integer.MAX_VALUE values wrap to -2.
            if base_distance.wrapping_add(resource_distance) < self.gs.pgs().width() / 2 {
                total_enemy_resources += 1;
            }
        }
        total_enemy_resources < self.cost(self.heavy_type)
    }

    fn barracks_action(&mut self) {
        let barracks = self.barracks.clone();
        for barrack in &barracks {
            if self.busy(barrack) {
                continue;
            }

            if self.is_separated(barrack) && self.produce_combat(barrack, self.ranged_type) {
                continue;
            }

            if self.produce_combat(barrack, self.heavy_type) {
                continue;
            }

            if self.enemy_heavies_weak() && self.produce_combat(barrack, self.ranged_type) {
                continue;
            }

            if self.resources.is_empty()
                && self.player_resources - self.resources_used < self.cost(self.heavy_type)
            {
                self.produce_combat(barrack, self.ranged_type);
            }
        }
    }

    fn valid_for_future_build(&self, p: Pos) -> bool {
        if self.out_of_bound(p) || self.gs.pgs().get_terrain(p.x, p.y) == TERRAIN_WALL {
            return false;
        }
        let existing = self.gs.pgs().get_unit_at(p.x, p.y);
        if let Some(existing) = existing {
            if existing.type_id == self.base_type || existing.type_id == self.barracks_type {
                return false;
            }
        }
        true
    }

    fn build_base(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        if !self.bases.is_empty() {
            return;
        }
        if self.resources.is_empty() {
            return;
        }
        if self.player_resources - self.resources_used < self.cost(self.base_type) {
            return;
        }

        let resources = self.to_positions(&self.resources);
        let mut worker: Option<Unit> = None;
        let mut best_score = i32::MAX;
        for candidate in &self.workers {
            let score = if self.busy(candidate) {
                i32::MAX
            } else {
                self.min_distance(self.to_pos(candidate), &resources)
            };
            if score < best_score {
                best_score = score;
                worker = Some(candidate.clone());
            }
        }
        let Some(worker) = worker else {
            return;
        };
        if self.busy(&worker) {
            return;
        }

        for direction in self.dirs.clone() {
            let p = self.future_pos_xy(worker.x, worker.y, direction);
            if self.valid_for_future_build(p) && self.produce(&worker, direction, self.base_type) {
                return;
            }
        }
    }

    fn between(&self, a: Pos, b: Pos, c: Pos) -> bool {
        if a.x < b.x && c.x < b.x {
            return false;
        }
        if a.x > b.x && c.x > b.x {
            return false;
        }
        if a.y < b.y && c.y < b.y {
            return false;
        }
        if a.y > b.y && c.y > b.y {
            return false;
        }
        true
    }

    fn build_barrack_worker_score(&self, dst: Pos, worker: &Unit) -> i32 {
        if self.busy(worker) {
            return i32::MIN;
        }
        let barrack_time = self.produce_time(self.barracks_type) / self.move_time(self.worker_type);
        let heavy_time = self.produce_time(self.heavy_type) / self.move_time(self.worker_type);
        let danger_time = barrack_time + heavy_time;
        let enemy = self.closest(dst, &self.enemies);
        let enemy_distance = enemy
            .as_ref()
            .map(|enemy| self.distance(dst, self.to_pos(enemy)).max(1))
            .unwrap_or(i32::MAX);
        let mut danger_penalty = 0;
        if enemy_distance < danger_time {
            danger_penalty = (2 * danger_time) / enemy_distance;
            if let Some(enemy) = &enemy {
                if self.between(self.to_pos(worker), dst, self.to_pos(enemy)) {
                    danger_penalty -= 3;
                }
            }
        }
        let worker_distance = self.distance(self.to_pos(worker), dst) / 2;
        -danger_penalty - worker_distance
    }

    fn build_block_penalty(&self, p: Pos, diagonals_penalty: bool) -> f64 {
        let mut blocking_score = 0.0;
        for neighbour in self.all_pos_range(p, 2) {
            let distance = self.distance(neighbour, p);
            if (!diagonals_penalty && distance == 2) || distance == 0 {
                continue;
            }
            if self.out_of_bound(neighbour)
                || self.gs.pgs().get_terrain(neighbour.x, neighbour.y) == TERRAIN_WALL
            {
                blocking_score += if distance > 1 { 0.0 } else { 0.2 };
            }
            let Some(unit) = self.gs.pgs().get_unit_at(neighbour.x, neighbour.y) else {
                continue;
            };
            if self.type_of(unit).is_resource || unit.type_id == self.base_type {
                blocking_score += if distance > 1 { 1.0 } else { 4.0 };
            }
        }
        blocking_score
    }

    fn build_barrack_score(&mut self, dst: Pos) -> i32 {
        if !self.valid_for_future_build(dst) {
            return i32::MIN;
        }
        if self.workers.is_empty() {
            return i32::MIN;
        }

        let Some(base) = self.closest(dst, &self.bases) else {
            return i32::MIN;
        };
        if self.is_separated(&base) {
            return -((self.build_block_penalty(dst, true) as i32) * 10);
        }

        let mut all_barracks = self.to_positions(&self.barracks);
        all_barracks.extend_from_slice(&self.future_barracks);
        let desert_score = if all_barracks.is_empty() {
            0
        } else {
            self.min_distance(self.to_pos(&base), &all_barracks) / 2
        };

        let blocking_penalty = self.build_block_penalty(dst, false);

        // Java uses `stream().max(comparingInt(...))`, whose reduction keeps
        // the first maximum. Recompute both keys per comparison to match the
        // Java call order (harmless here, but it keeps the port literal).
        let mut worker = self.workers[0].clone();
        for index in 1..self.workers.len() {
            let current_score = self.build_barrack_worker_score(dst, &worker);
            let candidate_score = self.build_barrack_worker_score(dst, &self.workers[index]);
            if current_score < candidate_score {
                worker = self.workers[index].clone();
            }
        }
        let worker_score = self.build_barrack_worker_score(dst, &worker);

        10 * (desert_score - (blocking_penalty as i32) + worker_score)
    }

    fn go_build_barrack(&mut self, worker: &Unit, dst: Pos) -> bool {
        if self.distance(self.to_pos(worker), dst) != 1 {
            return self.move_towards(worker, dst);
        }
        let direction = self.to_dir(self.to_pos(worker), dst);
        self.produce(worker, direction, self.barracks_type)
    }

    fn need_new_barracks(&self) -> bool {
        if self.barracks.len() + self.future_barracks.len() >= self.bases.len() {
            return false;
        }
        let max_distance = self.gs.pgs().width() / 4;
        for base in &self.bases {
            let min_distance = self.min_distance(self.to_pos(base), &self.future_barracks);
            if min_distance <= max_distance {
                continue;
            }
            let barracks = self.closest(self.to_pos(base), &self.barracks);
            if let Some(barracks) = barracks {
                if self.distance(self.to_pos(&barracks), self.to_pos(base)) < max_distance {
                    continue;
                }
            }
            return true;
        }
        false
    }

    fn build_bracks(&mut self) {
        if self.player_resources - self.resources_used - 1 < self.cost(self.barracks_type) {
            return;
        }
        if !self.need_new_barracks() {
            return;
        }
        if self.bases.is_empty() {
            return;
        }
        if self.workers.is_empty() {
            return;
        }

        let mut candidates: Vec<Pos> = Vec::new();
        for base in &self.bases {
            let positions = self.all_pos_range(self.to_pos(base), 2);
            candidates.extend(positions);
        }

        let mut counter = 0;
        while !candidates.is_empty() && counter < 2 {
            // `stream().max(comparingInt(...))`: two key evaluations per
            // comparison, first maximum wins ties.
            let mut selected = candidates[0];
            for candidate in &candidates[1..] {
                let selected_score = self.build_barrack_score(selected);
                let candidate_score = self.build_barrack_score(*candidate);
                if selected_score < candidate_score {
                    selected = *candidate;
                }
            }
            if self.build_barrack_score(selected) == i32::MIN {
                break;
            }

            let mut worker = self.workers[0].clone();
            for index in 1..self.workers.len() {
                let selected_score = self.build_barrack_worker_score(selected, &worker);
                let candidate_score =
                    self.build_barrack_worker_score(selected, &self.workers[index]);
                if selected_score < candidate_score {
                    worker = self.workers[index].clone();
                }
            }
            if self.build_barrack_worker_score(selected, &worker) == i32::MIN {
                break;
            }

            if self.go_build_barrack(&worker, selected) {
                return;
            }
            // Java `List.remove(Object)` removes only this element; leave
            // later duplicate positions in place.
            if let Some(index) = candidates
                .iter()
                .position(|candidate| *candidate == selected)
            {
                candidates.remove(index);
            }
            counter += 1;
        }
    }
}

#[cfg(test)]
mod fixed_tests {
    use super::*;
    use crate::pgs::PhysicalGameState;
    use crate::units::Player;

    fn table() -> UnitTypeTable {
        UnitTypeTable::new(1, 1)
    }

    fn state_with(pgs: PhysicalGameState, utt: &UnitTypeTable) -> GameState {
        GameState::new(pgs, utt.clone())
    }

    #[test]
    fn fixed_try_move_away_validates_the_moving_unit() {
        let utt = table();
        let worker = utt.index_of_name("Worker").unwrap();
        let mut pgs = PhysicalGameState::new(8, 8);
        pgs.add_player(Player::new(0, 0)).unwrap();
        pgs.add_player(Player::new(1, 0)).unwrap();
        pgs.set_terrain(1, 0, TERRAIN_WALL);
        pgs.set_terrain(1, 2, TERRAIN_WALL);
        let a = Unit::new(0, worker, 1, 1, 1, 0);
        let b = Unit::new(1, worker, 1, 2, 1, 0);
        pgs.add_unit(a.clone()).unwrap();
        pgs.add_unit(b.clone()).unwrap();
        let gs = state_with(pgs, &utt);
        let a = gs
            .get_units()
            .iter()
            .find(|u| u.id == a.id)
            .unwrap()
            .clone();
        let b = gs
            .get_units()
            .iter()
            .find(|u| u.id == b.id)
            .unwrap()
            .clone();

        let run = |fixed: bool| {
            let mut ai = Mayari::with_fixed(utt.clone(), fixed);
            let mut turn = ai.start_turn(0, &gs);
            turn.init();
            let moved = turn.try_move_away(&a, &b);
            let action = turn.pa.get_action(&a).cloned();
            (moved, action)
        };

        let (faithful_moved, _) = run(false);
        assert!(
            !faithful_moved,
            "Java validates LEFT for the pursuer at (2,1), where (1,1) is occupied"
        );
        let (fixed_moved, fixed_action) = run(true);
        assert!(fixed_moved);
        let fixed_action = fixed_action.expect("fixed variant moves");
        assert_eq!(fixed_action.action_type, TYPE_MOVE);
        assert_eq!(fixed_action.parameter, DIRECTION_LEFT);
    }

    #[test]
    fn fixed_best_build_worker_dir_checks_the_candidate_cell_once() {
        let utt = table();
        let base = utt.index_of_name("Base").unwrap();
        let resource = utt.index_of_name("Resource").unwrap();
        let mut pgs = PhysicalGameState::new(8, 8);
        pgs.add_player(Player::new(0, 0)).unwrap();
        pgs.add_player(Player::new(1, 0)).unwrap();
        pgs.set_terrain(3, 1, TERRAIN_WALL);
        pgs.add_unit(Unit::new(0, base, 10, 3, 3, 0)).unwrap();
        pgs.add_unit(Unit::new(-1, resource, 1, 3, 0, 20)).unwrap();
        pgs.add_unit(Unit::new(1, base, 10, 7, 7, 0)).unwrap();
        let gs = state_with(pgs, &utt);
        let base = gs
            .get_units()
            .iter()
            .find(|u| u.player == 0 && u.type_id == base)
            .unwrap()
            .clone();

        let run = |fixed: bool| {
            let mut ai = Mayari::with_fixed(utt.clone(), fixed);
            let mut turn = ai.start_turn(0, &gs);
            turn.init();
            turn.best_build_worker_dir(&base)
        };

        assert_ne!(
            run(false),
            DIRECTION_UP,
            "Java checks the cell two steps up, which is a wall"
        );
        assert_eq!(
            run(true),
            DIRECTION_UP,
            "the candidate cell one step up is free"
        );
    }

    #[test]
    fn fixed_over_powering_uses_the_12x_threshold() {
        let utt = table();
        let heavy = utt.index_of_name("Heavy").unwrap();
        let light = utt.index_of_name("Light").unwrap();
        let ranged = utt.index_of_name("Ranged").unwrap();
        let mut pgs = PhysicalGameState::new(8, 8);
        pgs.add_player(Player::new(0, 0)).unwrap();
        pgs.add_player(Player::new(1, 0)).unwrap();
        pgs.add_unit(Unit::new(0, heavy, 4, 1, 1, 0)).unwrap();
        pgs.add_unit(Unit::new(0, light, 4, 2, 1, 0)).unwrap();
        pgs.add_unit(Unit::new(1, heavy, 4, 6, 6, 0)).unwrap();
        pgs.add_unit(Unit::new(1, ranged, 1, 7, 6, 0)).unwrap();
        let gs = state_with(pgs, &utt);

        let run = |fixed: bool| {
            let mut ai = Mayari::with_fixed(utt.clone(), fixed);
            let mut turn = ai.start_turn(0, &gs);
            turn.init();
            turn.over_powering()
        };

        assert!(run(false), "Java compares 6 > 5");
        assert!(!run(true), "6 is not greater than 1.2 * 5");
    }

    #[test]
    fn fixed_planned_attack_books_max_damage() {
        let utt = table();
        let light = utt.index_of_name("Light").unwrap();
        let worker = utt.index_of_name("Worker").unwrap();
        let mut pgs = PhysicalGameState::new(8, 8);
        pgs.add_player(Player::new(0, 0)).unwrap();
        pgs.add_player(Player::new(1, 0)).unwrap();
        pgs.add_unit(Unit::new(0, light, 4, 3, 3, 0)).unwrap();
        let enemy = Unit::new(1, worker, 1, 4, 3, 0);
        pgs.add_unit(enemy.clone()).unwrap();
        let gs = state_with(pgs, &utt);
        let attacker = gs
            .get_units()
            .iter()
            .find(|u| u.player == 0)
            .unwrap()
            .clone();
        let enemy = gs
            .get_units()
            .iter()
            .find(|u| u.id == enemy.id)
            .unwrap()
            .clone();

        let run = |fixed: bool| {
            let mut ai = Mayari::with_fixed(utt.clone(), fixed);
            let mut turn = ai.start_turn(0, &gs);
            turn.init();
            assert!(turn.attack_now(&attacker, &enemy));
            *turn.new_dmgs.get(&enemy.slot).unwrap()
        };

        assert_eq!(run(false), 4, "Java books the attacker's max hit points");
        assert_eq!(run(true), 2, "fixed books the attacker's max damage");
    }
}
