//! Port of the Coac rule-based bot (`ai.coac.CoacAI`).
//!
//! Source: <https://github.com/Coac/coac-ai-microrts> (commit
//! `0c992fd1aa0d59867dfbd4ad8fe445c62e733f62`). The behavioral authority is
//! `lib/bots/Coac.jar`, which bundles its own
//! `ai.abstraction.AbstractionLayerAIWait1`. The jar was built in December
//! 2023, from a slightly newer working copy than the public source; the
//! differences that affect behavior are documented at the relevant helpers
//! (`reset`, `TrainDirection`/`BuildModified` logging).
//!
//! The bot keeps the Java design: a per-unit map of high-level actions is
//! rebuilt every cycle from a fresh snapshot of the game, actions are executed
//! lazily during translation, and the resulting player action is filled with
//! `NONE(1)` (the wait-1 abstraction layer) instead of the usual `NONE(10)`.
//! A separate `translate_actions_wait1` is used so the shared abstraction layer
//! used by the other bots keeps its wait-10 behavior.
//!
//! Faithfully reproduced quirks (verified against the jar with `javap -c` and
//! CFR decompilation):
//!
//! - The jar's `reset()` clears `harvesting`, `attackAll` and `wasSeparated`;
//!   the public 2020 source only calls `super.reset()`.
//! - `HarvestReturn.completed` checks only the resource, never the base. A
//!   worker carrying resources therefore keeps returning to a dead base.
//! - `isBaseSeparated` filters neighbours using `pos` (the cell just popped)
//!   instead of `p` (the candidate cell) for its wall/resource test, so it
//!   treats any neighbour of an empty cell as walkable and stops when it steps
//!   onto a wall/resource.
//! - The "ranged flee adjacent" branch calls `moveAwayFrom` and then falls
//!   through to overwrite it with `TrueIdle(1)`.
//! - `CoacAttack` falls back to `new Random().nextInt(4)` when A* fails or the
//!   move is not allowed. The JVM seeds that generator from
//!   `nanoTime()`, so the jar itself is not deterministic on those states.
//!   The faithful port uses a seeded `JavaRandom` fallback; the fixed variant
//!   uses a native Rust RNG.
//! - On maps at most 8 wide, `computeBasesAction` trains in both of its loops,
//!   charging `resourceUsed` twice even though the second put replaces the
//!   first action.
//! - `TrainDirection` marks itself completed even when the chosen direction is
//!   not allowed, returning `NONE(1)` after already charging the unit cost.
//! - The defense-position helpers and `AttackPosition` are dead code in the
//!   jar; they are omitted.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::action::{
    PlayerAction, ResourceUsage, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_RIGHT,
    DIRECTION_UP, TYPE_ATTACK_LOCATION, TYPE_MOVE, TYPE_PRODUCE,
};
use crate::ai::abstraction::{
    is_action_allowed_with, shared_path_finder, AbstractAction, SharedPathFinder, UnitMemory,
};
use crate::ai::{ParameterSpecification, AI};
use crate::error::Result;
use crate::pathfinding::AStarPathFinder;
use crate::pgs::{PhysicalGameState, TERRAIN_WALL};
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};

const SPECIAL_MAP: &str = "maps/16x16/basesWorkers16x16A.xml";
const SPECIAL_MAP_HASH: i32 = 1_835_166_811;

/// A high-level action in the Java `LinkedHashMap<Unit, AbstractAction>`.
///
/// The standard `ai.abstraction` action types are wrapped verbatim from the
/// shared abstraction module. The Coac-specific subclasses live here.
#[derive(Clone)]
enum CoacAction {
    Standard(AbstractAction),
    /// `ai.coac.TrainDirection`
    TrainDirection {
        unit: u64,
        type_id: UnitTypeId,
        direction: i32,
        completed: bool,
    },
    /// `ai.coac.BuildModified`
    BuildModified {
        unit: u64,
        type_id: UnitTypeId,
        x: i32,
        y: i32,
        pf: SharedPathFinder,
    },
    /// `ai.coac.HarvestReturn`
    HarvestReturn {
        unit: u64,
        target: Option<UnitMemory>,
        base: Option<UnitMemory>,
        pf: SharedPathFinder,
        /// `true` for `CoacAIFixed`: a carrier also completes when its base
        /// dies. Java only checks the resource target, so the worker keeps
        /// walking to a dead base forever.
        fixed: bool,
    },
    /// `ai.coac.CoacAttack`
    CoacAttack {
        unit: u64,
        target: UnitMemory,
        pf: SharedPathFinder,
    },
    /// `ai.coac.TrueIdle`
    TrueIdle,
}

impl CoacAction {
    fn completed(&self, gs: &GameState) -> bool {
        match self {
            CoacAction::Standard(action) => action.completed(gs),
            CoacAction::TrainDirection { completed, .. } => *completed,
            CoacAction::BuildModified { x, y, .. } => gs.pgs().get_unit_at(*x, *y).is_some(),
            CoacAction::HarvestReturn {
                unit,
                target,
                base,
                fixed,
                ..
            } => {
                let resources = gs
                    .pgs()
                    .get_unit_by_slot(*unit)
                    .map(|u| u.resources)
                    .unwrap_or(0);
                if resources == 0 {
                    target.as_ref().is_none_or(|t| !t.is_alive(gs))
                } else if *fixed {
                    base.as_ref().is_none_or(|b| !b.is_alive(gs))
                } else {
                    // Java's `HarvestReturn.completed` only checks the target,
                    // so a carrier is never considered complete.
                    false
                }
            }
            CoacAction::CoacAttack { target, .. } => !target.is_alive(gs),
            CoacAction::TrueIdle => false,
        }
    }

    fn execute(
        &mut self,
        gs: &GameState,
        ru: &mut ResourceUsage,
        base_usage: &ResourceUsage,
        rng: &mut CoacRng,
    ) -> Option<UnitAction> {
        match self {
            CoacAction::Standard(action) => action.execute_with(gs, ru, Some(base_usage)),
            CoacAction::TrainDirection {
                unit,
                type_id,
                direction,
                completed,
            } => {
                *completed = true;
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                let action = UnitAction::with_unit_type(TYPE_PRODUCE, *direction, *type_id);
                if is_action_allowed_with(gs, &unit, &action, base_usage) {
                    Some(action)
                } else {
                    // Java prints a warning and returns NONE(1).
                    Some(UnitAction::none(1))
                }
            }
            CoacAction::BuildModified {
                unit,
                type_id,
                x,
                y,
                pf,
            } => {
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                let target = *x + *y * gs.pgs().width();
                if let Some(action) = pf.borrow_mut().find_path_to_adjacent_position(
                    &unit,
                    target as usize,
                    gs,
                    Some(ru),
                ) {
                    return if is_action_allowed_with(gs, &unit, &action, base_usage) {
                        Some(action)
                    } else {
                        Some(UnitAction::none(1))
                    };
                }
                let direction = if *x == unit.x && *y == unit.y - 1 {
                    Some(DIRECTION_UP)
                } else if *x == unit.x + 1 && *y == unit.y {
                    Some(DIRECTION_RIGHT)
                } else if *x == unit.x && *y == unit.y + 1 {
                    Some(DIRECTION_DOWN)
                } else if *x == unit.x - 1 && *y == unit.y {
                    Some(DIRECTION_LEFT)
                } else {
                    None
                };
                if let Some(action) =
                    direction.map(|d| UnitAction::with_unit_type(TYPE_PRODUCE, d, *type_id))
                {
                    if is_action_allowed_with(gs, &unit, &action, base_usage) {
                        return Some(action);
                    }
                }
                // Java prints an error and returns NONE(1).
                Some(UnitAction::none(1))
            }
            CoacAction::HarvestReturn {
                unit,
                target,
                base,
                pf,
                ..
            } => {
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                if unit.resources == 0 {
                    let target = target.as_ref()?.resolve(gs);
                    let target_position = target.x + target.y * gs.pgs().width();
                    if let Some(action) = pf.borrow_mut().find_path_to_adjacent_position(
                        &unit,
                        target_position as usize,
                        gs,
                        Some(ru),
                    ) {
                        return is_action_allowed_with(gs, &unit, &action, base_usage)
                            .then_some(action);
                    }
                    return harvest_or_return_direction(&unit, target)
                        .map(|direction| UnitAction::with_parameter(2, direction));
                }
                let base = base.as_ref()?.resolve(gs);
                let base_position = base.x + base.y * gs.pgs().width();
                if let Some(action) = pf.borrow_mut().find_path_to_adjacent_position(
                    &unit,
                    base_position as usize,
                    gs,
                    Some(ru),
                ) {
                    return is_action_allowed_with(gs, &unit, &action, base_usage)
                        .then_some(action);
                }
                harvest_or_return_direction(&unit, base)
                    .map(|direction| UnitAction::with_parameter(3, direction))
            }
            CoacAction::CoacAttack { unit, target, pf } => {
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                let target = target.resolve(gs);
                if enemy_is_in_range_attack(gs, &unit, target) {
                    return Some(UnitAction::attack_location(target.x, target.y));
                }
                let next = next_pos(gs, target);
                if square_dist_position(&unit, &next) <= attack_range(gs, &unit) as f64 {
                    return Some(UnitAction::none(1));
                }
                let target_position = target.x + target.y * gs.pgs().width();
                if let Some(action) = pf.borrow_mut().find_path_to_position_in_range(
                    &unit,
                    target_position as usize,
                    attack_range(gs, &unit),
                    gs,
                    Some(ru),
                ) {
                    if is_action_allowed_with(gs, &unit, &action, base_usage) {
                        return Some(action);
                    }
                }
                // Java constructs `new Random()` on each fallback. Faithful
                // CoacAI uses the harness-seeded JavaRandom; CoacAI (fixed)
                // uses a native Rust RNG. The direction order matches Java.
                let m = rng.next_int(4);
                for offset in 0..4 {
                    let action = UnitAction::with_parameter(TYPE_MOVE, (m + offset) % 4);
                    if is_action_allowed_with(gs, &unit, &action, base_usage) {
                        return Some(action);
                    }
                }
                Some(UnitAction::none(1))
            }
            CoacAction::TrueIdle => Some(UnitAction::none(1)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Position {
    x: i32,
    y: i32,
}

impl Position {
    fn new(x: i32, y: i32) -> Self {
        Position { x, y }
    }

    /// Java `Position.adjacentPos`: down, up, right, left.
    fn adjacent(self) -> [Position; 4] {
        [
            Position::new(self.x, self.y + 1),
            Position::new(self.x, self.y - 1),
            Position::new(self.x + 1, self.y),
            Position::new(self.x - 1, self.y),
        ]
    }
}

#[derive(Debug, Clone)]
enum CoacRng {
    Java {
        seed: i64,
        rng: crate::rng::JavaRandom,
    },
    Rust {
        seed: i64,
        rng: crate::rng::RustRng,
    },
}

impl CoacRng {
    fn java(seed: i64) -> Self {
        Self::Java {
            seed,
            rng: crate::rng::JavaRandom::new(seed),
        }
    }

    fn rust(seed: i64) -> Self {
        Self::Rust {
            seed,
            rng: crate::rng::RustRng::new(seed),
        }
    }

    fn next_int(&mut self, bound: i32) -> i32 {
        match self {
            Self::Java { rng, .. } => rng.next_int(bound),
            Self::Rust { rng, .. } => rng.next_int(bound),
        }
    }

    /// A fresh generator at the original seed, matching Java's clone
    /// constructors that build a new controller rather than copying search
    /// state.
    fn fresh_clone(&self) -> Self {
        match self {
            Self::Java { seed, .. } => Self::java(*seed),
            Self::Rust { seed, .. } => Self::rust(*seed),
        }
    }
}

/// Port of `ai.coac.CoacAI` (jar build).
pub struct CoacAI {
    utt: UnitTypeTable,
    worker_type: UnitTypeId,
    base_type: UnitTypeId,
    barracks_type: UnitTypeId,
    ranged_type: UnitTypeId,
    heavy_type: UnitTypeId,
    pf: SharedPathFinder,
    rng: RefCell<CoacRng>,

    /// Java's insertion-ordered `LinkedHashMap<Unit, AbstractAction>`, keyed by
    /// the stable unit ID (Java's `Unit.equals` is identity and IDs are never
    /// reused).
    actions: Vec<(u64, CoacAction)>,

    player: i32,
    enemy_player: i32,
    resources: Vec<u64>,
    my_closest_resources: Vec<u64>,
    all_bases: Vec<u64>,
    my_bases: Vec<u64>,
    my_workers: Vec<u64>,
    my_workers_busy: Vec<u64>,
    enemies: Vec<u64>,
    alive_enemies: Vec<u64>,
    my_combat_units: Vec<u64>,
    enemy_combat_units: Vec<u64>,
    my_combat_units_busy: Vec<u64>,
    my_barracks: Vec<u64>,
    /// Java leaves this `null` until the first `init()`; it doubles as the
    /// "first action" marker for the map-hash check.
    my_workers_combat: Option<Vec<u64>>,
    map: String,

    damages: HashMap<u64, i32>,
    harvesting: HashMap<u64, u64>,
    constructing_barracks_for_base: HashSet<u64>,
    base_separated: HashMap<u64, bool>,

    resource_used: i32,
    attack_all: bool,
    attack_with_combat: bool,
    max_cycles: i32,
    was_separated: bool,

    /// Reused candidate buffers for `compute_combat_action`.
    scratch_in_range: Vec<u64>,
    scratch_attackable: Vec<u64>,
    scratch_my_units: Vec<u64>,

    /// `true` for `CoacAIFixed`: corrected building positions and
    /// `HarvestReturn` completion. Strategy quirks are shared with the faithful
    /// port.
    fixed: bool,
}

impl CoacAI {
    pub fn new(utt: &UnitTypeTable) -> Self {
        Self::with_seed(utt, 0)
    }

    pub fn with_seed(utt: &UnitTypeTable, seed: i64) -> Self {
        Self::with_path_finder(
            utt,
            shared_path_finder(AStarPathFinder::default()),
            false,
            CoacRng::java(seed),
        )
    }

    pub fn new_fixed(utt: &UnitTypeTable) -> Self {
        Self::new_fixed_with_seed(utt, 0)
    }

    pub fn new_fixed_with_seed(utt: &UnitTypeTable, seed: i64) -> Self {
        Self::with_path_finder(
            utt,
            shared_path_finder(AStarPathFinder::default()),
            true,
            CoacRng::rust(seed),
        )
    }

    fn with_path_finder(
        utt: &UnitTypeTable,
        pf: SharedPathFinder,
        fixed: bool,
        rng: CoacRng,
    ) -> Self {
        let mut ai = CoacAI {
            utt: utt.clone(),
            worker_type: 0,
            base_type: 0,
            barracks_type: 0,
            ranged_type: 0,
            heavy_type: 0,
            pf,
            rng: RefCell::new(rng),
            actions: Vec::new(),
            player: 0,
            enemy_player: 1,
            resources: Vec::new(),
            my_closest_resources: Vec::new(),
            all_bases: Vec::new(),
            my_bases: Vec::new(),
            my_workers: Vec::new(),
            my_workers_busy: Vec::new(),
            enemies: Vec::new(),
            alive_enemies: Vec::new(),
            my_combat_units: Vec::new(),
            enemy_combat_units: Vec::new(),
            my_combat_units_busy: Vec::new(),
            my_barracks: Vec::new(),
            my_workers_combat: None,
            map: String::new(),
            damages: HashMap::new(),
            harvesting: HashMap::new(),
            constructing_barracks_for_base: HashSet::new(),
            base_separated: HashMap::new(),
            resource_used: 0,
            attack_all: false,
            attack_with_combat: false,
            max_cycles: 12000,
            was_separated: false,
            scratch_in_range: Vec::new(),
            scratch_attackable: Vec::new(),
            scratch_my_units: Vec::new(),
            fixed,
        };
        ai.resolve_unit_types();
        ai
    }

    fn resolve_unit_types(&mut self) {
        self.worker_type = self.utt.index_of_name("Worker").unwrap_or(0);
        self.base_type = self.utt.index_of_name("Base").unwrap_or(0);
        self.barracks_type = self.utt.index_of_name("Barracks").unwrap_or(0);
        self.ranged_type = self.utt.index_of_name("Ranged").unwrap_or(0);
        self.heavy_type = self.utt.index_of_name("Heavy").unwrap_or(0);
    }

    fn clone_coac(&self) -> Self {
        CoacAI::with_path_finder(
            &self.utt,
            Rc::clone(&self.pf),
            self.fixed,
            self.rng.borrow().fresh_clone(),
        )
    }

    fn put_action(&mut self, unit_id: u64, action: CoacAction) {
        // Java `LinkedHashMap.put`: replacing a value keeps the original
        // iteration position.
        if let Some((_, existing)) = self
            .actions
            .iter_mut()
            .find(|(existing_id, _)| *existing_id == unit_id)
        {
            *existing = action;
        } else {
            self.actions.push((unit_id, action));
        }
    }

    fn player_resources(&self, gs: &GameState) -> i32 {
        gs.get_player(self.player).map(|p| p.resources).unwrap_or(0)
    }

    fn enemy_resources(&self, gs: &GameState) -> i32 {
        gs.get_player(self.enemy_player)
            .map(|p| p.resources)
            .unwrap_or(0)
    }

    fn is_enemy_unit(&self, unit: &Unit) -> bool {
        unit.player >= 0 && unit.player != self.player
    }

    fn is_ally_unit(&self, unit: &Unit) -> bool {
        unit.player == self.player
    }

    fn init(&mut self, gs: &GameState) {
        let pgs = gs.pgs();
        if pgs.width() <= 8 {
            self.max_cycles = 3000;
        } else if pgs.width() <= 16 {
            self.max_cycles = 4000;
        } else if pgs.width() <= 24 {
            self.max_cycles = 5000;
        } else if pgs.width() <= 32 {
            self.max_cycles = 6000;
        } else if pgs.width() <= 64 {
            self.max_cycles = 8000;
        } else {
            self.max_cycles = 12000;
        }

        self.resource_used = 0;
        self.resources.clear();
        self.all_bases.clear();
        self.my_bases.clear();
        self.my_workers.clear();
        self.my_workers_busy.clear();
        self.enemy_combat_units.clear();
        self.my_combat_units.clear();
        self.my_combat_units_busy.clear();
        self.my_barracks.clear();
        self.enemies.clear();
        self.alive_enemies.clear();

        for unit in &pgs.units {
            let unit_type = &self.utt.unit_types[unit.type_id];
            if unit_type.is_resource {
                self.resources.push(unit.id);
            } else if unit_type.is_stockpile {
                if self.is_enemy_unit(unit) {
                    // `enemyBases` is not read by the jar's decision paths.
                } else {
                    self.my_bases.push(unit.id);
                }
                self.all_bases.push(unit.id);
            } else if unit_type.can_harvest && self.is_ally_unit(unit) {
                if gs.get_action_assignment(unit).is_none() {
                    self.my_workers.push(unit.id);
                } else {
                    self.my_workers_busy.push(unit.id);
                }
            } else if !unit_type.can_harvest && unit_type.can_attack {
                if self.is_ally_unit(unit) {
                    if gs.get_action_assignment(unit).is_none() {
                        self.my_combat_units.push(unit.id);
                    } else {
                        self.my_combat_units_busy.push(unit.id);
                    }
                } else {
                    self.enemy_combat_units.push(unit.id);
                }
            } else if unit.type_id == self.barracks_type && self.is_ally_unit(unit) {
                self.my_barracks.push(unit.id);
                // `enemyBarracks` is not read by the jar's decision paths.
            }

            if self.is_enemy_unit(unit) {
                self.enemies.push(unit.id);
                self.alive_enemies.push(unit.id);
            }
        }

        self.my_closest_resources.clear();
        for resource_id in &self.resources {
            let Some(resource) = gs.get_unit(*resource_id) else {
                continue;
            };
            if let Some(base_id) = self.closest_unit(gs, resource, &self.all_bases) {
                if gs.get_unit(base_id).is_some_and(|b| self.is_ally_unit(b)) {
                    self.my_closest_resources.push(*resource_id);
                }
            }
        }

        // Java computes per-base defense positions here, but the only consumer
        // (`moveDefensePosition`) is dead code: its call site is commented out.
        // Skipping it cannot change actions, so the port omits it.

        self.damages.clear();
        let mut my_units_busy = self.my_combat_units_busy.clone();
        my_units_busy.extend_from_slice(&self.my_workers_busy);
        for unit_id in my_units_busy {
            let Some(unit) = gs.get_unit(unit_id) else {
                continue;
            };
            let Some(action) = gs.get_unit_action(unit) else {
                continue;
            };
            if action.action_type != TYPE_ATTACK_LOCATION {
                continue;
            }
            let Some(enemy) = pgs.get_unit_at(action.x, action.y) else {
                // Java only throws here when `debug` is true (it is false).
                continue;
            };
            let enemy = enemy.clone();
            self.register_attack_damage(unit, &enemy);
        }

        let mut to_be_removed = Vec::new();
        let mut my_workers_busy_and_free = self.my_workers.clone();
        my_workers_busy_and_free.extend_from_slice(&self.my_workers_busy);
        for (&harvester_id, &base_id) in &self.harvesting {
            if !my_workers_busy_and_free.contains(&harvester_id)
                || !self.my_bases.contains(&base_id)
            {
                to_be_removed.push(harvester_id);
            }
        }
        for id in to_be_removed {
            self.harvesting.remove(&id);
        }

        self.constructing_barracks_for_base.clear();
        for worker_id in self.my_workers_busy.clone() {
            let Some(worker) = gs.get_unit(worker_id) else {
                continue;
            };
            let Some(action) = gs.get_unit_action(worker) else {
                continue;
            };
            if action.action_type == TYPE_PRODUCE && action.unit_type == Some(self.barracks_type) {
                if let Some(base_id) = self.closest_unit(gs, worker, &self.my_bases) {
                    self.constructing_barracks_for_base.insert(base_id);
                }
            }
        }

        self.base_separated.clear();
        for base_id in self.my_bases.clone() {
            let Some(base) = gs.get_unit(base_id) else {
                continue;
            };
            let separated = self.is_base_separated(gs, base);
            self.base_separated.insert(base_id, separated);
        }

        if let Some(combat) = &mut self.my_workers_combat {
            combat.clear();
        } else {
            self.my_workers_combat = Some(Vec::new());
        }
    }

    /// Flood fill from a base. The jar's filter accidentally inspects the
    /// current cell (`pos`) instead of the candidate neighbour (`p`) for both
    /// terrain and occupied-unit checks; that bug is preserved.
    fn is_base_separated(&mut self, gs: &GameState, base: &Unit) -> bool {
        let pgs = gs.pgs();
        if pgs.width() >= 10 {
            return false;
        }
        let mut stack = vec![Position::new(base.x, base.y)];
        let mut visited: Vec<Position> = Vec::new();

        while !stack.is_empty() {
            let pos = stack.remove(0);
            if let Some(unit) = pgs.get_unit_at(pos.x, pos.y) {
                if self.is_enemy_unit(unit) {
                    return false;
                }
            }

            let mut valid = Vec::new();
            for candidate in pos.adjacent() {
                if !is_valid_pos(pgs, candidate)
                    || visited.contains(&candidate)
                    || stack.contains(&candidate)
                {
                    continue;
                }
                if pgs.get_terrain(pos.x, pos.y) == TERRAIN_WALL {
                    continue;
                }
                if let Some(unit) = pgs.get_unit_at(pos.x, pos.y) {
                    if self.utt.unit_types[unit.type_id].is_resource {
                        continue;
                    }
                }
                valid.push(candidate);
            }
            stack.extend(valid);
            visited.push(pos);
        }

        self.was_separated = true;
        true
    }

    fn compute_barracks_action(&mut self, gs: &GameState) {
        let heavy_count = self
            .my_combat_units
            .iter()
            .chain(self.my_combat_units_busy.iter())
            .filter(|id| {
                gs.get_unit(**id)
                    .is_some_and(|u| u.type_id == self.heavy_type)
            })
            .count();
        for barrack_id in self.my_barracks.clone() {
            if heavy_count > 3 || self.was_separated {
                self.train(gs, barrack_id, self.ranged_type);
            } else {
                self.train(gs, barrack_id, self.heavy_type);
            }
        }
    }

    fn compute_barracks_action_16x16a(&mut self, gs: &GameState) {
        let heavy_count = self
            .my_combat_units
            .iter()
            .chain(self.my_combat_units_busy.iter())
            .filter(|id| {
                gs.get_unit(**id)
                    .is_some_and(|u| u.type_id == self.heavy_type)
            })
            .count();
        for barrack_id in self.my_barracks.clone() {
            if heavy_count > 0 || self.was_separated {
                self.train(gs, barrack_id, self.ranged_type);
            } else {
                self.train(gs, barrack_id, self.heavy_type);
            }
        }
    }

    fn compute_combat_action(&mut self, gs: &GameState, unit_id: u64) {
        let Some(unit) = gs.get_unit(unit_id).cloned() else {
            return;
        };
        if self.alive_enemies.is_empty() {
            self.put_action(unit.id, CoacAction::TrueIdle);
            return;
        }

        self.scratch_in_range.clear();
        for &enemy_id in &self.alive_enemies {
            if let Some(enemy) = gs.get_unit(enemy_id) {
                if enemy_is_in_range_attack(gs, &unit, enemy) {
                    self.scratch_in_range.push(enemy_id);
                }
            }
        }
        self.scratch_attackable.clear();
        for &enemy_id in &self.scratch_in_range {
            if !self.will_be_move_before_attack(gs, &unit, enemy_id) {
                self.scratch_attackable.push(enemy_id);
            }
        }

        if !self.scratch_attackable.is_empty() {
            if let Some(target) = self.best_to_attack(gs, &unit, &self.scratch_attackable) {
                self.attack_and_register_damage(gs, &unit, target);
                return;
            }
        }

        if !self.scratch_in_range.is_empty() {
            if attack_range(gs, &unit) > 1 {
                if let Some(moving_enemy) =
                    self.closest_unit_after_move(gs, &unit, &self.scratch_in_range)
                {
                    let enemy = gs.get_unit(moving_enemy).unwrap();
                    let enemy_next = next_pos(gs, enemy);
                    if square_dist_position(&unit, &enemy_next) > attack_range(gs, enemy) as f64 {
                        self.move_away_from(gs, &unit, moving_enemy);
                        return;
                    }
                    if let Some(assignment) = gs.get_action_assignment(enemy) {
                        let eta = assignment.action.eta(enemy, &self.utt)
                            - (gs.get_time() - assignment.time);
                        if eta >= move_time(gs, &unit) {
                            // Java calls moveAwayFrom here but then falls
                            // through and overwrites it with TrueIdle.
                            self.move_away_from(gs, &unit, moving_enemy);
                        }
                    }
                }
            }
            self.put_action(unit.id, CoacAction::TrueIdle);
            return;
        }

        let Some(closest_enemy) = self.closest_unit_after_move(gs, &unit, &self.alive_enemies)
        else {
            return;
        };
        if self.attack_with_combat
            || distance_unit_unit(&unit, gs.get_unit(closest_enemy).unwrap()) <= 5
        {
            self.chase_to_attack(gs, &unit, closest_enemy);
            return;
        }

        self.scratch_my_units.clear();
        self.scratch_my_units
            .extend_from_slice(&self.my_combat_units);
        self.scratch_my_units
            .extend_from_slice(&self.my_combat_units_busy);
        self.scratch_my_units
            .extend_from_slice(self.my_workers_combat.as_ref().unwrap());
        if self.scratch_my_units.is_empty() {
            if gs.get_time() > self.max_cycles / 2 {
                self.chase_to_attack(gs, &unit, closest_enemy);
            } else {
                self.put_action(unit.id, CoacAction::TrueIdle);
            }
            return;
        }

        let centroid = centroid(gs, &self.scratch_my_units);
        if gs.get_time() > self.max_cycles / 2 || distance_unit_position(&unit, centroid) <= 3 {
            self.chase_to_attack(gs, &unit, closest_enemy);
        } else {
            self.put_action(
                unit.id,
                CoacAction::Standard(AbstractAction::Move {
                    unit: unit.slot,
                    x: centroid.x,
                    y: centroid.y,
                    pf: Rc::clone(&self.pf),
                }),
            );
        }
    }

    fn move_away_from(&mut self, gs: &GameState, unit: &Unit, moving_enemy_id: u64) {
        let Some(moving_enemy) = gs.get_unit(moving_enemy_id) else {
            return;
        };
        let enemy_pos = next_pos(gs, moving_enemy);
        let current_dist = distance_position_position(&enemy_pos, &Position::new(unit.x, unit.y));

        let pos_up = Position::new(unit.x, unit.y - 1);
        let pos_right = Position::new(unit.x + 1, unit.y);
        let pos_left = Position::new(unit.x - 1, unit.y);
        let pos_down = Position::new(unit.x, unit.y + 1);

        let Some(mut new_pos) = (if is_valid_pos(gs.pgs(), pos_up)
            && is_free_pos(gs.pgs(), pos_up)
            && distance_position_position(&enemy_pos, &pos_up) > current_dist
        {
            Some(pos_up)
        } else if is_valid_pos(gs.pgs(), pos_down)
            && is_free_pos(gs.pgs(), pos_down)
            && distance_position_position(&enemy_pos, &pos_down) > current_dist
        {
            Some(pos_down)
        } else if is_valid_pos(gs.pgs(), pos_right)
            && is_free_pos(gs.pgs(), pos_right)
            && distance_position_position(&enemy_pos, &pos_right) > current_dist
        {
            Some(pos_right)
        } else if is_valid_pos(gs.pgs(), pos_left)
            && is_free_pos(gs.pgs(), pos_left)
            && distance_position_position(&enemy_pos, &pos_left) > current_dist
        {
            Some(pos_left)
        } else {
            None
        }) else {
            self.put_action(unit.id, CoacAction::TrueIdle);
            return;
        };

        if enemy_pos.x == unit.x {
            if is_valid_pos(gs.pgs(), pos_up)
                && is_free_pos(gs.pgs(), pos_up)
                && distance_position_position(&enemy_pos, &pos_up) > current_dist
            {
                new_pos = pos_up;
            } else if is_valid_pos(gs.pgs(), pos_down)
                && is_free_pos(gs.pgs(), pos_down)
                && distance_position_position(&enemy_pos, &pos_down) > current_dist
            {
                new_pos = pos_down;
            }
        } else if enemy_pos.y == unit.y {
            if is_valid_pos(gs.pgs(), pos_right)
                && is_free_pos(gs.pgs(), pos_right)
                && distance_position_position(&enemy_pos, &pos_right) > current_dist
            {
                new_pos = pos_right;
            } else if is_valid_pos(gs.pgs(), pos_left)
                && is_free_pos(gs.pgs(), pos_left)
                && distance_position_position(&enemy_pos, &pos_left) > current_dist
            {
                new_pos = pos_left;
            }
        }

        self.put_action(
            unit.id,
            CoacAction::Standard(AbstractAction::Move {
                unit: unit.slot,
                x: new_pos.x,
                y: new_pos.y,
                pf: Rc::clone(&self.pf),
            }),
        );
    }

    fn compute_combat_units_action(&mut self, gs: &GameState) {
        for unit_id in self.my_combat_units.clone() {
            self.compute_combat_action(gs, unit_id);
        }
    }

    fn compute_bases_action(&mut self, gs: &GameState) {
        for base_id in self.my_bases.clone() {
            if self.base_separated.get(&base_id).copied().unwrap_or(false) {
                continue;
            }
            if gs.pgs().width() <= 8 {
                self.train(gs, base_id, self.worker_type);
            }
        }

        let worker_per_base = 2i64;
        let producing_count = self
            .my_bases
            .iter()
            .filter(|base_id| {
                gs.get_unit(**base_id)
                    .is_some_and(|base| gs.get_action_assignment(base).is_some())
            })
            .count() as i64;
        for (producing_worker, base_id) in self.my_bases.clone().into_iter().enumerate() {
            let total = (self.my_workers.len() + self.my_workers_busy.len()) as i64
                + producing_worker as i64
                + producing_count;
            if total >= worker_per_base * self.my_bases.len() as i64
                && self.player_resources(gs) - self.resource_used < 15
            {
                return;
            }
            self.train(gs, base_id, self.worker_type);
        }
    }

    fn compute_workers_action(&mut self, gs: &GameState) {
        if self.attack_all {
            for worker_id in self.my_workers.clone() {
                self.compute_combat_action(gs, worker_id);
            }
            return;
        }

        self.build_barracks(gs);

        if !self.my_workers.is_empty() && !self.my_bases.is_empty() && !self.resources.is_empty() {
            for _ in 0..self.my_bases.len() {
                let mut selected: Option<(u64, i32)> = None;
                for worker_id in self.my_workers.iter().copied() {
                    let Some(worker) = gs.get_unit(worker_id) else {
                        continue;
                    };
                    if self.harvesting.contains_key(&worker.id) {
                        continue;
                    }
                    let score = self.harvest_score(gs, worker);
                    if selected.is_none_or(|(_, best)| score < best) {
                        selected = Some((worker_id, score));
                    }
                }
                let Some((worker_id, score)) = selected else {
                    break;
                };
                if score == i32::MAX {
                    break;
                }
                self.harvest_closest(gs, worker_id);
            }
        }

        for worker_id in self.my_workers.clone() {
            let Some(worker) = gs.get_unit(worker_id).cloned() else {
                continue;
            };
            let is_harvester = self.harvesting.contains_key(&worker.id);
            let closest_enemy = self.closest_unit(gs, &worker, &self.alive_enemies);

            if is_harvester {
                if let Some(enemy_id) = closest_enemy {
                    if let Some(enemy) = gs.get_unit(enemy_id) {
                        if distance_unit_unit(enemy, &worker) <= 2 {
                            self.harvesting.remove(&worker.id);
                            self.my_workers_combat.as_mut().unwrap().push(worker.id);
                            self.compute_combat_action(gs, worker.id);
                            continue;
                        }
                    }
                }
                let assigned_base = self
                    .harvesting
                    .get(&worker.id)
                    .and_then(|base_id| gs.get_unit(*base_id));
                let closest_resource = self
                    .closest_unit(gs, &worker, &self.resources)
                    .and_then(|resource_id| gs.get_unit(resource_id));
                if let Some(base) = assigned_base {
                    self.put_action(
                        worker.id,
                        CoacAction::HarvestReturn {
                            unit: worker.slot,
                            target: closest_resource.map(UnitMemory::new),
                            base: Some(UnitMemory::new(base)),
                            pf: Rc::clone(&self.pf),
                            fixed: self.fixed,
                        },
                    );
                }
                continue;
            }

            self.my_workers_combat.as_mut().unwrap().push(worker.id);
            self.compute_combat_action(gs, worker.id);
        }
    }

    fn build_barracks(&mut self, gs: &GameState) {
        let barracks_cost = self.utt.unit_types[self.barracks_type].cost;
        let barracks_produce_time = self.utt.unit_types[self.barracks_type].produce_time;
        let worker_move_time = self.utt.unit_types[self.worker_type].move_time;
        if self.my_barracks.is_empty()
            && self.player_resources(gs) - self.resource_used > barracks_cost
        {
            for base_id in self.my_bases.clone() {
                if self.constructing_barracks_for_base.contains(&base_id) {
                    continue;
                }
                let Some(base) = gs.get_unit(base_id).cloned() else {
                    continue;
                };
                let mut safe_distance_to_build = true;
                if !self.base_separated.get(&base_id).copied().unwrap_or(false) {
                    if let Some(enemy_id) = self.closest_unit(gs, &base, &self.alive_enemies) {
                        if let Some(enemy) = gs.get_unit(enemy_id) {
                            safe_distance_to_build = distance_unit_unit(enemy, &base)
                                * worker_move_time
                                > barracks_produce_time;
                        }
                    }
                    if self.player_resources(gs) > 10
                        && self.player_resources(gs) >= self.enemy_resources(gs)
                    {
                        safe_distance_to_build = true;
                    }
                }
                if !safe_distance_to_build {
                    continue;
                }

                let Some(closest_worker_id) = self.closest_unit(gs, &base, &self.my_workers) else {
                    break;
                };
                let Some(closest_worker) = gs.get_unit(closest_worker_id).cloned() else {
                    continue;
                };
                let enemy = self
                    .closest_unit(gs, &closest_worker, &self.alive_enemies)
                    .and_then(|enemy_id| gs.get_unit(enemy_id));
                if let Some(enemy) = enemy {
                    if distance_unit_unit(&closest_worker, enemy) <= 2 {
                        continue;
                    }
                }
                if distance_unit_unit(&closest_worker, &base) > 2 {
                    continue;
                }

                let worker_pos = Position::new(closest_worker.x, closest_worker.y);
                let mut best_pos: Option<Position> = None;
                let mut closest_dist = if self.was_separated { 9_999_999 } else { 0 };
                for pos in worker_pos.adjacent() {
                    if !is_valid_pos(gs.pgs(), pos) {
                        continue;
                    }
                    if self.is_there_resource_adjacent(gs.pgs(), pos.x, pos.y, 1) {
                        continue;
                    }
                    if self.fixed {
                        // Java only checks for a unit (and never terrain), and
                        // it cannot see pending move/produce destinations.
                        // `GameState::free` covers terrain, current occupants
                        // and in-flight reservations.
                        if !gs.free(pos.x, pos.y) {
                            continue;
                        }
                    } else if gs.pgs().get_unit_at(pos.x, pos.y).is_some() {
                        continue;
                    }
                    let Some(enemy) = enemy else {
                        break;
                    };
                    let dist = distance_unit_position(enemy, pos);
                    if (self.was_separated && dist < closest_dist)
                        || (!self.was_separated && dist > closest_dist)
                    {
                        best_pos = Some(pos);
                        closest_dist = dist;
                    }
                }
                let Some(best_pos) = best_pos else {
                    continue;
                };

                self.put_action(
                    closest_worker.id,
                    CoacAction::BuildModified {
                        unit: closest_worker.slot,
                        type_id: self.barracks_type,
                        x: best_pos.x,
                        y: best_pos.y,
                        pf: Rc::clone(&self.pf),
                    },
                );
                self.my_workers.retain(|id| *id != closest_worker.id);
                self.my_workers_busy.push(closest_worker.id);
                self.resource_used += barracks_cost;
            }
        }
    }

    fn is_there_resource_adjacent(
        &self,
        pgs: &PhysicalGameState,
        x: i32,
        y: i32,
        distance: i32,
    ) -> bool {
        pgs.get_units_around_rect(x, y, distance, distance)
            .iter()
            .any(|unit| self.utt.unit_types[unit.type_id].is_resource)
    }

    fn chase_to_attack(&mut self, gs: &GameState, unit: &Unit, closest_enemy_id: u64) {
        self.attack_and_register_damage(gs, unit, closest_enemy_id);
    }

    fn attack_and_register_damage(&mut self, gs: &GameState, unit: &Unit, closest_enemy_id: u64) {
        let Some(enemy) = gs.get_unit(closest_enemy_id) else {
            return;
        };
        if enemy_is_in_range_attack(gs, unit, enemy) {
            let enemy = enemy.clone();
            self.register_attack_damage(unit, &enemy);
        }
        self.put_action(
            unit.id,
            CoacAction::CoacAttack {
                unit: unit.slot,
                target: UnitMemory::new(enemy),
                pf: Rc::clone(&self.pf),
            },
        );
    }

    fn register_attack_damage(&mut self, worker: &Unit, enemy: &Unit) {
        let worker_type = &self.utt.unit_types[worker.type_id];
        let damage = (worker_type.min_damage + worker_type.max_damage) / 2;
        let entry = self.damages.entry(enemy.id).or_insert(0);
        *entry += damage;
        if *entry >= enemy.hitpoints {
            self.alive_enemies.retain(|id| *id != enemy.id);
        }
    }

    fn harvest_closest(&mut self, gs: &GameState, worker_id: u64) {
        let Some(worker) = gs.get_unit(worker_id) else {
            return;
        };
        let closest_resource = self.closest_unit(gs, worker, &self.my_closest_resources);
        let bases: Vec<u64> = self
            .my_bases
            .iter()
            .copied()
            .filter(|base_id| !self.base_has_enough_harvester(*base_id))
            .collect();
        let closest_base = self.closest_unit(gs, worker, &bases);
        let Some(closest_base_id) = closest_base else {
            // `harvestScore` returns MAX_VALUE in this case, so the caller
            // never selects such a worker; guard the Java NPE anyway.
            return;
        };
        self.harvesting.insert(worker.id, closest_base_id);
        let base = gs.get_unit(closest_base_id);
        self.put_action(
            worker.id,
            CoacAction::Standard(AbstractAction::Harvest {
                unit: worker.slot,
                target: closest_resource
                    .and_then(|id| gs.get_unit(id))
                    .map(|u| u.slot),
                base: base.map(|u| u.slot),
                pf: Rc::clone(&self.pf),
            }),
        );
    }

    fn harvest_score(&self, gs: &GameState, worker: &Unit) -> i32 {
        let closest_resource = self.closest_unit(gs, worker, &self.my_closest_resources);
        let bases: Vec<u64> = self
            .my_bases
            .iter()
            .copied()
            .filter(|base_id| !self.base_has_enough_harvester(*base_id))
            .collect();
        let closest_base = self.closest_unit(gs, worker, &bases);
        let (Some(base_id), Some(resource_id)) = (closest_base, closest_resource) else {
            return i32::MAX;
        };
        let (Some(base), Some(resource)) = (gs.get_unit(base_id), gs.get_unit(resource_id)) else {
            return i32::MAX;
        };
        distance_unit_unit(worker, base) + distance_unit_unit(worker, resource)
    }

    fn base_has_enough_harvester(&self, base_id: u64) -> bool {
        self.harvesting
            .values()
            .filter(|assigned_base| **assigned_base == base_id)
            .count()
            >= 2
    }

    /// Java `Stream.min` keeps the first element on ties.
    fn closest_unit(&self, gs: &GameState, origin: &Unit, units: &[u64]) -> Option<u64> {
        let mut best: Option<(i32, u64)> = None;
        for unit_id in units {
            let Some(unit) = gs.get_unit(*unit_id) else {
                continue;
            };
            let distance = distance_unit_unit(origin, unit);
            if best.is_none_or(|(best_distance, _)| distance < best_distance) {
                best = Some((distance, *unit_id));
            }
        }
        best.map(|(_, id)| id)
    }

    /// Java `Stream.max` keeps the first element on ties.
    fn best_to_attack(&self, gs: &GameState, worker: &Unit, enemies: &[u64]) -> Option<u64> {
        let mut best: Option<u64> = None;
        for enemy_id in enemies {
            if gs.get_unit(*enemy_id).is_none() {
                continue;
            }
            let Some(current) = best else {
                best = Some(*enemy_id);
                continue;
            };
            if self.compare_attack_target(gs, worker, current, *enemy_id)
                == std::cmp::Ordering::Less
            {
                best = Some(*enemy_id);
            }
        }
        best
    }

    /// Ordering used by Java's `Stream.max` comparator in `bestToAttack`.
    fn compare_attack_target(
        &self,
        gs: &GameState,
        worker: &Unit,
        a_id: u64,
        b_id: u64,
    ) -> std::cmp::Ordering {
        let (Some(a), Some(b)) = (gs.get_unit(a_id), gs.get_unit(b_id)) else {
            return std::cmp::Ordering::Equal;
        };
        let worker_min_damage = self.utt.unit_types[worker.type_id].min_damage;
        let a_remaining =
            a.hitpoints - self.damages.get(&a.id).copied().unwrap_or(0) - worker_min_damage;
        let b_remaining =
            b.hitpoints - self.damages.get(&b.id).copied().unwrap_or(0) - worker_min_damage;
        if a_remaining <= 0 && b_remaining <= 0 {
            return (a_remaining - b_remaining).cmp(&0);
        }
        if a_remaining <= 0 {
            return std::cmp::Ordering::Greater;
        }
        if b_remaining <= 0 {
            return std::cmp::Ordering::Less;
        }
        (-distance_unit_unit(worker, a) + distance_unit_unit(worker, b)).cmp(&0)
    }

    /// Java `Comparator.comparing` over `nextPos`, first minimum on ties.
    fn closest_unit_after_move(&self, gs: &GameState, origin: &Unit, units: &[u64]) -> Option<u64> {
        let mut best: Option<(i32, u64)> = None;
        for unit_id in units {
            let Some(unit) = gs.get_unit(*unit_id) else {
                continue;
            };
            let distance = distance_unit_position(origin, next_pos(gs, unit));
            if best.is_none_or(|(best_distance, _)| distance < best_distance) {
                best = Some((distance, *unit_id));
            }
        }
        best.map(|(_, id)| id)
    }

    fn will_be_move_before_attack(&self, gs: &GameState, unit: &Unit, enemy_id: u64) -> bool {
        let Some(enemy) = gs.get_unit(enemy_id) else {
            return false;
        };
        let Some(assignment) = gs.get_action_assignment(enemy) else {
            return false;
        };
        if assignment.action.action_type != TYPE_MOVE {
            return false;
        }
        let eta = assignment.action.eta(enemy, &self.utt) - (gs.get_time() - assignment.time);
        eta <= attack_time(gs, unit)
    }

    fn train(&mut self, gs: &GameState, unit_id: u64, type_id: UnitTypeId) {
        let Some(unit) = gs.get_unit(unit_id).cloned() else {
            return;
        };
        if gs.get_action_assignment(&unit).is_some() {
            return;
        }
        let cost = self.utt.unit_types[type_id].cost;
        if self.player_resources(gs) - self.resource_used < cost {
            return;
        }
        self.resource_used += cost;

        // Java order: UP, DOWN, LEFT, RIGHT.
        let directions = [
            DIRECTION_UP,
            DIRECTION_DOWN,
            DIRECTION_LEFT,
            DIRECTION_RIGHT,
        ];
        let mut best_direction = directions[0];
        let mut best_score = self.score_train_direction(gs, &unit, best_direction);
        for direction in directions.into_iter().skip(1) {
            let score = self.score_train_direction(gs, &unit, direction);
            if score > best_score {
                best_score = score;
                best_direction = direction;
            }
        }
        if best_score == i32::MIN {
            return;
        }
        self.put_action(
            unit.id,
            CoacAction::TrainDirection {
                unit: unit.slot,
                type_id,
                direction: best_direction,
                completed: false,
            },
        );
    }

    fn score_train_direction(&self, gs: &GameState, unit: &Unit, direction: i32) -> i32 {
        let new_x = unit.x + crate::action::DIRECTION_OFFSET_X[direction as usize];
        let new_y = unit.y + crate::action::DIRECTION_OFFSET_Y[direction as usize];
        let pos = Position::new(new_x, new_y);
        if !is_valid_pos(gs.pgs(), pos) || !gs.free(new_x, new_y) {
            return i32::MIN;
        }
        let Some(enemy_id) = self.closest_unit(gs, unit, &self.enemies) else {
            // Java would NPE here; the game always has at least an enemy base.
            return i32::MIN;
        };
        let Some(enemy) = gs.get_unit(enemy_id) else {
            return i32::MIN;
        };
        -distance_unit_position(enemy, pos)
    }

    fn translate_actions_wait1(&mut self, player: i32, gs: &GameState) -> PlayerAction {
        let pgs = gs.pgs();
        // The state is immutable during the decision, so the resource usage of
        // already-issued actions is computed once and reused for every
        // action-validity check.
        let base_usage = gs.get_resource_usage();
        let mut desires: Vec<(Unit, UnitAction, ResourceUsage)> = Vec::new();
        let mut usage = ResourceUsage::default();
        let rng = self.rng.get_mut();

        let mut index = 0;
        while index < self.actions.len() {
            let unit_id = self.actions[index].0;
            let Some(unit) = gs.get_unit(unit_id) else {
                self.actions.remove(index);
                continue;
            };
            if self.actions[index].1.completed(gs) {
                self.actions.remove(index);
                continue;
            }
            if gs.get_action_assignment(unit).is_none() {
                let action = self.actions[index]
                    .1
                    .execute(gs, &mut usage, &base_usage, rng);
                if let Some(action) = action {
                    let resource_usage = action.resource_usage(unit, pgs, gs.utt());
                    usage.merge(&resource_usage);
                    desires.push((unit.clone(), action, resource_usage));
                }
            }
            index += 1;
        }

        let mut player_action = PlayerAction::new();
        player_action.set_resource_usage(base_usage);
        for (unit, action, resource_usage) in desires {
            if player_action.consistent_with(&resource_usage, pgs) {
                player_action.add_unit_action(unit, action);
                player_action.r.merge(&resource_usage);
            }
        }
        // `AbstractionLayerAIWait1` uses wait 1, not the shared layer's 10.
        player_action.fill_with_nones(gs, player, 1);
        player_action
    }
}

impl AI for CoacAI {
    fn reset(&mut self) {
        // Jar `CoacAI.reset()`: super.reset() plus the Coac-specific fields.
        self.actions.clear();
        self.harvesting.clear();
        self.attack_all = false;
        self.was_separated = false;
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.utt = utt.clone();
        self.resolve_unit_types();
        // The Rust equivalence driver uses this where Java calls `reset()`.
        self.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.player = player;
        self.enemy_player = if player == 0 { 1 } else { 0 };

        if self.my_workers_combat.is_none() {
            let hash = java_pgs_hash(gs);
            self.map = if hash == SPECIAL_MAP_HASH {
                SPECIAL_MAP.to_string()
            } else {
                String::new()
            };
        }

        self.init(gs);

        if self.player_resources(gs) == 0 && self.resources.is_empty() {
            self.attack_all = true;
        }
        let enemy_combat_score: i32 = self
            .enemy_combat_units
            .iter()
            .filter_map(|id| gs.get_unit(*id))
            .map(|unit| self.utt.unit_types[unit.type_id].cost)
            .sum();
        let my_combat_score: i32 = self
            .my_combat_units
            .iter()
            .chain(self.my_combat_units_busy.iter())
            .filter_map(|id| gs.get_unit(*id))
            .map(|unit| self.utt.unit_types[unit.type_id].cost)
            .sum();
        self.attack_with_combat = my_combat_score - 4 > enemy_combat_score;

        self.compute_workers_action(gs);
        if self.map == SPECIAL_MAP {
            self.compute_barracks_action_16x16a(gs);
        } else {
            self.compute_barracks_action(gs);
        }
        self.compute_bases_action(gs);
        self.compute_combat_units_action(gs);

        Ok(self.translate_actions_wait1(player, gs))
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_coac())
    }

    fn name(&self) -> &'static str {
        "CoacAI"
    }
}

fn attack_range(gs: &GameState, unit: &Unit) -> i32 {
    gs.utt().unit_types[unit.type_id].attack_range
}

fn attack_time(gs: &GameState, unit: &Unit) -> i32 {
    gs.utt().unit_types[unit.type_id].attack_time
}

fn move_time(gs: &GameState, unit: &Unit) -> i32 {
    gs.utt().unit_types[unit.type_id].move_time
}

fn enemy_is_in_range_attack(gs: &GameState, unit: &Unit, enemy: &Unit) -> bool {
    square_dist_unit(unit, enemy) <= attack_range(gs, unit) as f64
}

fn square_dist_unit(a: &Unit, b: &Unit) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    ((dx * dx + dy * dy) as f64).sqrt()
}

fn square_dist_position(unit: &Unit, pos: &Position) -> f64 {
    let dx = pos.x - unit.x;
    let dy = pos.y - unit.y;
    ((dx * dx + dy * dy) as f64).sqrt()
}

fn distance_unit_unit(a: &Unit, b: &Unit) -> i32 {
    (a.x - b.x).abs() + (a.y - b.y).abs()
}

fn distance_unit_position(unit: &Unit, pos: Position) -> i32 {
    (unit.x - pos.x).abs() + (unit.y - pos.y).abs()
}

fn distance_position_position(a: &Position, b: &Position) -> i32 {
    (a.x - b.x).abs() + (a.y - b.y).abs()
}

fn is_valid_pos(pgs: &PhysicalGameState, pos: Position) -> bool {
    pos.x < pgs.width() && pos.x >= 0 && pos.y < pgs.height() && pos.y >= 0
}

fn is_free_pos(pgs: &PhysicalGameState, pos: Position) -> bool {
    if pgs.get_terrain(pos.x, pos.y) == TERRAIN_WALL {
        return false;
    }
    pgs.get_unit_at(pos.x, pos.y).is_none()
}

fn next_pos(gs: &GameState, target: &Unit) -> Position {
    if let Some(action) = gs.get_unit_action(target) {
        if action.action_type == TYPE_MOVE
            && action.parameter != crate::action::DIRECTION_NONE
            && (0..4).contains(&action.parameter)
        {
            return Position::new(
                target.x + crate::action::DIRECTION_OFFSET_X[action.parameter as usize],
                target.y + crate::action::DIRECTION_OFFSET_Y[action.parameter as usize],
            );
        }
    }
    Position::new(target.x, target.y)
}

fn centroid(gs: &GameState, units: &[u64]) -> Position {
    let mut x = 0;
    let mut y = 0;
    let mut count = 0;
    for unit_id in units {
        if let Some(unit) = gs.get_unit(*unit_id) {
            x += unit.x;
            y += unit.y;
            count += 1;
        }
    }
    Position::new(x / count, y / count)
}

fn harvest_or_return_direction(unit: &Unit, target: &Unit) -> Option<i32> {
    if target.x == unit.x && target.y == unit.y - 1 {
        Some(DIRECTION_UP)
    } else if target.x == unit.x + 1 && target.y == unit.y {
        Some(DIRECTION_RIGHT)
    } else if target.x == unit.x && target.y == unit.y + 1 {
        Some(DIRECTION_DOWN)
    } else if target.x == unit.x - 1 && target.y == unit.y {
        Some(DIRECTION_LEFT)
    } else {
        None
    }
}

/// Corrected Coac variant (`CoacAIFixed`).
///
/// Only clear bugs are corrected:
///
/// - barracks build positions respect terrain and pending move/produce
///   reservations (`GameState::free`), instead of only current unit positions;
/// - a harvesting worker whose assigned base dies completes its
///   `HarvestReturn` instead of walking to the stale coordinates forever.
///
/// Strategy quirks (`isBaseSeparated`'s `pos`/`p` mix-up, the discarded
/// `moveAwayFrom`, `TrainDirection` completion after an illegal direction, and
/// the `<= 8` double-train booking) are retained, matching the faithful port.
pub struct CoacAIFixed {
    inner: CoacAI,
}

impl CoacAIFixed {
    pub fn new(utt: &UnitTypeTable) -> Self {
        Self::with_seed(utt, 0)
    }

    pub fn with_seed(utt: &UnitTypeTable, seed: i64) -> Self {
        Self {
            inner: CoacAI::new_fixed_with_seed(utt, seed),
        }
    }
}

impl AI for CoacAIFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.inner.reset_with_utt(utt);
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            inner: self.inner.clone_coac(),
        })
    }

    fn name(&self) -> &'static str {
        "CoacAI"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        self.inner.get_parameters()
    }
}

/// Java `String.hashCode` of `PhysicalGameState.toString()`.
fn java_pgs_hash(gs: &GameState) -> i32 {
    let pgs = gs.pgs();
    let mut text = String::from("PhysicalGameState:\n");
    for player in &pgs.players {
        text.push_str(&format!("  player {}({})\n", player.id, player.resources));
    }
    for unit in &pgs.units {
        let type_name = &gs.utt().unit_types[unit.type_id].name;
        text.push_str(&format!(
            "  {}({})({}, ({},{}), {}, {})\n",
            type_name, unit.id, unit.player, unit.x, unit.y, unit.hitpoints, unit.resources
        ));
    }
    let mut hash: i32 = 0;
    for character in text.encode_utf16() {
        hash = hash.wrapping_mul(31).wrapping_add(character as i32);
    }
    hash
}

#[cfg(test)]
mod fixed_tests {
    use super::*;
    use crate::units::Player;

    #[test]
    fn fixed_harvest_return_completes_when_the_base_dies() {
        let utt = UnitTypeTable::new(1, 1);
        let worker = utt.index_of_name("Worker").unwrap();
        let resource = utt.index_of_name("Resource").unwrap();
        let base = utt.index_of_name("Base").unwrap();
        let mut pgs = PhysicalGameState::new(8, 8);
        pgs.add_player(Player::new(0, 0)).unwrap();
        pgs.add_player(Player::new(1, 0)).unwrap();
        let harvester = Unit::new(0, worker, 1, 1, 1, 1);
        pgs.add_unit(harvester.clone()).unwrap();
        let resource_unit = Unit::new(-1, resource, 1, 0, 0, 20);
        pgs.add_unit(resource_unit.clone()).unwrap();
        let base_unit = Unit::new(0, base, 10, 2, 2, 0);
        pgs.add_unit(base_unit.clone()).unwrap();

        let mut gs = GameState::new(pgs, utt);
        let harvester = gs
            .get_units()
            .iter()
            .find(|u| u.id == harvester.id)
            .unwrap()
            .clone();
        let resource_unit = gs
            .get_units()
            .iter()
            .find(|u| u.id == resource_unit.id)
            .unwrap()
            .clone();
        let base_unit = gs
            .get_units()
            .iter()
            .find(|u| u.id == base_unit.id)
            .unwrap()
            .clone();

        // The base dies while the worker is carrying resources.
        gs.pgs_mut().remove_unit(base_unit.slot);

        let action = |fixed| CoacAction::HarvestReturn {
            unit: harvester.slot,
            target: Some(UnitMemory::new(&resource_unit)),
            base: Some(UnitMemory::new(&base_unit)),
            pf: shared_path_finder(AStarPathFinder::default()),
            fixed,
        };
        assert!(
            !action(false).completed(&gs),
            "Java keeps returning to the stale base coordinates"
        );
        assert!(
            action(true).completed(&gs),
            "the fixed variant abandons a dead base"
        );
    }
}
