//! Abstraction layer (`ai.abstraction`).
//!
//! Abstract actions are keyed by stable unit slot, which is the Rust equivalent
//! of Java's object-identity `HashMap<Unit, AbstractAction>`. The high-level
//! actions are the same: move, train, build, harvest, attack and idle.

pub mod crush;
mod defense_base;
pub mod partial_observability;
mod rush_base;
pub mod strategies;
pub mod worker_rush_plus_plus;

pub use crush::{
    CRangedTacticAction, CRush_V1, CRush_V1Fixed, CRush_V2, CRush_V2Fixed, RangedAttackAction,
};
pub use partial_observability::{
    POHeavyRush, POHeavyRushFixed, POLightRush, POLightRushFixed, PORangedRush, PORangedRushFixed,
    POWorkerRush, POWorkerRushFixed,
};
pub use strategies::{
    EMRDeterministico, EconomyMilitaryRush, EconomyRush, EconomyRushBurster, HeavyDefense,
    HeavyDefenseFixed, HeavyRush, HeavyRushFixed, LightDefense, LightDefenseFixed, LightRush,
    LightRushFixed, RangedDefense, RangedDefenseFixed, RangedRush, RangedRushFixed,
    SimpleEconomyRush, WorkerDefense, WorkerDefenseFixed, WorkerRush, WorkerRushFixed,
};
pub use worker_rush_plus_plus::{WorkerRushPlusPlus, WorkerRushPlusPlusFixed};

use std::cell::RefCell;
use std::rc::Rc;

use crate::action::{
    PlayerAction, ResourceUsage, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_OFFSET_X,
    DIRECTION_OFFSET_Y, DIRECTION_RIGHT, DIRECTION_UP, TYPE_HARVEST, TYPE_MOVE, TYPE_PRODUCE,
    TYPE_RETURN,
};
use crate::pathfinding::PathFinder;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId};

pub type SharedPathFinder = Rc<RefCell<Box<dyn PathFinder>>>;

pub fn shared_path_finder<P: PathFinder + 'static>(finder: P) -> SharedPathFinder {
    Rc::new(RefCell::new(Box::new(finder)))
}

/// A Java `Unit` reference captured by an abstract action.
///
/// Java's `CRanged_Tactic` and `RangedAttack` keep `Unit` object pointers for
/// their target/home/enemy-base/barracks roles. Those objects stay non-null
/// even after the unit dies (with its last coordinates), while Rust's action
/// layer addresses units by stable slot. `UnitMemory` resolves the live unit
/// when the slot still exists and falls back to the captured last state, which
/// reproduces Java's stale-pointer behavior for dead immobile buildings.
#[derive(Clone, Debug)]
pub struct UnitMemory {
    pub slot: u64,
    pub last: Unit,
}

impl UnitMemory {
    pub fn new(unit: &Unit) -> Self {
        UnitMemory {
            slot: unit.slot,
            last: unit.clone(),
        }
    }

    pub fn resolve<'a>(&'a self, gs: &'a GameState) -> &'a Unit {
        gs.pgs().get_unit_by_slot(self.slot).unwrap_or(&self.last)
    }

    pub fn is_alive(&self, gs: &GameState) -> bool {
        gs.pgs().get_unit_by_slot(self.slot).is_some()
    }
}

/// Java `GameState.isUnitActionAllowed` with a precomputed base resource usage.
///
/// `base` must equal `gs.get_resource_usage()`. A controller can compute that
/// once per decision because the game state is immutable while it decides; the
/// stock `GameState::is_unit_action_allowed` rescans every unit and rebuilds a
/// `ResourceUsage` for each of its assignments on every call.
pub fn is_action_allowed_with(
    gs: &GameState,
    unit: &Unit,
    action: &UnitAction,
    base: &ResourceUsage,
) -> bool {
    let pgs = gs.pgs();
    let width = pgs.width();
    match action.action_type {
        TYPE_MOVE => {
            let x2 = unit.x + DIRECTION_OFFSET_X[action.parameter as usize];
            let y2 = unit.y + DIRECTION_OFFSET_Y[action.parameter as usize];
            if x2 < 0
                || y2 < 0
                || x2 >= width
                || y2 >= pgs.height()
                || pgs.get_terrain(x2, y2) == crate::pgs::TERRAIN_WALL
                || pgs.get_unit_at(x2, y2).is_some()
            {
                return false;
            }
            // `UnitAction.resourceUsage` for a move: the destination cell.
            !base.positions_used.contains(&((x2 + y2 * width) as usize))
        }
        TYPE_PRODUCE => {
            let type_id = action.unit_type.expect("produce action without unit type");
            let cost = gs.utt().unit_types[type_id].cost;
            let mut pos = unit.x + unit.y * width;
            match action.parameter {
                DIRECTION_UP => pos -= width,
                DIRECTION_RIGHT => pos += 1,
                DIRECTION_DOWN => pos += width,
                DIRECTION_LEFT => pos -= 1,
                _ => {}
            }
            if base.positions_used.contains(&(pos.max(0) as usize)) {
                return false;
            }
            // `ResourceUsage::consistent_with` skips zero resource entries.
            if cost == 0 {
                return true;
            }
            let player = unit.player as usize;
            let total = base.resources_used[player] + cost;
            let available = pgs.players.get(player).map(|p| p.resources).unwrap_or(0);
            !(total > 0 && total > available)
        }
        _ => true,
    }
}

/// `is_unit_action_allowed`, using the cached base usage when available.
fn allowed(gs: &GameState, unit: &Unit, action: &UnitAction, base: Option<&ResourceUsage>) -> bool {
    match base {
        Some(base) => is_action_allowed_with(gs, unit, action, base),
        None => gs.is_unit_action_allowed(unit, action),
    }
}

/// High-level action. A `None` target means "use the nearest currently valid
/// target", as in Java's `Harvest` with `null` fields.
#[derive(Clone)]
pub enum AbstractAction {
    Move {
        unit: u64,
        x: i32,
        y: i32,
        pf: SharedPathFinder,
    },
    Train {
        unit: u64,
        type_id: UnitTypeId,
        completed: bool,
    },
    Build {
        unit: u64,
        type_id: UnitTypeId,
        x: i32,
        y: i32,
        pf: SharedPathFinder,
    },
    Harvest {
        unit: u64,
        target: Option<u64>,
        base: Option<u64>,
        pf: SharedPathFinder,
    },
    Attack {
        unit: u64,
        target: u64,
        pf: SharedPathFinder,
    },
    Idle {
        unit: u64,
    },
    /// `ai.abstraction.cRush.CRanged_Tactic`.
    CRangedTactic(crush::CRangedTacticAction),
    /// `ai.abstraction.cRush.RangedAttack`.
    CRangedAttack(crush::RangedAttackAction),
}

impl AbstractAction {
    pub fn unit_slot(&self) -> u64 {
        match self {
            AbstractAction::Move { unit, .. }
            | AbstractAction::Train { unit, .. }
            | AbstractAction::Build { unit, .. }
            | AbstractAction::Harvest { unit, .. }
            | AbstractAction::Attack { unit, .. }
            | AbstractAction::Idle { unit } => *unit,
            AbstractAction::CRangedTactic(action) => action.unit,
            AbstractAction::CRangedAttack(action) => action.unit,
        }
    }

    pub fn set_unit_slot(&mut self, slot: u64) {
        match self {
            AbstractAction::Move { unit, .. }
            | AbstractAction::Train { unit, .. }
            | AbstractAction::Build { unit, .. }
            | AbstractAction::Harvest { unit, .. }
            | AbstractAction::Attack { unit, .. }
            | AbstractAction::Idle { unit } => *unit = slot,
            AbstractAction::CRangedTactic(action) => action.unit = slot,
            AbstractAction::CRangedAttack(action) => action.unit = slot,
        }
    }

    pub fn completed(&self, gs: &GameState) -> bool {
        let pgs = gs.pgs();
        match self {
            AbstractAction::Move { unit, x, y, .. } => pgs
                .get_unit_by_slot(*unit)
                .is_some_and(|u| u.x == *x && u.y == *y),
            AbstractAction::Train { completed, .. } => *completed,
            AbstractAction::Build { x, y, .. } => pgs.get_unit_at(*x, *y).is_some(),
            AbstractAction::Harvest {
                unit, target, base, ..
            } => {
                let Some(unit) = pgs.get_unit_by_slot(*unit) else {
                    return true;
                };
                if unit.resources > 0 {
                    base.is_none_or(|slot| pgs.get_unit_by_slot(slot).is_none())
                } else {
                    target.is_none_or(|slot| pgs.get_unit_by_slot(slot).is_none())
                }
            }
            AbstractAction::Attack { target, .. } => pgs.get_unit_by_slot(*target).is_none(),
            AbstractAction::Idle { .. } => false,
            AbstractAction::CRangedTactic(action) => action.completed(gs),
            AbstractAction::CRangedAttack(action) => action.completed(gs),
        }
    }

    pub fn execute(&mut self, gs: &GameState, ru: &mut ResourceUsage) -> Option<UnitAction> {
        self.execute_with(gs, ru, None)
    }

    /// `execute` with an optional precomputed `gs.get_resource_usage()`.
    ///
    /// Passing `Some` preserves behavior exactly while avoiding a full unit
    /// scan (with one allocation per assigned unit) for each action-validity
    /// check.
    pub fn execute_with(
        &mut self,
        gs: &GameState,
        ru: &mut ResourceUsage,
        base: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        match self {
            AbstractAction::Move { unit, x, y, pf } => {
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                let target = *x + *y * gs.pgs().width();
                let action = pf
                    .borrow_mut()
                    .find_path(&unit, target as usize, gs, Some(ru))?;
                allowed(gs, &unit, &action, base).then_some(action)
            }
            AbstractAction::Train {
                unit,
                type_id,
                completed,
            } => {
                *completed = true;
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                let unit_type = gs.utt().get_unit_type(*type_id)?;
                let pgs = gs.pgs();
                let mut best_direction = -1;
                let mut best_score = -1;
                for (direction, x, y) in [
                    (DIRECTION_UP, unit.x, unit.y - 1),
                    (DIRECTION_RIGHT, unit.x + 1, unit.y),
                    (DIRECTION_DOWN, unit.x, unit.y + 1),
                    (DIRECTION_LEFT, unit.x - 1, unit.y),
                ] {
                    if x < 0 || y < 0 || x >= pgs.width() || y >= pgs.height() || !gs.free(x, y) {
                        continue;
                    }
                    let score = train_score(x, y, unit_type.can_harvest, unit.player, gs);
                    if best_direction == -1 || score > best_score {
                        best_score = score;
                        best_direction = direction;
                    }
                }
                if best_direction == -1 {
                    return None;
                }
                let action = UnitAction::with_unit_type(TYPE_PRODUCE, best_direction, *type_id);
                allowed(gs, &unit, &action, base).then_some(action)
            }
            AbstractAction::Build {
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
                    return allowed(gs, &unit, &action, base).then_some(action);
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
                }?;
                let action = UnitAction::with_unit_type(TYPE_PRODUCE, direction, *type_id);
                allowed(gs, &unit, &action, base).then_some(action)
            }
            AbstractAction::Harvest {
                unit,
                target,
                base: harvest_base,
                pf,
            } => {
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                let (target, direction_type) = if unit.resources == 0 {
                    let target = target.and_then(|slot| gs.pgs().get_unit_by_slot(slot))?;
                    (target, TYPE_HARVEST)
                } else {
                    let target = harvest_base.and_then(|slot| gs.pgs().get_unit_by_slot(slot))?;
                    (target, TYPE_RETURN)
                };
                let target_position = target.x + target.y * gs.pgs().width();
                if let Some(action) = pf.borrow_mut().find_path_to_adjacent_position(
                    &unit,
                    target_position as usize,
                    gs,
                    Some(ru),
                ) {
                    return allowed(gs, &unit, &action, base).then_some(action);
                }
                let direction = if target.x == unit.x && target.y == unit.y - 1 {
                    Some(DIRECTION_UP)
                } else if target.x == unit.x + 1 && target.y == unit.y {
                    Some(DIRECTION_RIGHT)
                } else if target.x == unit.x && target.y == unit.y + 1 {
                    Some(DIRECTION_DOWN)
                } else if target.x == unit.x - 1 && target.y == unit.y {
                    Some(DIRECTION_LEFT)
                } else {
                    None
                }?;
                let action = UnitAction::with_parameter(direction_type, direction);
                allowed(gs, &unit, &action, base).then_some(action)
            }
            AbstractAction::Attack { unit, target, pf } => {
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                let target = gs.pgs().get_unit_by_slot(*target)?.clone();
                let dx = target.x - unit.x;
                let dy = target.y - unit.y;
                let attack_range = gs.utt().get_unit_type(unit.type_id)?.attack_range;
                if dx * dx + dy * dy <= attack_range * attack_range {
                    return Some(UnitAction::attack_location(target.x, target.y));
                }
                let target_position = target.x + target.y * gs.pgs().width();
                let action = pf.borrow_mut().find_path_to_position_in_range(
                    &unit,
                    target_position as usize,
                    attack_range,
                    gs,
                    Some(ru),
                )?;
                allowed(gs, &unit, &action, base).then_some(action)
            }
            AbstractAction::Idle { unit } => {
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                let unit_type = gs.utt().get_unit_type(unit.type_id)?;
                if !unit_type.can_attack {
                    return None;
                }
                for target in &gs.pgs().units {
                    if target.player < 0 || target.player == unit.player {
                        continue;
                    }
                    let dx = target.x - unit.x;
                    let dy = target.y - unit.y;
                    if dx * dx + dy * dy <= unit_type.attack_range * unit_type.attack_range {
                        return Some(UnitAction::attack_location(target.x, target.y));
                    }
                }
                None
            }
            AbstractAction::CRangedTactic(action) => action.execute_with(gs, ru, base),
            AbstractAction::CRangedAttack(action) => action.execute_with(gs, ru, base),
        }
    }
}

fn train_score(x: i32, y: i32, can_harvest: bool, player: i32, gs: &GameState) -> i32 {
    let mut distance = 0;
    let mut first = true;
    for unit in &gs.pgs().units {
        let relevant = if can_harvest {
            gs.utt()
                .get_unit_type(unit.type_id)
                .is_some_and(|t| t.is_resource)
        } else {
            unit.player >= 0 && unit.player != player
        };
        if !relevant {
            continue;
        }
        let d = (unit.x - x).abs() + (unit.y - y).abs();
        if first || d < distance {
            distance = d;
            first = false;
        }
    }
    -distance
}

/// Java's ring search shared by the faithful and corrected
/// `findBuildingPosition` variants.
fn search_building_position<F>(
    reserved: &[usize],
    desired_x: i32,
    desired_y: i32,
    width: i32,
    height: i32,
    is_free: F,
) -> i32
where
    F: Fn(i32, i32) -> bool,
{
    for l in 1..height.max(width) {
        for side in 0..4 {
            match side {
                0 => {
                    let y = desired_y - l;
                    if y < 0 {
                        continue;
                    }
                    for dx in -l..=l {
                        let x = desired_x + dx;
                        if x < 0 || x >= width {
                            continue;
                        }
                        let pos = (x + y * width) as usize;
                        if !reserved.contains(&pos) && is_free(x, y) {
                            return pos as i32;
                        }
                    }
                }
                1 => {
                    let x = desired_x + l;
                    if x >= width {
                        continue;
                    }
                    for dy in -l..=l {
                        let y = desired_y + dy;
                        if y < 0 || y >= height {
                            continue;
                        }
                        let pos = (x + y * width) as usize;
                        if !reserved.contains(&pos) && is_free(x, y) {
                            return pos as i32;
                        }
                    }
                }
                2 => {
                    let y = desired_y + l;
                    if y >= height {
                        continue;
                    }
                    for dx in -l..=l {
                        let x = desired_x + dx;
                        if x < 0 || x >= width {
                            continue;
                        }
                        let pos = (x + y * width) as usize;
                        if !reserved.contains(&pos) && is_free(x, y) {
                            return pos as i32;
                        }
                    }
                }
                3 => {
                    let x = desired_x - l;
                    if x < 0 {
                        continue;
                    }
                    for dy in -l..=l {
                        let y = desired_y + dy;
                        if y < 0 || y >= height {
                            continue;
                        }
                        let pos = (x + y * width) as usize;
                        if !reserved.contains(&pos) && is_free(x, y) {
                            return pos as i32;
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
    }
    -1
}

/// Java's `AbstractionLayerAI`.
pub struct AbstractionLayerAI {
    /// Insertion-ordered, matching Java's `LinkedHashMap<Unit, AbstractAction>`.
    pub actions: Vec<(u64, AbstractAction)>,
    pub pf: SharedPathFinder,
}

impl AbstractionLayerAI {
    pub fn new<P: PathFinder + 'static>(pf: P) -> Self {
        Self {
            actions: Vec::new(),
            pf: shared_path_finder(pf),
        }
    }

    pub fn from_boxed(pf: Box<dyn PathFinder>) -> Self {
        Self {
            actions: Vec::new(),
            pf: Rc::new(RefCell::new(pf)),
        }
    }

    pub fn with_shared_path_finder(pf: SharedPathFinder) -> Self {
        Self {
            actions: Vec::new(),
            pf,
        }
    }

    pub fn reset(&mut self) {
        self.actions.clear();
    }

    /// Insert or replace the abstract action for a unit slot. Exposed for the
    /// custom `CRanged_Tactic`/`RangedAttack` actions.
    pub fn put_action(&mut self, unit_slot: u64, action: AbstractAction) {
        if let Some((_, existing)) = self.actions.iter_mut().find(|(slot, _)| *slot == unit_slot) {
            *existing = action;
        } else {
            self.actions.push((unit_slot, action));
        }
    }

    pub fn get_abstract_action(&self, unit_slot: u64) -> Option<&AbstractAction> {
        self.actions
            .iter()
            .find(|(slot, _)| *slot == unit_slot)
            .map(|(_, action)| action)
    }

    pub fn move_to(&mut self, unit: &Unit, x: i32, y: i32) {
        self.put_action(
            unit.slot,
            AbstractAction::Move {
                unit: unit.slot,
                x,
                y,
                pf: Rc::clone(&self.pf),
            },
        );
    }

    pub fn train(&mut self, unit: &Unit, type_id: UnitTypeId) {
        self.put_action(
            unit.slot,
            AbstractAction::Train {
                unit: unit.slot,
                type_id,
                completed: false,
            },
        );
    }

    pub fn build(&mut self, unit: &Unit, type_id: UnitTypeId, x: i32, y: i32) {
        self.put_action(
            unit.slot,
            AbstractAction::Build {
                unit: unit.slot,
                type_id,
                x,
                y,
                pf: Rc::clone(&self.pf),
            },
        );
    }

    pub fn harvest(&mut self, unit: &Unit, target: Option<u64>, base: Option<u64>) {
        self.put_action(
            unit.slot,
            AbstractAction::Harvest {
                unit: unit.slot,
                target,
                base,
                pf: Rc::clone(&self.pf),
            },
        );
    }

    pub fn attack(&mut self, unit: &Unit, target: u64) {
        self.put_action(
            unit.slot,
            AbstractAction::Attack {
                unit: unit.slot,
                target,
                pf: Rc::clone(&self.pf),
            },
        );
    }

    pub fn idle(&mut self, unit: &Unit) {
        self.put_action(unit.slot, AbstractAction::Idle { unit: unit.slot });
    }

    pub fn translate_actions(&mut self, player: i32, gs: &GameState) -> PlayerAction {
        let pgs = gs.pgs();
        // `gs` is immutable while the controller decides, so the resource usage
        // of already-issued unit actions can be computed once and reused for
        // every action-validity check instead of once per check.
        let base_usage = gs.get_resource_usage();
        let mut desires: Vec<(Unit, UnitAction, ResourceUsage)> = Vec::new();
        let mut usage = ResourceUsage::default();
        let mut index = 0;
        while index < self.actions.len() {
            let slot = self.actions[index].0;
            let Some(unit) = pgs.get_unit_by_slot(slot) else {
                self.actions.remove(index);
                continue;
            };
            if self.actions[index].1.completed(gs) {
                self.actions.remove(index);
                continue;
            }
            if gs.get_action_assignment(unit).is_none() {
                if let Some(action) =
                    self.actions[index]
                        .1
                        .execute_with(gs, &mut usage, Some(&base_usage))
                {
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
        player_action.fill_with_nones(gs, player, 10);
        player_action
    }

    pub fn find_building_position(
        &self,
        reserved: &[usize],
        desired_x: i32,
        desired_y: i32,
        pgs: &crate::pgs::PhysicalGameState,
    ) -> i32 {
        let free = pgs.get_all_free();
        search_building_position(
            reserved,
            desired_x,
            desired_y,
            pgs.width(),
            pgs.height(),
            |x, y| free[x as usize][y as usize],
        )
    }

    /// Corrected `findBuildingPosition` used by the `*Fixed` controllers.
    ///
    /// Java passes a `PhysicalGameState` to `findBuildingPosition`, so its
    /// `getAllFree()` only sees terrain and the *current* unit positions.
    /// Cells that another unit is already moving into or producing into are
    /// treated as free, and two workers can be assigned overlapping buildings.
    /// `GameState::get_all_free` also marks those pending move/produce
    /// destinations, which is the intent of `GameState.free`.
    pub fn find_building_position_fixed(
        &self,
        reserved: &[usize],
        desired_x: i32,
        desired_y: i32,
        gs: &GameState,
    ) -> i32 {
        let free = gs.get_all_free();
        let pgs = gs.pgs();
        search_building_position(
            reserved,
            desired_x,
            desired_y,
            pgs.width(),
            pgs.height(),
            |x, y| free[x as usize][y as usize],
        )
    }

    pub fn build_if_not_already_building(
        &mut self,
        unit: &Unit,
        type_id: UnitTypeId,
        desired_x: i32,
        desired_y: i32,
        reserved: &mut Vec<usize>,
        pgs: &crate::pgs::PhysicalGameState,
    ) -> bool {
        let already = matches!(
            self.get_abstract_action(unit.slot),
            Some(AbstractAction::Build { type_id: existing, .. }) if *existing == type_id
        );
        if already {
            return false;
        }
        let position = self.find_building_position(reserved, desired_x, desired_y, pgs);
        if position < 0 {
            return false;
        }
        let x = position % pgs.width();
        let y = position / pgs.width();
        self.build(unit, type_id, x, y);
        reserved.push(position as usize);
        true
    }

    /// Java `AbstractionLayerAI.buildIfNotAlreadyBuilding` verbatim.
    ///
    /// Unlike the older Rust helper above, this preserves the Java bug where a
    /// failed `findBuildingPosition` (`-1`) is still turned into a Build action
    /// at `(-1, 0)` and stored in the action map. That stale Build is not
    /// completed (no unit occupies `(-1, 0)`), so it blocks future retries for
    /// the same building type. Used by the verbatim cRush, PO and
    /// WorkerRushPlusPlus ports.
    pub fn java_build_if_not_already_building(
        &mut self,
        unit: &Unit,
        type_id: UnitTypeId,
        desired_x: i32,
        desired_y: i32,
        reserved: &mut Vec<usize>,
        pgs: &crate::pgs::PhysicalGameState,
    ) -> bool {
        let already = matches!(
            self.get_abstract_action(unit.slot),
            Some(AbstractAction::Build { type_id: existing, .. }) if *existing == type_id
        );
        if already {
            return false;
        }
        let position = self.find_building_position(reserved, desired_x, desired_y, pgs);
        let x = position % pgs.width();
        let y = position / pgs.width();
        self.build(unit, type_id, x, y);
        // Java stores the raw integer (-1). usize::MAX can never be a real
        // position, so it is an equivalent reserved sentinel.
        reserved.push(if position < 0 {
            usize::MAX
        } else {
            position as usize
        });
        true
    }

    /// Corrected `buildIfNotAlreadyBuilding` for the `*Fixed` controllers.
    ///
    /// Compared with [`Self::java_build_if_not_already_building`]:
    ///
    /// - the position search uses [`Self::find_building_position_fixed`], so
    ///   pending move/produce destinations count as occupied;
    /// - a failed search does not queue a `Build` at `(-1, 0)`, which in Java
    ///   is never completed and permanently blocks retries for that type.
    pub fn build_if_not_already_building_fixed(
        &mut self,
        unit: &Unit,
        type_id: UnitTypeId,
        desired_x: i32,
        desired_y: i32,
        reserved: &mut Vec<usize>,
        gs: &GameState,
    ) -> bool {
        let already = matches!(
            self.get_abstract_action(unit.slot),
            Some(AbstractAction::Build { type_id: existing, .. }) if *existing == type_id
        );
        if already {
            return false;
        }
        let position = self.find_building_position_fixed(reserved, desired_x, desired_y, gs);
        if position < 0 {
            return false;
        }
        let width = gs.pgs().width();
        let x = position % width;
        let y = position / width;
        self.build(unit, type_id, x, y);
        reserved.push(position as usize);
        true
    }
}
