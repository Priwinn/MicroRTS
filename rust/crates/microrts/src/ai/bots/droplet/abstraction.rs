//! The `GNS` abstraction layer used by `GNS.EconomyLightRush`.
//!
//! The GNS classes are copies of the stock `ai.abstraction` classes (from the
//! microRTS snapshot Droplet was built against), with two deliberate changes:
//!
//! * `Attack`, `Build`, `Harvest` and `Move` try random directions when their
//!   pathfinder fails (a new unseeded `java.util.Random` per call);
//! * `AbstractionLayerAI.findBuildingPosition` enumerates the positive side of
//!   each scan line first, then the negative side, instead of `-l..l`.
//!
//! `Train` and `Idle` are unchanged. The `GNS.Harvest.completed` check only
//! looks at the resource target, not at the base, even when the worker is
//! carrying resources; that quirk is preserved here.

use crate::action::{
    PlayerAction, ResourceUsage, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_RIGHT,
    DIRECTION_UP, TYPE_HARVEST, TYPE_MOVE, TYPE_PRODUCE, TYPE_RETURN,
};
use crate::ai::abstraction::{shared_path_finder, SharedPathFinder, UnitMemory};
use crate::ai::bots::droplet::fixes::DropletFixes;
use crate::pathfinding::PathFinder;
use crate::pgs::PhysicalGameState;
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId};

/// A `GNS.AbstractAction`.
#[derive(Clone)]
pub enum GnsAbstractAction {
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
        target: UnitMemory,
        base: UnitMemory,
        pf: SharedPathFinder,
    },
    Attack {
        unit: u64,
        target: UnitMemory,
        pf: SharedPathFinder,
    },
    Idle {
        unit: u64,
    },
}

impl GnsAbstractAction {
    pub fn unit_slot(&self) -> u64 {
        match self {
            GnsAbstractAction::Move { unit, .. }
            | GnsAbstractAction::Train { unit, .. }
            | GnsAbstractAction::Build { unit, .. }
            | GnsAbstractAction::Harvest { unit, .. }
            | GnsAbstractAction::Attack { unit, .. }
            | GnsAbstractAction::Idle { unit } => *unit,
        }
    }

    pub fn completed(&self, gs: &GameState) -> bool {
        self.completed_with_fixes(gs, DropletFixes::NONE)
    }

    pub fn completed_with_fixes(&self, gs: &GameState, fixes: DropletFixes) -> bool {
        let pgs = gs.pgs();
        match self {
            GnsAbstractAction::Move { unit, x, y, .. } => pgs
                .get_unit_by_slot(*unit)
                .is_some_and(|u| u.x == *x && u.y == *y),
            GnsAbstractAction::Train { completed, .. } => *completed,
            GnsAbstractAction::Build { x, y, .. } => {
                if fixes.failed_build_position && (*x < 0 || *y < 0) {
                    // A failed placement must not stay in the action map and
                    // block every later Build of the same type.
                    return true;
                }
                pgs.get_unit_at(*x, *y).is_some()
            }
            // GNS.Harvest only tests the resource target, even when returning.
            // The fixed action instead checks the return base while the worker
            // is carrying resources, so a dead base ends the stale pointer.
            GnsAbstractAction::Harvest {
                unit, target, base, ..
            } => {
                if fixes.harvest_stale_base {
                    let carrying = pgs
                        .get_unit_by_slot(*unit)
                        .is_some_and(|worker| worker.resources > 0);
                    if carrying {
                        !base.is_alive(gs)
                    } else {
                        !target.is_alive(gs)
                    }
                } else {
                    !target.is_alive(gs)
                }
            }
            GnsAbstractAction::Attack { target, .. } => !target.is_alive(gs),
            GnsAbstractAction::Idle { .. } => false,
        }
    }

    pub fn execute(
        &mut self,
        gs: &GameState,
        ru: &mut ResourceUsage,
        rng: &mut JavaRandom,
    ) -> Option<UnitAction> {
        self.execute_with_fixes(gs, ru, rng, DropletFixes::NONE)
    }

    pub fn execute_with_fixes(
        &mut self,
        gs: &GameState,
        ru: &mut ResourceUsage,
        rng: &mut JavaRandom,
        fixes: DropletFixes,
    ) -> Option<UnitAction> {
        match self {
            GnsAbstractAction::Move { unit, x, y, pf } => {
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                let target_position = *x + *y * gs.pgs().width();
                let action = pf.borrow_mut().find_path_to_position_in_range_raw(
                    &unit,
                    target_position,
                    0,
                    gs,
                    Some(ru),
                );
                if let Some(action) = action {
                    if gs.is_unit_action_allowed(&unit, &action) {
                        return Some(action);
                    }
                }
                random_move(gs, &unit, rng).into_option()
            }
            GnsAbstractAction::Train {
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
                let candidates = [
                    (DIRECTION_UP, unit.x, unit.y - 1),
                    (DIRECTION_RIGHT, unit.x + 1, unit.y),
                    (DIRECTION_DOWN, unit.x, unit.y + 1),
                    (DIRECTION_LEFT, unit.x - 1, unit.y),
                ];
                for (direction, x, y) in candidates {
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
                gs.is_unit_action_allowed(&unit, &action).then_some(action)
            }
            GnsAbstractAction::Build {
                unit,
                type_id,
                x,
                y,
                pf,
            } => {
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                let target_position = *x + *y * gs.pgs().width();
                let move_action = pf.borrow_mut().find_path_to_position_in_range_raw(
                    &unit,
                    target_position,
                    1,
                    gs,
                    Some(ru),
                );
                if let Some(action) = move_action {
                    // GNS.Build returns immediately (with null) when the path
                    // action exists but is not currently allowed.
                    return gs.is_unit_action_allowed(&unit, &action).then_some(action);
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
                if let Some(direction) = direction {
                    let action = UnitAction::with_unit_type(TYPE_PRODUCE, direction, *type_id);
                    if gs.is_unit_action_allowed(&unit, &action) {
                        return Some(action);
                    }
                }
                random_move(gs, &unit, rng).into_option()
            }
            GnsAbstractAction::Harvest {
                unit,
                target,
                base,
                pf,
            } => {
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                if unit.resources == 0 {
                    let target = target.resolve(gs).clone();
                    let target_position = target.x + target.y * gs.pgs().width();
                    let move_action = pf.borrow_mut().find_path_to_position_in_range_raw(
                        &unit,
                        target_position,
                        1,
                        gs,
                        Some(ru),
                    );
                    if let Some(action) = move_action {
                        if gs.is_unit_action_allowed(&unit, &action) {
                            return Some(action);
                        }
                        // GNS tries random moves here; `m == 4` returns null
                        // immediately (skipping the adjacency check), while a
                        // blocked fallback falls through to it. The fixed
                        // variant treats the `m == 4` draw as "no random move"
                        // and still checks adjacency.
                        match random_move(gs, &unit, rng) {
                            FallbackMove::Move(action) => return Some(action),
                            FallbackMove::Abort if fixes.harvest_random_abort => {}
                            FallbackMove::Abort => return None,
                            FallbackMove::NoMove => {}
                        }
                    }
                    if let Some(direction) = adjacent_direction(&unit, &target) {
                        return Some(UnitAction::with_parameter(TYPE_HARVEST, direction));
                    }
                } else {
                    if fixes.harvest_stale_base && !base.is_alive(gs) {
                        // The completed check normally removes this action; if
                        // it is executed directly, do not path to a dead base.
                        return None;
                    }
                    let base = base.resolve(gs).clone();
                    let base_position = base.x + base.y * gs.pgs().width();
                    let move_action = pf.borrow_mut().find_path_to_position_in_range_raw(
                        &unit,
                        base_position,
                        1,
                        gs,
                        Some(ru),
                    );
                    if let Some(action) = move_action {
                        if gs.is_unit_action_allowed(&unit, &action) {
                            return Some(action);
                        }
                    }
                    if let Some(direction) = adjacent_direction(&unit, &base) {
                        return Some(UnitAction::with_parameter(TYPE_RETURN, direction));
                    }
                }
                random_move(gs, &unit, rng).into_option()
            }
            GnsAbstractAction::Attack { unit, target, pf } => {
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                let target = target.resolve(gs).clone();
                let dx = target.x - unit.x;
                let dy = target.y - unit.y;
                let attack_range = gs.utt().get_unit_type(unit.type_id)?.attack_range;
                if dx * dx + dy * dy <= attack_range * attack_range {
                    return Some(UnitAction::attack_location(target.x, target.y));
                }
                let target_position = target.x + target.y * gs.pgs().width();
                let move_action = pf.borrow_mut().find_path_to_position_in_range_raw(
                    &unit,
                    target_position,
                    attack_range,
                    gs,
                    Some(ru),
                );
                if let Some(action) = move_action {
                    if gs.is_unit_action_allowed(&unit, &action) {
                        return Some(action);
                    }
                }
                random_move(gs, &unit, rng).into_option()
            }
            GnsAbstractAction::Idle { unit } => {
                let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
                let unit_type = gs.utt().get_unit_type(unit.type_id)?;
                if !unit_type.can_attack {
                    return None;
                }
                for target in &gs.pgs().units {
                    if target.player != -1 && target.player != unit.player {
                        let dx = target.x - unit.x;
                        let dy = target.y - unit.y;
                        if dx * dx + dy * dy <= unit_type.attack_range * unit_type.attack_range {
                            return Some(UnitAction::attack_location(target.x, target.y));
                        }
                    }
                }
                None
            }
        }
    }
}

fn adjacent_direction(unit: &Unit, target: &Unit) -> Option<i32> {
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

/// Outcome of the GNS random-direction fallback. `Abort` corresponds to the
/// Java `if (m == 4) return null;` path, which is distinct from exhausting all
/// four directions (where `Harvest` falls through to its adjacency check).
enum FallbackMove {
    Move(UnitAction),
    NoMove,
    Abort,
}

impl FallbackMove {
    fn into_option(self) -> Option<UnitAction> {
        match self {
            FallbackMove::Move(action) => Some(action),
            FallbackMove::NoMove | FallbackMove::Abort => None,
        }
    }
}

/// The GNS random-direction fallback.
fn random_move(gs: &GameState, unit: &Unit, rng: &mut JavaRandom) -> FallbackMove {
    let m = rng.next_int(5);
    if m == 4 {
        return FallbackMove::Abort;
    }
    for offset in 0..4 {
        let direction = (m + offset) % 4;
        let action = UnitAction::with_parameter(TYPE_MOVE, direction);
        if gs.is_unit_action_allowed(unit, &action) {
            return FallbackMove::Move(action);
        }
    }
    FallbackMove::NoMove
}

/// GNS's `AbstractionLayerAI`.
pub struct GnsAbstractionLayer {
    /// Insertion-ordered `LinkedHashMap<Unit, GNS.AbstractAction>`.
    pub actions: Vec<(u64, GnsAbstractAction)>,
    pub pf: SharedPathFinder,
    pub rng: JavaRandom,
    pub fixes: DropletFixes,
}

impl GnsAbstractionLayer {
    pub fn new<P: PathFinder + 'static>(pf: P, seed: i64) -> Self {
        Self::with_fixes(pf, seed, DropletFixes::NONE)
    }

    pub fn with_fixes<P: PathFinder + 'static>(pf: P, seed: i64, fixes: DropletFixes) -> Self {
        Self {
            actions: Vec::new(),
            pf: shared_path_finder(pf),
            rng: JavaRandom::new(seed),
            fixes,
        }
    }

    pub fn from_boxed(pf: Box<dyn PathFinder>, seed: i64) -> Self {
        Self::from_boxed_with_fixes(pf, seed, DropletFixes::NONE)
    }

    pub fn from_boxed_with_fixes(pf: Box<dyn PathFinder>, seed: i64, fixes: DropletFixes) -> Self {
        Self {
            actions: Vec::new(),
            pf: std::rc::Rc::new(std::cell::RefCell::new(pf)),
            rng: JavaRandom::new(seed),
            fixes,
        }
    }

    pub fn reset(&mut self) {
        self.actions.clear();
        // Java deliberately does not reset the random fallback source.
    }

    pub fn put_action(&mut self, unit_slot: u64, action: GnsAbstractAction) {
        if let Some((_, existing)) = self.actions.iter_mut().find(|(slot, _)| *slot == unit_slot) {
            *existing = action;
        } else {
            self.actions.push((unit_slot, action));
        }
    }

    pub fn get_abstract_action(&self, unit_slot: u64) -> Option<&GnsAbstractAction> {
        self.actions
            .iter()
            .find(|(slot, _)| *slot == unit_slot)
            .map(|(_, action)| action)
    }

    pub fn move_to(&mut self, unit: &Unit, x: i32, y: i32) {
        self.put_action(
            unit.slot,
            GnsAbstractAction::Move {
                unit: unit.slot,
                x,
                y,
                pf: self.pf.clone(),
            },
        );
    }

    pub fn train(&mut self, unit: &Unit, type_id: UnitTypeId) {
        self.put_action(
            unit.slot,
            GnsAbstractAction::Train {
                unit: unit.slot,
                type_id,
                completed: false,
            },
        );
    }

    pub fn build(&mut self, unit: &Unit, type_id: UnitTypeId, x: i32, y: i32) {
        self.put_action(
            unit.slot,
            GnsAbstractAction::Build {
                unit: unit.slot,
                type_id,
                x,
                y,
                pf: self.pf.clone(),
            },
        );
    }

    pub fn harvest(&mut self, unit: &Unit, target: &Unit, base: &Unit) {
        self.put_action(
            unit.slot,
            GnsAbstractAction::Harvest {
                unit: unit.slot,
                target: UnitMemory::new(target),
                base: UnitMemory::new(base),
                pf: self.pf.clone(),
            },
        );
    }

    pub fn attack(&mut self, unit: &Unit, target: &Unit) {
        self.put_action(
            unit.slot,
            GnsAbstractAction::Attack {
                unit: unit.slot,
                target: UnitMemory::new(target),
                pf: self.pf.clone(),
            },
        );
    }

    pub fn idle(&mut self, unit: &Unit) {
        self.put_action(unit.slot, GnsAbstractAction::Idle { unit: unit.slot });
    }

    pub fn translate_actions(&mut self, player: i32, gs: &GameState) -> PlayerAction {
        let mut desires: Vec<(Unit, UnitAction)> = Vec::new();
        let mut usage = ResourceUsage::default();
        let mut remove = Vec::new();
        let mut index = 0;
        while index < self.actions.len() {
            let slot = self.actions[index].0;
            let Some(unit) = gs.pgs().get_unit_by_slot(slot).cloned() else {
                remove.push(index);
                index += 1;
                continue;
            };
            if self.actions[index].1.completed_with_fixes(gs, self.fixes) {
                remove.push(index);
                index += 1;
                continue;
            }
            if gs.get_action_assignment(&unit).is_none() {
                // Temporarily move the action out so the random source and the
                // action map are disjoint borrows.
                let mut action = std::mem::replace(
                    &mut self.actions[index].1,
                    GnsAbstractAction::Idle { unit: slot },
                );
                let executed = action.execute_with_fixes(gs, &mut usage, &mut self.rng, self.fixes);
                self.actions[index].1 = action;
                if let Some(action) = executed {
                    usage.merge(&action.resource_usage(&unit, gs.pgs(), gs.utt()));
                    desires.push((unit, action));
                }
            }
            index += 1;
        }
        for index in remove.into_iter().rev() {
            self.actions.remove(index);
        }

        let mut player_action = PlayerAction::new();
        player_action.set_resource_usage(gs.get_resource_usage());
        for (unit, action) in desires {
            let resource_usage = action.resource_usage(&unit, gs.pgs(), gs.utt());
            if player_action.consistent_with(&resource_usage, gs.pgs()) {
                player_action.add_unit_action(unit, action);
                player_action.r.merge(&resource_usage);
            }
        }
        player_action.fill_with_nones(gs, player, 10);
        player_action
    }

    /// GNS's `findBuildingPosition`. The faithful layer keeps GNS's
    /// positive-then-negative scan order; the fixed layer uses the stock
    /// microRTS `-l..=l` order. Returns `-1` when no free cell is found.
    pub fn find_building_position(
        &self,
        reserved: &[usize],
        desired_x: i32,
        desired_y: i32,
        pgs: &PhysicalGameState,
    ) -> i32 {
        let free = pgs.get_all_free();
        let width = pgs.width();
        let height = pgs.height();
        // GNS scans positive offsets first; the stock scan goes -l..=l.
        let positive_first = !self.fixes.building_scan_order;
        for l in 1..height.max(width) {
            // up
            if let Some(pos) = first_free_in_row(
                &free,
                width,
                height,
                reserved,
                desired_y - l,
                desired_x,
                l,
                positive_first,
            ) {
                return pos;
            }
            // right
            if let Some(pos) = first_free_in_column(
                &free,
                width,
                height,
                reserved,
                desired_x + l,
                desired_y,
                l,
                positive_first,
            ) {
                return pos;
            }
            // down
            if let Some(pos) = first_free_in_row(
                &free,
                width,
                height,
                reserved,
                desired_y + l,
                desired_x,
                l,
                positive_first,
            ) {
                return pos;
            }
            // left
            if let Some(pos) = first_free_in_column(
                &free,
                width,
                height,
                reserved,
                desired_x - l,
                desired_y,
                l,
                positive_first,
            ) {
                return pos;
            }
        }
        -1
    }

    pub fn build_if_not_already_building(
        &mut self,
        unit: &Unit,
        type_id: UnitTypeId,
        desired_x: i32,
        desired_y: i32,
        reserved: &mut Vec<usize>,
        pgs: &PhysicalGameState,
    ) -> bool {
        let already = matches!(
            self.get_abstract_action(unit.slot),
            Some(GnsAbstractAction::Build { type_id: existing, .. }) if *existing == type_id
        );
        if already {
            return false;
        }
        let position = self.find_building_position(reserved, desired_x, desired_y, pgs);
        if position < 0 && self.fixes.failed_build_position {
            // No free cell: do not store the Java (-1, 0) placeholder, which
            // would never complete and would block later retries.
            return false;
        }
        // Java uses the raw position: -1 becomes (-1, 0), exactly the quirk in
        // the stock abstraction layer.
        self.build(
            unit,
            type_id,
            position % pgs.width(),
            position / pgs.width(),
        );
        reserved.push(if position < 0 {
            usize::MAX
        } else {
            position as usize
        });
        true
    }
}

/// GNS scans `0..=l` on both sides of the desired coordinate; the stock
/// microRTS order is `-l..=l`. Duplicating zero matches GNS's two loops.
fn scan_offsets(l: i32, positive_first: bool) -> Vec<i32> {
    let mut offsets = Vec::with_capacity((2 * l + 2) as usize);
    if positive_first {
        for offset in 0..=l {
            offsets.push(offset);
        }
        for offset in 0..=l {
            offsets.push(-offset);
        }
    } else {
        for offset in -l..=l {
            offsets.push(offset);
        }
    }
    offsets
}

#[allow(clippy::too_many_arguments)]
fn first_free_in_row(
    free: &[Vec<bool>],
    width: i32,
    height: i32,
    reserved: &[usize],
    y: i32,
    desired_x: i32,
    l: i32,
    positive_first: bool,
) -> Option<i32> {
    if y < 0 || y >= height {
        return None;
    }
    for dx in scan_offsets(l, positive_first) {
        let x = desired_x + dx;
        if x < 0 || x >= width {
            continue;
        }
        let pos = x + y * width;
        if !reserved.contains(&(pos as usize)) && free[x as usize][y as usize] {
            return Some(pos);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn first_free_in_column(
    free: &[Vec<bool>],
    width: i32,
    height: i32,
    reserved: &[usize],
    x: i32,
    desired_y: i32,
    l: i32,
    positive_first: bool,
) -> Option<i32> {
    if x < 0 || x >= width {
        return None;
    }
    for dy in scan_offsets(l, positive_first) {
        let y = desired_y + dy;
        if y < 0 || y >= height {
            continue;
        }
        let pos = x + y * width;
        if !reserved.contains(&(pos as usize)) && free[x as usize][y as usize] {
            return Some(pos);
        }
    }
    None
}
