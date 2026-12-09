//! Portfolio Greedy Search (`ai.portfolio.portfoliogreedysearch`).
//!
//! This is a direct port of `PGSAI` and its unit scripts. Java arrays that may
//! contain `null` are represented as `Vec<Option<Box<dyn UnitScript>>>`; this is
//! important because `PGSAI.improve` stores a null when every candidate script
//! fails to instantiate.
//!
//! Quirks preserved from Java:
//! - `improve` keeps the *template* script, not the instantiated one, in the
//!   portfolio.
//! - `UnitScriptsAI` re-instantiates a script on every decision but only writes
//!   the result back into its script map on the fallback path.
//! - `UnitScriptBuild.findBuildingPosition` ignores terrain and only checks
//!   whether a cell currently contains a unit.
//! - `UnitScriptHarvest` and `UnitScriptAttack` break distance ties by physical
//!   game-state order because they use a strict `<` comparison.
//! - The default evaluation is Java's `SimpleSqrtEvaluationFunction3`. Its
//!   hit-point factor is `Math.sqrt(int hitPoints / int maxHitPoints)`, so a
//!   damaged unit contributes zero; the shared Rust evaluation reproduces that
//!   integer division.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use crate::action::{
    ResourceUsage, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_OFFSET_X,
    DIRECTION_OFFSET_Y, DIRECTION_RIGHT, DIRECTION_UP, TYPE_HARVEST, TYPE_MOVE, TYPE_PRODUCE,
    TYPE_RETURN,
};
use crate::ai::abstraction::{shared_path_finder, AbstractAction, SharedPathFinder};
use crate::ai::evaluation::{EvaluationFunction, SimpleSqrtEvaluationFunction};
use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, AI,
};
use crate::error::Result;
use crate::pathfinding::AStarPathFinder;
use crate::pgs::{PhysicalGameState, TERRAIN_WALL};
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};
use crate::PlayerAction;

/// Java's `UnitScript` abstract class.
pub trait UnitScript {
    /// Returns `null` in Java when the script has completed or cannot act.
    fn get_action(&mut self, unit: &Unit, gs: &GameState) -> Option<UnitAction>;

    /// Returns a fresh instance bound to `unit`, or `null` in Java when the
    /// script has no applicable target.
    fn instantiate(&self, unit: &Unit, gs: &GameState) -> Option<Box<dyn UnitScript>>;

    fn clone_box(&self) -> Box<dyn UnitScript>;

    fn class_name(&self) -> &'static str;

    /// Internal fast path used by `UnitScriptsAI`: identical to
    /// [`UnitScript::get_action`] except that the resource usage of the actions
    /// already in progress is supplied by the caller.
    ///
    /// Java recomputes that usage inside every `GameState.isUnitActionAllowed`
    /// call; the state cannot change during one `getAction`, so the usage can be
    /// computed once per decision instead. The default implementation keeps
    /// third-party scripts correct by ignoring the hint.
    #[doc(hidden)]
    fn get_action_with_base_usage(
        &mut self,
        unit: &Unit,
        gs: &GameState,
        _base_usage: &ResourceUsage,
    ) -> Option<UnitAction> {
        self.get_action(unit, gs)
    }
}

impl Clone for Box<dyn UnitScript> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

fn execute_action(action: &mut AbstractAction, gs: &GameState) -> Option<UnitAction> {
    if action.completed(gs) {
        return None;
    }
    let mut resource_usage = ResourceUsage::default();
    action.execute(gs, &mut resource_usage)
}

/// `GameState::is_unit_action_allowed`, with the resource usage of the actions
/// already in progress supplied by the caller instead of recomputed.
///
/// `AbstractAction::execute` is reproduced below so that the check can use a
/// cached base usage. The caller (`UnitScriptsAI`/`PGSAI`) computes that usage
/// once per decision, and the state does not change while the decision is
/// being built, so the accept/reject result is identical to calling
/// `GameState::is_unit_action_allowed` for every script action.
fn action_allowed_with_base(
    gs: &GameState,
    unit: &Unit,
    action: &UnitAction,
    base_usage: &ResourceUsage,
) -> bool {
    if action.action_type == TYPE_MOVE {
        let x2 = unit.x + DIRECTION_OFFSET_X[action.parameter as usize];
        let y2 = unit.y + DIRECTION_OFFSET_Y[action.parameter as usize];
        if x2 < 0
            || y2 < 0
            || x2 >= gs.pgs().width()
            || y2 >= gs.pgs().height()
            || gs.pgs().get_terrain(x2, y2) == TERRAIN_WALL
            || gs.pgs().get_unit_at(x2, y2).is_some()
        {
            return false;
        }
    }
    action
        .resource_usage(unit, gs.pgs(), gs.utt())
        .consistent_with(base_usage, gs.pgs())
}

/// [`execute_action`] with a cached base resource usage.
///
/// This mirrors `AbstractAction::execute` branch by branch. The only change is
/// that the final legality check uses `base_usage`, which is what
/// `GameState::is_unit_action_allowed` would rebuild from `gs` on every call.
/// The `CRanged*` variants are not used by PGSAI's scripts and delegate to the
/// shared implementation.
fn execute_action_with_base_usage(
    action: &mut AbstractAction,
    gs: &GameState,
    base_usage: &ResourceUsage,
) -> Option<UnitAction> {
    if action.completed(gs) {
        return None;
    }
    let mut resource_usage = ResourceUsage::default();
    // `AbstractAction::Train` relies on `abstraction::train_score`, which is
    // private to the abstraction module. Training scripts are only used by
    // bases/barracks (two or three units), so falling back to the shared
    // implementation costs one extra base-usage scan per such unit while
    // avoiding a duplicate of that helper.
    if matches!(action, AbstractAction::Train { .. }) {
        return action.execute(gs, &mut resource_usage);
    }
    match action {
        AbstractAction::Move { unit, x, y, pf } => {
            let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
            let target = *x + *y * gs.pgs().width();
            let action = pf
                .borrow_mut()
                .find_path(&unit, target as usize, gs, Some(&resource_usage))?;
            action_allowed_with_base(gs, &unit, &action, base_usage).then_some(action)
        }
        AbstractAction::Train {
            unit,
            type_id,
            completed,
        } => {
            // Handled above by the shared implementation; keep the binding
            // explicit so the match stays exhaustive if the guard moves.
            let _ = (unit, type_id, completed);
            unreachable!("Train actions use AbstractAction::execute")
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
                Some(&resource_usage),
            ) {
                return action_allowed_with_base(gs, &unit, &action, base_usage).then_some(action);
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
            action_allowed_with_base(gs, &unit, &action, base_usage).then_some(action)
        }
        AbstractAction::Harvest {
            unit,
            target,
            base,
            pf,
        } => {
            let unit = gs.pgs().get_unit_by_slot(*unit)?.clone();
            let (target, direction_type) = if unit.resources == 0 {
                let target = target.and_then(|slot| gs.pgs().get_unit_by_slot(slot))?;
                (target, TYPE_HARVEST)
            } else {
                let target = base.and_then(|slot| gs.pgs().get_unit_by_slot(slot))?;
                (target, TYPE_RETURN)
            };
            let target_position = target.x + target.y * gs.pgs().width();
            if let Some(action) = pf.borrow_mut().find_path_to_adjacent_position(
                &unit,
                target_position as usize,
                gs,
                Some(&resource_usage),
            ) {
                return action_allowed_with_base(gs, &unit, &action, base_usage).then_some(action);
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
            action_allowed_with_base(gs, &unit, &action, base_usage).then_some(action)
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
                Some(&resource_usage),
            )?;
            action_allowed_with_base(gs, &unit, &action, base_usage).then_some(action)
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
        AbstractAction::CRangedTactic(action) => action.execute(gs, &mut resource_usage),
        AbstractAction::CRangedAttack(action) => action.execute(gs, &mut resource_usage),
    }
}

/// `PlayerAction::fill_with_nones` without the intermediate `Vec<Unit>` clone.
fn fill_with_nones(pa: &mut PlayerAction, gs: &GameState, p_id: i32, duration: i32) {
    for u in gs.get_units() {
        if u.player == p_id
            && gs.get_action_assignment(u).is_none()
            && !pa.actions.iter().any(|(unit, _)| unit.slot == u.slot)
        {
            pa.add_unit_action(u.clone(), UnitAction::none(duration));
        }
    }
}

/// `UnitScriptAttack`.
pub struct UnitScriptAttack {
    pub action: Option<AbstractAction>,
    pub pf: SharedPathFinder,
}

impl UnitScriptAttack {
    pub fn new(pf: SharedPathFinder) -> Self {
        Self { action: None, pf }
    }

    pub fn closest_enemy_unit<'a>(unit: &Unit, gs: &'a GameState) -> Option<&'a Unit> {
        let mut closest = None;
        let mut closest_distance = 0;
        for other in gs.pgs().units.iter() {
            if other.player >= 0 && other.player != unit.player {
                let distance = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                if closest.is_none() || distance < closest_distance {
                    closest = Some(other);
                    closest_distance = distance;
                }
            }
        }
        closest
    }
}

impl UnitScript for UnitScriptAttack {
    fn get_action(&mut self, _unit: &Unit, gs: &GameState) -> Option<UnitAction> {
        execute_action(self.action.as_mut()?, gs)
    }

    fn get_action_with_base_usage(
        &mut self,
        _unit: &Unit,
        gs: &GameState,
        base_usage: &ResourceUsage,
    ) -> Option<UnitAction> {
        execute_action_with_base_usage(self.action.as_mut()?, gs, base_usage)
    }

    fn instantiate(&self, unit: &Unit, gs: &GameState) -> Option<Box<dyn UnitScript>> {
        let target = Self::closest_enemy_unit(unit, gs)?;
        Some(Box::new(Self {
            action: Some(AbstractAction::Attack {
                unit: unit.slot,
                target: target.slot,
                pf: self.pf.clone(),
            }),
            pf: self.pf.clone(),
        }))
    }

    fn clone_box(&self) -> Box<dyn UnitScript> {
        Box::new(Self {
            action: self.action.clone(),
            pf: self.pf.clone(),
        })
    }

    fn class_name(&self) -> &'static str {
        "UnitScriptAttack"
    }
}

/// `UnitScriptHarvest`.
pub struct UnitScriptHarvest {
    pub action: Option<AbstractAction>,
    pub pf: SharedPathFinder,
    pub resource_type: Option<UnitTypeId>,
    pub base_type: Option<UnitTypeId>,
}

impl UnitScriptHarvest {
    pub fn new(pf: SharedPathFinder, utt: &UnitTypeTable) -> Self {
        Self {
            action: None,
            pf,
            resource_type: utt.index_of_name("Resource"),
            base_type: utt.index_of_name("Base"),
        }
    }

    pub fn closest_unit_of_type<'a>(
        unit: &Unit,
        gs: &'a GameState,
        type_id: Option<UnitTypeId>,
        player: Option<i32>,
    ) -> Option<&'a Unit> {
        let type_id = type_id?;
        let mut closest = None;
        let mut closest_distance = 0;
        for other in gs.pgs().units.iter() {
            if other.type_id != type_id {
                continue;
            }
            if player.is_some_and(|player| other.player != player) {
                continue;
            }
            let distance = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            if closest.is_none() || distance < closest_distance {
                closest = Some(other);
                closest_distance = distance;
            }
        }
        closest
    }
}

impl UnitScript for UnitScriptHarvest {
    fn get_action(&mut self, _unit: &Unit, gs: &GameState) -> Option<UnitAction> {
        execute_action(self.action.as_mut()?, gs)
    }

    fn get_action_with_base_usage(
        &mut self,
        _unit: &Unit,
        gs: &GameState,
        base_usage: &ResourceUsage,
    ) -> Option<UnitAction> {
        execute_action_with_base_usage(self.action.as_mut()?, gs, base_usage)
    }

    fn instantiate(&self, unit: &Unit, gs: &GameState) -> Option<Box<dyn UnitScript>> {
        // Java performs two separate scans here (resource, then own base). Both
        // minima are independent, so one pass over the unit list selects the
        // same targets while halving the scan cost.
        let resource_type = self.resource_type?;
        let base_type = self.base_type?;
        let mut target: Option<&Unit> = None;
        let mut target_distance = 0;
        let mut base: Option<&Unit> = None;
        let mut base_distance = 0;
        for other in gs.pgs().units.iter() {
            if other.type_id == resource_type {
                let distance = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                if target.is_none() || distance < target_distance {
                    target = Some(other);
                    target_distance = distance;
                }
            }
            if other.type_id == base_type && other.player == unit.player {
                let distance = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                if base.is_none() || distance < base_distance {
                    base = Some(other);
                    base_distance = distance;
                }
            }
        }
        Some(Box::new(Self {
            action: Some(AbstractAction::Harvest {
                unit: unit.slot,
                target: Some(target?.slot),
                base: Some(base?.slot),
                pf: self.pf.clone(),
            }),
            pf: self.pf.clone(),
            resource_type: self.resource_type,
            base_type: self.base_type,
        }))
    }

    fn clone_box(&self) -> Box<dyn UnitScript> {
        Box::new(Self {
            action: self.action.clone(),
            pf: self.pf.clone(),
            resource_type: self.resource_type,
            base_type: self.base_type,
        })
    }

    fn class_name(&self) -> &'static str {
        "UnitScriptHarvest"
    }
}

/// `UnitScriptBuild`.
pub struct UnitScriptBuild {
    pub action: Option<AbstractAction>,
    pub pf: SharedPathFinder,
    pub unit_type: Option<UnitTypeId>,
}

impl UnitScriptBuild {
    pub fn new(pf: SharedPathFinder, unit_type: Option<UnitTypeId>) -> Self {
        Self {
            action: None,
            pf,
            unit_type,
        }
    }

    /// Java scans x-major and only requires that no unit currently occupies the
    /// cell. Terrain is deliberately not checked.
    pub fn find_building_position(unit: &Unit, pgs: &PhysicalGameState) -> i32 {
        let width = pgs.width();
        let height = pgs.height();
        // `get_unit_at` is a linear scan over the units; filling an occupancy
        // grid once is equivalent and turns the Java O(cells*units) scan into
        // O(cells+units).
        let mut occupied = vec![false; (width * height).max(0) as usize];
        for other in &pgs.units {
            if other.x >= 0 && other.y >= 0 && other.x < width && other.y < height {
                occupied[(other.x + other.y * width) as usize] = true;
            }
        }
        let mut best_pos = -1;
        let mut best_score = 0;
        for x in 0..width {
            for y in 0..height {
                let pos = x + y * width;
                if !occupied[pos as usize] {
                    let score = -((unit.x - x).abs() + (unit.y - y).abs());
                    if best_pos == -1 || score > best_score {
                        best_pos = pos;
                        best_score = score;
                    }
                }
            }
        }
        best_pos
    }
}

impl UnitScript for UnitScriptBuild {
    fn get_action(&mut self, _unit: &Unit, gs: &GameState) -> Option<UnitAction> {
        execute_action(self.action.as_mut()?, gs)
    }

    fn get_action_with_base_usage(
        &mut self,
        _unit: &Unit,
        gs: &GameState,
        base_usage: &ResourceUsage,
    ) -> Option<UnitAction> {
        execute_action_with_base_usage(self.action.as_mut()?, gs, base_usage)
    }

    fn instantiate(&self, unit: &Unit, gs: &GameState) -> Option<Box<dyn UnitScript>> {
        let unit_type = self.unit_type?;
        let pos = Self::find_building_position(unit, gs.pgs());
        if pos == -1 {
            return None;
        }
        let x = pos % gs.pgs().width();
        let y = pos / gs.pgs().width();
        Some(Box::new(Self {
            action: Some(AbstractAction::Build {
                unit: unit.slot,
                type_id: unit_type,
                x,
                y,
                pf: self.pf.clone(),
            }),
            pf: self.pf.clone(),
            unit_type: self.unit_type,
        }))
    }

    fn clone_box(&self) -> Box<dyn UnitScript> {
        Box::new(Self {
            action: self.action.clone(),
            pf: self.pf.clone(),
            unit_type: self.unit_type,
        })
    }

    fn class_name(&self) -> &'static str {
        "UnitScriptBuild"
    }
}

/// `UnitScriptIdle`.
pub struct UnitScriptIdle {
    pub action: Option<AbstractAction>,
}

impl UnitScriptIdle {
    pub fn new() -> Self {
        Self { action: None }
    }
}

impl Default for UnitScriptIdle {
    fn default() -> Self {
        Self::new()
    }
}

impl UnitScript for UnitScriptIdle {
    fn get_action(&mut self, _unit: &Unit, gs: &GameState) -> Option<UnitAction> {
        execute_action(self.action.as_mut()?, gs)
    }

    fn get_action_with_base_usage(
        &mut self,
        _unit: &Unit,
        gs: &GameState,
        base_usage: &ResourceUsage,
    ) -> Option<UnitAction> {
        execute_action_with_base_usage(self.action.as_mut()?, gs, base_usage)
    }

    fn instantiate(&self, unit: &Unit, _gs: &GameState) -> Option<Box<dyn UnitScript>> {
        Some(Box::new(Self {
            action: Some(AbstractAction::Idle { unit: unit.slot }),
        }))
    }

    fn clone_box(&self) -> Box<dyn UnitScript> {
        Box::new(Self {
            action: self.action.clone(),
        })
    }

    fn class_name(&self) -> &'static str {
        "UnitScriptIdle"
    }
}

/// `UnitScriptTrain`.
pub struct UnitScriptTrain {
    pub action: Option<AbstractAction>,
    pub unit_type: Option<UnitTypeId>,
}

impl UnitScriptTrain {
    pub fn new(unit_type: Option<UnitTypeId>) -> Self {
        Self {
            action: None,
            unit_type,
        }
    }
}

impl UnitScript for UnitScriptTrain {
    fn get_action(&mut self, _unit: &Unit, gs: &GameState) -> Option<UnitAction> {
        execute_action(self.action.as_mut()?, gs)
    }

    fn get_action_with_base_usage(
        &mut self,
        _unit: &Unit,
        gs: &GameState,
        base_usage: &ResourceUsage,
    ) -> Option<UnitAction> {
        execute_action_with_base_usage(self.action.as_mut()?, gs, base_usage)
    }

    fn instantiate(&self, unit: &Unit, _gs: &GameState) -> Option<Box<dyn UnitScript>> {
        let unit_type = self.unit_type?;
        Some(Box::new(Self {
            action: Some(AbstractAction::Train {
                unit: unit.slot,
                type_id: unit_type,
                completed: false,
            }),
            unit_type: self.unit_type,
        }))
    }

    fn clone_box(&self) -> Box<dyn UnitScript> {
        Box::new(Self {
            action: self.action.clone(),
            unit_type: self.unit_type,
        })
    }

    fn class_name(&self) -> &'static str {
        "UnitScriptTrain"
    }
}

fn clone_script_map(
    scripts: &HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>>,
) -> HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>> {
    scripts
        .iter()
        .map(|(type_id, list)| {
            (
                *type_id,
                list.iter().map(|script| script.clone_box()).collect(),
            )
        })
        .collect()
}

/// `UnitScriptsAI`, used as the playout policy inside PGSAI.
pub struct UnitScriptsAI {
    pub scripts_input: Vec<Option<Box<dyn UnitScript>>>,
    pub units_input: Vec<Unit>,
    /// Java's `HashMap<Long, UnitScript>`, in insertion order. The value is
    /// optional because Java permits a null script in this map.
    pub scripts: Vec<(u64, Option<Box<dyn UnitScript>>)>,
    pub all_scripts: HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>>,
    pub default_script: Box<dyn UnitScript>,
}

impl UnitScriptsAI {
    pub fn new(
        scripts_input: Vec<Option<Box<dyn UnitScript>>>,
        units_input: Vec<Unit>,
        all_scripts: HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>>,
        default_script: Box<dyn UnitScript>,
    ) -> Self {
        let scripts = scripts_input
            .iter()
            .enumerate()
            .map(|(index, script)| {
                (
                    units_input
                        .get(index)
                        .map(|unit| unit.id)
                        .unwrap_or(u64::MAX),
                    script.as_ref().map(|script| script.clone_box()),
                )
            })
            .collect();
        Self {
            scripts_input,
            units_input,
            scripts,
            all_scripts,
            default_script,
        }
    }

    fn put_script(&mut self, id: u64, script: Option<Box<dyn UnitScript>>) {
        if let Some((_, existing)) = self.scripts.iter_mut().find(|(key, _)| *key == id) {
            *existing = script;
        } else {
            self.scripts.push((id, script));
        }
    }

    fn script_for(&self, id: u64) -> Option<&dyn UnitScript> {
        self.scripts
            .iter()
            .find(|(key, _)| *key == id)
            .and_then(|(_, script)| script.as_deref())
    }

    /// Java's `resetScripts`. It re-instantiates every map entry; a null entry
    /// would throw in Java, so it is left alone here.
    pub fn reset_scripts(&mut self, gs: &GameState) {
        for (id, script) in &mut self.scripts {
            let Some(existing) = script.as_ref() else {
                continue;
            };
            let Some(unit) = gs.get_unit(*id) else {
                continue;
            };
            *script = existing.instantiate(unit, gs);
        }
    }
}

impl AI for UnitScriptsAI {
    fn reset(&mut self) {}

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let mut player_action = PlayerAction::new();
        let base_usage = gs.get_resource_usage();
        let mut resource_usage = base_usage.clone();
        for unit in gs.get_units() {
            if unit.player != player || gs.get_action_assignment(unit).is_some() {
                continue;
            }

            let mut script = self
                .script_for(unit.id)
                .and_then(|script| script.instantiate(unit, gs));
            if script.is_none() {
                // New unit, or the stored script could not be re-instantiated.
                script = self
                    .all_scripts
                    .get(&unit.type_id)
                    .and_then(|scripts| scripts.first())
                    .and_then(|template| template.instantiate(unit, gs));
                if script.is_none() {
                    script = self.default_script.instantiate(unit, gs);
                }
                self.put_script(unit.id, script.as_ref().map(|script| script.clone_box()));
            }

            let Some(script) = script.as_mut() else {
                continue;
            };
            let Some(action) = script.get_action_with_base_usage(unit, gs, &base_usage) else {
                continue;
            };
            let action_usage = action.resource_usage(unit, gs.pgs(), gs.utt());
            if resource_usage.consistent_with(&action_usage, gs.pgs()) {
                resource_usage.merge(&action_usage);
                player_action.add_unit_action(unit.clone(), action);
            }
        }
        fill_with_nones(&mut player_action, gs, player, 10);
        Ok(player_action)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self::new(
            self.scripts_input.clone(),
            self.units_input.clone(),
            clone_script_map(&self.all_scripts),
            self.default_script.clone_box(),
        ))
    }

    fn name(&self) -> &'static str {
        "UnitScriptsAI"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new(
                "Scripts",
                ParameterType::Custom("List"),
                ParameterValue::None,
            ),
            ParameterSpecification::new(
                "Units",
                ParameterType::Custom("List"),
                ParameterValue::None,
            ),
            ParameterSpecification::new(
                "AllScripts",
                ParameterType::Custom("HashMap"),
                ParameterValue::None,
            ),
            ParameterSpecification::new(
                "DefaultScript",
                ParameterType::Custom("UnitScript"),
                ParameterValue::None,
            ),
        ]
    }
}

/// Borrowed equivalent of `UnitScriptsAI` used for PGSAI rollouts.
///
/// Java's `UnitScriptsAI` stores references to the caller's script array and to
/// the shared `allScripts`/`defaultScript` objects; it never copies them. The
/// Rust port used to deep-clone the whole script map for every playout, which
/// dominates the meager work of a short rollout. This type borrows the same
/// objects and only allocates when Java itself would write a fallback entry into
/// its script map.
struct PlayoutScriptsAI<'a> {
    scripts_input: &'a [Option<Box<dyn UnitScript>>],
    units_input: &'a [Unit],
    /// Java's `HashMap<Long, UnitScript>`, restricted to entries written by the
    /// fallback path. Input units are looked up from `scripts_input` directly.
    scripts: Vec<(u64, Option<Box<dyn UnitScript>>)>,
    all_scripts: &'a HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>>,
    default_script: &'a dyn UnitScript,
}

impl<'a> PlayoutScriptsAI<'a> {
    fn new(
        scripts_input: &'a [Option<Box<dyn UnitScript>>],
        units_input: &'a [Unit],
        all_scripts: &'a HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>>,
        default_script: &'a dyn UnitScript,
    ) -> Self {
        Self {
            scripts_input,
            units_input,
            scripts: Vec::new(),
            all_scripts,
            default_script,
        }
    }

    fn input_script(&self, id: u64) -> Option<&dyn UnitScript> {
        for (index, script) in self.scripts_input.iter().enumerate() {
            if self.units_input.get(index).is_some_and(|unit| unit.id == id) {
                return script.as_deref();
            }
        }
        None
    }

    fn put_script(&mut self, id: u64, script: Option<Box<dyn UnitScript>>) {
        if let Some((_, existing)) = self.scripts.iter_mut().find(|(key, _)| *key == id) {
            *existing = script;
        } else {
            self.scripts.push((id, script));
        }
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> PlayerAction {
        let mut player_action = PlayerAction::new();
        let base_usage = gs.get_resource_usage();
        let mut resource_usage = base_usage.clone();
        for unit in gs.get_units() {
            if unit.player != player || gs.get_action_assignment(unit).is_some() {
                continue;
            }

            let mut script = match self.scripts.iter().find(|(key, _)| *key == unit.id) {
                // Entry written by an earlier fallback (possibly null).
                Some((_, script)) => script
                    .as_ref()
                    .and_then(|script| script.instantiate(unit, gs)),
                // Input unit: Java's map still holds the caller's script object.
                None => self
                    .input_script(unit.id)
                    .and_then(|script| script.instantiate(unit, gs)),
            };
            if script.is_none() {
                // New unit, or the stored script could not be re-instantiated.
                script = self
                    .all_scripts
                    .get(&unit.type_id)
                    .and_then(|scripts| scripts.first())
                    .and_then(|template| template.instantiate(unit, gs));
                if script.is_none() {
                    script = self.default_script.instantiate(unit, gs);
                }
                self.put_script(unit.id, script.as_ref().map(|script| script.clone_box()));
            }

            let Some(script) = script.as_mut() else {
                continue;
            };
            let Some(action) = script.get_action_with_base_usage(unit, gs, &base_usage) else {
                continue;
            };
            let action_usage = action.resource_usage(unit, gs.pgs(), gs.utt());
            if resource_usage.consistent_with(&action_usage, gs.pgs()) {
                resource_usage.merge(&action_usage);
                player_action.add_unit_action(unit.clone(), action);
            }
        }
        fill_with_nones(&mut player_action, gs, player, 10);
        player_action
    }
}

/// `PGSAI`.
pub struct PGSAI {
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub lookahead: i32,
    /// Java's `I`: number of improvement iterations for a given player.
    pub i: i32,
    /// Java's `R`: number of rounds against the opponent's response.
    pub r: i32,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub scripts: HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>>,
    pub utt: UnitTypeTable,
    pub pf: SharedPathFinder,
    pub default_script: Box<dyn UnitScript>,
    start_time: Option<Instant>,
    pub nplayouts: i32,
}

impl PGSAI {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::with_params(
            100,
            -1,
            100,
            1,
            1,
            Arc::new(SimpleSqrtEvaluationFunction::number3()),
            utt,
            shared_path_finder(AStarPathFinder::default()),
        )
    }

    /// Deterministic equivalence configuration: no wall-clock budget, fixed
    /// playouts and the harness lookahead/I/R values.
    pub fn with_limits(
        utt: &UnitTypeTable,
        iterations: i32,
        lookahead: i32,
        i: i32,
        r: i32,
    ) -> Self {
        Self::with_params(
            0,
            iterations,
            lookahead,
            i,
            r,
            Arc::new(SimpleSqrtEvaluationFunction::number3()),
            utt.clone(),
            shared_path_finder(AStarPathFinder::default()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_params(
        time: i32,
        max_playouts: i32,
        lookahead: i32,
        i: i32,
        r: i32,
        evaluation: Arc<dyn EvaluationFunction>,
        utt: UnitTypeTable,
        pf: SharedPathFinder,
    ) -> Self {
        let mut scripts: HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>> = HashMap::new();
        let worker = utt.index_of_name("Worker");
        let base = utt.index_of_name("Base");
        let barracks = utt.index_of_name("Barracks");
        let light = utt.index_of_name("Light");
        let heavy = utt.index_of_name("Heavy");
        let ranged = utt.index_of_name("Ranged");

        if let Some(worker) = worker {
            let mut list: Vec<Box<dyn UnitScript>> = Vec::new();
            list.push(Box::new(UnitScriptHarvest::new(pf.clone(), &utt)));
            if let Some(barracks) = barracks {
                list.push(Box::new(UnitScriptBuild::new(pf.clone(), Some(barracks))));
            }
            if let Some(base) = base {
                list.push(Box::new(UnitScriptBuild::new(pf.clone(), Some(base))));
            }
            list.push(Box::new(UnitScriptAttack::new(pf.clone())));
            list.push(Box::new(UnitScriptIdle::new()));
            scripts.insert(worker, list);
        }
        if let Some(base) = base {
            scripts.insert(
                base,
                vec![
                    Box::new(UnitScriptTrain::new(worker)),
                    Box::new(UnitScriptIdle::new()),
                ],
            );
        }
        if let Some(barracks) = barracks {
            scripts.insert(
                barracks,
                vec![
                    Box::new(UnitScriptTrain::new(light)),
                    Box::new(UnitScriptTrain::new(heavy)),
                    Box::new(UnitScriptTrain::new(ranged)),
                    Box::new(UnitScriptIdle::new()),
                ],
            );
        }
        for combat in [light, heavy, ranged].into_iter().flatten() {
            scripts.insert(
                combat,
                vec![
                    Box::new(UnitScriptAttack::new(pf.clone())),
                    Box::new(UnitScriptIdle::new()),
                ],
            );
        }

        Self {
            time_budget_ms: time,
            iterations: max_playouts,
            lookahead,
            i,
            r,
            evaluation,
            scripts,
            utt,
            pf,
            default_script: Box::new(UnitScriptIdle::new()),
            start_time: None,
            nplayouts: 0,
        }
    }

    pub fn default_script_for(&self, unit: &Unit, gs: &GameState) -> Option<Box<dyn UnitScript>> {
        self.scripts
            .get(&unit.type_id)
            .and_then(|scripts| scripts.first())
            .and_then(|template| template.instantiate(unit, gs))
    }

    fn budget_exhausted(&self) -> bool {
        if self.iterations > 0 && self.nplayouts >= self.iterations {
            return true;
        }
        if self.time_budget_ms > 0 {
            if let Some(start_time) = self.start_time {
                return start_time.elapsed().as_millis() >= self.time_budget_ms as u128;
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn improve(
        &mut self,
        player: i32,
        scripts_to_improve: &mut [Option<Box<dyn UnitScript>>],
        units: &[Unit],
        other_scripts: &[Option<Box<dyn UnitScript>>],
        other_units: &[Unit],
        gs: &GameState,
    ) -> Result<()> {
        for _ in 0..self.i {
            for unit_index in 0..scripts_to_improve.len() {
                if self.budget_exhausted() {
                    return Ok(());
                }

                let unit = &units[unit_index];
                let mut best_evaluation = 0.0f64;
                let mut best_index: Option<usize> = None;
                // Java iterates the shared script templates directly; keep the
                // full candidate list borrowed and clone only the chosen
                // template once, at the end of the unit.
                if let Some(candidates) = self.scripts.get(&unit.type_id) {
                    for (candidate_index, candidate) in candidates.iter().enumerate() {
                        if let Some(instance) = candidate.instantiate(unit, gs) {
                            scripts_to_improve[unit_index] = Some(instance);
                            let evaluation = playout(
                                &mut self.nplayouts,
                                self.lookahead,
                                &*self.evaluation,
                                &self.scripts,
                                &*self.default_script,
                                player,
                                scripts_to_improve,
                                units,
                                other_scripts,
                                other_units,
                                gs,
                            )?;
                            if best_index.is_none() || evaluation > best_evaluation {
                                best_index = Some(candidate_index);
                                best_evaluation = evaluation;
                            }
                        }
                    }
                    scripts_to_improve[unit_index] =
                        best_index.map(|index| candidates[index].clone_box());
                } else {
                    scripts_to_improve[unit_index] = None;
                }
            }
        }
        Ok(())
    }
}

/// `GameState::is_complete` for rollout states.
///
/// Inside a PGSAI rollout every assignment targets an existing, non-neutral
/// unit and there is at most one assignment per slot (`put_assignment`
/// enforces that), so completeness is equivalent to "one assignment per
/// non-neutral unit". Counting is a single pass instead of the per-unit
/// assignment scan; the debug assertion pins the equivalence in tests.
fn rollout_is_complete(gs: &GameState) -> bool {
    let needed = gs.get_units().iter().filter(|unit| unit.player != -1).count();
    let complete = gs.unit_actions.len() == needed;
    debug_assert_eq!(complete, gs.is_complete());
    complete
}

/// One PGSAI playout. Mirrors Java's `PGSAI.playout`: both `UnitScriptsAI`
/// instances share the live script templates, and only the state is cloned.
#[allow(clippy::too_many_arguments)]
fn playout(
    nplayouts: &mut i32,
    lookahead: i32,
    evaluation: &dyn EvaluationFunction,
    all_scripts: &HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>>,
    default_script: &dyn UnitScript,
    player: i32,
    scripts1: &[Option<Box<dyn UnitScript>>],
    units1: &[Unit],
    scripts2: &[Option<Box<dyn UnitScript>>],
    units2: &[Unit],
    gs: &GameState,
) -> Result<f64> {
    *nplayouts += 1;
    let mut ai1 = PlayoutScriptsAI::new(scripts1, units1, all_scripts, default_script);
    let mut ai2 = PlayoutScriptsAI::new(scripts2, units2, all_scripts, default_script);
    let mut state = gs.clone();
    let time_limit = state.get_time() + lookahead;
    let mut gameover = false;
    while !gameover && state.get_time() < time_limit {
        if rollout_is_complete(&state) {
            gameover = state.cycle()?;
        } else {
            let mut action1 = ai1.get_action(player, &state);
            state.issue(&mut action1);
            let mut action2 = ai2.get_action(1 - player, &state);
            state.issue(&mut action2);
        }
    }
    Ok(evaluation.evaluate(player, 1 - player, &state) as f64)
}

impl AI for PGSAI {
    fn reset(&mut self) {}

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.winner() != -1 {
            return Ok(PlayerAction::new());
        }
        if !gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }

        let player_units: Vec<Unit> = gs
            .get_units()
            .iter()
            .filter(|unit| unit.player == player)
            .cloned()
            .collect();
        let enemy_units: Vec<Unit> = gs
            .get_units()
            .iter()
            .filter(|unit| unit.player >= 0 && unit.player != player)
            .cloned()
            .collect();
        let mut player_scripts: Vec<Option<Box<dyn UnitScript>>> = player_units
            .iter()
            .map(|unit| self.default_script_for(unit, gs))
            .collect();
        let mut enemy_scripts: Vec<Option<Box<dyn UnitScript>>> = enemy_units
            .iter()
            .map(|unit| self.default_script_for(unit, gs))
            .collect();

        self.start_time = Some(Instant::now());
        self.nplayouts = 0;
        self.improve(
            player,
            &mut player_scripts,
            &player_units,
            &enemy_scripts,
            &enemy_units,
            gs,
        )?;
        for _ in 0..self.r {
            self.improve(
                1 - player,
                &mut enemy_scripts,
                &enemy_units,
                &player_scripts,
                &player_units,
                gs,
            )?;
            self.improve(
                player,
                &mut player_scripts,
                &player_units,
                &enemy_scripts,
                &enemy_units,
                gs,
            )?;
        }

        let mut player_action = PlayerAction::new();
        let base_usage = gs.get_resource_usage();
        let mut resource_usage = base_usage.clone();
        for (index, unit) in player_units.iter().enumerate() {
            if gs.get_action_assignment(unit).is_some() {
                continue;
            }
            let Some(script) = player_scripts[index].as_ref() else {
                continue;
            };
            let Some(mut instance) = script.instantiate(unit, gs) else {
                continue;
            };
            let Some(action) = instance.get_action_with_base_usage(unit, gs, &base_usage) else {
                continue;
            };
            let action_usage = action.resource_usage(unit, gs.pgs(), gs.utt());
            if resource_usage.consistent_with(&action_usage, gs.pgs()) {
                player_action.add_unit_action(unit.clone(), action);
                resource_usage.merge(&action_usage);
            }
        }
        fill_with_nones(&mut player_action, gs, player, 10);
        Ok(player_action)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self::with_params(
            self.time_budget_ms,
            self.iterations,
            self.lookahead,
            self.i,
            self.r,
            Arc::clone(&self.evaluation),
            self.utt.clone(),
            self.pf.clone(),
        ))
    }

    fn name(&self) -> &'static str {
        "PGSAI"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new("TimeBudget", ParameterType::Int, ParameterValue::Int(100)),
            ParameterSpecification::new(
                "IterationsBudget",
                ParameterType::Int,
                ParameterValue::Int(-1),
            ),
            ParameterSpecification::new(
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(100),
            ),
            ParameterSpecification::new("I", ParameterType::Int, ParameterValue::Int(1)),
            ParameterSpecification::new("R", ParameterType::Int, ParameterValue::Int(1)),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::Custom("EvaluationFunction"),
                ParameterValue::String(self.evaluation.name().to_string()),
            ),
            ParameterSpecification::new(
                "PathFinding",
                ParameterType::Custom("PathFinding"),
                ParameterValue::String("AStarPathFinding".to_string()),
            ),
        ]
    }
}

impl AIWithComputationBudget for PGSAI {
    fn time_budget(&self) -> i32 {
        self.time_budget_ms
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget_ms = milliseconds;
    }

    fn iterations_budget(&self) -> i32 {
        self.iterations
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations = iterations;
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(Self::with_params(
            self.time_budget_ms,
            self.iterations,
            self.lookahead,
            self.i,
            self.r,
            Arc::clone(&self.evaluation),
            self.utt.clone(),
            self.pf.clone(),
        ))
    }
}

impl fmt::Display for PGSAI {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PGSAI({}, {}, {}, {}, {}, {}, AStarPathFinding)",
            self.time_budget_ms,
            self.iterations,
            self.lookahead,
            self.i,
            self.r,
            self.evaluation.name()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::PlayerActionGenerator;
    use crate::ai::abstraction::shared_path_finder;
    use crate::pathfinding::AStarPathFinder;
    use std::path::{Path, PathBuf};

    fn map_path(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .join(name)
    }

    fn script_templates(utt: &UnitTypeTable) -> Vec<Box<dyn UnitScript>> {
        let pf = shared_path_finder(AStarPathFinder::default());
        vec![
            Box::new(UnitScriptHarvest::new(pf.clone(), utt)),
            Box::new(UnitScriptBuild::new(pf.clone(), utt.index_of_name("Barracks"))),
            Box::new(UnitScriptBuild::new(pf.clone(), utt.index_of_name("Base"))),
            Box::new(UnitScriptAttack::new(pf.clone())),
            Box::new(UnitScriptIdle::new()),
            Box::new(UnitScriptTrain::new(utt.index_of_name("Worker"))),
            Box::new(UnitScriptTrain::new(utt.index_of_name("Light"))),
        ]
    }

    fn next_action(gs: &GameState, player: i32) -> Option<PlayerAction> {
        let mut generator = PlayerActionGenerator::new(gs, player, 10).ok()?;
        generator.get_next_action(None)
    }

    /// The cached-base executor must accept/reject and return exactly what
    /// `AbstractAction::execute` (and therefore `GameState::is_unit_action_allowed`)
    /// does on states with pending actions.
    #[test]
    fn cached_base_execution_matches_shared_execution() {
        for map in ["maps/8x8/basesWorkers8x8.xml", "maps/melee14x12Mixed18.xml"] {
            let utt = UnitTypeTable::new(1, 1);
            let pgs = PhysicalGameState::load(map_path(map).to_str().unwrap(), &utt).unwrap();
            let mut gs = GameState::new(pgs, utt.clone());
            let templates = script_templates(&utt);
            for round in 0..3 {
                for player in 0..2 {
                    if let Some(mut action) = next_action(&gs, player) {
                        gs.issue(&mut action);
                    }
                    for unit in gs.get_units() {
                        for template in &templates {
                            let mut slow = match template.instantiate(unit, &gs) {
                                Some(script) => script,
                                None => continue,
                            };
                            let mut fast = match template.instantiate(unit, &gs) {
                                Some(script) => script,
                                None => continue,
                            };
                            let base = gs.get_resource_usage();
                            let fast_action = fast.get_action_with_base_usage(unit, &gs, &base);
                            let slow_action = slow.get_action(unit, &gs);
                            match (fast_action, slow_action) {
                                (None, None) => {}
                                (Some(fast_action), Some(slow_action)) => {
                                    assert!(
                                        fast_action.java_eq(&slow_action),
                                        "{map} round {round}: fast {fast_action:?} != slow {slow_action:?}"
                                    );
                                    assert_eq!(
                                        fast_action.resource_usage(unit, gs.pgs(), gs.utt()),
                                        slow_action.resource_usage(unit, gs.pgs(), gs.utt())
                                    );
                                }
                                (fast_action, slow_action) => panic!(
                                    "{map} round {round}: fast {fast_action:?} vs slow {slow_action:?}"
                                ),
                            }
                        }
                    }
                }
                gs.cycle().unwrap();
            }
        }
    }

    /// The occupancy-grid building scan must pick the same cell as Java's
    /// `getUnitAt` scan (x-major, strict improvement).
    #[test]
    fn building_position_matches_linear_scan() {
        fn reference(unit: &Unit, pgs: &PhysicalGameState) -> i32 {
            let mut best_pos = -1;
            let mut best_score = 0;
            for x in 0..pgs.width() {
                for y in 0..pgs.height() {
                    let pos = x + y * pgs.width();
                    if pgs.get_unit_at(x, y).is_none() {
                        let score = -((unit.x - x).abs() + (unit.y - y).abs());
                        if best_pos == -1 || score > best_score {
                            best_pos = pos;
                            best_score = score;
                        }
                    }
                }
            }
            best_pos
        }

        for map in ["maps/8x8/basesWorkers8x8.xml", "maps/melee14x12Mixed18.xml"] {
            let utt = UnitTypeTable::new(1, 1);
            let pgs = PhysicalGameState::load(map_path(map).to_str().unwrap(), &utt).unwrap();
            for unit in &pgs.units {
                assert_eq!(
                    UnitScriptBuild::find_building_position(unit, &pgs),
                    reference(unit, &pgs)
                );
            }
        }
    }
}
