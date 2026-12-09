//! `ai.ScriptsGenerator` subset used by Rojo and GRojoA3N.
//!
//! The jar ships the full genetic-programming script language. Rojo only uses a
//! fixed subset of its grammar, but the scripts are the actual search guidance,
//! so they are parsed and executed rather than replaced by hand-written
//! behaviours. The supported grammar is:
//!
//! ```text
//! script   := command*
//! command  := for(u) "(" command* ")"
//!           | if "(" condition ")" "(" command* ")" ("(" command* ")")?
//!           | attack(type, behaviour[, u])
//!           | harvest(qty[, u])
//!           | build(structure, qty, position[, u])
//!           | train(type, qty, position)
//!           | moveToUnit(type, target, behaviour[, u])
//!           | moveaway(type[, u])
//! condition:= HaveQtdEnemiesbyType(type, qty)
//!           | HaveQtdUnitsAttacking(type, qty)
//!           | HaveQtdUnitsbyType(type, qty)
//!           | HaveQtdUnitsHarversting(qty[, u])   // `u` is dropped by Java
//!           | HaveUnitsToDistantToEnemy(type, distance[, u])
//! ```
//!
//! Java quirks preserved (see also `docs` in the port report):
//! - Command state such as `HarvestBasic.unitsID` survives across frames and is
//!   shared by every MCTS node because `GuidedA3NW.scripts` is one list.
//! - `AbstractCommand.getUnitAlly` is never used by Rojo's commands.
//! - Behaviour filters compare against the *target* player, not the acting
//!   player, which is what makes `moveToUnit(Worker, Ally, ...)` select allies.
//! - `LessHealthyEnemy` and `MostHealthyEnemy` use maximum HP, not current HP.
//! - `BuildBasic.getResourceCost` always returns the Barracks cost.
//! - `BuildBasic.getQuantityUnitsBuilded` counts the source unit's type for
//!   actions already in the current `PlayerAction`, not the produced type.
//! - `MoveAwayBasic`'s unit variant targets the base's attack range while the
//!   global variant targets an adjacent position; the unit-variant guard also
//!   has an impossible player check.
//! - `HaveUnitsToDistantToEnemy` actually tests "within distance", despite its
//!   name.

use std::collections::{HashMap, HashSet};

use crate::action::{
    PlayerAction, ResourceUsage, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_RIGHT,
    DIRECTION_UP, TYPE_ATTACK_LOCATION, TYPE_HARVEST, TYPE_MOVE, TYPE_PRODUCE, TYPE_RETURN,
};
use crate::ai::bots::grojoa3n::fixes::GrojoFixes;
use crate::error::{Error, Result};
use crate::pathfinding::{AStarPathFinder, PathFinder};
use crate::pgs::PhysicalGameState;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Behavior {
    Closest,
    Farthest,
    LessHealthy,
    MostHealthy,
    Strongest,
    Weakest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlayerTarget {
    Enemy,
    Ally,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PositionType {
    Up,
    Right,
    Down,
    Left,
    EnemyDir,
}

impl PositionType {
    fn code(self) -> i32 {
        match self {
            PositionType::Up => DIRECTION_UP,
            PositionType::Right => DIRECTION_RIGHT,
            PositionType::Down => DIRECTION_DOWN,
            PositionType::Left => DIRECTION_LEFT,
            PositionType::EnemyDir => 4,
        }
    }

    fn by_name(name: &str) -> Result<Self> {
        match name {
            "Up" => Ok(PositionType::Up),
            "Right" => Ok(PositionType::Right),
            "Down" => Ok(PositionType::Down),
            "Left" => Ok(PositionType::Left),
            "EnemyDir" => Ok(PositionType::EnemyDir),
            other => Err(Error::Invalid(format!(
                "GRojoA3N script: unknown position '{other}'"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConstructionType {
    Base,
    Barracks,
    Both,
}

#[derive(Clone, Debug)]
struct TypeSet(Vec<UnitTypeId>);

impl TypeSet {
    fn contains(&self, unit: &Unit) -> bool {
        self.0.contains(&unit.type_id)
    }
}

/// Java's global `FunctionGPCompiler.counterCommands`; Rojo resets it before
/// parsing. Rust does not need the numeric command IDs, but keeping the command
/// order is enough for `usedCommands` bookkeeping.
#[derive(Default)]
struct ScriptContext {
    pf: AStarPathFinder,
    used_commands: HashSet<String>,
    counter_by_function: HashMap<u64, String>,
    fixes: GrojoFixes,
}

fn type_ids_for_names(utt: &UnitTypeTable, names: &[&str]) -> Result<Vec<UnitTypeId>> {
    names
        .iter()
        .map(|name| {
            utt.index_of_name(name).ok_or_else(|| {
                Error::Invalid(format!("GRojoA3N script: unit type '{name}' not in table"))
            })
        })
        .collect()
}

fn behavior_by_name(name: &str) -> Behavior {
    match name {
        "closest" => Behavior::Closest,
        "farthest" => Behavior::Farthest,
        "lessHealthy" => Behavior::LessHealthy,
        "mostHealthy" => Behavior::MostHealthy,
        "strongest" => Behavior::Strongest,
        "weakest" => Behavior::Weakest,
        // Java's `getBehaviorByName` falls back to RandomEnemy. Rojo's scripts
        // never rely on it; using `closest` keeps the interpreter total.
        _ => Behavior::Closest,
    }
}

fn player_target_by_name(name: &str) -> PlayerTarget {
    if name == "Ally" {
        PlayerTarget::Ally
    } else {
        PlayerTarget::Enemy
    }
}

fn construction_by_name(name: &str) -> Result<ConstructionType> {
    match name {
        "Base" => Ok(ConstructionType::Base),
        "Barrack" | "Barracks" => Ok(ConstructionType::Barracks),
        "All" => Ok(ConstructionType::Both),
        other => Err(Error::Invalid(format!(
            "GRojoA3N script: unknown construction '{other}'"
        ))),
    }
}

fn resources_used(
    current: &PlayerAction,
    pgs: &PhysicalGameState,
    utt: &UnitTypeTable,
) -> ResourceUsage {
    let mut resources = ResourceUsage::default();
    for (unit, action) in &current.actions {
        resources.merge(&action.resource_usage(unit, pgs, utt));
    }
    resources
}

fn resources_in_current_action(current: &PlayerAction, utt: &UnitTypeTable) -> i32 {
    current
        .actions
        .iter()
        .filter_map(|(_, action)| action.unit_type)
        .map(|type_id| utt.unit_types[type_id].cost)
        .sum()
}

fn player_resources(gs: &GameState, player: i32) -> i32 {
    gs.get_player(player).map(|p| p.resources).unwrap_or(0)
}

fn max_hp(gs: &GameState, unit: &Unit) -> i32 {
    gs.utt().unit_types[unit.type_id].hp
}

fn max_damage(gs: &GameState, unit: &Unit) -> i32 {
    gs.utt().unit_types[unit.type_id].max_damage
}

fn is_resource(gs: &GameState, unit: &Unit) -> bool {
    gs.utt().unit_types[unit.type_id].is_resource
}

fn is_stockpile(gs: &GameState, unit: &Unit) -> bool {
    gs.utt().unit_types[unit.type_id].is_stockpile
}

fn attack_range(gs: &GameState, unit: &Unit) -> i32 {
    gs.utt().unit_types[unit.type_id].attack_range
}

fn potential_units(
    gs: &GameState,
    current: &PlayerAction,
    player: i32,
    types: &TypeSet,
) -> Vec<Unit> {
    gs.get_units()
        .iter()
        .filter(|u| {
            u.player == player
                && current.get_action(u).is_none()
                && gs.get_action_assignment(u).is_none()
                && u.resources == 0
                && types.contains(u)
        })
        .cloned()
        .collect()
}

fn has_in_potential_units(
    gs: &GameState,
    current: &PlayerAction,
    unit: &Unit,
    player: i32,
    types: &TypeSet,
) -> bool {
    unit.player == player
        && current.get_action(unit).is_none()
        && gs.get_action_assignment(unit).is_none()
        && unit.resources == 0
        && types.contains(unit)
}

fn target_by_behavior(
    gs: &GameState,
    target_player: i32,
    behavior: Behavior,
    ally: &Unit,
    fixes: GrojoFixes,
) -> Option<Unit> {
    let mut best: Option<Unit> = None;
    let mut best_value: i32 = 0;
    for other in &gs.pgs().units {
        if other.player < 0 || other.player != target_player {
            continue;
        }
        let health = if fixes.health_behavior_current_hp {
            other.hitpoints
        } else {
            max_hp(gs, other)
        };
        let value = match behavior {
            Behavior::Closest => (other.x - ally.x).abs() + (other.y - ally.y).abs(),
            Behavior::Farthest => (other.x - ally.x).abs() + (other.y - ally.y).abs(),
            Behavior::LessHealthy => health,
            Behavior::MostHealthy => health,
            Behavior::Strongest => max_damage(gs, other),
            Behavior::Weakest => max_damage(gs, other),
        };
        let replace = match best {
            None => true,
            Some(_) => match behavior {
                Behavior::Closest | Behavior::LessHealthy | Behavior::Weakest => value < best_value,
                Behavior::Farthest | Behavior::MostHealthy | Behavior::Strongest => {
                    value > best_value
                }
            },
        };
        if replace {
            best = Some(other.clone());
            best_value = value;
        }
    }
    best
}

fn attack_action(
    ctx: &mut ScriptContext,
    gs: &GameState,
    unit: &Unit,
    target: &Unit,
    resources: &ResourceUsage,
) -> Option<UnitAction> {
    let dx = target.x - unit.x;
    let dy = target.y - unit.y;
    let range = attack_range(gs, unit);
    if dx * dx + dy * dy <= range * range {
        return Some(UnitAction::attack_location(target.x, target.y));
    }
    let target_position = (target.x + target.y * gs.pgs().width()) as usize;
    let action =
        ctx.pf
            .find_path_to_position_in_range(unit, target_position, range, gs, Some(resources))?;
    gs.is_unit_action_allowed(unit, &action).then_some(action)
}

fn adjacent_direction(unit: &Unit, x: i32, y: i32) -> Option<i32> {
    if x == unit.x && y == unit.y - 1 {
        Some(DIRECTION_UP)
    } else if x == unit.x + 1 && y == unit.y {
        Some(DIRECTION_RIGHT)
    } else if x == unit.x && y == unit.y + 1 {
        Some(DIRECTION_DOWN)
    } else if x == unit.x - 1 && y == unit.y {
        Some(DIRECTION_LEFT)
    } else {
        None
    }
}

fn harvest_action(
    ctx: &mut ScriptContext,
    gs: &GameState,
    unit: &Unit,
    target: &Unit,
    base: &Unit,
    resources: &ResourceUsage,
) -> Option<UnitAction> {
    let (goal, type_id) = if unit.resources == 0 {
        (target, TYPE_HARVEST)
    } else {
        (base, TYPE_RETURN)
    };
    let target_position = (goal.x + goal.y * gs.pgs().width()) as usize;
    if let Some(action) =
        ctx.pf
            .find_path_to_adjacent_position(unit, target_position, gs, Some(resources))
    {
        return gs.is_unit_action_allowed(unit, &action).then_some(action);
    }
    let direction = adjacent_direction(unit, goal.x, goal.y)?;
    Some(UnitAction::with_parameter(type_id, direction))
}

fn closest_base(gs: &GameState, player: i32, unit: &Unit) -> Option<Unit> {
    let mut best: Option<Unit> = None;
    let mut best_distance = 0;
    for other in &gs.pgs().units {
        if !is_stockpile(gs, other) || other.player != player {
            continue;
        }
        let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
        if best.is_some() && d >= best_distance {
            continue;
        }
        best = Some(other.clone());
        best_distance = d;
    }
    best
}

/// `HarvestBasic.getClosestResource`, including the malformed adjacency test
/// that accepts any candidate where either axis happens to be one cell away.
fn closest_resource(
    ctx: &mut ScriptContext,
    gs: &GameState,
    unit: &Unit,
    resources: &ResourceUsage,
) -> Option<Unit> {
    let mut best: Option<Unit> = None;
    let mut best_distance = 0;
    for other in gs.get_units() {
        if !is_resource(gs, other) {
            continue;
        }
        let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
        let no_path = ctx
            .pf
            .find_path_to_adjacent_position(
                unit,
                (other.x + other.y * gs.pgs().width()) as usize,
                gs,
                Some(resources),
            )
            .is_none();
        let looks_adjacent = unit.x == other.x + 1
            || unit.x == other.x - 1
            || unit.y == other.y + 1
            || unit.y == other.y - 1;
        if (best.is_some() && d >= best_distance) || (no_path && !looks_adjacent) {
            continue;
        }
        best = Some(other.clone());
        best_distance = d;
    }
    best
}

fn has_resources(gs: &GameState) -> bool {
    gs.get_units().iter().any(|u| is_resource(gs, u))
}

fn is_position_free(gs: &GameState, action: &UnitAction, unit: &Unit) -> bool {
    let (x, y) = match action.parameter {
        DIRECTION_UP => (unit.x, unit.y - 1),
        DIRECTION_RIGHT => (unit.x + 1, unit.y),
        DIRECTION_DOWN => (unit.x, unit.y + 1),
        DIRECTION_LEFT => (unit.x - 1, unit.y),
        _ => return false,
    };
    if x < 0 || y < 0 || x >= gs.pgs().width() || y >= gs.pgs().height() {
        return false;
    }
    gs.free(x, y)
}

fn ordered_enemy_unit(gs: &GameState, enemy: i32, utt: &UnitTypeTable) -> Option<Unit> {
    let base_type = utt.index_of_name("Base");
    let barracks_type = utt.index_of_name("Barracks");
    let mut base = None;
    let mut barracks = None;
    let mut other = None;
    for unit in gs.get_units() {
        if unit.player != enemy {
            continue;
        }
        if base.is_none() && Some(unit.type_id) == base_type {
            base = Some(unit.clone());
            continue;
        }
        if barracks.is_none() && Some(unit.type_id) == barracks_type {
            barracks = Some(unit.clone());
            continue;
        }
        if other.is_some() {
            break;
        }
        other = Some(unit.clone());
    }
    base.or(barracks).or(other)
}

fn directions_by_enemy(gs: &GameState, unit: &Unit, utt: &UnitTypeTable) -> Vec<i32> {
    let enemy = 1 - unit.player;
    let Some(enemy_unit) = ordered_enemy_unit(gs, enemy, utt) else {
        return Vec::new();
    };
    let mut directions = Vec::with_capacity(2);
    if enemy_unit.x >= unit.x {
        directions.push(DIRECTION_RIGHT);
    } else {
        directions.push(DIRECTION_LEFT);
    }
    if enemy_unit.y >= unit.y {
        directions.push(DIRECTION_DOWN);
    } else {
        directions.push(DIRECTION_UP);
    }
    directions
}

fn train_unit_based_in_priority_position(
    gs: &GameState,
    utt: &UnitTypeTable,
    unit: &Unit,
    type_id: UnitTypeId,
    position: PositionType,
) -> Option<UnitAction> {
    if position == PositionType::EnemyDir {
        for direction in directions_by_enemy(gs, unit, utt) {
            let action = UnitAction::with_unit_type(TYPE_PRODUCE, direction, type_id);
            if !gs.is_unit_action_allowed(unit, &action) || !is_position_free(gs, &action, unit) {
                continue;
            }
            return Some(action);
        }
        None
    } else {
        let action = UnitAction::with_unit_type(TYPE_PRODUCE, position.code(), type_id);
        if gs.is_unit_action_allowed(unit, &action) && is_position_free(gs, &action, unit) {
            Some(action)
        } else {
            None
        }
    }
}

fn train_score(x: i32, y: i32, type_id: UnitTypeId, player: i32, gs: &GameState) -> i32 {
    let type_can_harvest = gs.utt().unit_types[type_id].can_harvest;
    let mut distance = 0;
    let mut first = true;
    for unit in gs.get_units() {
        let relevant = if type_can_harvest {
            is_resource(gs, unit)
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

/// `ai.abstraction.Train.execute`.
fn train_action(gs: &GameState, unit: &Unit, type_id: UnitTypeId) -> Option<UnitAction> {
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
        let score = train_score(x, y, type_id, unit.player, gs);
        if best_direction == -1 || score > best_score {
            best_score = score;
            best_direction = direction;
        }
    }
    if best_direction == -1 {
        return None;
    }
    let action = UnitAction::with_unit_type(TYPE_PRODUCE, best_direction, type_id);
    gs.is_unit_action_allowed(unit, &action).then_some(action)
}

fn train_translate_unit_action(
    gs: &GameState,
    utt: &UnitTypeTable,
    unit: &Unit,
    types: &[UnitTypeId],
    position: PositionType,
) -> Option<UnitAction> {
    let player = unit.player;
    for &type_id in types {
        if player_resources(gs, player) < utt.unit_types[type_id].cost {
            continue;
        }
        let action = train_unit_based_in_priority_position(gs, utt, unit, type_id, position)
            .or_else(|| train_action(gs, unit, type_id));
        if action
            .as_ref()
            .is_some_and(|a| a.action_type == TYPE_PRODUCE)
        {
            return action;
        }
    }
    None
}

fn count_units_by_type(gs: &GameState, player: i32, type_id: UnitTypeId) -> i32 {
    gs.get_units()
        .iter()
        .filter(|u| u.player == player && u.type_id == type_id)
        .count() as i32
}

fn quantity_units_built_train(
    gs: &GameState,
    current: &PlayerAction,
    player: i32,
    type_id: UnitTypeId,
) -> i32 {
    let mut quantity = count_units_by_type(gs, player, type_id);
    for (_, action) in &current.actions {
        if action.unit_type == Some(type_id) {
            quantity += 1;
        }
    }
    quantity
}

fn quantity_units_built_build(
    gs: &GameState,
    current: &PlayerAction,
    player: i32,
    construction: ConstructionType,
    fixes: GrojoFixes,
) -> i32 {
    let type_ids: Vec<UnitTypeId> = match construction {
        ConstructionType::Base => gs.utt().index_of_name("Base").into_iter().collect(),
        ConstructionType::Barracks => gs.utt().index_of_name("Barracks").into_iter().collect(),
        ConstructionType::Both => {
            let mut ids = Vec::new();
            if let Some(id) = gs.utt().index_of_name("Base") {
                ids.push(id);
            }
            if let Some(id) = gs.utt().index_of_name("Barracks") {
                ids.push(id);
            }
            ids
        }
    };
    let mut quantity = 0;
    for type_id in &type_ids {
        quantity += count_units_by_type(gs, player, *type_id);
    }
    if fixes.produced_type_build_count {
        // Count only structures actually being produced, by produced type.
        for (_, action) in &current.actions {
            if action.action_type != TYPE_PRODUCE {
                continue;
            }
            if let Some(produced) = action.unit_type {
                if type_ids.contains(&produced) {
                    quantity += 1;
                }
            }
        }
    } else {
        // Java bug: it compares the *source* unit's type, not the produced type.
        for (unit, _) in &current.actions {
            if type_ids.contains(&unit.type_id) {
                quantity += 1;
            }
        }
    }
    quantity
}

fn construction_type_id(gs: &GameState, construction: ConstructionType) -> Result<UnitTypeId> {
    let name = match construction {
        ConstructionType::Base => "Base",
        ConstructionType::Barracks => "Barracks",
        ConstructionType::Both => "Base",
    };
    gs.utt()
        .index_of_name(name)
        .ok_or_else(|| Error::Invalid(format!("GRojoA3N script: missing unit type {name}")))
}

fn direction_by_enemy(
    gs: &GameState,
    utt: &UnitTypeTable,
    unit: &Unit,
    position: PositionType,
    type_id: UnitTypeId,
) -> Option<UnitAction> {
    if position == PositionType::EnemyDir {
        for direction in directions_by_enemy(gs, unit, utt) {
            let action = UnitAction::with_unit_type(TYPE_PRODUCE, direction, type_id);
            if gs.is_unit_action_allowed(unit, &action) && is_position_free(gs, &action, unit) {
                return Some(action);
            }
        }
        None
    } else {
        let action = UnitAction::with_unit_type(TYPE_PRODUCE, position.code(), type_id);
        if gs.is_unit_action_allowed(unit, &action) && is_position_free(gs, &action, unit) {
            Some(action)
        } else {
            None
        }
    }
}

fn move_to_unit_action(
    ctx: &mut ScriptContext,
    gs: &GameState,
    unit: &Unit,
    target: &Unit,
    resources: &ResourceUsage,
) -> Option<UnitAction> {
    let target_position = (target.x + target.y * gs.pgs().width()) as usize;
    let action = ctx.pf.find_path_to_position_in_range(
        unit,
        target_position,
        attack_range(gs, unit),
        gs,
        Some(resources),
    )?;
    (action.action_type == TYPE_ATTACK_LOCATION || action.action_type == TYPE_MOVE)
        .then_some(action)
}

fn farthest_ally_base(gs: &GameState, player: i32, unit: &Unit) -> Option<Unit> {
    let mut best: Option<Unit> = None;
    let mut best_distance = 0;
    for other in gs.get_units() {
        let is_base = gs.utt().unit_types[other.type_id].name == "Base";
        if !is_base || other.player < 0 || other.player != player {
            continue;
        }
        let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
        if best.is_some() && d <= best_distance {
            continue;
        }
        best = Some(other.clone());
        best_distance = d;
    }
    best
}

#[derive(Clone, Debug)]
enum Condition {
    QtdEnemiesByType {
        quantity: i32,
        types: TypeSet,
    },
    QtdUnitsAttacking {
        quantity: i32,
        types: TypeSet,
    },
    QtdUnitsByType {
        quantity: i32,
        types: TypeSet,
    },
    QtdUnitsHarvesting {
        quantity: i32,
    },
    UnitsToDistantToEnemy {
        distance: i32,
        types: TypeSet,
        needs_unit: bool,
    },
}

impl Condition {
    fn needs_unit(&self) -> bool {
        matches!(
            self,
            Condition::UnitsToDistantToEnemy {
                needs_unit: true,
                ..
            }
        )
    }

    fn evaluate(
        &self,
        ctx: &ScriptContext,
        gs: &GameState,
        player: i32,
        current: &PlayerAction,
        unit: Option<&Unit>,
    ) -> bool {
        match self {
            Condition::QtdEnemiesByType { quantity, types } => {
                let count = gs
                    .get_units()
                    .iter()
                    .filter(|u| u.player == 1 - player && types.contains(u))
                    .count() as i32;
                count >= *quantity
            }
            Condition::QtdUnitsAttacking { quantity, types } => {
                let mut count = 0;
                for (unit_id, action) in &ctx.counter_by_function {
                    if action != "attack" {
                        continue;
                    }
                    let Some(unit) = gs.get_unit(*unit_id) else {
                        continue;
                    };
                    // Java's `getUnitByIdFree` is inverted: it returns true
                    // only when the unit currently has a `PlayerAction` or game
                    // assignment. This is the actual competition behaviour.
                    if current.get_action(unit).is_none()
                        && gs.get_action_assignment(unit).is_none()
                    {
                        continue;
                    }
                    if types.contains(unit) {
                        count += 1;
                    }
                }
                count >= *quantity
            }
            Condition::QtdUnitsByType { quantity, types } => {
                let count = gs
                    .get_units()
                    .iter()
                    .filter(|u| u.player == player && types.contains(u))
                    .count() as i32;
                count >= *quantity
            }
            Condition::QtdUnitsHarvesting { quantity } => {
                // The unit argument is dropped by Java's compiler, and this
                // condition ignores it even in the per-unit path.
                let mut count = 0;
                for (unit_id, action) in &ctx.counter_by_function {
                    if action != "harvest" {
                        continue;
                    }
                    let Some(unit) = gs.get_unit(*unit_id) else {
                        continue;
                    };
                    if current.get_action(unit).is_none()
                        && gs.get_action_assignment(unit).is_none()
                    {
                        continue;
                    }
                    count += 1;
                }
                count >= *quantity
            }
            Condition::UnitsToDistantToEnemy {
                distance, types, ..
            } => {
                let within = |ally: &Unit| {
                    gs.get_units().iter().any(|other| {
                        if other.player < 0 || other.player == player {
                            return false;
                        }
                        let dx = (other.x - ally.x) as f64;
                        let dy = (other.y - ally.y) as f64;
                        dx * dx + dy * dy <= (*distance as f64) * (*distance as f64)
                    })
                };
                if let Some(ally) = unit {
                    if !types.contains(ally) {
                        return false;
                    }
                    return within(ally);
                }
                gs.get_units()
                    .iter()
                    .filter(|u| u.player == player && types.contains(u))
                    .any(within)
            }
        }
    }
}

#[derive(Clone, Debug)]
struct AttackCommand {
    types: TypeSet,
    target: PlayerTarget,
    behavior: Behavior,
    needs_unit: bool,
}

#[derive(Clone, Debug)]
struct HarvestCommand {
    quantity: i32,
    needs_unit: bool,
    units_id: JavaLongSet,
}

/// Insertion-preserving set of `long` unit IDs that iterates in the order of a
/// Java `HashSet<Long>` / `HashMap<Long, ...>`.
///
/// `HarvestBasic.unitsID` is such a set, and the order determines the order of
/// harvest actions inside a `PlayerAction`. Reproducing it keeps script-only
/// action streams comparable with Java, including the FourBases8x8 case where
/// IDs 61, 67 and 92 iterate as 67, 92, 61.
#[derive(Clone, Debug, Default)]
struct JavaLongSet {
    values: Vec<u64>,
}

impl JavaLongSet {
    fn len(&self) -> usize {
        self.values.len()
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn contains(&self, value: u64) -> bool {
        self.values.contains(&value)
    }

    fn insert(&mut self, value: u64) {
        if !self.contains(value) {
            self.values.push(value);
        }
    }

    fn remove(&mut self, value: u64) {
        if let Some(position) = self.values.iter().position(|candidate| *candidate == value) {
            self.values.remove(position);
        }
    }

    /// Iterate in Java `HashMap` table order for the capacity the set would
    /// currently have (`16` until 12 entries, then doubling).
    fn java_iter(&self) -> Vec<u64> {
        let mut capacity = 16usize;
        while self.values.len() > capacity * 3 / 4 {
            capacity *= 2;
        }
        let mut ordered: Vec<(usize, u64)> = self
            .values
            .iter()
            .map(|value| {
                let hash = *value ^ (*value >> 32);
                let spread = hash ^ (hash >> 16);
                ((spread as usize) & (capacity - 1), *value)
            })
            .collect();
        ordered.sort_by_key(|(bucket, _)| *bucket);
        ordered.into_iter().map(|(_, value)| value).collect()
    }
}

#[derive(Clone, Debug)]
struct BuildCommand {
    construction: ConstructionType,
    quantity: i32,
    position: PositionType,
    needs_unit: bool,
}

#[derive(Clone, Debug)]
struct TrainCommand {
    build_from: ConstructionType,
    types: Vec<UnitTypeId>,
    quantity: i32,
    position: PositionType,
}

#[derive(Clone, Debug)]
struct MoveToUnitCommand {
    types: TypeSet,
    target: PlayerTarget,
    behavior: Behavior,
    needs_unit: bool,
}

#[derive(Clone, Debug)]
struct MoveAwayCommand {
    types: TypeSet,
    needs_unit: bool,
}

#[derive(Clone, Debug)]
enum Command {
    For(Vec<Command>),
    If {
        condition: Condition,
        then_commands: Vec<Command>,
        else_commands: Vec<Command>,
    },
    Attack(AttackCommand),
    Harvest(HarvestCommand),
    Build(BuildCommand),
    Train(TrainCommand),
    MoveToUnit(MoveToUnitCommand),
    MoveAway(MoveAwayCommand),
}

impl Command {
    fn is_unit_command(&self) -> bool {
        matches!(
            self,
            Command::Attack(_)
                | Command::Harvest(_)
                | Command::Build(_)
                | Command::MoveToUnit(_)
                | Command::MoveAway(_)
                | Command::If { .. }
        )
    }

    fn needs_unit(&self) -> bool {
        match self {
            Command::Attack(command) => command.needs_unit,
            Command::Harvest(command) => command.needs_unit,
            Command::Build(command) => command.needs_unit,
            Command::MoveToUnit(command) => command.needs_unit,
            Command::MoveAway(command) => command.needs_unit,
            Command::If {
                condition,
                then_commands,
                else_commands,
            } => {
                condition.needs_unit()
                    || then_commands
                        .iter()
                        .any(|c| c.is_unit_command() && c.needs_unit())
                    || else_commands
                        .iter()
                        .any(|c| c.is_unit_command() && c.needs_unit())
            }
            Command::For(_) | Command::Train(_) => false,
        }
    }

    fn execute(
        &mut self,
        ctx: &mut ScriptContext,
        gs: &GameState,
        player: i32,
        current: PlayerAction,
        unit: Option<&Unit>,
        utt: &UnitTypeTable,
    ) -> Result<PlayerAction> {
        match self {
            Command::For(commands) => {
                let mut current = current;
                let units: Vec<Unit> = gs
                    .get_units()
                    .iter()
                    .filter(|u| u.player == player)
                    .cloned()
                    .collect();
                for ally in &units {
                    for command in commands.iter_mut() {
                        if command.is_unit_command() && command.needs_unit() {
                            current = command.execute(ctx, gs, player, current, Some(ally), utt)?;
                        } else {
                            current = command.execute(ctx, gs, player, current, None, utt)?;
                        }
                    }
                }
                Ok(current)
            }
            Command::If {
                condition,
                then_commands,
                else_commands,
            } => {
                let with_unit = unit.filter(|_| condition.needs_unit());
                let condition_result = condition.evaluate(ctx, gs, player, &current, with_unit);
                let commands = if condition_result {
                    then_commands
                } else {
                    else_commands
                };
                let mut current = current;
                for command in commands.iter_mut() {
                    if command.is_unit_command() && command.needs_unit() {
                        if let Some(ally) = unit {
                            current = command.execute(ctx, gs, player, current, Some(ally), utt)?;
                        } else {
                            // Java's global `IfFunction.getAction` still calls
                            // the global command method for unit commands.
                            current = command.execute(ctx, gs, player, current, None, utt)?;
                        }
                    } else {
                        current = command.execute(ctx, gs, player, current, None, utt)?;
                    }
                }
                Ok(current)
            }
            Command::Attack(command) => command.execute(ctx, gs, player, current, unit, utt),
            Command::Harvest(command) => command.execute(ctx, gs, player, current, unit, utt),
            Command::Build(command) => command.execute(ctx, gs, player, current, unit, utt),
            Command::Train(command) => command.execute(ctx, gs, player, current, utt),
            Command::MoveToUnit(command) => command.execute(ctx, gs, player, current, unit, utt),
            Command::MoveAway(command) => command.execute(ctx, gs, player, current, unit, utt),
        }
    }
}

impl AttackCommand {
    fn execute(
        &self,
        ctx: &mut ScriptContext,
        gs: &GameState,
        player: i32,
        current: PlayerAction,
        unit: Option<&Unit>,
        utt: &UnitTypeTable,
    ) -> Result<PlayerAction> {
        let target_player = match self.target {
            PlayerTarget::Ally => player,
            PlayerTarget::Enemy => 1 - player,
        };
        let mut current = current;
        let pgs = gs.pgs();
        let mut resources = resources_used(&current, pgs, utt);
        let candidates: Vec<Unit> = match unit {
            Some(ally) => {
                if has_in_potential_units(gs, &current, ally, player, &self.types) {
                    vec![ally.clone()]
                } else {
                    Vec::new()
                }
            }
            None => potential_units(gs, &current, player, &self.types),
        };
        for ally in candidates {
            if gs.get_action_assignment(&ally).is_some() {
                continue;
            }
            let Some(target) =
                target_by_behavior(gs, target_player, self.behavior, &ally, ctx.fixes)
            else {
                continue;
            };
            let Some(action) = attack_action(ctx, gs, &ally, &target, &resources) else {
                continue;
            };
            if action.action_type != TYPE_ATTACK_LOCATION && action.action_type != TYPE_MOVE {
                continue;
            }
            ctx.used_commands.insert("attack".to_string());
            ctx.counter_by_function
                .insert(ally.id, "attack".to_string());
            resources.merge(&action.resource_usage(&ally, pgs, utt));
            current.add_unit_action(ally, action);
        }
        Ok(current)
    }
}

impl HarvestCommand {
    fn units_to_harvest(&mut self, gs: &GameState, player: i32, current: &PlayerAction) {
        let mut other_player = Vec::new();
        for id in self.units_id.values.iter().copied() {
            match gs.get_unit(id) {
                Some(unit) if unit.player == player => {}
                _ => other_player.push(id),
            }
        }
        for id in other_player {
            self.units_id.remove(id);
        }
        if self.units_id.is_empty() {
            for unit in gs.get_units() {
                if unit.player != player
                    || gs.get_action_assignment(unit).is_some()
                    || current.get_action(unit).is_some()
                    || self.units_id.len() >= self.quantity as usize
                    || unit.type_id != gs.utt().index_of_name("Worker").unwrap_or(usize::MAX)
                {
                    continue;
                }
                self.units_id.insert(unit.id);
            }
        } else {
            let mut removed = Vec::new();
            for id in self.units_id.values.iter().copied() {
                if gs.get_unit(id).is_none() {
                    removed.push(id);
                }
            }
            for id in removed {
                self.units_id.remove(id);
            }
            for unit in gs.get_units() {
                if unit.player != player
                    || gs.get_action_assignment(unit).is_some()
                    || current.get_action(unit).is_some()
                    || self.units_id.len() >= self.quantity as usize
                    || unit.type_id != gs.utt().index_of_name("Worker").unwrap_or(usize::MAX)
                {
                    continue;
                }
                self.units_id.insert(unit.id);
            }
        }
    }

    fn execute(
        &mut self,
        ctx: &mut ScriptContext,
        gs: &GameState,
        player: i32,
        current: PlayerAction,
        unit: Option<&Unit>,
        utt: &UnitTypeTable,
    ) -> Result<PlayerAction> {
        if !has_resources(gs) {
            return Ok(current);
        }
        let mut current = current;
        let pgs = gs.pgs();
        let mut resources = resources_used(&current, pgs, utt);
        self.units_to_harvest(gs, player, &current);
        let ids: Vec<u64> = self.units_id.java_iter();
        for id in ids {
            if let Some(ally) = unit {
                if ally.id != id {
                    continue;
                }
            }
            let Some(unit_now) = gs.get_unit(id).cloned() else {
                continue;
            };
            if gs.get_action_assignment(&unit_now).is_some()
                || current.get_action(&unit_now).is_some()
            {
                continue;
            }
            let Some(base) = closest_base(gs, player, &unit_now) else {
                continue;
            };
            let Some(resource) = closest_resource(ctx, gs, &unit_now, &resources) else {
                continue;
            };
            let Some(action) = harvest_action(ctx, gs, &unit_now, &resource, &base, &resources)
            else {
                continue;
            };
            ctx.used_commands.insert("harvest".to_string());
            ctx.counter_by_function
                .insert(unit_now.id, "harvest".to_string());
            resources.merge(&action.resource_usage(&unit_now, pgs, utt));
            current.add_unit_action(unit_now, action);
        }
        Ok(current)
    }
}

impl BuildCommand {
    fn execute(
        &self,
        ctx: &mut ScriptContext,
        gs: &GameState,
        player: i32,
        current: PlayerAction,
        _unit: Option<&Unit>,
        utt: &UnitTypeTable,
    ) -> Result<PlayerAction> {
        if self.quantity
            <= quantity_units_built_build(gs, &current, player, self.construction, ctx.fixes)
        {
            return Ok(current);
        }
        let type_id = construction_type_id(gs, self.construction)?;
        let resources_used_now = resources_in_current_action(&current, utt)
            + gs.get_resource_usage().get_resources_used(player as usize);
        let cost = if ctx.fixes.build_cost_by_target {
            utt.unit_types[type_id].cost
        } else {
            // Java bug: always charges the Barracks cost, even for a Base.
            utt.index_of_name("Barracks")
                .map(|id| utt.unit_types[id].cost)
                .unwrap_or(0)
        };
        if player_resources(gs, player) - resources_used_now < cost {
            return Ok(current);
        }
        let mut current = current;
        let worker_type = gs.utt().index_of_name("Worker");
        let Some(worker_type) = worker_type else {
            return Ok(current);
        };
        for candidate in gs.get_units() {
            if candidate.player != player
                || candidate.type_id != worker_type
                || gs.get_action_assignment(candidate).is_some()
                || current.get_action(candidate).is_some()
            {
                continue;
            }
            let Some(action) = direction_by_enemy(gs, utt, candidate, self.position, type_id)
            else {
                continue;
            };
            ctx.used_commands.insert("build".to_string());
            ctx.counter_by_function
                .insert(candidate.id, "build".to_string());
            current.add_unit_action(candidate.clone(), action);
            break;
        }
        Ok(current)
    }
}

impl TrainCommand {
    fn execute(
        &self,
        ctx: &mut ScriptContext,
        gs: &GameState,
        player: i32,
        current: PlayerAction,
        utt: &UnitTypeTable,
    ) -> Result<PlayerAction> {
        let mut current = current;
        let resources_used_now = resources_in_current_action(&current, utt)
            + gs.get_resource_usage().get_resources_used(player as usize);
        let mut min_cost = 999;
        for &type_id in &self.types {
            min_cost = min_cost.min(utt.unit_types[type_id].cost);
        }
        let built = self
            .types
            .iter()
            .map(|type_id| quantity_units_built_train(gs, &current, player, *type_id))
            .sum::<i32>();
        if !(player_resources(gs, player) - resources_used_now >= min_cost && self.quantity > built)
        {
            return Ok(current);
        }
        let build_from_ids: Vec<UnitTypeId> = match self.build_from {
            ConstructionType::Base => gs.utt().index_of_name("Base").into_iter().collect(),
            ConstructionType::Barracks => gs.utt().index_of_name("Barracks").into_iter().collect(),
            ConstructionType::Both => ["Base", "Barracks"]
                .iter()
                .filter_map(|name| gs.utt().index_of_name(name))
                .collect(),
        };
        if build_from_ids.is_empty() {
            return Ok(current);
        }
        let mut used = resources_used_now;
        for candidate in gs.get_units() {
            if candidate.player != player || !build_from_ids.contains(&candidate.type_id) {
                continue;
            }
            if gs.get_action_assignment(candidate).is_some()
                || current.get_action(candidate).is_some()
            {
                continue;
            }
            let Some(action) =
                train_translate_unit_action(gs, utt, candidate, &self.types, self.position)
            else {
                continue;
            };
            let Some(action_type) = action.unit_type else {
                continue;
            };
            if player_resources(gs, player) - used < utt.unit_types[action_type].cost {
                continue;
            }
            used += utt.unit_types[action_type].cost;
            ctx.used_commands.insert("train".to_string());
            ctx.counter_by_function
                .insert(candidate.id, "train".to_string());
            current.add_unit_action(candidate.clone(), action);
        }
        Ok(current)
    }
}

impl MoveToUnitCommand {
    fn execute(
        &self,
        ctx: &mut ScriptContext,
        gs: &GameState,
        player: i32,
        current: PlayerAction,
        unit: Option<&Unit>,
        utt: &UnitTypeTable,
    ) -> Result<PlayerAction> {
        let target_player = match self.target {
            PlayerTarget::Ally => player,
            PlayerTarget::Enemy => 1 - player,
        };
        let mut current = current;
        let pgs = gs.pgs();
        let mut resources = resources_used(&current, pgs, utt);
        let candidates: Vec<Unit> = match unit {
            Some(ally) => {
                if current.get_action(ally).is_some() {
                    return Ok(current);
                }
                if has_in_potential_units(gs, &current, ally, player, &self.types) {
                    vec![ally.clone()]
                } else {
                    Vec::new()
                }
            }
            None => potential_units(gs, &current, player, &self.types),
        };
        for ally in candidates {
            if gs.get_action_assignment(&ally).is_some() {
                continue;
            }
            let Some(target) =
                target_by_behavior(gs, target_player, self.behavior, &ally, ctx.fixes)
            else {
                continue;
            };
            let Some(action) = move_to_unit_action(ctx, gs, &ally, &target, &resources) else {
                continue;
            };
            ctx.used_commands.insert("moveToUnit".to_string());
            ctx.counter_by_function
                .insert(ally.id, "moveToUnit".to_string());
            resources.merge(&action.resource_usage(&ally, pgs, utt));
            current.add_unit_action(ally, action);
        }
        Ok(current)
    }
}

impl MoveAwayCommand {
    fn execute(
        &self,
        ctx: &mut ScriptContext,
        gs: &GameState,
        player: i32,
        current: PlayerAction,
        unit: Option<&Unit>,
        utt: &UnitTypeTable,
    ) -> Result<PlayerAction> {
        let mut current = current;
        let pgs = gs.pgs();
        let mut resources = resources_used(&current, pgs, utt);
        let candidates: Vec<Unit> = match unit {
            Some(ally) => {
                // Java's guard only returns when an action exists *and* the
                // unit belongs to another player; the second condition is never
                // true in the script's own loop.
                if current.get_action(ally).is_some() && ally.player != player {
                    return Ok(current);
                }
                if has_in_potential_units(gs, &current, ally, player, &self.types) {
                    vec![ally.clone()]
                } else {
                    Vec::new()
                }
            }
            None => potential_units(gs, &current, player, &self.types),
        };
        for ally in candidates {
            if gs.get_action_assignment(&ally).is_some() {
                continue;
            }
            let Some(base) = farthest_ally_base(gs, player, &ally) else {
                continue;
            };
            let base_position = (base.x + base.y * pgs.width()) as usize;
            let action = if unit.is_some() {
                // Unit variant: path to attack range of the base.
                ctx.pf.find_path_to_position_in_range(
                    &ally,
                    base_position,
                    attack_range(gs, &ally),
                    gs,
                    Some(&resources),
                )
            } else {
                // Global variant: path adjacent to the base.
                ctx.pf
                    .find_path_to_adjacent_position(&ally, base_position, gs, Some(&resources))
            };
            let Some(action) = action else { continue };
            if action.action_type != TYPE_ATTACK_LOCATION && action.action_type != TYPE_MOVE {
                continue;
            }
            ctx.used_commands.insert("moveAway".to_string());
            ctx.counter_by_function
                .insert(ally.id, "moveAway".to_string());
            resources.merge(&action.resource_usage(&ally, pgs, utt));
            current.add_unit_action(ally, action);
        }
        Ok(current)
    }
}

struct Parser<'a> {
    tokens: Vec<String>,
    position: usize,
    utt: &'a UnitTypeTable,
}

impl<'a> Parser<'a> {
    fn new(code: &str, utt: &'a UnitTypeTable) -> Self {
        let mut tokens = Vec::new();
        let mut current = String::new();
        for ch in code.chars() {
            if ch == '(' || ch == ')' || ch == ',' {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
                tokens.push(ch.to_string());
            } else if ch.is_whitespace() {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            } else {
                current.push(ch);
            }
        }
        if !current.is_empty() {
            tokens.push(current);
        }
        Parser {
            tokens,
            position: 0,
            utt,
        }
    }

    fn peek(&self) -> Option<&str> {
        self.tokens.get(self.position).map(String::as_str)
    }

    fn next(&mut self) -> Result<String> {
        let token = self
            .tokens
            .get(self.position)
            .cloned()
            .ok_or_else(|| Error::Invalid("GRojoA3N script: unexpected end".to_string()))?;
        self.position += 1;
        Ok(token)
    }

    fn expect(&mut self, expected: &str) -> Result<()> {
        let token = self.next()?;
        if token != expected {
            return Err(Error::Invalid(format!(
                "GRojoA3N script: expected '{expected}', got '{token}'"
            )));
        }
        Ok(())
    }

    fn parse(&mut self) -> Result<Vec<Command>> {
        self.parse_commands(false)
    }

    fn parse_commands(&mut self, require_paren: bool) -> Result<Vec<Command>> {
        let mut commands = Vec::new();
        loop {
            match self.peek() {
                None => {
                    if require_paren {
                        return Err(Error::Invalid("GRojoA3N script: missing ')'".to_string()));
                    }
                    break;
                }
                Some(")") => {
                    if require_paren {
                        self.position += 1;
                        break;
                    }
                    return Err(Error::Invalid(
                        "GRojoA3N script: unexpected ')'".to_string(),
                    ));
                }
                _ => commands.push(self.parse_command()?),
            }
        }
        Ok(commands)
    }

    fn parse_command(&mut self) -> Result<Command> {
        let name = self.next()?;
        match name.as_str() {
            "for" => {
                self.expect("(")?;
                let _variable = self.next()?;
                self.expect(")")?;
                self.expect("(")?;
                let body = self.parse_commands(true)?;
                Ok(Command::For(body))
            }
            "if" => {
                self.expect("(")?;
                let condition = self.parse_condition()?;
                self.expect(")")?;
                self.expect("(")?;
                let then_commands = self.parse_commands(true)?;
                let else_commands = if self.peek() == Some("(") {
                    self.position += 1;
                    self.parse_commands(true)?
                } else {
                    Vec::new()
                };
                Ok(Command::If {
                    condition,
                    then_commands,
                    else_commands,
                })
            }
            _ => {
                self.expect("(")?;
                let mut args = Vec::new();
                while self.peek() != Some(")") {
                    if self.peek() == Some(",") {
                        self.position += 1;
                        continue;
                    }
                    args.push(self.next()?);
                }
                self.expect(")")?;
                self.build_basic(&name, &args)
            }
        }
    }

    fn parse_condition(&mut self) -> Result<Condition> {
        let name = self.next()?;
        self.expect("(")?;
        let mut args = Vec::new();
        while self.peek() != Some(")") {
            if self.peek() == Some(",") {
                self.position += 1;
                continue;
            }
            args.push(self.next()?);
        }
        self.expect(")")?;
        let quantity = |index: usize| -> Result<i32> {
            args.get(index)
                .ok_or_else(|| Error::Invalid("GRojoA3N script: missing quantity".to_string()))?
                .parse::<i32>()
                .map_err(|_| Error::Invalid("GRojoA3N script: bad quantity".to_string()))
        };
        let types = |index: usize| -> Result<TypeSet> {
            let name = args
                .get(index)
                .ok_or_else(|| Error::Invalid("GRojoA3N script: missing unit type".to_string()))?;
            Ok(TypeSet(type_ids_for_names(self.utt, &[name.as_str()])?))
        };
        match name.as_str() {
            "HaveQtdEnemiesbyType" => Ok(Condition::QtdEnemiesByType {
                quantity: quantity(1)?,
                types: types(0)?,
            }),
            "HaveQtdUnitsAttacking" => Ok(Condition::QtdUnitsAttacking {
                quantity: quantity(1)?,
                types: types(0)?,
            }),
            "HaveQtdUnitsbyType" => Ok(Condition::QtdUnitsByType {
                quantity: quantity(1)?,
                types: types(0)?,
            }),
            "HaveQtdUnitsHarversting" => Ok(Condition::QtdUnitsHarvesting {
                quantity: quantity(0)?,
            }),
            "HaveUnitsToDistantToEnemy" => Ok(Condition::UnitsToDistantToEnemy {
                types: types(0)?,
                distance: quantity(1)?,
                needs_unit: args.len() > 2,
            }),
            other => Err(Error::Invalid(format!(
                "GRojoA3N script: condition '{other}' is not used by Rojo and is not ported"
            ))),
        }
    }

    fn build_basic(&mut self, name: &str, args: &[String]) -> Result<Command> {
        let arg = |index: usize| -> Result<&str> {
            args.get(index).map(String::as_str).ok_or_else(|| {
                Error::Invalid(format!("GRojoA3N script: {name} missing arg {index}"))
            })
        };
        match name {
            "attack" => Ok(Command::Attack(AttackCommand {
                types: TypeSet(type_ids_for_names(self.utt, &[arg(0)?])?),
                target: PlayerTarget::Enemy,
                behavior: behavior_by_name(arg(1)?),
                needs_unit: args.len() > 2,
            })),
            "harvest" => Ok(Command::Harvest(HarvestCommand {
                quantity: arg(0)?.parse::<i32>().map_err(|_| {
                    Error::Invalid("GRojoA3N script: bad harvest quantity".to_string())
                })?,
                needs_unit: args.len() > 1,
                units_id: JavaLongSet::default(),
            })),
            "build" => Ok(Command::Build(BuildCommand {
                construction: construction_by_name(arg(0)?)?,
                quantity: arg(1)?.parse::<i32>().map_err(|_| {
                    Error::Invalid("GRojoA3N script: bad build quantity".to_string())
                })?,
                position: PositionType::by_name(arg(2)?)?,
                needs_unit: args.len() > 3,
            })),
            "train" => {
                let type_name = arg(0)?;
                let (build_from, types) = if type_name == "All" {
                    (
                        ConstructionType::Both,
                        type_ids_for_names(self.utt, &["Worker", "Light", "Ranged", "Heavy"])?,
                    )
                } else {
                    (
                        if type_name == "Worker" {
                            ConstructionType::Base
                        } else {
                            ConstructionType::Barracks
                        },
                        type_ids_for_names(self.utt, &[type_name])?,
                    )
                };
                Ok(Command::Train(TrainCommand {
                    build_from,
                    types,
                    quantity: arg(1)?.parse::<i32>().map_err(|_| {
                        Error::Invalid("GRojoA3N script: bad train quantity".to_string())
                    })?,
                    position: PositionType::by_name(arg(2)?)?,
                }))
            }
            "moveToUnit" => Ok(Command::MoveToUnit(MoveToUnitCommand {
                types: TypeSet(type_ids_for_names(self.utt, &[arg(0)?])?),
                target: player_target_by_name(arg(1)?),
                behavior: behavior_by_name(arg(2)?),
                needs_unit: args.len() > 3,
            })),
            "moveaway" => Ok(Command::MoveAway(MoveAwayCommand {
                types: TypeSet(type_ids_for_names(self.utt, &[arg(0)?])?),
                needs_unit: args.len() > 1,
            })),
            other => Err(Error::Invalid(format!(
                "GRojoA3N script: command '{other}' is not used by Rojo and is not ported"
            ))),
        }
    }
}

/// `ai.ScriptsGenerator.ChromosomeAI`, restricted to Rojo's grammar. The name
/// is kept because the command state (counter map and harvest targets) must be
/// shared across script invocations exactly like Java's object.
#[derive(Clone)]
pub struct ChromosomeAI {
    utt: UnitTypeTable,
    commands: Vec<Command>,
    name: String,
    original_grammar: String,
    used_commands: HashSet<String>,
    counter_by_function: HashMap<u64, String>,
    fixes: GrojoFixes,
}

impl ChromosomeAI {
    pub fn from_grammar(utt: &UnitTypeTable, code: &str) -> Result<Self> {
        Self::from_grammar_with_fixes(utt, code, GrojoFixes::NONE)
    }

    pub fn from_grammar_with_fixes(
        utt: &UnitTypeTable,
        code: &str,
        fixes: GrojoFixes,
    ) -> Result<Self> {
        let mut parser = Parser::new(code, utt);
        let commands = parser.parse()?;
        Ok(Self {
            utt: utt.clone(),
            commands,
            name: "P1".to_string(),
            original_grammar: code.to_string(),
            used_commands: HashSet::new(),
            counter_by_function: HashMap::new(),
            fixes,
        })
    }

    pub fn fixes(&self) -> GrojoFixes {
        self.fixes
    }

    pub fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let mut ctx = ScriptContext {
            pf: AStarPathFinder::default(),
            used_commands: std::mem::take(&mut self.used_commands),
            counter_by_function: std::mem::take(&mut self.counter_by_function),
            fixes: self.fixes,
        };
        let mut current = PlayerAction::new();
        for command in &mut self.commands {
            current = command.execute(&mut ctx, gs, player, current, None, &self.utt)?;
        }
        self.used_commands = ctx.used_commands;
        self.counter_by_function = ctx.counter_by_function;
        current.fill_with_nones(gs, player, 10);
        Ok(current)
    }

    pub fn original_grammar(&self) -> &str {
        &self.original_grammar
    }

    pub fn script_name(&self) -> &str {
        &self.name
    }

    /// Java's `ChromosomeAI.clone`: reinterpret the grammar and copy the
    /// per-unit command history, but reset `usedCommands` and harvest targets.
    pub fn clone_script(&self) -> Result<Self> {
        let mut cloned =
            Self::from_grammar_with_fixes(&self.utt, &self.original_grammar, self.fixes)?;
        cloned.name = self.name.clone();
        cloned.counter_by_function = self.counter_by_function.clone();
        Ok(cloned)
    }
}

impl std::fmt::Debug for ChromosomeAI {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChromosomeAI")
            .field("name", &self.name)
            .field("commands", &self.commands.len())
            .finish()
    }
}
