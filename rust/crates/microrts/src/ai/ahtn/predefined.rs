//! Predefined AHTN functions, predicates and operators
//! (`ai.ahtn.domain.PredefinedFunctions`, `PredefinedPredicates`,
//! `PredefinedOperators`).
//!
//! Java's implementations contain several deliberate bugs (notably
//! `can-produce` looking up `p1` where it should look up `p2`, and
//! `direction`'s `firstMatch` building an unused binding list and returning
//! `null`). Those quirks are reproduced and commented below.
//!
//! `AHTNAIFixed` switches the predicate/operator corrections through the
//! thread-local `FIXES` set, scoped by `enter_fixes`. The `*_with_fixes`
//! entry points take an explicit [`AHTNFixes`] for tests and tools; the plain
//! entry points read the thread-local set, which is `AHTNFixes::NONE` unless a
//! fixed controller is running, so faithful callers are unaffected.

use std::cell::{Cell, RefCell};

use crate::action::{
    PlayerAction, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_OFFSET_X,
    DIRECTION_OFFSET_Y, DIRECTION_RIGHT, DIRECTION_UP, TYPE_HARVEST, TYPE_PRODUCE, TYPE_RETURN,
};
use crate::pathfinding::{AStarPathFinder, PathFinder};
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId};

use super::domain::MdRef;
use super::fixed::AHTNFixes;
use super::symbol::Symbol;
use super::term::{Binding, Function, Parameter, Term, Variable};

thread_local! {
    /// Java's `PredefinedPredicates.pf` / `PredefinedOperators.pf` are shared
    /// static path finders. Reusing the Rust finder keeps its scratch buffers
    /// alive instead of reallocating them on every predicate/operator call.
    static A_STAR_PATH_FINDER: RefCell<AStarPathFinder> =
        RefCell::new(AStarPathFinder::default());

    /// Corrections requested by the controller currently running on this
    /// thread. `AHTNAIFixed` scopes this around each `get_action` call; the
    /// faithful `AHTNAI` never changes it, so its behavior is untouched.
    static FIXES: Cell<AHTNFixes> = const { Cell::new(AHTNFixes::NONE) };
}

pub(crate) fn current_fixes() -> AHTNFixes {
    FIXES.with(|cell| cell.get())
}

/// Scoped thread-local correction set. The previous value is restored on drop.
pub(crate) struct FixesGuard {
    previous: AHTNFixes,
}

impl Drop for FixesGuard {
    fn drop(&mut self) {
        FIXES.with(|fixes| fixes.set(self.previous));
    }
}

pub(crate) fn enter_fixes(fixes: AHTNFixes) -> FixesGuard {
    let previous = FIXES.with(|cell| cell.replace(fixes));
    FixesGuard { previous }
}

fn with_astar_path_finder<R>(f: impl FnOnce(&mut AStarPathFinder) -> R) -> R {
    A_STAR_PATH_FINDER.with(|finder| {
        let mut finder = finder.borrow_mut();
        f(&mut finder)
    })
}

/// `ai.ahtn.domain.PredefinedFunctions`.
pub struct PredefinedFunctions;

impl PredefinedFunctions {
    /// Java `PredefinedFunctions.evaluate`.
    ///
    /// Returns `Parameter::Null` for undefined functions and for defined
    /// functions whose arguments do not have the expected shape, mirroring
    /// Java's `null` returns.
    pub fn evaluate(function: &Function, gs: &GameState) -> Parameter {
        match function.functor.get() {
            "neighbor-position" => {
                // Java returns null for the wrong arity or argument types.
                if function.parameters.len() != 2 {
                    return Parameter::Null;
                }
                let (Parameter::IntegerConstant(position), Parameter::IntegerConstant(direction)) =
                    (&function.parameters[0], &function.parameters[1])
                else {
                    return Parameter::Null;
                };
                match *direction {
                    DIRECTION_UP => Parameter::IntegerConstant(position - gs.pgs().width()),
                    DIRECTION_RIGHT => Parameter::IntegerConstant(position + 1),
                    DIRECTION_DOWN => Parameter::IntegerConstant(position + gs.pgs().width()),
                    DIRECTION_LEFT => Parameter::IntegerConstant(position - 1),
                    // Java's switch falls through and returns null.
                    _ => Parameter::Null,
                }
            }
            "+" => {
                if function.parameters.len() != 2 {
                    return Parameter::Null;
                }
                if let (Parameter::IntegerConstant(a), Parameter::IntegerConstant(b)) =
                    (&function.parameters[0], &function.parameters[1])
                {
                    Parameter::IntegerConstant(a + b)
                } else {
                    Parameter::Null
                }
            }
            _ => {
                eprintln!("PredefinedFunctions.evaluate: undefined function {function}");
                Parameter::Null
            }
        }
    }
}

/// `ai.ahtn.domain.PredefinedPredicates`.
pub struct PredefinedPredicates;

impl PredefinedPredicates {
    pub fn first_match(term: &Term, gs: &GameState) -> Option<Vec<Binding>> {
        Self::first_match_with_fixes(term, gs, current_fixes())
    }

    /// `first_match` with an explicit correction set. The public wrapper uses
    /// the thread-local set installed by the active controller.
    pub fn first_match_with_fixes(
        term: &Term,
        gs: &GameState,
        fixes: AHTNFixes,
    ) -> Option<Vec<Binding>> {
        match term.functor.get() {
            "=" => {
                let p1 = term.parameters.first()?.resolve_parameter(None, gs);
                let p2 = term.parameters.get(1)?.resolve_parameter(None, gs);
                let mut bindings = Vec::new();
                match &p1 {
                    Parameter::Variable(v1) => {
                        let same_variable = matches!(&p2, Parameter::Variable(v2) if v2 == v1);
                        if !same_variable && !v1.ignore() {
                            bindings.push(Binding::new(v1.clone(), p2));
                        }
                    }
                    _ => {
                        if let Parameter::Variable(v2) = &p2 {
                            if !v2.ignore() {
                                bindings.push(Binding::new(v2.clone(), p1));
                            }
                        } else if p1 != p2 {
                            return None;
                        }
                    }
                }
                Some(bindings)
            }
            "unit" => {
                for unit in gs.get_units() {
                    if let Some(bindings) = unit_attribute_matches(term, 0, unit, gs) {
                        return Some(bindings);
                    }
                }
                None
            }
            "closest-unit-to" => {
                let reference_index = match term.parameters.first()? {
                    Parameter::IntegerConstant(value) => *value,
                    _ => return None,
                };
                let reference = gs.get_unit(reference_index as u64)?;
                let mut closest: Option<(i32, Vec<Binding>)> = None;
                for unit in gs.get_units() {
                    let Some(bindings) = unit_attribute_matches(term, 1, unit, gs) else {
                        continue;
                    };
                    let distance = (unit.x - reference.x).abs() + (unit.y - reference.y).abs();
                    if closest.as_ref().is_none_or(|(best, _)| distance < *best) {
                        closest = Some((distance, bindings));
                    }
                }
                closest.map(|(_, bindings)| bindings)
            }
            "can-move" => can_do(term, gs, |unit_type| unit_type.can_move),
            "can-attack" => can_do(term, gs, |unit_type| unit_type.can_attack),
            "can-harvest" => can_do(term, gs, |unit_type| unit_type.can_harvest),
            "can-produce" => can_produce_first_match(term, gs, fixes),
            "in-attack-range" => {
                let (u1, u2) = two_units(term, gs)?;
                let attack_range = gs
                    .utt()
                    .get_unit_type(u1.type_id)
                    .map(|unit_type| unit_type.attack_range)
                    .unwrap_or(1);
                let dx = u1.x - u2.x;
                let dy = u1.y - u2.y;
                if dx * dx + dy * dy <= attack_range * attack_range {
                    Some(Vec::new())
                } else {
                    None
                }
            }
            "in-harvest-range" | "in-return-range" => {
                // Java dereferences both units without a null check; returning
                // null instead of throwing avoids crashing on transient states
                // while preserving "no match" semantics.
                let (u1, u2) = two_units(term, gs)?;
                let dx = u1.x - u2.x;
                let dy = u1.y - u2.y;
                if dx * dx + dy * dy <= 1 {
                    Some(Vec::new())
                } else {
                    None
                }
            }
            "has-resources-to-produce" => {
                let (
                    Some(Parameter::IntegerConstant(player_id)),
                    Some(Parameter::SymbolConstant(type_name)),
                ) = (term.parameters.first(), term.parameters.get(1))
                else {
                    return None;
                };
                let player = gs.get_player(*player_id)?;
                let unit_type = gs.utt().get_unit_type_by_name(type_name.get())?;
                let resource_usage = gs.get_resource_usage();
                let available =
                    player.resources - resource_usage.get_resources_used(*player_id as usize);
                if available >= unit_type.cost {
                    Some(Vec::new())
                } else {
                    None
                }
            }
            "direction" => match term.parameters.first() {
                Some(Parameter::IntegerConstant(direction)) => {
                    if (DIRECTION_UP..=DIRECTION_LEFT).contains(direction) {
                        Some(Vec::new())
                    } else {
                        None
                    }
                }
                Some(Parameter::Variable(variable)) if fixes.direction_first_match => {
                    // Java builds this binding and then discards it (`return
                    // null` sits outside the else). The corrected enumeration
                    // returns the first direction, matching `all_matches[0]`.
                    Some(if variable.ignore() {
                        Vec::new()
                    } else {
                        vec![Binding::new(
                            variable.clone(),
                            Parameter::IntegerConstant(DIRECTION_UP),
                        )]
                    })
                }
                // Faithful path: Java returns null for variables.
                _ => None,
            },
            "free-building-position" => {
                let Some(Parameter::IntegerConstant(position)) = term.parameters.first() else {
                    return None;
                };
                let width = gs.pgs().width();
                if gs.free(position % width, position / width) {
                    Some(Vec::new())
                } else {
                    None
                }
            }
            "free-producing-direction" => {
                let Some(Parameter::IntegerConstant(unit_id)) = term.parameters.first() else {
                    return None;
                };
                let unit = gs.get_unit(*unit_id as u64)?;
                match term.parameters.get(1) {
                    Some(Parameter::IntegerConstant(direction)) => {
                        let direction = *direction;
                        if !(0..4).contains(&direction) {
                            return None;
                        }
                        let x = unit.x + DIRECTION_OFFSET_X[direction as usize];
                        let y = unit.y + DIRECTION_OFFSET_Y[direction as usize];
                        if x >= 0
                            && x < gs.pgs().width()
                            && y >= 0
                            && y < gs.pgs().height()
                            && gs.free(x, y)
                        {
                            Some(Vec::new())
                        } else {
                            None
                        }
                    }
                    Some(Parameter::Variable(variable)) => {
                        for direction in 0..4 {
                            let x = unit.x + DIRECTION_OFFSET_X[direction];
                            let y = unit.y + DIRECTION_OFFSET_Y[direction];
                            if x >= 0
                                && x < gs.pgs().width()
                                && y >= 0
                                && y < gs.pgs().height()
                                && gs.free(x, y)
                            {
                                return Some(
                                    variable.match_int(direction as i32).unwrap_or_default(),
                                );
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            "next-available-unit" => {
                let (
                    Some(Parameter::IntegerConstant(last_unit)),
                    Some(Parameter::IntegerConstant(player)),
                ) = (term.parameters.first(), term.parameters.get(1))
                else {
                    return None;
                };
                let Some(Parameter::Variable(variable)) = term.parameters.get(2) else {
                    return None;
                };
                let mut found: Option<&Unit> = None;
                for unit in gs.get_units() {
                    if unit.player == *player
                        && unit.id as i32 > *last_unit
                        && gs.get_action_assignment(unit).is_none()
                        && found.is_none_or(|best| unit.id < best.id)
                    {
                        found = Some(unit);
                    }
                }
                let found = found?;
                // Java adds a binding even for `?_` (no ignore check here).
                Some(vec![Binding::new(
                    variable.clone(),
                    Parameter::IntegerConstant(found.id as i32),
                )])
            }
            "no-more-available-units" => {
                let (
                    Some(Parameter::IntegerConstant(last_unit)),
                    Some(Parameter::IntegerConstant(player)),
                ) = (term.parameters.first(), term.parameters.get(1))
                else {
                    return None;
                };
                for unit in gs.get_units() {
                    if unit.player == *player
                        && unit.id as i32 > *last_unit
                        && gs.get_action_assignment(unit).is_none()
                    {
                        return None;
                    }
                }
                Some(Vec::new())
            }
            "path" => {
                let (u1, u2) = two_units(term, gs)?;
                if with_astar_path_finder(|finder| {
                    finder.path_to_position_in_range_exists(
                        u1,
                        u2.get_position(gs.pgs().width()) as usize,
                        1,
                        gs,
                        None,
                    )
                }) {
                    Some(Vec::new())
                } else {
                    None
                }
            }
            "path-to-attack" => {
                let (
                    Some(Parameter::IntegerConstant(unit_id1)),
                    Some(Parameter::IntegerConstant(unit_id2)),
                ) = (term.parameters.first(), term.parameters.get(1))
                else {
                    // Java throws an Exception here; treat malformed terms as
                    // a non-match instead of aborting the search.
                    return None;
                };
                let u1 = gs.get_unit(*unit_id1 as u64)?;
                let u2 = gs.get_unit(*unit_id2 as u64)?;
                let attack_range = gs
                    .utt()
                    .get_unit_type(u1.type_id)
                    .map(|unit_type| unit_type.attack_range)
                    .unwrap_or(1);
                if with_astar_path_finder(|finder| {
                    finder.path_to_position_in_range_exists(
                        u1,
                        u2.get_position(gs.pgs().width()) as usize,
                        attack_range,
                        gs,
                        None,
                    )
                }) {
                    Some(Vec::new())
                } else {
                    None
                }
            }
            _ => {
                eprintln!("PredefinedPredicates.firstMatch: undefined predicate {term}");
                None
            }
        }
    }

    pub fn all_matches(term: &Term, gs: &GameState) -> Option<Vec<Vec<Binding>>> {
        Self::all_matches_with_fixes(term, gs, current_fixes())
    }

    /// `all_matches` with an explicit correction set.
    pub fn all_matches_with_fixes(
        term: &Term,
        gs: &GameState,
        fixes: AHTNFixes,
    ) -> Option<Vec<Vec<Binding>>> {
        match term.functor.get() {
            "="
            | "closest-unit-to"
            | "can-move"
            | "can-attack"
            | "can-harvest"
            | "in-attack-range"
            | "in-harvest-range"
            | "in-return-range"
            | "has-resources-to-produce"
            | "free-building-position"
            | "next-available-unit"
            | "no-more-available-units"
            | "path"
            | "path-to-attack" => Some(
                Self::first_match_with_fixes(term, gs, fixes)
                    .into_iter()
                    .collect(),
            ),
            "unit" => {
                let mut all = Vec::new();
                for unit in gs.get_units() {
                    if let Some(bindings) = unit_attribute_matches(term, 0, unit, gs) {
                        all.push(bindings);
                    }
                }
                Some(all)
            }
            "can-produce" => Some(can_produce_all_matches(term, gs, fixes)),
            "direction" => {
                let mut all = Vec::new();
                match term.parameters.first() {
                    Some(Parameter::IntegerConstant(direction)) => {
                        if (DIRECTION_UP..=DIRECTION_LEFT).contains(direction) {
                            all.push(Vec::new());
                        }
                    }
                    Some(Parameter::Variable(variable)) => {
                        for direction in [
                            DIRECTION_UP,
                            DIRECTION_RIGHT,
                            DIRECTION_DOWN,
                            DIRECTION_LEFT,
                        ] {
                            let bindings = if variable.ignore() {
                                Vec::new()
                            } else {
                                vec![Binding::new(
                                    variable.clone(),
                                    Parameter::IntegerConstant(direction),
                                )]
                            };
                            all.push(bindings);
                        }
                    }
                    _ => {}
                }
                Some(all)
            }
            "free-producing-direction" => {
                let Some(Parameter::IntegerConstant(unit_id)) = term.parameters.first() else {
                    return Some(Vec::new());
                };
                let Some(unit) = gs.get_unit(*unit_id as u64) else {
                    return Some(Vec::new());
                };
                let mut all = Vec::new();
                match term.parameters.get(1) {
                    Some(Parameter::IntegerConstant(direction)) => {
                        let direction = *direction;
                        if !(0..4).contains(&direction) {
                            return Some(Vec::new());
                        }
                        let x = unit.x + DIRECTION_OFFSET_X[direction as usize];
                        let y = unit.y + DIRECTION_OFFSET_Y[direction as usize];
                        if x >= 0
                            && x < gs.pgs().width()
                            && y >= 0
                            && y < gs.pgs().height()
                            && gs.free(x, y)
                        {
                            all.push(Vec::new());
                        }
                    }
                    Some(Parameter::Variable(variable)) => {
                        for direction in 0..4 {
                            let x = unit.x + DIRECTION_OFFSET_X[direction];
                            let y = unit.y + DIRECTION_OFFSET_Y[direction];
                            if x >= 0
                                && x < gs.pgs().width()
                                && y >= 0
                                && y < gs.pgs().height()
                                && gs.free(x, y)
                            {
                                all.push(if variable.ignore() {
                                    Vec::new()
                                } else {
                                    vec![Binding::new(
                                        variable.clone(),
                                        Parameter::IntegerConstant(direction as i32),
                                    )]
                                });
                            }
                        }
                    }
                    _ => {}
                }
                Some(all)
            }
            _ => {
                eprintln!("PredefinedPredicates.allMatches: undefined predicate {term}");
                None
            }
        }
    }
}

/// Java's `can-move`/`can-attack`/`can-harvest` only accept a
/// `SymbolConstant` first parameter; they never bind a variable.
fn can_do(
    term: &Term,
    gs: &GameState,
    test: impl Fn(&crate::units::UnitType) -> bool,
) -> Option<Vec<Binding>> {
    let Some(Parameter::SymbolConstant(type_name)) = term.parameters.first() else {
        return None;
    };
    let unit_type = gs.utt().get_unit_type_by_name(type_name.get())?;
    if test(unit_type) {
        Some(Vec::new())
    } else {
        None
    }
}

fn two_units<'a>(term: &Term, gs: &'a GameState) -> Option<(&'a Unit, &'a Unit)> {
    let (Some(Parameter::IntegerConstant(unit_id1)), Some(Parameter::IntegerConstant(unit_id2))) =
        (term.parameters.first(), term.parameters.get(1))
    else {
        return None;
    };
    Some((
        gs.get_unit(*unit_id1 as u64)?,
        gs.get_unit(*unit_id2 as u64)?,
    ))
}

/// Shared implementation of `unit` and `closest-unit-to` attribute matching.
///
/// `start` is the index of the unit-ID parameter; the next four parameters are
/// type, player, resources and position. Matching is performed sequentially and
/// each later parameter is resolved with the bindings found so far, exactly
/// like Java.
fn unit_attribute_matches(
    term: &Term,
    start: usize,
    unit: &Unit,
    gs: &GameState,
) -> Option<Vec<Binding>> {
    let mut bindings = term.parameters.get(start)?.match_int(unit.id as i32)?;

    let type_name = gs.utt().get_unit_type(unit.type_id)?.name.as_str();
    let parameter = term
        .parameters
        .get(start + 1)?
        .resolve_parameter(Some(&bindings), gs);
    bindings.extend(parameter.match_symbol_str(type_name)?);

    let parameter = term
        .parameters
        .get(start + 2)?
        .resolve_parameter(Some(&bindings), gs);
    bindings.extend(parameter.match_int(unit.player)?);

    let parameter = term
        .parameters
        .get(start + 3)?
        .resolve_parameter(Some(&bindings), gs);
    bindings.extend(parameter.match_int(unit.resources)?);

    let parameter = term
        .parameters
        .get(start + 4)?
        .resolve_parameter(Some(&bindings), gs);
    bindings.extend(parameter.match_int(unit.get_position(gs.pgs().width()))?);

    Some(bindings)
}

/// Java's `can-produce.firstMatch`. With
/// [`AHTNFixes::can_produce_parameters`] the second parameter is resolved
/// correctly; otherwise the faithful Java lookup (`p1` again) is preserved.
fn can_produce_first_match(term: &Term, gs: &GameState, fixes: AHTNFixes) -> Option<Vec<Binding>> {
    let p1 = term.parameters.first()?;
    let p2 = term.parameters.get(1)?;

    if let Parameter::SymbolConstant(type_name1) = p1 {
        let unit_type1_id = gs.utt().index_of_name(type_name1.get())?;
        let unit_type1 = &gs.utt().unit_types[unit_type1_id];
        match p2 {
            Parameter::SymbolConstant(type_name2) => {
                let unit_type2_id = if fixes.can_produce_parameters {
                    gs.utt().index_of_name(type_name2.get())?
                } else {
                    // Java bug: it looks up `p1` again instead of `p2`.
                    gs.utt().index_of_name(type_name1.get())?
                };
                if unit_type1.produces.contains(&unit_type2_id) {
                    Some(Vec::new())
                } else {
                    None
                }
            }
            Parameter::Variable(variable) => {
                let produced = unit_type1.produces.first()?;
                Some(bind_variable_to_type(variable, *produced, gs))
            }
            _ => None,
        }
    } else if let Parameter::Variable(variable1) = p1 {
        match p2 {
            Parameter::SymbolConstant(type_name2) => {
                let unit_type2_id = if fixes.can_produce_parameters {
                    gs.utt().index_of_name(type_name2.get())?
                } else {
                    // Java bug: it looks up `p1` (a variable) rather than `p2`.
                    gs.utt()
                        .get_unit_type_by_name(&p1.to_string())
                        .and_then(|unit_type| gs.utt().index_of_name(&unit_type.name))?
                };
                for (index, unit_type) in gs.utt().unit_types.iter().enumerate() {
                    if unit_type.produces.contains(&unit_type2_id) {
                        return Some(bind_variable_to_type(variable1, index, gs));
                    }
                }
                None
            }
            Parameter::Variable(variable2) => {
                for unit_type in &gs.utt().unit_types {
                    if let Some(produced) = unit_type.produces.first() {
                        let mut bindings = if variable1.ignore() {
                            Vec::new()
                        } else {
                            vec![Binding::new(
                                variable1.clone(),
                                Parameter::SymbolConstant(Symbol::from(unit_type.name.as_str())),
                            )]
                        };
                        if !variable2.ignore() {
                            bindings.push(Binding::new(
                                variable2.clone(),
                                Parameter::SymbolConstant(Symbol::from(
                                    gs.utt().unit_types[*produced].name.as_str(),
                                )),
                            ));
                        }
                        return Some(bindings);
                    }
                }
                None
            }
            _ => None,
        }
    } else {
        None
    }
}

/// Java's `can-produce.allMatches`. With
/// [`AHTNFixes::can_produce_parameters`] the second parameter is resolved
/// correctly; otherwise the faithful Java lookup (`p1` again) is preserved.
fn can_produce_all_matches(term: &Term, gs: &GameState, fixes: AHTNFixes) -> Vec<Vec<Binding>> {
    let mut all = Vec::new();
    let Some(p1) = term.parameters.first() else {
        return all;
    };
    let Some(p2) = term.parameters.get(1) else {
        return all;
    };

    if let Parameter::SymbolConstant(type_name1) = p1 {
        let Some(unit_type1_id) = gs.utt().index_of_name(type_name1.get()) else {
            return all;
        };
        let unit_type1 = &gs.utt().unit_types[unit_type1_id];
        match p2 {
            Parameter::SymbolConstant(type_name2) => {
                let unit_type2_id = if fixes.can_produce_parameters {
                    gs.utt().index_of_name(type_name2.get())
                } else {
                    // Same Java bug as firstMatch: uses p1 for both lookups.
                    gs.utt().index_of_name(type_name1.get())
                };
                if let Some(unit_type2_id) = unit_type2_id {
                    if unit_type1.produces.contains(&unit_type2_id) {
                        all.push(Vec::new());
                    }
                }
            }
            Parameter::Variable(variable) => {
                for produced in &unit_type1.produces {
                    all.push(bind_variable_to_type(variable, *produced, gs));
                }
            }
            _ => {}
        }
    } else if let Parameter::Variable(variable1) = p1 {
        match p2 {
            Parameter::SymbolConstant(type_name2) => {
                let unit_type2_id = if fixes.can_produce_parameters {
                    gs.utt().index_of_name(type_name2.get())
                } else {
                    // Same Java bug: looks up p1, not p2.
                    gs.utt()
                        .get_unit_type_by_name(&p1.to_string())
                        .and_then(|unit_type| gs.utt().index_of_name(&unit_type.name))
                };
                if let Some(unit_type2_id) = unit_type2_id {
                    for (index, unit_type) in gs.utt().unit_types.iter().enumerate() {
                        if unit_type.produces.contains(&unit_type2_id) {
                            all.push(bind_variable_to_type(variable1, index, gs));
                        }
                    }
                }
            }
            Parameter::Variable(variable2) => {
                for unit_type in &gs.utt().unit_types {
                    for produced in &unit_type.produces {
                        let mut bindings = if variable1.ignore() {
                            Vec::new()
                        } else {
                            vec![Binding::new(
                                variable1.clone(),
                                Parameter::SymbolConstant(Symbol::from(unit_type.name.as_str())),
                            )]
                        };
                        if !variable2.ignore() {
                            bindings.push(Binding::new(
                                variable2.clone(),
                                Parameter::SymbolConstant(Symbol::from(
                                    gs.utt().unit_types[*produced].name.as_str(),
                                )),
                            ));
                        }
                        all.push(bindings);
                    }
                }
            }
            _ => {}
        }
    }
    all
}

fn bind_variable_to_type(variable: &Variable, type_id: UnitTypeId, gs: &GameState) -> Vec<Binding> {
    if variable.ignore() {
        Vec::new()
    } else {
        vec![Binding::new(
            variable.clone(),
            Parameter::SymbolConstant(Symbol::from(gs.utt().unit_types[type_id].name.as_str())),
        )]
    }
}

/// `ai.ahtn.domain.PredefinedOperators`.
pub struct PredefinedOperators;

impl PredefinedOperators {
    /// Java `PredefinedOperators.execute(MethodDecomposition, GameState)`.
    pub fn execute(state: &MdRef, gs: &mut GameState) -> crate::Result<bool> {
        Self::execute_with_fixes(state, gs, current_fixes())
    }

    /// `execute` with an explicit correction set.
    pub fn execute_with_fixes(
        state: &MdRef,
        gs: &mut GameState,
        fixes: AHTNFixes,
    ) -> crate::Result<bool> {
        Self::execute_with_player_action_and_fixes(state, gs, None, fixes)
    }

    /// Java `PredefinedOperators.execute(MethodDecomposition, GameState,
    /// PlayerAction)`.
    pub fn execute_with_player_action(
        state: &MdRef,
        gs: &mut GameState,
        pa: Option<&mut PlayerAction>,
    ) -> crate::Result<bool> {
        Self::execute_with_player_action_and_fixes(state, gs, pa, current_fixes())
    }

    /// `execute_with_player_action` with an explicit correction set.
    pub fn execute_with_player_action_and_fixes(
        state: &MdRef,
        gs: &mut GameState,
        mut pa: Option<&mut PlayerAction>,
        fixes: AHTNFixes,
    ) -> crate::Result<bool> {
        // Hold one mutable borrow of the node for the whole call. `term`
        // borrows only `updated_term`/`term`, so the state fields this function
        // mutates remain disjoint, and no `Term` clone is needed per execution
        // cycle.
        let mut guard = state.borrow_mut();
        let state = &mut *guard;
        let term = state
            .updated_term
            .as_ref()
            .or(state.term.as_ref())
            .ok_or_else(|| crate::error::Error::Invalid("operator without a term".to_string()))?;

        match term.functor.get() {
            "!wait" => {
                let time = int_parameter(term, 0)?;
                if fixes.wait_operator_cycle && state.updated_term_cycle < 0 {
                    // Java leaves `updatedTermCycle == -1` for operator-only
                    // decompositions created by `convertToOperatorList`, so the
                    // subtraction below treats a fresh operator as having
                    // waited since cycle -1. Start the clock when execution
                    // actually begins, including restored execution states
                    // whose cycle was never recorded.
                    state.updated_term_cycle = gs.get_time();
                    state.operator_executing_state = 1;
                    return Ok(false);
                }
                if state.operator_executing_state == 1 {
                    Ok(gs.get_time() - state.updated_term_cycle >= time)
                } else {
                    state.operator_executing_state = 1;
                    Ok(false)
                }
            }
            "!wait-for-free-unit" => {
                let player = int_parameter(term, 0)?;
                for unit in gs.get_units() {
                    if unit.player == player && gs.get_action_assignment(unit).is_none() {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            "!fill-with-idles" => {
                let player = int_parameter(term, 0)?;
                match pa.as_deref_mut() {
                    Some(pa) => {
                        for unit in gs.get_units() {
                            if unit.player == player
                                && pa.get_action(unit).is_none()
                                && gs.get_action_assignment(unit).is_none()
                            {
                                pa.add_unit_action(unit.clone(), UnitAction::none(10));
                            }
                        }
                    }
                    None => {
                        let mut player_action = PlayerAction::new();
                        for unit in gs.get_units() {
                            if unit.player == player && gs.get_action_assignment(unit).is_none() {
                                player_action.add_unit_action(unit.clone(), UnitAction::none(10));
                            }
                        }
                        gs.issue(&mut player_action);
                    }
                }
                Ok(true)
            }
            "!idle" => {
                let unit_id = int_parameter(term, 0)?;
                let Some(unit) = gs.get_unit(unit_id as u64).cloned() else {
                    return Ok(true);
                };
                if state.operator_executing_state == 1 {
                    return Ok(gs.get_unit_action(&unit).is_none());
                }
                add_action(gs, pa.as_deref_mut(), unit, UnitAction::none(10));
                state.operator_executing_state = 1;
                Ok(false)
            }
            "!attack" => {
                let unit_id = int_parameter(term, 0)?;
                let Some(unit) = gs.get_unit(unit_id as u64).cloned() else {
                    return Ok(true);
                };
                if gs.get_unit_action(&unit).is_some() {
                    return Ok(false);
                }
                if state.operator_executing_state == 1 {
                    return Ok(gs.get_unit_action(&unit).is_none());
                }
                let target_id = int_parameter(term, 1)?;
                let Some(target) = gs.get_unit(target_id as u64).cloned() else {
                    return Ok(true);
                };
                add_action(
                    gs,
                    pa.as_deref_mut(),
                    unit,
                    UnitAction::attack_location(target.x, target.y),
                );
                state.operator_executing_state = 1;
                Ok(false)
            }
            "!harvest" | "!return" => {
                let unit_id = int_parameter(term, 0)?;
                let Some(unit) = gs.get_unit(unit_id as u64).cloned() else {
                    return Ok(true);
                };
                if gs.get_unit_action(&unit).is_some() {
                    return Ok(false);
                }
                if state.operator_executing_state == 1 {
                    return Ok(gs.get_unit_action(&unit).is_none());
                }
                let target_id = int_parameter(term, 1)?;
                let Some(target) = gs.get_unit(target_id as u64).cloned() else {
                    return Ok(true);
                };
                let action_type = if term.functor == "!harvest" {
                    TYPE_HARVEST
                } else {
                    TYPE_RETURN
                };
                let mut actions = Vec::new();
                if unit.x == target.x - 1 {
                    actions.push(UnitAction::with_parameter(action_type, DIRECTION_RIGHT));
                }
                if unit.x == target.x + 1 {
                    actions.push(UnitAction::with_parameter(action_type, DIRECTION_LEFT));
                }
                if unit.y == target.y - 1 {
                    actions.push(UnitAction::with_parameter(action_type, DIRECTION_DOWN));
                }
                if unit.y == target.y + 1 {
                    actions.push(UnitAction::with_parameter(action_type, DIRECTION_UP));
                }
                match pa.as_deref_mut() {
                    Some(pa) => {
                        for action in actions {
                            pa.add_unit_action(unit.clone(), action);
                        }
                    }
                    None => {
                        let mut player_action = PlayerAction::new();
                        for action in actions {
                            player_action.add_unit_action(unit.clone(), action);
                        }
                        gs.issue(&mut player_action);
                    }
                }
                state.operator_executing_state = 1;
                Ok(false)
            }
            "!produce" => {
                let unit_id = int_parameter(term, 0)?;
                let Some(unit) = gs.get_unit(unit_id as u64).cloned() else {
                    return Ok(true);
                };
                if gs.get_unit_action(&unit).is_some() {
                    return Ok(false);
                }
                if state.operator_executing_state == 1 {
                    return Ok(gs.get_unit_action(&unit).is_none());
                }

                let direction = int_parameter(term, 1)?;
                let type_name = match term.parameters.get(2) {
                    Some(Parameter::SymbolConstant(name)) => name.get(),
                    _ => return Ok(true),
                };
                let Some(unit_type_id) = gs.utt().index_of_name(type_name) else {
                    return Ok(true);
                };
                let cost = gs.utt().unit_types[unit_type_id].cost;

                // Java builds `ru` from the game state and then merges the
                // resource usage of every action already in `pa`.
                let mut resource_usage = gs.get_resource_usage();
                if let Some(player_action) = pa.as_deref() {
                    for (unit, action) in &player_action.actions {
                        resource_usage.merge(&action.resource_usage(unit, gs.pgs(), gs.utt()));
                    }
                }

                let x = unit.x + DIRECTION_OFFSET_X[direction as usize];
                let y = unit.y + DIRECTION_OFFSET_Y[direction as usize];
                let player_id = unit.player;
                let player_resources = gs
                    .get_player(player_id)
                    .map(|player| player.resources)
                    .unwrap_or(0);
                if x >= 0
                    && x < gs.pgs().width()
                    && y >= 0
                    && y < gs.pgs().height()
                    && gs.free(x, y)
                    && player_resources - resource_usage.get_resources_used(player_id as usize)
                        >= cost
                {
                    let action = UnitAction::with_unit_type(TYPE_PRODUCE, direction, unit_type_id);
                    match pa {
                        Some(player_action) => {
                            let action_usage = action.resource_usage(&unit, gs.pgs(), gs.utt());
                            player_action.set_resource_usage(
                                player_action.resource_usage().merge_into_new(&action_usage),
                            );
                            player_action.add_unit_action(unit, action);
                        }
                        None => {
                            let mut player_action = PlayerAction::new();
                            player_action.add_unit_action(unit, action);
                            gs.issue(&mut player_action);
                        }
                    }
                    state.operator_executing_state = 1;
                }
                Ok(false)
            }
            "!move" => {
                let mut resource_usage = gs.get_resource_usage();
                if let Some(player_action) = pa.as_deref() {
                    for (unit, action) in &player_action.actions {
                        resource_usage.merge(&action.resource_usage(unit, gs.pgs(), gs.utt()));
                    }
                }
                let unit_id = int_parameter(term, 0)?;
                let Some(unit) = gs.get_unit(unit_id as u64).cloned() else {
                    return Ok(true);
                };
                if gs.get_unit_action(&unit).is_some() {
                    return Ok(false);
                }
                let target_position = match term
                    .parameters
                    .get(1)
                    .map(|parameter| parameter.resolve_parameter(None, gs))
                {
                    Some(Parameter::IntegerConstant(position)) => position,
                    _ => return Ok(true),
                };
                let action = with_astar_path_finder(|finder| {
                    finder.find_path(&unit, target_position as usize, gs, Some(&resource_usage))
                });
                match action {
                    Some(action) => {
                        match pa.as_deref_mut() {
                            Some(player_action) => {
                                let action_usage = action.resource_usage(&unit, gs.pgs(), gs.utt());
                                player_action.set_resource_usage(
                                    player_action.resource_usage().merge_into_new(&action_usage),
                                );
                                player_action.add_unit_action(unit, action);
                            }
                            None => {
                                let mut player_action = PlayerAction::new();
                                player_action.add_unit_action(unit, action);
                                gs.issue(&mut player_action);
                            }
                        }
                        Ok(false)
                    }
                    None => Ok(true),
                }
            }
            "!move-into-attack-range" | "!move-into-harvest-range" | "!move-into-return-range" => {
                let mut resource_usage = gs.get_resource_usage();
                if let Some(player_action) = pa.as_deref() {
                    for (unit, action) in &player_action.actions {
                        resource_usage.merge(&action.resource_usage(unit, gs.pgs(), gs.utt()));
                    }
                }
                let unit_id = int_parameter(term, 0)?;
                let Some(unit) = gs.get_unit(unit_id as u64).cloned() else {
                    return Ok(true);
                };
                if gs.get_unit_action(&unit).is_some() {
                    return Ok(false);
                }
                let target_id = int_parameter(term, 1)?;
                let Some(target) = gs.get_unit(target_id as u64).cloned() else {
                    return Ok(true);
                };
                let range = if term.functor == "!move-into-attack-range" {
                    gs.utt()
                        .get_unit_type(unit.type_id)
                        .map(|unit_type| unit_type.attack_range)
                        .unwrap_or(1)
                } else {
                    1
                };
                let action = with_astar_path_finder(|finder| {
                    finder.find_path_to_position_in_range(
                        &unit,
                        target.get_position(gs.pgs().width()) as usize,
                        range,
                        gs,
                        Some(&resource_usage),
                    )
                });
                match action {
                    Some(action) => {
                        match pa {
                            Some(player_action) => {
                                let action_usage = action.resource_usage(&unit, gs.pgs(), gs.utt());
                                player_action.set_resource_usage(
                                    player_action.resource_usage().merge_into_new(&action_usage),
                                );
                                player_action.add_unit_action(unit, action);
                            }
                            None => {
                                let mut player_action = PlayerAction::new();
                                player_action.add_unit_action(unit, action);
                                gs.issue(&mut player_action);
                            }
                        }
                        Ok(false)
                    }
                    None => Ok(true),
                }
            }
            _ => Err(crate::error::Error::Invalid(format!(
                "PredefinedFunctions.evaluate: undefined operator {term}"
            ))),
        }
    }
}

fn int_parameter(term: &Term, index: usize) -> crate::Result<i32> {
    match term.parameters.get(index) {
        Some(Parameter::IntegerConstant(value)) => Ok(*value),
        Some(other) => Err(crate::error::Error::Invalid(format!(
            "operator {} expected integer parameter #{index}, got {other}",
            term.functor
        ))),
        None => Err(crate::error::Error::Invalid(format!(
            "operator {} is missing parameter #{index}",
            term.functor
        ))),
    }
}

fn add_action(gs: &mut GameState, pa: Option<&mut PlayerAction>, unit: Unit, action: UnitAction) {
    match pa {
        Some(player_action) => player_action.add_unit_action(unit, action),
        None => {
            let mut player_action = PlayerAction::new();
            player_action.add_unit_action(unit, action);
            gs.issue(&mut player_action);
        }
    }
}
