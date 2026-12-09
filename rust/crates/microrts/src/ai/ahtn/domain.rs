//! AHTN domain model (`ai.ahtn.domain`).
//!
//! `Clause` keeps Java's lazy, stateful match enumeration: `first_match` sets
//! up backtracking state, `next_match` continues it. `MethodDecomposition`
//! keeps Java's mutable execution fields; its children are `Rc<RefCell<...>>`
//! so that choice points can hold references to descendants and restore their
//! state, just like Java object references.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{Error, Result};
use crate::state::GameState;

use super::lisp::LispElement;
use super::lisp::LispParser;
use super::predefined::PredefinedPredicates;
use super::symbol::Symbol;
use super::term::{Binding, Term};

// Clause types (`Clause.CLAUSE_*`).
pub const CLAUSE_TERM: i32 = 0;
pub const CLAUSE_AND: i32 = 1;
pub const CLAUSE_OR: i32 = 2;
pub const CLAUSE_NOT: i32 = 3;
pub const CLAUSE_TRUE: i32 = 4;
pub const CLAUSE_FALSE: i32 = 5;

// Method decomposition types (`MethodDecomposition.METHOD_*`).
pub const METHOD_CONDITION: i32 = 0;
pub const METHOD_OPERATOR: i32 = 1;
pub const METHOD_METHOD: i32 = 2;
pub const METHOD_SEQUENCE: i32 = 3;
pub const METHOD_PARALLEL: i32 = 4;
pub const METHOD_NON_BRANCHING_CONDITION: i32 = 5;

// Execution results (`MethodDecomposition.EXECUTION_*`).
pub const EXECUTION_SUCCESS: i32 = 0;
pub const EXECUTION_FAILURE: i32 = 1;
pub const EXECUTION_ACTION_ISSUE: i32 = 2;
pub const EXECUTION_WAITING_FOR_ACTION: i32 = 3;
pub const EXECUTION_CHOICE_POINT: i32 = 4;

/// A resolved child clause. Java stores the original clause object itself when
/// `Clause.resolve` has no bindings to apply (it returns `this`) and a fresh
/// clause otherwise. Keeping the distinction avoids a deep clause clone on the
/// common first-clause path.
#[derive(Debug)]
enum ResolvedClause {
    Source(usize),
    Owned(Clause),
}

/// A clause (`ai.ahtn.domain.Clause`).
///
/// The `matches_*` fields are Java's mutable backtracking state. `Clone`
/// intentionally copies only the clause structure, exactly like Java's
/// `Clause.clone`.
#[derive(Debug)]
pub struct Clause {
    pub clause_type: i32,
    pub term: Option<Term>,
    pub clauses: Option<Vec<Clause>>,

    matches_left: Option<Vec<Vec<Binding>>>,
    /// Cursor into `matches_left` for `CLAUSE_TERM`. Java uses a `LinkedList`
    /// and `remove(0)`; indexing avoids shifting the remaining matches.
    matches_index: usize,
    matches_current: i32,
    matches_previous: i32,
    matches_l: Vec<Binding>,
    matches_resolved: Vec<ResolvedClause>,
    matches_trail: Vec<usize>,
}

impl Clause {
    fn new(clause_type: i32) -> Self {
        Clause {
            clause_type,
            term: None,
            clauses: None,
            matches_left: None,
            matches_index: 0,
            matches_current: 0,
            matches_previous: -1,
            matches_l: Vec::new(),
            matches_resolved: Vec::new(),
            matches_trail: Vec::new(),
        }
    }

    /// Java `Clause.fromLispElement`.
    pub fn from_lisp_element(element: &LispElement) -> Result<Self> {
        let LispElement::List(children) = element else {
            return Err(Error::Invalid("clause is not a list".to_string()));
        };
        let Some(LispElement::Atom(head)) = children.first() else {
            return Err(Error::Invalid("clause has no head".to_string()));
        };
        match head.as_str() {
            "and" | "or" => {
                let clause_type = if head == "and" { CLAUSE_AND } else { CLAUSE_OR };
                let mut clause = Clause::new(clause_type);
                let mut clauses = Vec::with_capacity(children.len().saturating_sub(1));
                for child in children.iter().skip(1) {
                    clauses.push(Clause::from_lisp_element(child)?);
                }
                clause.clauses = Some(clauses);
                Ok(clause)
            }
            "not" => {
                let mut clause = Clause::new(CLAUSE_NOT);
                let child = children.get(1).ok_or_else(|| {
                    Error::Invalid("not clause does not have an argument".to_string())
                })?;
                clause.clauses = Some(vec![Clause::from_lisp_element(child)?]);
                Ok(clause)
            }
            "true" => Ok(Clause::new(CLAUSE_TRUE)),
            "false" => Ok(Clause::new(CLAUSE_FALSE)),
            _ => {
                let mut clause = Clause::new(CLAUSE_TERM);
                clause.term = Some(Term::from_lisp_element(element)?);
                Ok(clause)
            }
        }
    }

    /// Clones just the clause structure (no match state), like Java `clone()`.
    fn clone_without_state(&self) -> Clause {
        Clause {
            clause_type: self.clause_type,
            term: self.term.clone(),
            clauses: self.clauses.clone(),
            matches_left: None,
            matches_index: 0,
            matches_current: 0,
            matches_previous: -1,
            matches_l: Vec::new(),
            matches_resolved: Vec::new(),
            matches_trail: Vec::new(),
        }
    }

    /// `Clause.resolve`: returns `this` in Java when there are no bindings, so
    /// nested functions are not evaluated either. The returned Rust clause is a
    /// copy because terms are immutable values here.
    pub fn resolve(&self, bindings: &[Binding], gs: &GameState) -> Clause {
        if bindings.is_empty() {
            return self.clone_without_state();
        }
        let mut clause = Clause::new(self.clause_type);
        clause.term = self
            .term
            .as_ref()
            .map(|term| term.resolve(Some(bindings), gs));
        clause.clauses = self
            .clauses
            .as_ref()
            .map(|clauses| clauses.iter().map(|c| c.resolve(bindings, gs)).collect());
        clause
    }

    pub fn apply_bindings(&mut self, bindings: &[Binding]) {
        if bindings.is_empty() {
            return;
        }
        if let Some(term) = &mut self.term {
            term.apply_bindings(bindings);
        }
        if let Some(clauses) = &mut self.clauses {
            for clause in clauses {
                clause.apply_bindings(bindings);
            }
        }
    }

    /// Fused `applyBindings` + `renameVariables`.
    pub fn apply_bindings_and_rename(&mut self, bindings: &[Binding], renaming: i32) {
        if let Some(term) = &mut self.term {
            term.apply_bindings_and_rename(bindings, renaming);
        }
        if let Some(clauses) = &mut self.clauses {
            for clause in clauses {
                clause.apply_bindings_and_rename(bindings, renaming);
            }
        }
    }

    pub fn rename_variables(&mut self, renaming: i32) {
        if let Some(term) = &mut self.term {
            term.rename_variables(renaming);
        }
        if let Some(clauses) = &mut self.clauses {
            for clause in clauses {
                clause.rename_variables(renaming);
            }
        }
    }

    pub fn count_variable_appearances(&self, appearances: &mut HashMap<Symbol, usize>) {
        if let Some(term) = &self.term {
            term.count_variable_appearances(appearances);
        }
        if let Some(clauses) = &self.clauses {
            for clause in clauses {
                clause.count_variable_appearances(appearances);
            }
        }
    }

    pub fn replace_singletons_by_wildcards(&mut self, singletons: &[Symbol]) {
        if let Some(term) = &mut self.term {
            term.replace_singletons_by_wildcards(singletons);
        }
        if let Some(clauses) = &mut self.clauses {
            for clause in clauses {
                clause.replace_singletons_by_wildcards(singletons);
            }
        }
    }

    /// Java `Clause.firstMatch`.
    pub fn first_match(&mut self, gs: &GameState) -> Option<Vec<Binding>> {
        match self.clause_type {
            CLAUSE_TERM => {
                let term = self.term.as_ref()?;
                // Java would dereference null if the predicate were undefined.
                // Shipped domains only use defined predicates.
                let matches = PredefinedPredicates::all_matches(term, gs).unwrap_or_default();
                if matches.is_empty() {
                    self.matches_left = Some(Vec::new());
                    self.matches_index = 0;
                    return None;
                }
                let first = matches[0].clone();
                self.matches_left = Some(matches);
                self.matches_index = 1;
                Some(first)
            }
            CLAUSE_AND => {
                let clause_count = self.clauses.as_ref().map_or(0, Vec::len);
                self.matches_left = Some(Vec::new());
                self.matches_current = 0;
                self.matches_previous = -1;
                // Reuse the backtracking buffers across repeated evaluations
                // of the same clause (Java allocates new arrays every time).
                self.matches_l.clear();
                self.matches_resolved.clear();
                self.matches_resolved
                    .resize_with(clause_count, || ResolvedClause::Source(0));
                self.matches_trail.clear();
                self.matches_trail.resize(clause_count, 0);
                self.and_advance(gs)
            }
            CLAUSE_OR => {
                self.matches_left = Some(Vec::new());
                self.matches_current = 0;
                let clause_count = self.clauses.as_ref().map_or(0, Vec::len) as i32;
                while self.matches_current < clause_count {
                    let current = self.matches_current as usize;
                    // Enumerate the actual child clause so its `nextMatch`
                    // state survives until the next call (Java stores match
                    // state in the child object).
                    let matches = self.clauses.as_mut().expect("OR clause has children")[current]
                        .first_match(gs);
                    if let Some(matches) = matches {
                        return Some(matches);
                    }
                    self.matches_current += 1;
                }
                self.matches_left = None;
                None
            }
            CLAUSE_NOT => {
                // Java calls `firstMatch` on the live child clause. Its state
                // is never reused by NOT's `nextMatch`, so mutating it in place
                // avoids cloning the child's term structure.
                let matches = self
                    .clauses
                    .as_mut()
                    .and_then(|clauses| clauses.first_mut())
                    .map(|clause| clause.first_match(gs))?;
                self.matches_left = Some(Vec::new());
                if matches.is_none() {
                    Some(Vec::new())
                } else {
                    None
                }
            }
            CLAUSE_TRUE => {
                self.matches_left = Some(Vec::new());
                Some(Vec::new())
            }
            CLAUSE_FALSE => {
                self.matches_left = Some(Vec::new());
                None
            }
            _ => None,
        }
    }

    /// Java `Clause.nextMatch`.
    pub fn next_match(&mut self, gs: &GameState) -> Option<Vec<Binding>> {
        if self.matches_left.is_none() {
            return self.first_match(gs);
        }

        match self.clause_type {
            CLAUSE_TERM => {
                let Some(matches) = &self.matches_left else {
                    return None;
                };
                if self.matches_index >= matches.len() {
                    self.matches_left = None;
                    self.matches_index = 0;
                    None
                } else {
                    let next = matches[self.matches_index].clone();
                    self.matches_index += 1;
                    Some(next)
                }
            }
            CLAUSE_AND => {
                let clause_count = self.clauses.as_ref().map_or(0, Vec::len) as i32;
                if self.matches_current >= clause_count {
                    self.matches_current -= 1;
                    if self.matches_current < 0 {
                        self.matches_left = None;
                        return None;
                    }
                    let trail = self.matches_trail[self.matches_current as usize];
                    while self.matches_l.len() > trail {
                        self.matches_l.pop();
                    }
                }
                self.and_advance(gs)
            }
            CLAUSE_OR => {
                let clause_count = self.clauses.as_ref().map_or(0, Vec::len) as i32;
                while self.matches_current < clause_count {
                    let current = self.matches_current as usize;
                    let matches = self.clauses.as_mut().expect("OR clause has children")[current]
                        .next_match(gs);
                    if let Some(matches) = matches {
                        return Some(matches);
                    }
                    self.matches_current += 1;
                }
                self.matches_left = None;
                None
            }
            CLAUSE_NOT | CLAUSE_TRUE | CLAUSE_FALSE => {
                self.matches_left = None;
                None
            }
            _ => None,
        }
    }

    fn resolved_mut(&mut self, index: usize) -> &mut Clause {
        let source = match &self.matches_resolved[index] {
            ResolvedClause::Source(source) => Some(*source),
            ResolvedClause::Owned(_) => None,
        };
        if let Some(source) = source {
            return &mut self.clauses.as_mut().expect("resolved source clause")[source];
        }
        match &mut self.matches_resolved[index] {
            ResolvedClause::Owned(clause) => clause,
            ResolvedClause::Source(_) => unreachable!("resolved clause changed kind"),
        }
    }

    fn and_advance(&mut self, gs: &GameState) -> Option<Vec<Binding>> {
        loop {
            let current = self.matches_current;
            let clause_count = self.clauses.as_ref().map_or(0, Vec::len) as i32;
            let resolved = if self.matches_previous < current {
                if self.matches_l.is_empty() {
                    // Java's `Clause.resolve` returns `this` when there are no
                    // bindings, so no copy is needed on the common first pass.
                    self.matches_resolved[current as usize] =
                        ResolvedClause::Source(current as usize);
                } else {
                    let resolved_clause = self.clauses.as_ref().unwrap()[current as usize]
                        .resolve(&self.matches_l, gs);
                    self.matches_resolved[current as usize] =
                        ResolvedClause::Owned(resolved_clause);
                }
                self.resolved_mut(current as usize).first_match(gs)
            } else {
                self.resolved_mut(current as usize).next_match(gs)
            };
            self.matches_previous = current;

            if let Some(matches) = resolved {
                self.matches_trail[current as usize] = self.matches_l.len();
                self.matches_l.extend(matches);
                self.matches_current = current + 1;
                if self.matches_current >= clause_count {
                    return Some(self.matches_l.clone());
                }
            } else {
                self.matches_current = current - 1;
                if self.matches_current < 0 {
                    self.matches_left = None;
                    return None;
                }
                let trail = self.matches_trail[self.matches_current as usize];
                while self.matches_l.len() > trail {
                    self.matches_l.pop();
                }
            }
        }
    }
}

impl Clone for Clause {
    fn clone(&self) -> Self {
        self.clone_without_state()
    }
}

impl fmt::Display for Clause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.clause_type {
            CLAUSE_TERM => write!(f, "{}", self.term.as_ref().unwrap()),
            CLAUSE_AND | CLAUSE_OR | CLAUSE_NOT => {
                let head = match self.clause_type {
                    CLAUSE_AND => "and",
                    CLAUSE_OR => "or",
                    _ => "not",
                };
                write!(f, "({head}")?;
                if let Some(clauses) = &self.clauses {
                    for clause in clauses {
                        write!(f, " {clause}")?;
                    }
                }
                write!(f, ")")
            }
            CLAUSE_TRUE => f.write_str("(true)"),
            CLAUSE_FALSE => f.write_str("(false)"),
            _ => Ok(()),
        }
    }
}

/// An HTN operator (`ai.ahtn.domain.HTNOperator`).
#[derive(Clone, Debug)]
pub struct HtnOperator {
    pub head: Term,
    pub precondition: Clause,
}

impl HtnOperator {
    pub fn new(head: Term, precondition: Clause) -> Self {
        HtnOperator { head, precondition }
    }

    pub fn from_lisp_element(element: &LispElement) -> Result<Self> {
        let LispElement::List(children) = element else {
            return Err(Error::Invalid("operator is not a list".to_string()));
        };
        let head_element = children
            .get(1)
            .ok_or_else(|| Error::Invalid("operator has no head".to_string()))?;
        let precondition_element = children
            .get(2)
            .ok_or_else(|| Error::Invalid("operator has no precondition".to_string()))?;
        Ok(HtnOperator::new(
            Term::from_lisp_element(head_element)?,
            Clause::from_lisp_element(precondition_element)?,
        ))
    }
}

impl fmt::Display for HtnOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "operator: {}, precondition: {}",
            self.head, self.precondition
        )
    }
}

static NEXT_MD_ID: AtomicU64 = AtomicU64::new(1);

fn next_md_id() -> u64 {
    NEXT_MD_ID.fetch_add(1, Ordering::Relaxed)
}

/// Shared reference to a mutable method decomposition (`MethodDecomposition`
/// object identity in Java).
pub type MdRef = Rc<RefCell<MethodDecomposition>>;

/// A method decomposition node (`ai.ahtn.domain.MethodDecomposition`).
///
/// `operators_being_executed` is intentionally not cloned by `clone_deep`,
/// matching Java's comment on `clone()`.
#[derive(Debug)]
pub struct MethodDecomposition {
    /// Stable per-object identity, used where Java uses reference identity.
    pub id: u64,
    pub md_type: i32,
    pub clause: Option<Clause>,
    pub term: Option<Term>,
    pub subelements: Option<Vec<MdRef>>,
    pub method: Option<HtnMethod>,
    pub execution_state: i32,
    pub operator_executing_state: i32,
    pub operators_being_executed: Option<Vec<MdRef>>,
    pub updated_term: Option<Term>,
    pub updated_term_cycle: i32,
}

impl MethodDecomposition {
    pub fn new_empty() -> Self {
        MethodDecomposition {
            id: next_md_id(),
            md_type: METHOD_CONDITION,
            clause: None,
            term: None,
            subelements: None,
            method: None,
            execution_state: 0,
            operator_executing_state: 0,
            operators_being_executed: None,
            updated_term: None,
            updated_term_cycle: -1,
        }
    }

    pub fn new_method(term: Term, method: Option<HtnMethod>) -> Self {
        let mut decomposition = MethodDecomposition::new_empty();
        decomposition.md_type = METHOD_METHOD;
        decomposition.term = Some(term);
        decomposition.method = method;
        decomposition
    }

    pub fn new_operator(term: Term) -> Self {
        let mut decomposition = MethodDecomposition::new_empty();
        decomposition.md_type = METHOD_OPERATOR;
        decomposition.term = Some(term);
        decomposition
    }

    pub fn get_type(&self) -> i32 {
        self.md_type
    }

    pub fn set_type(&mut self, md_type: i32) {
        self.md_type = md_type;
    }

    pub fn get_clause(&self) -> Option<&Clause> {
        self.clause.as_ref()
    }

    pub fn get_term(&self) -> Option<&Term> {
        self.term.as_ref()
    }

    pub fn get_updated_term(&self) -> Option<&Term> {
        self.updated_term.as_ref()
    }

    pub fn set_updated_term(&mut self, term: Option<Term>) {
        self.updated_term = term;
    }

    pub fn get_updated_term_cycle(&self) -> i32 {
        self.updated_term_cycle
    }

    pub fn set_updated_term_cycle(&mut self, cycle: i32) {
        self.updated_term_cycle = cycle;
    }

    pub fn get_method(&self) -> Option<&HtnMethod> {
        self.method.as_ref()
    }

    pub fn get_subparts(&self) -> Option<&[MdRef]> {
        self.subelements.as_deref()
    }

    pub fn set_subparts(&mut self, subelements: Option<Vec<MdRef>>) {
        self.subelements = subelements;
    }

    pub fn get_execution_state(&self) -> i32 {
        self.execution_state
    }

    pub fn get_operator_executing_state(&self) -> i32 {
        self.operator_executing_state
    }

    pub fn get_operators_being_executed(&self) -> Option<&[MdRef]> {
        self.operators_being_executed.as_deref()
    }

    pub fn set_operators_being_executed(&mut self, operators: Option<Vec<MdRef>>) {
        self.operators_being_executed = operators;
    }

    pub fn set_operator_executing_state(&mut self, state: i32) {
        self.operator_executing_state = state;
    }

    pub fn set_method(&mut self, method: Option<HtnMethod>) {
        self.method = method;
    }

    pub fn set_execution_state(&mut self, state: i32) {
        self.execution_state = state;
    }

    /// Java `MethodDecomposition.fromLispElement`.
    pub fn from_lisp_element(element: &LispElement) -> Result<MdRef> {
        let LispElement::List(children) = element else {
            return Err(Error::Invalid(
                "method decomposition is not a list".to_string(),
            ));
        };
        let Some(LispElement::Atom(head)) = children.first() else {
            return Err(Error::Invalid(
                "method decomposition has no head".to_string(),
            ));
        };
        let mut decomposition = MethodDecomposition::new_empty();
        match head.as_str() {
            ":condition" => {
                decomposition.md_type = METHOD_CONDITION;
                decomposition.clause =
                    Some(Clause::from_lisp_element(children.get(1).ok_or_else(
                        || Error::Invalid(":condition has no clause".to_string()),
                    )?)?);
            }
            ":!condition" => {
                decomposition.md_type = METHOD_NON_BRANCHING_CONDITION;
                decomposition.clause =
                    Some(Clause::from_lisp_element(children.get(1).ok_or_else(
                        || Error::Invalid(":!condition has no clause".to_string()),
                    )?)?);
            }
            ":operator" => {
                decomposition.md_type = METHOD_OPERATOR;
                decomposition.term =
                    Some(Term::from_lisp_element(children.get(1).ok_or_else(
                        || Error::Invalid(":operator has no term".to_string()),
                    )?)?);
            }
            ":method" => {
                decomposition.md_type = METHOD_METHOD;
                decomposition.term =
                    Some(Term::from_lisp_element(children.get(1).ok_or_else(
                        || Error::Invalid(":method has no term".to_string()),
                    )?)?);
            }
            ":sequence" | ":parallel" => {
                decomposition.md_type = if head == ":sequence" {
                    METHOD_SEQUENCE
                } else {
                    METHOD_PARALLEL
                };
                let mut subelements = Vec::with_capacity(children.len().saturating_sub(1));
                for child in children.iter().skip(1) {
                    subelements.push(MethodDecomposition::from_lisp_element(child)?);
                }
                decomposition.subelements = Some(subelements);
            }
            other => {
                return Err(Error::Invalid(format!(
                    "unrecognized method decomposition!: {other}"
                )));
            }
        }
        Ok(Rc::new(RefCell::new(decomposition)))
    }

    /// Java `MethodDecomposition.clone`.
    pub fn clone_deep(&self) -> MdRef {
        let mut copy = MethodDecomposition::new_empty();
        copy.md_type = self.md_type;
        copy.clause = self.clause.clone();
        copy.term = self.term.clone();
        copy.updated_term = self.updated_term.clone();
        copy.updated_term_cycle = self.updated_term_cycle;
        copy.execution_state = self.execution_state;
        copy.operator_executing_state = self.operator_executing_state;
        copy.subelements = self
            .subelements
            .as_ref()
            .map(|subs| subs.iter().map(|sub| sub.borrow().clone_deep()).collect());
        copy.method = self.method.clone();
        copy.operators_being_executed = None;
        Rc::new(RefCell::new(copy))
    }

    /// Java `MethodDecomposition.printDetailed`.
    pub fn print_detailed(&self) {
        self.print_detailed_tabs(0);
    }

    fn print_detailed_tabs(&self, tabs: usize) {
        let indent = "  ".repeat(tabs);
        match self.md_type {
            METHOD_CONDITION => println!(
                "{indent}{} - {} - (:condition {})",
                self.id,
                self.execution_state,
                self.clause
                    .as_ref()
                    .map(ToString::to_string)
                    .unwrap_or_default()
            ),
            METHOD_NON_BRANCHING_CONDITION => println!(
                "{indent}{} - {} - (:!condition {})",
                self.id,
                self.execution_state,
                self.clause
                    .as_ref()
                    .map(ToString::to_string)
                    .unwrap_or_default()
            ),
            METHOD_OPERATOR => println!(
                "{indent}{} - {} - (:operator {})",
                self.id,
                self.execution_state,
                self.updated_term
                    .as_ref()
                    .or(self.term.as_ref())
                    .map(ToString::to_string)
                    .unwrap_or_default()
            ),
            METHOD_METHOD => {
                if let Some(method) = &self.method {
                    println!(
                        "{indent}{} - {} - (:method {})",
                        self.id, self.execution_state, method.head
                    );
                    println!("{indent}Decomposition:");
                    method.decomposition.borrow().print_detailed_tabs(tabs + 1);
                } else {
                    println!(
                        "{indent}{} - {} - (:method {})",
                        self.id,
                        self.execution_state,
                        self.term
                            .as_ref()
                            .map(ToString::to_string)
                            .unwrap_or_default()
                    );
                }
            }
            METHOD_SEQUENCE | METHOD_PARALLEL => {
                let head = if self.md_type == METHOD_SEQUENCE {
                    ":sequence"
                } else {
                    ":parallel"
                };
                println!("{indent}{} - {} - ({head}", self.id, self.execution_state);
                if let Some(subelements) = &self.subelements {
                    for subelement in subelements {
                        subelement.borrow().print_detailed_tabs(tabs + 1);
                    }
                }
                println!("{indent})");
            }
            _ => {}
        }
    }
}

/// Clone a method decomposition tree (`MethodDecomposition.clone`).
pub fn clone_decomposition(md: &MdRef) -> MdRef {
    md.borrow().clone_deep()
}

/// Java `MethodDecomposition.cloneTrackingDescendants`.
pub fn clone_decomposition_tracking_descendants(
    md: &MdRef,
    descendants_to_track: &[MdRef],
    new_descendants: &mut [Option<MdRef>],
) -> MdRef {
    let copy = Rc::new(RefCell::new(MethodDecomposition::new_empty()));
    for (index, tracked) in descendants_to_track.iter().enumerate() {
        if Rc::ptr_eq(tracked, md) {
            new_descendants[index] = Some(copy.clone());
        }
    }

    let (
        md_type,
        clause,
        term,
        updated_term,
        updated_term_cycle,
        execution_state,
        operator_executing_state,
        subelements,
        method,
    ) = {
        let node = md.borrow();
        (
            node.md_type,
            node.clause.clone(),
            node.term.clone(),
            node.updated_term.clone(),
            node.updated_term_cycle,
            node.execution_state,
            node.operator_executing_state,
            node.subelements.as_ref().map(|subs| subs.to_vec()),
            node.method.as_ref().map(|method| {
                method.clone_tracking_descendants(descendants_to_track, new_descendants)
            }),
        )
    };

    {
        let mut node = copy.borrow_mut();
        node.md_type = md_type;
        node.clause = clause;
        node.term = term;
        node.updated_term = updated_term;
        node.updated_term_cycle = updated_term_cycle;
        node.execution_state = execution_state;
        node.operator_executing_state = operator_executing_state;
        node.subelements = subelements.map(|subs| {
            subs.iter()
                .map(|sub| {
                    clone_decomposition_tracking_descendants(
                        sub,
                        descendants_to_track,
                        new_descendants,
                    )
                })
                .collect()
        });
        node.method = method;
    }
    copy
}

impl fmt::Display for MethodDecomposition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.md_type {
            METHOD_CONDITION => write!(
                f,
                "(:condition {})",
                self.clause
                    .as_ref()
                    .map(ToString::to_string)
                    .unwrap_or_default()
            ),
            METHOD_NON_BRANCHING_CONDITION => write!(
                f,
                "(:!condition {})",
                self.clause
                    .as_ref()
                    .map(ToString::to_string)
                    .unwrap_or_default()
            ),
            METHOD_OPERATOR => {
                let term = self.updated_term.as_ref().or(self.term.as_ref());
                write!(
                    f,
                    "(:operator {})",
                    term.map(ToString::to_string).unwrap_or_default()
                )
            }
            METHOD_METHOD => {
                if let Some(method) = &self.method {
                    write!(f, "({method})")
                } else {
                    write!(
                        f,
                        "(:method {})",
                        self.term
                            .as_ref()
                            .map(ToString::to_string)
                            .unwrap_or_default()
                    )
                }
            }
            METHOD_SEQUENCE | METHOD_PARALLEL => {
                let head = if self.md_type == METHOD_SEQUENCE {
                    ":sequence"
                } else {
                    ":parallel"
                };
                write!(f, "({head}")?;
                if let Some(subelements) = &self.subelements {
                    for subelement in subelements {
                        write!(f, " {}", subelement.borrow())?;
                    }
                }
                write!(f, ")")
            }
            _ => Ok(()),
        }
    }
}

/// Java `HTNMethod`.
#[derive(Debug)]
pub struct HtnMethod {
    pub name: String,
    pub head: Term,
    pub decomposition: MdRef,
}

impl HtnMethod {
    pub fn new(name: impl Into<String>, head: Term, decomposition: MdRef) -> Self {
        HtnMethod {
            name: name.into(),
            head,
            decomposition,
        }
    }

    pub fn from_lisp_element(element: &LispElement) -> Result<Self> {
        let LispElement::List(children) = element else {
            return Err(Error::Invalid("method is not a list".to_string()));
        };
        let name_element = children
            .get(1)
            .ok_or_else(|| Error::Invalid("method has no name".to_string()))?;
        let head_element = children
            .get(2)
            .ok_or_else(|| Error::Invalid("method has no head".to_string()))?;
        let decomposition_element = children
            .get(3)
            .ok_or_else(|| Error::Invalid("method has no decomposition".to_string()))?;
        let LispElement::Atom(name) = name_element else {
            return Err(Error::Invalid("method name is not an atom".to_string()));
        };
        Ok(HtnMethod::new(
            name.clone(),
            Term::from_lisp_element(head_element)?,
            MethodDecomposition::from_lisp_element(decomposition_element)?,
        ))
    }

    pub fn get_name(&self) -> &str {
        &self.name
    }

    pub fn get_head(&self) -> &Term {
        &self.head
    }

    pub fn get_decomposition(&self) -> &MdRef {
        &self.decomposition
    }

    pub fn rename_variables(&mut self, renaming: i32) {
        self.head.rename_variables(renaming);
        rename_decomposition_variables(&self.decomposition, renaming);
    }

    pub fn apply_bindings(&mut self, bindings: &[Binding]) {
        self.head.apply_bindings(bindings);
        apply_bindings_to_decomposition(&self.decomposition, bindings);
    }

    /// Fused `applyBindings` + `renameVariables` used by method expansion.
    pub fn apply_bindings_and_rename(&mut self, bindings: &[Binding], renaming: i32) {
        self.head.apply_bindings_and_rename(bindings, renaming);
        apply_bindings_and_rename_to_decomposition(&self.decomposition, bindings, renaming);
    }

    pub fn replace_singletons_by_wildcards(&mut self) {
        let singletons = self.find_singletons();
        self.head.replace_singletons_by_wildcards(&singletons);
        replace_decomposition_singletons(&self.decomposition, &singletons);
    }

    pub fn find_singletons(&self) -> Vec<Symbol> {
        let mut appearances = HashMap::new();
        self.count_variable_appearances(&mut appearances);
        appearances
            .into_iter()
            .filter_map(|(symbol, count)| if count == 1 { Some(symbol) } else { None })
            .collect()
    }

    pub fn count_variable_appearances(&self, appearances: &mut HashMap<Symbol, usize>) {
        self.head.count_variable_appearances(appearances);
        count_decomposition_variable_appearances(&self.decomposition, appearances);
    }

    /// Java `HTNMethod.cloneTrackingDescendants`.
    pub fn clone_tracking_descendants(
        &self,
        descendants_to_track: &[MdRef],
        new_descendants: &mut [Option<MdRef>],
    ) -> Self {
        HtnMethod {
            name: self.name.clone(),
            head: self.head.clone(),
            decomposition: clone_decomposition_tracking_descendants(
                &self.decomposition,
                descendants_to_track,
                new_descendants,
            ),
        }
    }
}

impl Clone for HtnMethod {
    fn clone(&self) -> Self {
        HtnMethod {
            name: self.name.clone(),
            head: self.head.clone(),
            decomposition: clone_decomposition(&self.decomposition),
        }
    }
}

impl fmt::Display for HtnMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "method({}): {}, decomposition: {}",
            self.name,
            self.head,
            self.decomposition.borrow()
        )
    }
}

/// Java `MethodDecomposition.renameVariables`.
pub fn rename_decomposition_variables(md: &MdRef, renaming: i32) {
    let (subelement_count, method) = {
        let mut decomposition = md.borrow_mut();
        if let Some(clause) = &mut decomposition.clause {
            clause.rename_variables(renaming);
        }
        if let Some(term) = &mut decomposition.term {
            term.rename_variables(renaming);
        }
        if let Some(term) = &mut decomposition.updated_term {
            term.rename_variables(renaming);
        }
        (
            decomposition.subelements.as_ref().map(Vec::len),
            decomposition
                .method
                .as_ref()
                .map(|method| method.decomposition.clone()),
        )
    };
    if let Some(count) = subelement_count {
        for index in 0..count {
            let subelement = md.borrow().subelements.as_ref().expect("subelements")[index].clone();
            rename_decomposition_variables(&subelement, renaming);
        }
    }
    if let Some(method_decomposition) = method {
        rename_decomposition_variables(&method_decomposition, renaming);
    }
}

/// Java `MethodDecomposition.applyBindings`.
pub fn apply_bindings_to_decomposition(md: &MdRef, bindings: &[Binding]) {
    // Every mutation below is a no-op for an empty list, so skip the whole
    // traversal (Java still walks the tree node by node).
    if bindings.is_empty() {
        return;
    }
    let (subelement_count, method) = {
        let mut decomposition = md.borrow_mut();
        if let Some(clause) = &mut decomposition.clause {
            clause.apply_bindings(bindings);
        }
        if let Some(term) = &mut decomposition.term {
            term.apply_bindings(bindings);
        }
        if let Some(term) = &mut decomposition.updated_term {
            term.apply_bindings(bindings);
        }
        (
            decomposition.subelements.as_ref().map(Vec::len),
            decomposition
                .method
                .as_ref()
                .map(|method| method.decomposition.clone()),
        )
    };
    if let Some(count) = subelement_count {
        for index in 0..count {
            let subelement = md.borrow().subelements.as_ref().expect("subelements")[index].clone();
            apply_bindings_to_decomposition(&subelement, bindings);
        }
    }
    if let Some(method_decomposition) = method {
        apply_bindings_to_decomposition(&method_decomposition, bindings);
    }
}

/// Fused `applyBindings` + `renameVariables` over a decomposition tree.
pub fn apply_bindings_and_rename_to_decomposition(md: &MdRef, bindings: &[Binding], renaming: i32) {
    let (subelement_count, method) = {
        let mut decomposition = md.borrow_mut();
        if let Some(clause) = &mut decomposition.clause {
            clause.apply_bindings_and_rename(bindings, renaming);
        }
        if let Some(term) = &mut decomposition.term {
            term.apply_bindings_and_rename(bindings, renaming);
        }
        if let Some(term) = &mut decomposition.updated_term {
            term.apply_bindings_and_rename(bindings, renaming);
        }
        (
            decomposition.subelements.as_ref().map(Vec::len),
            decomposition
                .method
                .as_ref()
                .map(|method| method.decomposition.clone()),
        )
    };
    if let Some(count) = subelement_count {
        for index in 0..count {
            let subelement = md.borrow().subelements.as_ref().expect("subelements")[index].clone();
            apply_bindings_and_rename_to_decomposition(&subelement, bindings, renaming);
        }
    }
    if let Some(method_decomposition) = method {
        apply_bindings_and_rename_to_decomposition(&method_decomposition, bindings, renaming);
    }
}

/// Java `MethodDecomposition.countVariableAppearances`.
pub fn count_decomposition_variable_appearances(
    md: &MdRef,
    appearances: &mut HashMap<Symbol, usize>,
) {
    let subelement_count = {
        let decomposition = md.borrow();
        if let Some(clause) = &decomposition.clause {
            clause.count_variable_appearances(appearances);
        }
        if let Some(term) = &decomposition.term {
            term.count_variable_appearances(appearances);
        }
        decomposition.subelements.as_ref().map(Vec::len)
    };
    if let Some(count) = subelement_count {
        for index in 0..count {
            let subelement = md.borrow().subelements.as_ref().expect("subelements")[index].clone();
            count_decomposition_variable_appearances(&subelement, appearances);
        }
    }
}

/// Java `MethodDecomposition.replaceSingletonsByWildcards`.
pub fn replace_decomposition_singletons(md: &MdRef, singletons: &[Symbol]) {
    let subelement_count = {
        let mut decomposition = md.borrow_mut();
        if let Some(clause) = &mut decomposition.clause {
            clause.replace_singletons_by_wildcards(singletons);
        }
        if let Some(term) = &mut decomposition.term {
            term.replace_singletons_by_wildcards(singletons);
        }
        decomposition.subelements.as_ref().map(Vec::len)
    };
    if let Some(count) = subelement_count {
        for index in 0..count {
            let subelement = md.borrow().subelements.as_ref().expect("subelements")[index].clone();
            replace_decomposition_singletons(&subelement, singletons);
        }
    }
}

/// Java `MethodDecomposition.executionReset`.
pub fn execution_reset(md: &MdRef) {
    let (subelement_count, method) = {
        let mut decomposition = md.borrow_mut();
        decomposition.execution_state = 0;
        decomposition.operator_executing_state = 0;
        decomposition.operators_being_executed = None;
        (
            decomposition.subelements.as_ref().map(Vec::len),
            decomposition
                .method
                .as_ref()
                .map(|method| method.decomposition.clone()),
        )
    };
    if let Some(count) = subelement_count {
        for index in 0..count {
            let subelement = md.borrow().subelements.as_ref().expect("subelements")[index].clone();
            execution_reset(&subelement);
        }
    }
    if let Some(method_decomposition) = method {
        execution_reset(&method_decomposition);
    }
}

/// Java `MethodDecomposition.getLeaves`.
pub fn decomposition_leaves(md: &MdRef, leaves: &mut Vec<MdRef>) {
    let (subelement_count, method) = {
        let decomposition = md.borrow();
        (
            decomposition.subelements.as_ref().map(Vec::len),
            decomposition
                .method
                .as_ref()
                .map(|method| method.decomposition.clone()),
        )
    };
    if let Some(count) = subelement_count {
        for index in 0..count {
            let subelement = md.borrow().subelements.as_ref().expect("subelements")[index].clone();
            decomposition_leaves(&subelement, leaves);
        }
    } else if let Some(method) = method {
        decomposition_leaves(&method, leaves);
    } else {
        leaves.push(md.clone());
    }
}

/// Java `MethodDecomposition.convertToOperatorList`.
///
/// The list is sorted by cycle with a stable sort, exactly like Java's
/// `List.sort` on the cycle field.
pub fn convert_to_operator_list(md: &MdRef) -> Vec<(i32, Vec<Term>)> {
    let mut operators = convert_to_operator_list_unsorted(md);
    operators.sort_by_key(|(cycle, _)| *cycle);
    operators
}

/// Same traversal as `convert_to_operator_list` but without the final sort.
/// Groups are exactly the runs of equal cycles produced in traversal order, so
/// rebuilding a tree from this list and then calling
/// `convert_to_operator_list` reproduces Java's sorted output (including
/// separate equal-cycle groups that become adjacent after sorting).
pub fn convert_to_operator_list_unsorted(md: &MdRef) -> Vec<(i32, Vec<Term>)> {
    let mut operators: Vec<(i32, Vec<Term>)> = Vec::new();
    convert_to_operator_list_inner(md, &mut operators);
    operators
}

fn convert_to_operator_list_inner(md: &MdRef, operators: &mut Vec<(i32, Vec<Term>)>) {
    let (md_type, updated_term, updated_term_cycle, subelement_count, method) = {
        let decomposition = md.borrow();
        (
            decomposition.md_type,
            decomposition.updated_term.clone(),
            decomposition.updated_term_cycle,
            decomposition.subelements.as_ref().map(Vec::len),
            decomposition
                .method
                .as_ref()
                .map(|method| method.decomposition.clone()),
        )
    };
    match md_type {
        METHOD_CONDITION | METHOD_NON_BRANCHING_CONDITION => {}
        METHOD_OPERATOR => {
            if let Some(updated_term) = updated_term {
                if let Some(last) = operators.last_mut() {
                    if last.0 == updated_term_cycle {
                        last.1.push(updated_term);
                    } else {
                        operators.push((updated_term_cycle, vec![updated_term]));
                    }
                } else {
                    operators.push((updated_term_cycle, vec![updated_term]));
                }
            }
        }
        METHOD_METHOD => {
            if let Some(method) = method {
                convert_to_operator_list_inner(&method, operators);
            }
        }
        METHOD_SEQUENCE | METHOD_PARALLEL => {
            if let Some(count) = subelement_count {
                for index in 0..count {
                    let subelement =
                        md.borrow().subelements.as_ref().expect("subelements")[index].clone();
                    convert_to_operator_list_inner(&subelement, operators);
                }
            }
        }
        _ => {}
    }
}

/// The domain definition (`ai.ahtn.domain.DomainDefinition`).
///
/// `Domain` is kept as an alias so the crate's previous public name continues
/// to work.
#[derive(Default)]
pub struct DomainDefinition {
    pub name: String,
    pub operators: Vec<HtnOperator>,
    pub methods: Vec<HtnMethod>,
    pub methods_per_goal: HashMap<Symbol, Vec<usize>>,
}

/// The crate's historical name for `DomainDefinition`.
pub type Domain = DomainDefinition;

impl DomainDefinition {
    pub fn from_file(path: &Path) -> Result<Self> {
        Self::from_lisp_file(path)
    }

    pub fn from_lisp_file(path: &Path) -> Result<Self> {
        let elements = LispParser::parse_lisp_file(path)?;
        let first = elements
            .first()
            .ok_or_else(|| Error::Invalid("empty lisp domain file".to_string()))?;
        // Java returns null for an empty file; Rust must return an error
        // instead because DomainDefinition is not nullable.
        Self::from_lisp_element(first)
    }

    /// Parse a domain directly from a string (the crate's historical helper).
    pub fn parse(text: &str) -> Result<Self> {
        let elements = LispParser::parse_string(text)?;
        let first = elements
            .first()
            .ok_or_else(|| Error::Invalid("empty lisp domain string".to_string()))?;
        Self::from_lisp_element(first)
    }

    pub fn from_lisp_element(element: &LispElement) -> Result<Self> {
        let LispElement::List(children) = element else {
            return Err(Error::Invalid(
                "lisp domain definition is not a list".to_string(),
            ));
        };
        if children.len() != 3 {
            return Err(Error::Invalid(
                "Lisp domain definition does not have 3 arguments".to_string(),
            ));
        }
        let Some(LispElement::Atom(defdomain)) = children.first() else {
            return Err(Error::Invalid(
                "Lisp domain definition does not start by 'defdomain'".to_string(),
            ));
        };
        if defdomain != "defdomain" {
            return Err(Error::Invalid(
                "Lisp domain definition does not start by 'defdomain'".to_string(),
            ));
        }
        let Some(LispElement::Atom(name)) = children.get(1) else {
            return Err(Error::Invalid(
                "second parameter of defdomain is not a domain name".to_string(),
            ));
        };
        let LispElement::List(definitions) = &children[2] else {
            return Err(Error::Invalid(
                "third parameter of defdomain is not a list".to_string(),
            ));
        };

        let mut domain = DomainDefinition {
            name: name.clone(),
            ..DomainDefinition::default()
        };
        for definition in definitions {
            let LispElement::List(def_children) = definition else {
                return Err(Error::Invalid(
                    "Element in domain definition is not an operator nor method".to_string(),
                ));
            };
            let Some(LispElement::Atom(head)) = def_children.first() else {
                return Err(Error::Invalid(
                    "Element in domain definition is not an operator nor method".to_string(),
                ));
            };
            if head == ":operator" {
                domain
                    .operators
                    .push(HtnOperator::from_lisp_element(definition)?);
            } else if head == ":method" {
                domain.add_method(HtnMethod::from_lisp_element(definition)?);
            } else {
                return Err(Error::Invalid(
                    "Element in domain definition is not an operator nor method".to_string(),
                ));
            }
        }

        // Remove singletons, exactly like Java: only methods, not operator
        // preconditions.
        for method in &mut domain.methods {
            method.replace_singletons_by_wildcards();
        }

        Ok(domain)
    }

    pub fn add_method(&mut self, method: HtnMethod) {
        let goal = method.head.functor.clone();
        let index = self.methods.len();
        self.methods.push(method);
        self.methods_per_goal.entry(goal).or_default().push(index);
    }

    pub fn get_operators(&self) -> &[HtnOperator] {
        &self.operators
    }

    pub fn get_methods(&self) -> &[HtnMethod] {
        &self.methods
    }

    pub fn get_method_indices_for_goal(&self, functor: &Symbol) -> Option<&[usize]> {
        self.methods_per_goal.get(functor).map(Vec::as_slice)
    }

    pub fn get_methods_for_goal(&self, functor: &Symbol) -> Option<Vec<&HtnMethod>> {
        self.get_method_indices_for_goal(functor)
            .map(|indices| indices.iter().map(|index| &self.methods[*index]).collect())
    }
}

impl Clone for DomainDefinition {
    fn clone(&self) -> Self {
        let methods: Vec<HtnMethod> = self.methods.iter().map(HtnMethod::clone).collect();
        DomainDefinition {
            name: self.name.clone(),
            operators: self.operators.clone(),
            methods,
            methods_per_goal: self.methods_per_goal.clone(),
        }
    }
}

impl fmt::Display for DomainDefinition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Domain: {}", self.name)?;
        writeln!(f, "Operators:")?;
        for operator in &self.operators {
            writeln!(f, "  {operator}")?;
        }
        writeln!(f, "Methods:")?;
        for method in &self.methods {
            writeln!(f, "  {method}")?;
        }
        Ok(())
    }
}
