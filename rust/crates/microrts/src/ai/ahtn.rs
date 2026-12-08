//! AHTN domain language and planner (`ai.ahtn`).
//!
//! This is a compact port of the Java domain model and a depth-first method
//! decomposition planner. It supports the Lisp domains shipped in `data/ahtn`
//! and the predefined operators/predicates used by those domains. The Java
//! adversarial planner is approximated by a deterministic first-successful
//! decomposition search, which keeps AHTN usable without importing the full
//! choice-point machinery.

use std::collections::HashMap;
use std::path::Path;

use crate::action::{
    PlayerAction, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_RIGHT, DIRECTION_UP,
    TYPE_HARVEST, TYPE_PRODUCE, TYPE_RETURN,
};
use crate::ai::abstraction::WorkerRush;
use crate::ai::{ParameterSpecification, AI};
use crate::error::{Error, Result};
use crate::pathfinding::{AStarPathFinder, PathFinder};
use crate::state::GameState;
use crate::units::{Unit, UnitTypeTable};

#[derive(Clone, Debug, PartialEq)]
pub enum Lisp {
    Atom(String),
    List(Vec<Lisp>),
}

fn parse_lisp(text: &str) -> Result<Vec<Lisp>> {
    let mut stack: Vec<Vec<Lisp>> = Vec::new();
    let mut roots = Vec::new();
    let mut characters = text.chars().peekable();
    while let Some(c) = characters.next() {
        match c {
            ';' => {
                while characters.peek().is_some_and(|next| *next != '\n') {
                    characters.next();
                }
            }
            '(' => stack.push(Vec::new()),
            ')' => {
                let list = stack
                    .pop()
                    .ok_or_else(|| Error::Invalid("unbalanced ')' in lisp".to_string()))?;
                if let Some(parent) = stack.last_mut() {
                    parent.push(Lisp::List(list));
                } else {
                    roots.push(Lisp::List(list));
                }
            }
            c if c.is_whitespace() => {}
            c => {
                let mut atom = String::from(c);
                while let Some(&next) = characters.peek() {
                    if next.is_whitespace() || next == '(' || next == ')' || next == ';' {
                        break;
                    }
                    atom.push(next);
                    characters.next();
                }
                if let Some(parent) = stack.last_mut() {
                    parent.push(Lisp::Atom(atom));
                } else {
                    roots.push(Lisp::Atom(atom));
                }
            }
        }
    }
    if !stack.is_empty() {
        return Err(Error::Invalid("unbalanced '(' in lisp".to_string()));
    }
    Ok(roots)
}

#[derive(Clone, Debug, PartialEq)]
pub enum Param {
    Var(String),
    Int(i32),
    Symbol(String),
    Function(Box<Term>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Term {
    pub functor: String,
    pub params: Vec<Param>,
}

impl Term {
    pub fn new(functor: impl Into<String>, params: Vec<Param>) -> Self {
        Self {
            functor: functor.into(),
            params,
        }
    }

    fn from_lisp(value: &Lisp) -> Result<Self> {
        let Lisp::List(items) = value else {
            return Err(Error::Invalid("term is not a list".to_string()));
        };
        let Some(Lisp::Atom(functor)) = items.first() else {
            return Err(Error::Invalid("term has no functor".to_string()));
        };
        let mut params = Vec::new();
        for item in items.iter().skip(1) {
            params.push(Param::from_lisp(item)?);
        }
        Ok(Self::new(functor, params))
    }

    fn rename(&mut self, prefix: &str) {
        for param in &mut self.params {
            param.rename(prefix);
        }
    }

    fn resolve(&self, bindings: &Bindings, gs: &GameState) -> Term {
        Self {
            functor: self.functor.clone(),
            params: self
                .params
                .iter()
                .map(|param| param.resolve(bindings, gs))
                .collect(),
        }
    }
}

impl Param {
    fn from_lisp(value: &Lisp) -> Result<Self> {
        match value {
            Lisp::List(_) => Ok(Param::Function(Box::new(Term::from_lisp(value)?))),
            Lisp::Atom(atom) => {
                if atom.starts_with('?') {
                    Ok(Param::Var(atom.clone()))
                } else if let Ok(value) = atom.parse::<i32>() {
                    Ok(Param::Int(value))
                } else {
                    Ok(Param::Symbol(atom.clone()))
                }
            }
        }
    }

    fn rename(&mut self, prefix: &str) {
        match self {
            Param::Var(name) => {
                if name != "?_" {
                    *name = format!("{name}#{prefix}");
                }
            }
            Param::Function(term) => term.rename(prefix),
            _ => {}
        }
    }

    fn resolve(&self, bindings: &Bindings, gs: &GameState) -> Param {
        match self {
            Param::Var(name) => {
                if let Some(value) = bindings.get(name) {
                    value.resolve(bindings, gs)
                } else {
                    self.clone()
                }
            }
            Param::Function(term) => {
                let resolved = term.resolve(bindings, gs);
                if resolved.functor == "neighbor-position" && resolved.params.len() == 2 {
                    let position = match &resolved.params[0] {
                        Param::Int(value) => *value,
                        _ => return self.clone(),
                    };
                    let direction = match &resolved.params[1] {
                        Param::Int(value) => *value,
                        _ => return self.clone(),
                    };
                    let width = gs.pgs().width();
                    let offset = match direction {
                        DIRECTION_UP => -width,
                        DIRECTION_RIGHT => 1,
                        DIRECTION_DOWN => width,
                        DIRECTION_LEFT => -1,
                        _ => 0,
                    };
                    Param::Int(position + offset)
                } else {
                    Param::Function(Box::new(resolved))
                }
            }
            _ => self.clone(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Bindings {
    values: Vec<(String, Param)>,
}

impl Bindings {
    fn get(&self, name: &str) -> Option<&Param> {
        self.values
            .iter()
            .rev()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value)
    }

    fn insert(&mut self, name: String, value: Param) {
        self.values.push((name, value));
    }
}

fn unify_param(pattern: &Param, value: &Param, bindings: &mut Bindings) -> bool {
    match pattern {
        Param::Var(name) if name == "?_" => true,
        Param::Var(name) => {
            if let Some(existing) = bindings.get(name).cloned() {
                unify_param(&existing, value, bindings)
            } else {
                bindings.insert(name.clone(), value.clone());
                true
            }
        }
        _ => pattern == value,
    }
}

fn unify_term(pattern: &Term, value: &Term, bindings: &mut Bindings) -> bool {
    if pattern.functor != value.functor || pattern.params.len() != value.params.len() {
        return false;
    }
    for (a, b) in pattern.params.iter().zip(&value.params) {
        if !unify_param(a, b, bindings) {
            return false;
        }
    }
    true
}

#[derive(Clone, Debug)]
pub enum Clause {
    Term(Term),
    And(Vec<Clause>),
    Or(Vec<Clause>),
    Not(Box<Clause>),
    True,
    False,
}

impl Clause {
    fn from_lisp(value: &Lisp) -> Result<Self> {
        let Lisp::List(items) = value else {
            return Err(Error::Invalid("clause is not a list".to_string()));
        };
        let Some(Lisp::Atom(head)) = items.first() else {
            return Err(Error::Invalid("clause has no head".to_string()));
        };
        match head.as_str() {
            "and" | "or" => {
                let clauses = items
                    .iter()
                    .skip(1)
                    .map(Clause::from_lisp)
                    .collect::<Result<Vec<_>>>()?;
                Ok(if head == "and" {
                    Clause::And(clauses)
                } else {
                    Clause::Or(clauses)
                })
            }
            "not" => Ok(Clause::Not(Box::new(Clause::from_lisp(
                items
                    .get(1)
                    .ok_or_else(|| Error::Invalid("not needs a clause".to_string()))?,
            )?))),
            "true" => Ok(Clause::True),
            "false" => Ok(Clause::False),
            _ => Ok(Clause::Term(Term::from_lisp(value)?)),
        }
    }

    fn resolve(&self, bindings: &Bindings, gs: &GameState) -> Clause {
        match self {
            Clause::Term(term) => Clause::Term(term.resolve(bindings, gs)),
            Clause::And(items) => {
                Clause::And(items.iter().map(|c| c.resolve(bindings, gs)).collect())
            }
            Clause::Or(items) => {
                Clause::Or(items.iter().map(|c| c.resolve(bindings, gs)).collect())
            }
            Clause::Not(clause) => Clause::Not(Box::new(clause.resolve(bindings, gs))),
            other => other.clone(),
        }
    }

    fn rename(&mut self, prefix: &str) {
        match self {
            Clause::Term(term) => term.rename(prefix),
            Clause::And(items) | Clause::Or(items) => {
                for item in items {
                    item.rename(prefix);
                }
            }
            Clause::Not(item) => item.rename(prefix),
            _ => {}
        }
    }
}

#[derive(Clone, Debug)]
pub enum Decomp {
    Condition(Clause),
    NonBranchingCondition(Clause),
    Operator(Term),
    Method(Term),
    Sequence(Vec<Decomp>),
    Parallel(Vec<Decomp>),
}

impl Decomp {
    fn rename(&mut self, prefix: &str) {
        match self {
            Decomp::Condition(clause) | Decomp::NonBranchingCondition(clause) => {
                clause.rename(prefix)
            }
            Decomp::Operator(term) | Decomp::Method(term) => term.rename(prefix),
            Decomp::Sequence(items) | Decomp::Parallel(items) => {
                for item in items {
                    item.rename(prefix);
                }
            }
        }
    }

    fn from_lisp(value: &Lisp) -> Result<Self> {
        let Lisp::List(items) = value else {
            return Err(Error::Invalid("decomposition is not a list".to_string()));
        };
        let Some(Lisp::Atom(head)) = items.first() else {
            return Err(Error::Invalid("decomposition has no head".to_string()));
        };
        let first = || -> Result<&Lisp> {
            items
                .get(1)
                .ok_or_else(|| Error::Invalid("empty decomposition".to_string()))
        };
        Ok(match head.as_str() {
            ":condition" => Decomp::Condition(Clause::from_lisp(first()?)?),
            ":!condition" => Decomp::NonBranchingCondition(Clause::from_lisp(first()?)?),
            ":operator" => Decomp::Operator(Term::from_lisp(first()?)?),
            ":method" => Decomp::Method(Term::from_lisp(first()?)?),
            ":sequence" => Decomp::Sequence(
                items
                    .iter()
                    .skip(1)
                    .map(Decomp::from_lisp)
                    .collect::<Result<Vec<_>>>()?,
            ),
            ":parallel" => Decomp::Parallel(
                items
                    .iter()
                    .skip(1)
                    .map(Decomp::from_lisp)
                    .collect::<Result<Vec<_>>>()?,
            ),
            other => return Err(Error::Invalid(format!("unknown decomposition '{other}'"))),
        })
    }
}

#[derive(Clone)]
pub struct HtnOperator {
    pub head: Term,
    pub precondition: Clause,
}

#[derive(Clone)]
pub struct HtnMethod {
    pub name: String,
    pub head: Term,
    pub decomposition: Decomp,
}

#[derive(Clone, Default)]
pub struct Domain {
    pub operators: HashMap<String, HtnOperator>,
    pub methods: HashMap<String, Vec<HtnMethod>>,
}

impl Domain {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Invalid(format!("cannot read {}: {e}", path.display())))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self> {
        let roots = parse_lisp(text)?;
        let root = roots
            .first()
            .ok_or_else(|| Error::Invalid("empty domain".to_string()))?;
        let Lisp::List(items) = root else {
            return Err(Error::Invalid("domain is not a list".to_string()));
        };
        if items.first() != Some(&Lisp::Atom("defdomain".to_string())) || items.len() < 3 {
            return Err(Error::Invalid("invalid domain header".to_string()));
        }
        let Lisp::List(definitions) = &items[2] else {
            return Err(Error::Invalid(
                "domain definitions are not a list".to_string(),
            ));
        };
        let mut domain = Domain::default();
        for definition in definitions {
            let Lisp::List(parts) = definition else {
                continue;
            };
            let Some(Lisp::Atom(kind)) = parts.first() else {
                continue;
            };
            match kind.as_str() {
                ":operator" => {
                    let head = Term::from_lisp(
                        parts
                            .get(1)
                            .ok_or_else(|| Error::Invalid("operator has no head".to_string()))?,
                    )?;
                    let precondition = Clause::from_lisp(parts.get(2).ok_or_else(|| {
                        Error::Invalid("operator has no precondition".to_string())
                    })?)?;
                    domain
                        .operators
                        .insert(head.functor.clone(), HtnOperator { head, precondition });
                }
                ":method" => {
                    let name = match parts.get(1) {
                        Some(Lisp::Atom(name)) => name.clone(),
                        _ => "method".to_string(),
                    };
                    let head = Term::from_lisp(
                        parts
                            .get(2)
                            .ok_or_else(|| Error::Invalid("method has no head".to_string()))?,
                    )?;
                    let decomposition = Decomp::from_lisp(parts.get(3).ok_or_else(|| {
                        Error::Invalid("method has no decomposition".to_string())
                    })?)?;
                    domain
                        .methods
                        .entry(head.functor.clone())
                        .or_default()
                        .push(HtnMethod {
                            name,
                            head,
                            decomposition,
                        });
                }
                _ => {}
            }
        }
        Ok(domain)
    }
}

fn unit_type_name(gs: &GameState, unit: &Unit) -> String {
    gs.utt()
        .get_unit_type(unit.type_id)
        .map(|t| t.name.clone())
        .unwrap_or_default()
}

fn predicate(term: &Term, gs: &GameState, bindings: &Bindings) -> Vec<Bindings> {
    let resolved = term.resolve(bindings, gs);
    let mut results = Vec::new();
    match resolved.functor.as_str() {
        "=" => {
            if let (Some(a), Some(b)) = (resolved.params.first(), resolved.params.get(1)) {
                let mut candidate = bindings.clone();
                if unify_param(a, b, &mut candidate) {
                    results.push(candidate);
                }
            }
        }
        "unit" => {
            for unit in &gs.pgs().units {
                let mut candidate = bindings.clone();
                let values = [
                    Param::Int(unit.id as i32),
                    Param::Symbol(unit_type_name(gs, unit)),
                    Param::Int(unit.player),
                    Param::Int(unit.resources),
                    Param::Int(unit.x + unit.y * gs.pgs().width()),
                ];
                let ok = resolved
                    .params
                    .iter()
                    .zip(values.iter())
                    .all(|(pattern, value)| unify_param(pattern, value, &mut candidate));
                if ok {
                    results.push(candidate);
                }
            }
        }
        "closest-unit-to" => {
            let reference = resolved.params.first().and_then(|p| match p {
                Param::Int(value) => gs.pgs().get_unit(*value as u64),
                _ => None,
            });
            if let Some(reference) = reference {
                let mut best: Option<(i32, Bindings)> = None;
                for unit in &gs.pgs().units {
                    let mut candidate = bindings.clone();
                    let values = [
                        Param::Int(unit.id as i32),
                        Param::Symbol(unit_type_name(gs, unit)),
                        Param::Int(unit.player),
                        Param::Int(unit.resources),
                        Param::Int(unit.x + unit.y * gs.pgs().width()),
                    ];
                    let ok = resolved
                        .params
                        .iter()
                        .skip(1)
                        .zip(values.iter())
                        .all(|(pattern, value)| unify_param(pattern, value, &mut candidate));
                    if ok {
                        let distance = (unit.x - reference.x).abs() + (unit.y - reference.y).abs();
                        if best.as_ref().is_none_or(|(d, _)| distance < *d) {
                            best = Some((distance, candidate));
                        }
                    }
                }
                if let Some((_, candidate)) = best {
                    results.push(candidate);
                }
            }
        }
        "can-move" | "can-attack" | "can-harvest" => {
            if let Some(Param::Symbol(name)) = resolved.params.first() {
                if gs
                    .utt()
                    .get_unit_type_by_name(name)
                    .is_some_and(|unit_type| match term.functor.as_str() {
                        "can-move" => unit_type.can_move,
                        "can-attack" => unit_type.can_attack,
                        _ => unit_type.can_harvest,
                    })
                {
                    results.push(bindings.clone());
                }
            }
        }
        "can-produce" => {
            let p1 = resolved.params.first();
            let p2 = resolved.params.get(1);
            if let Some(Param::Symbol(name)) = p1 {
                if let Some(unit_type) = gs.utt().get_unit_type_by_name(name) {
                    for produced in &unit_type.produces {
                        let mut candidate = bindings.clone();
                        if let (Some(pattern), Some(produced_type)) =
                            (p2, gs.utt().get_unit_type(*produced))
                        {
                            if unify_param(
                                pattern,
                                &Param::Symbol(produced_type.name.clone()),
                                &mut candidate,
                            ) {
                                results.push(candidate);
                            }
                        }
                    }
                }
            }
        }
        "in-attack-range" | "in-harvest-range" | "in-return-range" => {
            if let (Some(Param::Int(a)), Some(Param::Int(b))) =
                (resolved.params.first(), resolved.params.get(1))
            {
                if let (Some(a), Some(b)) =
                    (gs.pgs().get_unit(*a as u64), gs.pgs().get_unit(*b as u64))
                {
                    let range = if resolved.functor == "in-attack-range" {
                        gs.utt()
                            .get_unit_type(a.type_id)
                            .map(|t| t.attack_range)
                            .unwrap_or(1)
                    } else {
                        1
                    };
                    let dx = a.x - b.x;
                    let dy = a.y - b.y;
                    if dx * dx + dy * dy <= range * range {
                        results.push(bindings.clone());
                    }
                }
            }
        }
        "has-resources-to-produce" => {
            if let (Some(Param::Int(player)), Some(Param::Symbol(name))) =
                (resolved.params.first(), resolved.params.get(1))
            {
                if let (Some(player), Some(unit_type)) =
                    (gs.get_player(*player), gs.utt().get_unit_type_by_name(name))
                {
                    if player.resources >= unit_type.cost {
                        results.push(bindings.clone());
                    }
                }
            }
        }
        "free-building-position" => {
            if let Some(Param::Int(position)) = resolved.params.first() {
                let width = gs.pgs().width();
                let x = position % width;
                let y = position / width;
                if x >= 0 && y >= 0 && x < width && y < gs.pgs().height() && gs.free(x, y) {
                    results.push(bindings.clone());
                }
            }
        }
        "free-producing-direction" => {
            if let Some(Param::Int(unit_id)) = resolved.params.first() {
                if let Some(unit) = gs.pgs().get_unit(*unit_id as u64) {
                    let direction = resolved.params.get(1);
                    for d in 0..4 {
                        let dx = [0, 1, 0, -1][d];
                        let dy = [-1, 0, 1, 0][d];
                        let x = unit.x + dx;
                        let y = unit.y + dy;
                        if x >= 0
                            && y >= 0
                            && x < gs.pgs().width()
                            && y < gs.pgs().height()
                            && gs.free(x, y)
                        {
                            let mut candidate = bindings.clone();
                            if let Some(pattern) = direction {
                                if !unify_param(pattern, &Param::Int(d as i32), &mut candidate) {
                                    continue;
                                }
                            }
                            results.push(candidate);
                            break;
                        }
                    }
                }
            }
        }
        "next-available-unit" | "no-more-available-units" => {
            if let (Some(Param::Int(last)), Some(Param::Int(player))) =
                (resolved.params.first(), resolved.params.get(1))
            {
                let found = gs
                    .pgs()
                    .units
                    .iter()
                    .filter(|unit| {
                        unit.player == *player
                            && unit.id as i32 > *last
                            && gs.get_action_assignment(unit).is_none()
                    })
                    .min_by_key(|unit| unit.id);
                if resolved.functor == "next-available-unit" {
                    if let Some(unit) = found {
                        let mut candidate = bindings.clone();
                        if let Some(pattern) = resolved.params.get(2) {
                            if unify_param(pattern, &Param::Int(unit.id as i32), &mut candidate) {
                                results.push(candidate);
                            }
                        }
                    }
                } else if found.is_none() {
                    results.push(bindings.clone());
                }
            }
        }
        "path-to-attack" => {
            if let (Some(Param::Int(a)), Some(Param::Int(b))) =
                (resolved.params.first(), resolved.params.get(1))
            {
                if let (Some(a), Some(b)) =
                    (gs.pgs().get_unit(*a as u64), gs.pgs().get_unit(*b as u64))
                {
                    let range = gs
                        .utt()
                        .get_unit_type(a.type_id)
                        .map(|t| t.attack_range)
                        .unwrap_or(1);
                    let mut finder = AStarPathFinder::default();
                    if finder.path_to_position_in_range_exists(
                        a,
                        (b.x + b.y * gs.pgs().width()) as usize,
                        range,
                        gs,
                        None,
                    ) {
                        results.push(bindings.clone());
                    }
                }
            }
        }
        "true" => results.push(bindings.clone()),
        "false" => {}
        _ => {}
    }
    results
}

fn eval_clause(clause: &Clause, gs: &GameState, bindings: &Bindings) -> Vec<Bindings> {
    match clause {
        Clause::Term(term) => predicate(term, gs, bindings),
        Clause::And(items) => {
            let mut current = vec![bindings.clone()];
            for item in items {
                let mut next = Vec::new();
                for binding in &current {
                    next.extend(eval_clause(item, gs, binding));
                }
                current = next;
                if current.is_empty() {
                    return current;
                }
            }
            current
        }
        Clause::Or(items) => {
            let mut result = Vec::new();
            for item in items {
                result.extend(eval_clause(item, gs, bindings));
            }
            result
        }
        Clause::Not(item) => {
            if eval_clause(item, gs, bindings).is_empty() {
                vec![bindings.clone()]
            } else {
                Vec::new()
            }
        }
        Clause::True => vec![bindings.clone()],
        Clause::False => Vec::new(),
    }
}

fn plan_goal(
    domain: &Domain,
    goal: &Term,
    gs: &GameState,
    bindings: Bindings,
    depth: usize,
) -> Option<(Vec<Term>, Bindings)> {
    if depth > 12 {
        return None;
    }
    let methods = domain.methods.get(&goal.functor)?;
    let debug = std::env::var_os("AHTN_DEBUG").is_some();
    if debug {
        eprintln!(
            "plan_goal {} depth {} methods {}",
            goal.functor,
            depth,
            methods.len()
        );
    }
    for method in methods {
        let mut method = method.clone();
        if depth > 0 {
            let prefix = format!("{depth}");
            method.head.rename(&prefix);
            method.decomposition.rename(&prefix);
        }
        let mut candidate = bindings.clone();
        if !unify_term(&method.head, goal, &mut candidate) {
            continue;
        }
        if let Some(result) = plan_decomp(domain, &method.decomposition, gs, candidate, depth + 1) {
            return Some(result);
        }
    }
    None
}

fn plan_decomp(
    domain: &Domain,
    decomp: &Decomp,
    gs: &GameState,
    bindings: Bindings,
    depth: usize,
) -> Option<(Vec<Term>, Bindings)> {
    match decomp {
        Decomp::Condition(clause) | Decomp::NonBranchingCondition(clause) => {
            let resolved = clause.resolve(&bindings, gs);
            let matches = eval_clause(&resolved, gs, &bindings);
            if std::env::var_os("AHTN_DEBUG").is_some() && matches.is_empty() {
                eprintln!("condition failed: {resolved:?} bindings {:?}", bindings);
            }
            matches
                .into_iter()
                .next()
                .map(|binding| (Vec::new(), binding))
        }
        Decomp::Operator(term) => {
            let resolved = term.resolve(&bindings, gs);
            if let Some(operator) = domain.operators.get(&resolved.functor) {
                let precondition = operator.precondition.resolve(&bindings, gs);
                if eval_clause(&precondition, gs, &bindings).is_empty() {
                    return None;
                }
            }
            Some((vec![resolved], bindings))
        }
        Decomp::Method(term) => {
            let resolved = term.resolve(&bindings, gs);
            plan_goal(domain, &resolved, gs, bindings, depth)
        }
        Decomp::Sequence(items) => {
            let mut operators = Vec::new();
            let mut current = bindings;
            for item in items {
                let (mut ops, next) = plan_decomp(domain, item, gs, current, depth)?;
                operators.append(&mut ops);
                current = next;
            }
            Some((operators, current))
        }
        Decomp::Parallel(items) => {
            let mut operators = Vec::new();
            let mut current = bindings;
            for item in items {
                if let Some((mut ops, next)) = plan_decomp(domain, item, gs, current.clone(), depth)
                {
                    operators.append(&mut ops);
                    current = next;
                }
            }
            Some((operators, current))
        }
    }
}

fn int_param(term: &Term, index: usize) -> Option<i32> {
    match term.params.get(index) {
        Some(Param::Int(value)) => Some(*value),
        _ => None,
    }
}

fn symbol_param(term: &Term, index: usize) -> Option<String> {
    match term.params.get(index) {
        Some(Param::Symbol(value)) => Some(value.clone()),
        _ => None,
    }
}

pub struct AHTNAI {
    domain: Domain,
    plan: Vec<Term>,
    plan_index: usize,
    pathfinder: AStarPathFinder,
    wait_started: Option<i32>,
    fallback: WorkerRush,
}

impl AHTNAI {
    pub fn new(utt: UnitTypeTable) -> Result<Self> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../../data/ahtn/microrts-ahtn-definition-flexible-single-target-portfolio.lisp",
        );
        Self::with_domain(utt, &path)
    }

    pub fn with_domain(utt: UnitTypeTable, path: &Path) -> Result<Self> {
        Ok(Self {
            domain: Domain::from_file(path)?,
            plan: Vec::new(),
            plan_index: 0,
            pathfinder: AStarPathFinder::default(),
            wait_started: None,
            fallback: WorkerRush::new(utt),
        })
    }

    fn get_player_unit<'a>(&self, gs: &'a GameState, id: i32) -> Option<&'a Unit> {
        gs.pgs().get_unit(id as u64)
    }

    fn action_for(
        &mut self,
        gs: &GameState,
        pa: &mut PlayerAction,
        unit: &Unit,
        action: UnitAction,
    ) -> bool {
        let ru = action.resource_usage(unit, gs.pgs(), gs.utt());
        if pa.consistent_with(&ru, gs.pgs()) {
            pa.r.merge(&ru);
            pa.add_unit_action(unit.clone(), action);
            false
        } else {
            true
        }
    }

    fn execute_operator(&mut self, term: &Term, gs: &GameState, pa: &mut PlayerAction) -> bool {
        match term.functor.as_str() {
            "!wait" => {
                let duration = int_param(term, 0).unwrap_or(1);
                let Some(started) = self.wait_started else {
                    self.wait_started = Some(gs.get_time());
                    return false;
                };
                gs.get_time() - started >= duration
            }
            "!wait-for-free-unit" => {
                let player = int_param(term, 0).unwrap_or(0);
                gs.pgs()
                    .units
                    .iter()
                    .any(|unit| unit.player == player && gs.get_action_assignment(unit).is_none())
            }
            "!fill-with-idles" => {
                let player = int_param(term, 0).unwrap_or(0);
                for unit in &gs.pgs().units {
                    if unit.player == player && gs.get_action_assignment(unit).is_none() {
                        pa.add_unit_action(unit.clone(), UnitAction::none(10));
                    }
                }
                true
            }
            "!idle" => {
                let Some(unit) = self.get_player_unit(gs, int_param(term, 0).unwrap_or(-1)) else {
                    return true;
                };
                if gs.get_action_assignment(unit).is_some() {
                    return false;
                }
                self.action_for(gs, pa, unit, UnitAction::none(10));
                false
            }
            "!attack" => {
                let Some(unit) = self.get_player_unit(gs, int_param(term, 0).unwrap_or(-1)) else {
                    return true;
                };
                let Some(target) = self.get_player_unit(gs, int_param(term, 1).unwrap_or(-1))
                else {
                    return true;
                };
                if gs.get_action_assignment(unit).is_some() {
                    return false;
                }
                let range = gs
                    .utt()
                    .get_unit_type(unit.type_id)
                    .map(|t| t.attack_range)
                    .unwrap_or(1);
                let dx = unit.x - target.x;
                let dy = unit.y - target.y;
                if dx * dx + dy * dy <= range * range {
                    self.action_for(
                        gs,
                        pa,
                        unit,
                        UnitAction::attack_location(target.x, target.y),
                    )
                } else {
                    self.move_into_range(gs, pa, unit, target, range)
                }
            }
            "!harvest" | "!return" => {
                let Some(unit) = self.get_player_unit(gs, int_param(term, 0).unwrap_or(-1)) else {
                    return true;
                };
                let Some(target) = self.get_player_unit(gs, int_param(term, 1).unwrap_or(-1))
                else {
                    return true;
                };
                if gs.get_action_assignment(unit).is_some() {
                    return false;
                }
                let (dx, dy) = (target.x - unit.x, target.y - unit.y);
                let direction = match (dx, dy) {
                    (0, -1) => Some(DIRECTION_UP),
                    (1, 0) => Some(DIRECTION_RIGHT),
                    (0, 1) => Some(DIRECTION_DOWN),
                    (-1, 0) => Some(DIRECTION_LEFT),
                    _ => None,
                };
                if let Some(direction) = direction {
                    let action_type = if term.functor == "!harvest" {
                        TYPE_HARVEST
                    } else {
                        TYPE_RETURN
                    };
                    self.action_for(
                        gs,
                        pa,
                        unit,
                        UnitAction::with_parameter(action_type, direction),
                    );
                    false
                } else {
                    self.move_into_range(gs, pa, unit, target, 1)
                }
            }
            "!move-into-attack-range" | "!move-into-harvest-range" | "!move-into-return-range" => {
                let Some(unit) = self.get_player_unit(gs, int_param(term, 0).unwrap_or(-1)) else {
                    return true;
                };
                let Some(target) = self.get_player_unit(gs, int_param(term, 1).unwrap_or(-1))
                else {
                    return true;
                };
                if gs.get_action_assignment(unit).is_some() {
                    return false;
                }
                let range = if term.functor == "!move-into-attack-range" {
                    gs.utt()
                        .get_unit_type(unit.type_id)
                        .map(|t| t.attack_range)
                        .unwrap_or(1)
                } else {
                    1
                };
                self.move_into_range(gs, pa, unit, target, range)
            }
            "!move" => {
                let Some(unit) = self.get_player_unit(gs, int_param(term, 0).unwrap_or(-1)) else {
                    return true;
                };
                if gs.get_action_assignment(unit).is_some() {
                    return false;
                }
                let Some(position) = int_param(term, 1) else {
                    return true;
                };
                match self.pathfinder.find_path(unit, position as usize, gs, None) {
                    Some(action) if gs.is_unit_action_allowed(unit, &action) => {
                        self.action_for(gs, pa, unit, action);
                        false
                    }
                    _ => true,
                }
            }
            "!produce" => {
                let Some(unit) = self.get_player_unit(gs, int_param(term, 0).unwrap_or(-1)) else {
                    return true;
                };
                if gs.get_action_assignment(unit).is_some() {
                    return false;
                }
                let direction = int_param(term, 1).unwrap_or(-1);
                let Some(type_name) = symbol_param(term, 2) else {
                    return true;
                };
                let Some(type_id) = gs.utt().index_of_name(&type_name) else {
                    return true;
                };
                let action = UnitAction::with_unit_type(TYPE_PRODUCE, direction, type_id);
                if gs.is_unit_action_allowed(unit, &action) {
                    self.action_for(gs, pa, unit, action);
                    false
                } else {
                    true
                }
            }
            _ => true,
        }
    }

    fn move_into_range(
        &mut self,
        gs: &GameState,
        pa: &mut PlayerAction,
        unit: &Unit,
        target: &Unit,
        range: i32,
    ) -> bool {
        let position = (target.x + target.y * gs.pgs().width()) as usize;
        if let Some(action) = self
            .pathfinder
            .find_path_to_position_in_range(unit, position, range, gs, None)
        {
            if gs.is_unit_action_allowed(unit, &action) {
                self.action_for(gs, pa, unit, action);
                return false;
            }
        }
        true
    }

    pub fn planned_operators(&self) -> usize {
        self.plan.len()
    }

    fn ensure_plan(&mut self, player: i32, gs: &GameState) {
        if !self.plan.is_empty() {
            return;
        }
        let goal = Term::new(
            "destroy-player",
            vec![Param::Int(player), Param::Int(1 - player)],
        );
        if let Some((plan, _)) = plan_goal(&self.domain, &goal, gs, Bindings::default(), 0) {
            self.plan = plan;
            self.plan_index = 0;
            self.wait_started = None;
        }
    }
}

impl AI for AHTNAI {
    fn reset(&mut self) {
        self.plan.clear();
        self.plan_index = 0;
        self.wait_started = None;
        self.fallback.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.fallback.reset_with_utt(utt);
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if !gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }
        self.ensure_plan(player, gs);
        if self.plan.is_empty() {
            return self.fallback.get_action(player, gs);
        }
        let mut player_action = PlayerAction::new();
        while self.plan_index < self.plan.len() {
            let operator = self.plan[self.plan_index].clone();
            if self.execute_operator(&operator, gs, &mut player_action) {
                self.plan_index += 1;
                self.wait_started = None;
            } else {
                break;
            }
        }
        if self.plan_index >= self.plan.len() {
            self.plan.clear();
            self.plan_index = 0;
        }
        player_action.fill_with_nones(gs, player, 10);
        Ok(player_action)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            domain: self.domain.clone(),
            plan: Vec::new(),
            plan_index: 0,
            pathfinder: AStarPathFinder::default(),
            wait_started: None,
            fallback: WorkerRush::new(UnitTypeTable::new(1, 1)),
        })
    }

    fn name(&self) -> &'static str {
        "AHTNAI"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        Vec::new()
    }
}
