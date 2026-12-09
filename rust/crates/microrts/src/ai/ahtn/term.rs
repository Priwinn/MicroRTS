//! AHTN terms, parameters and bindings (`ai.ahtn.domain.Term`, `Parameter`,
//! `Variable`, `IntegerConstant`, `SymbolConstant`, `Function`, `Binding`).
//!
//! Java uses `null` for the result of undefined function evaluation and for
//! some casts. `Parameter::Null` models that value explicitly so no legitimate
//! term silently loses a parameter. Where Java would throw a
//! `NullPointerException` on such a value, the port either treats it as a
//! non-match or documents the difference at the call site.

use std::collections::HashMap;
use std::fmt;

use crate::error::{Error, Result};
use crate::state::GameState;

use super::lisp::LispElement;
use super::predefined::PredefinedFunctions;
use super::symbol::Symbol;

/// A logic variable (`ai.ahtn.domain.Variable`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Variable {
    pub name: Symbol,
    pub renaming: i32,
}

impl Variable {
    pub fn new(name: impl Into<Symbol>) -> Self {
        Variable {
            name: name.into(),
            renaming: 0,
        }
    }

    pub fn with_symbol(name: Symbol) -> Self {
        Variable { name, renaming: 0 }
    }

    pub fn set_renaming(&mut self, renaming: i32) {
        self.renaming = renaming;
    }

    /// The Prolog `_` variable: it matches anything but keeps no binding.
    pub fn ignore(&self) -> bool {
        self.name == "?_"
    }

    pub fn match_int(&self, value: i32) -> Option<Vec<Binding>> {
        if self.ignore() {
            Some(Vec::new())
        } else {
            Some(vec![Binding::new(
                self.clone(),
                Parameter::IntegerConstant(value),
            )])
        }
    }

    pub fn match_symbol(&self, value: &Symbol) -> Option<Vec<Binding>> {
        if self.ignore() {
            Some(Vec::new())
        } else {
            Some(vec![Binding::new(
                self.clone(),
                Parameter::SymbolConstant(value.clone()),
            )])
        }
    }

    pub fn clone_parameter(&self) -> Parameter {
        Parameter::Variable(self.clone())
    }

    /// `Variable.resolveParameter`: `null` bindings keep the variable; otherwise
    /// apply the binding list.
    pub fn resolve_parameter(&self, bindings: Option<&[Binding]>, _gs: &GameState) -> Parameter {
        match bindings {
            None => self.clone_parameter(),
            Some(bindings) => self.apply_bindings_parameter(bindings),
        }
    }

    pub fn apply_bindings_parameter(&self, bindings: &[Binding]) -> Parameter {
        if self.ignore() {
            return self.clone_parameter();
        }
        // Exactly Java's loop: `tmp` starts as this variable, and bindings are
        // consulted in order, only while `tmp` is still a variable.
        let mut tmp = self.clone_parameter();
        for binding in bindings {
            if let Parameter::Variable(current) = &tmp {
                if binding.v == *current {
                    tmp = binding.p.clone();
                }
            }
        }
        tmp
    }
}

impl fmt::Display for Variable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.renaming == 0 {
            write!(f, "{}", self.name)
        } else {
            write!(f, "{}/{}", self.name, self.renaming)
        }
    }
}

/// A parameter to a term (`ai.ahtn.domain.Parameter` implementations).
///
/// Java has a `Parameter` interface implemented by `Variable`,
/// `IntegerConstant`, `SymbolConstant` and `Function`. Rust represents those
/// four implementations as variants so matching and cloning stay simple;
/// `Null` models Java's `null` returns.
#[derive(Clone, Debug, PartialEq)]
pub enum Parameter {
    Variable(Variable),
    IntegerConstant(i32),
    SymbolConstant(Symbol),
    Function(Box<Function>),
    /// Java `null` (e.g. the result of `PredefinedFunctions.evaluate` for an
    /// undefined function).
    Null,
}

impl Parameter {
    pub fn variable(name: impl Into<Symbol>) -> Self {
        Parameter::Variable(Variable::new(name))
    }

    pub fn integer(value: i32) -> Self {
        Parameter::IntegerConstant(value)
    }

    pub fn symbol(name: impl Into<Symbol>) -> Self {
        Parameter::SymbolConstant(name.into())
    }

    pub fn function(function: Function) -> Self {
        Parameter::Function(Box::new(function))
    }

    pub fn match_int(&self, value: i32) -> Option<Vec<Binding>> {
        match self {
            Parameter::Variable(v) => v.match_int(value),
            Parameter::IntegerConstant(v) if *v == value => Some(Vec::new()),
            Parameter::IntegerConstant(_) => None,
            Parameter::SymbolConstant(_) => None,
            Parameter::Function(_) => {
                // Java: `System.err.println("Function.match not implemented yet");`
                eprintln!("Function.match not implemented yet");
                None
            }
            Parameter::Null => None,
        }
    }

    pub fn match_symbol(&self, value: &Symbol) -> Option<Vec<Binding>> {
        match self {
            Parameter::Variable(v) => v.match_symbol(value),
            Parameter::IntegerConstant(_) => None,
            Parameter::SymbolConstant(v) if v == value => Some(Vec::new()),
            Parameter::SymbolConstant(_) => None,
            Parameter::Function(_) => {
                eprintln!("Function.match not implemented yet");
                None
            }
            Parameter::Null => None,
        }
    }

    /// `match_symbol` without constructing a `Symbol` for constant matches.
    pub fn match_symbol_str(&self, value: &str) -> Option<Vec<Binding>> {
        match self {
            Parameter::Variable(v) => v.match_symbol(&Symbol::from(value)),
            Parameter::IntegerConstant(_) => None,
            Parameter::SymbolConstant(v) if v.get() == value => Some(Vec::new()),
            Parameter::SymbolConstant(_) => None,
            Parameter::Function(_) => {
                eprintln!("Function.match not implemented yet");
                None
            }
            Parameter::Null => None,
        }
    }

    pub fn clone_parameter(&self) -> Parameter {
        match self {
            Parameter::Variable(v) => v.clone_parameter(),
            Parameter::IntegerConstant(v) => Parameter::IntegerConstant(*v),
            Parameter::SymbolConstant(v) => Parameter::SymbolConstant(v.clone()),
            Parameter::Function(f) => f.clone_parameter(),
            Parameter::Null => Parameter::Null,
        }
    }

    pub fn resolve_parameter(&self, bindings: Option<&[Binding]>, gs: &GameState) -> Parameter {
        match self {
            Parameter::Variable(v) => v.resolve_parameter(bindings, gs),
            Parameter::IntegerConstant(v) => Parameter::IntegerConstant(*v),
            Parameter::SymbolConstant(v) => Parameter::SymbolConstant(v.clone()),
            Parameter::Function(f) => f.resolve_parameter(bindings, gs),
            Parameter::Null => Parameter::Null,
        }
    }

    pub fn apply_bindings_parameter(&self, bindings: &[Binding]) -> Parameter {
        match self {
            Parameter::Variable(v) => v.apply_bindings_parameter(bindings),
            Parameter::IntegerConstant(v) => Parameter::IntegerConstant(*v),
            Parameter::SymbolConstant(v) => Parameter::SymbolConstant(v.clone()),
            Parameter::Function(f) => {
                let mut function = (**f).clone();
                function.apply_bindings(bindings);
                Parameter::Function(Box::new(function))
            }
            Parameter::Null => Parameter::Null,
        }
    }

    /// Java `Parameter.renameVariables`.
    pub fn rename_variables(&mut self, renaming: i32) {
        match self {
            Parameter::Variable(v) => v.set_renaming(renaming),
            Parameter::Function(f) => f.rename_variables(renaming),
            _ => {}
        }
    }

    /// Java `applyBindings` followed by `renameVariables`. Keeping both
    /// mutations in one traversal is observationally identical because the
    /// binding list and the renaming index are independent.
    pub fn apply_bindings_and_rename(&mut self, bindings: &[Binding], renaming: i32) {
        if !bindings.is_empty() {
            *self = self.apply_bindings_parameter(bindings);
        }
        self.rename_variables(renaming);
    }
}

impl fmt::Display for Parameter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Parameter::Variable(v) => write!(f, "{v}"),
            Parameter::IntegerConstant(v) => write!(f, "{v}"),
            Parameter::SymbolConstant(v) => write!(f, "{v}"),
            Parameter::Function(v) => write!(f, "{v}"),
            Parameter::Null => f.write_str("null"),
        }
    }
}

/// A function term usable as a parameter (`ai.ahtn.domain.Function`, which
/// extends `Term`). Kept as a separate type so `Function` is a real port rather
/// than an alias, matching Java's `instanceof Function` checks.
#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    pub functor: Symbol,
    pub parameters: Vec<Parameter>,
}

impl Function {
    pub fn new(functor: impl Into<Symbol>, parameters: Vec<Parameter>) -> Self {
        Function {
            functor: functor.into(),
            parameters,
        }
    }

    pub fn from_lisp_element(element: &LispElement) -> Result<Self> {
        let term = Term::from_lisp_element(element)?;
        Ok(Function {
            functor: term.functor,
            parameters: term.parameters,
        })
    }

    pub fn is_ground(&self) -> bool {
        self.parameters.iter().all(Parameter::is_ground)
    }

    pub fn rename_variables(&mut self, renaming: i32) {
        for parameter in &mut self.parameters {
            match parameter {
                Parameter::Variable(v) => v.set_renaming(renaming),
                Parameter::Function(f) => f.rename_variables(renaming),
                _ => {}
            }
        }
    }

    pub fn apply_bindings(&mut self, bindings: &[Binding]) {
        if bindings.is_empty() {
            return;
        }
        for parameter in &mut self.parameters {
            *parameter = parameter.apply_bindings_parameter(bindings);
        }
    }

    /// Fused `applyBindings` + `renameVariables`.
    pub fn apply_bindings_and_rename(&mut self, bindings: &[Binding], renaming: i32) {
        for parameter in &mut self.parameters {
            parameter.apply_bindings_and_rename(bindings, renaming);
        }
    }

    pub fn clone_parameter(&self) -> Parameter {
        Parameter::Function(Box::new(self.clone()))
    }

    /// Java `Function.resolveParameter`: if the function is ground after
    /// applying the bindings, evaluate it; otherwise return the function.
    pub fn resolve_parameter(&self, bindings: Option<&[Binding]>, gs: &GameState) -> Parameter {
        let function = match bindings {
            Some(bindings) if !bindings.is_empty() => {
                let mut resolved = Function {
                    functor: self.functor.clone(),
                    parameters: Vec::with_capacity(self.parameters.len()),
                };
                for parameter in &self.parameters {
                    resolved
                        .parameters
                        .push(parameter.resolve_parameter(Some(bindings), gs));
                }
                resolved
            }
            _ => self.clone(),
        };
        if function.is_ground() {
            PredefinedFunctions::evaluate(&function, gs)
        } else {
            Parameter::Function(Box::new(function))
        }
    }

    pub fn count_variable_appearances(&self, appearances: &mut HashMap<Symbol, usize>) {
        for parameter in &self.parameters {
            match parameter {
                Parameter::Variable(v) if !v.ignore() => {
                    *appearances.entry(v.name.clone()).or_insert(0) += 1;
                }
                Parameter::Function(f) => f.count_variable_appearances(appearances),
                _ => {}
            }
        }
    }

    pub fn replace_singletons_by_wildcards(&mut self, singletons: &[Symbol]) {
        for parameter in &mut self.parameters {
            match parameter {
                Parameter::Variable(v) if singletons.contains(&v.name) => {
                    *parameter = Parameter::Variable(Variable::new("?_"));
                }
                Parameter::Function(f) => f.replace_singletons_by_wildcards(singletons),
                _ => {}
            }
        }
    }
}

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}", self.functor)?;
        for parameter in &self.parameters {
            write!(f, " {parameter}")?;
        }
        write!(f, ")")
    }
}

impl Parameter {
    fn is_ground(&self) -> bool {
        match self {
            // Java treats a null parameter (or a null nested parameter) as
            // "not a variable and not a function", hence ground.
            Parameter::Variable(_) => false,
            Parameter::Function(f) => f.is_ground(),
            _ => true,
        }
    }
}

/// A variable/value pair (`ai.ahtn.domain.Binding`).
#[derive(Clone, Debug, PartialEq)]
pub struct Binding {
    pub v: Variable,
    pub p: Parameter,
}

impl Binding {
    pub fn new(v: Variable, p: Parameter) -> Self {
        Binding { v, p }
    }
}

impl fmt::Display for Binding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({} -> {})", self.v, self.p)
    }
}

/// A first-order term (`ai.ahtn.domain.Term`).
///
/// Java allows `parameters == null` for zero-arity terms and snapshots it in a
/// raw array. Rust always stores a `Vec`; `Display` and `is_ground` behave the
/// same for both representations. Java's `Term.equals` dereferences
/// `parameters.length`, so it would throw for two zero-arity terms; Rust simply
/// compares the empty vectors.
#[derive(Clone, Debug, PartialEq)]
pub struct Term {
    pub functor: Symbol,
    pub parameters: Vec<Parameter>,
}

impl Term {
    pub fn new(functor: impl Into<Symbol>) -> Self {
        Term {
            functor: functor.into(),
            parameters: Vec::new(),
        }
    }

    pub fn with_parameters(functor: impl Into<Symbol>, parameters: Vec<Parameter>) -> Self {
        Term {
            functor: functor.into(),
            parameters,
        }
    }

    pub fn from_string(text: &str) -> Result<Self> {
        let elements = super::lisp::LispParser::parse_string(text)?;
        let element = elements
            .first()
            .ok_or_else(|| Error::Invalid("empty term string".to_string()))?;
        Self::from_lisp_element(element)
    }

    /// Java `Term.fromLispElement`.
    pub fn from_lisp_element(element: &LispElement) -> Result<Self> {
        let LispElement::List(children) = element else {
            return Err(Error::Invalid("term is not a list".to_string()));
        };
        let Some(LispElement::Atom(functor)) = children.first() else {
            return Err(Error::Invalid("term has no functor".to_string()));
        };
        let functor = Symbol::from(functor.as_str());
        let mut parameters = Vec::with_capacity(children.len().saturating_sub(1));
        for child in children.iter().skip(1) {
            parameters.push(Self::parameter_from_lisp_element(child)?);
        }
        Ok(Term {
            functor,
            parameters,
        })
    }

    fn parameter_from_lisp_element(element: &LispElement) -> Result<Parameter> {
        match element {
            LispElement::List(_) => Ok(Parameter::Function(Box::new(Function::from_lisp_element(
                element,
            )?))),
            LispElement::Atom(text) => {
                if text.starts_with('?') {
                    Ok(Parameter::Variable(Variable::new(text.clone())))
                } else if let Ok(value) = text.parse::<i32>() {
                    Ok(Parameter::IntegerConstant(value))
                } else {
                    Ok(Parameter::SymbolConstant(Symbol::from(text.as_str())))
                }
            }
        }
    }

    pub fn get_functor(&self) -> &Symbol {
        &self.functor
    }

    pub fn rename_variables(&mut self, renaming: i32) {
        for parameter in &mut self.parameters {
            match parameter {
                Parameter::Variable(v) => v.set_renaming(renaming),
                Parameter::Function(f) => f.rename_variables(renaming),
                _ => {}
            }
        }
    }

    /// Java `Term.simpleUnificationDestructiveNoSharedVariables`.
    ///
    /// Modifies `self` in place and returns the bindings, or `None` if the
    /// terms do not unify. The Java implementation dereferences null parameters
    /// and would throw a `NullPointerException`; Rust treats a `Null` parameter
    /// as a constant that only unifies with another `Null`.
    pub fn simple_unification_destructive_no_shared_variables(
        &mut self,
        other: &Term,
        gs: &GameState,
    ) -> Option<Vec<Binding>> {
        if self.functor != other.functor {
            return None;
        }
        if self.parameters.len() != other.parameters.len() {
            return None;
        }
        let mut bindings: Vec<Binding> = Vec::new();
        let mut resolved = Vec::with_capacity(self.parameters.len());

        for (p1_raw, p2_raw) in self.parameters.iter().zip(other.parameters.iter()) {
            let p1 = p1_raw.resolve_parameter(Some(&bindings), gs);
            let p2 = p2_raw.resolve_parameter(Some(&bindings), gs);

            resolved.push(p1.clone());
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
        }
        self.parameters = resolved;
        Some(bindings)
    }

    /// Java `Term.resolve`. If the binding list is empty, Java returns `this`
    /// without resolving/evaluating any nested functions; that quirk is
    /// preserved.
    pub fn resolve(&self, bindings: Option<&[Binding]>, gs: &GameState) -> Term {
        match bindings {
            None => self.clone(),
            Some(bindings) => {
                if bindings.is_empty() {
                    self.clone()
                } else {
                    Term {
                        functor: self.functor.clone(),
                        parameters: self
                            .parameters
                            .iter()
                            .map(|parameter| parameter.resolve_parameter(Some(bindings), gs))
                            .collect(),
                    }
                }
            }
        }
    }

    pub fn apply_bindings(&mut self, bindings: &[Binding]) {
        if bindings.is_empty() {
            return;
        }
        for parameter in &mut self.parameters {
            *parameter = parameter.apply_bindings_parameter(bindings);
        }
    }

    /// Fused `applyBindings` + `renameVariables`.
    pub fn apply_bindings_and_rename(&mut self, bindings: &[Binding], renaming: i32) {
        for parameter in &mut self.parameters {
            parameter.apply_bindings_and_rename(bindings, renaming);
        }
    }

    pub fn is_ground(&self) -> bool {
        self.parameters.iter().all(Parameter::is_ground)
    }

    pub fn count_variable_appearances(&self, appearances: &mut HashMap<Symbol, usize>) {
        for parameter in &self.parameters {
            match parameter {
                Parameter::Variable(v) if !v.ignore() => {
                    *appearances.entry(v.name.clone()).or_insert(0) += 1;
                }
                Parameter::Function(f) => f.count_variable_appearances(appearances),
                _ => {}
            }
        }
    }

    pub fn replace_singletons_by_wildcards(&mut self, singletons: &[Symbol]) {
        for parameter in &mut self.parameters {
            match parameter {
                Parameter::Variable(v) if singletons.contains(&v.name) => {
                    *parameter = Parameter::Variable(Variable::new("?_"));
                }
                Parameter::Function(f) => f.replace_singletons_by_wildcards(singletons),
                _ => {}
            }
        }
    }
}

impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}", self.functor)?;
        for parameter in &self.parameters {
            write!(f, " {parameter}")?;
        }
        write!(f, ")")
    }
}
