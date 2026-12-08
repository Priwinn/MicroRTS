//! `ai.ahtn.domain.Symbol`.
//!
//! Java interns symbols in a static `HashMap<String,StringBuffer>` so that two
//! symbols built from the same text are `==`. Rust stores the text in an owned
//! `String`; equality and hashing are by text, which is observationally
//! equivalent for the AHTN subsystem. `Symbol.set` in Java mutates only the
//! `StringBuffer` held by that `Symbol` instance (not the intern table); it is
//! ported for API parity even though the domain code never calls it.

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Symbol(String);

impl Symbol {
    pub fn new(name: impl Into<String>) -> Self {
        Symbol(name.into())
    }

    pub fn get(&self) -> &str {
        &self.0
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn set(&mut self, name: impl Into<String>) {
        self.0 = name.into();
    }
}

impl fmt::Display for Symbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for Symbol {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for Symbol {
    fn from(value: &str) -> Self {
        Symbol::new(value)
    }
}

impl From<String> for Symbol {
    fn from(value: String) -> Self {
        Symbol(value)
    }
}

impl PartialEq<str> for Symbol {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for Symbol {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}
