//! `ai.ahtn.domain.Symbol`.
//!
//! Java interns symbols in a static `HashMap<String,StringBuffer>` so that two
//! symbols built from the same text are `==`. Rust stores the text in a
//! reference-counted string and interns constructed symbols in a thread-local
//! table, which keeps equality and hashing by text while making `Symbol`
//! clones (and therefore term/binding clones) cheap, exactly like Java's
//! reference copies. `Symbol.set` in Java mutates only the `StringBuffer` held
//! by that `Symbol` instance (not the intern table); it is ported for API
//! parity even though the domain code never calls it.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

thread_local! {
    /// Process-wide symbol intern table (per thread, since `Symbol` is `Rc`
    /// based and AHTN is single-threaded like the Java original).
    static SYMBOLS: RefCell<HashMap<Box<str>, Symbol>> = RefCell::new(HashMap::new());
}

#[derive(Clone, Debug, PartialOrd, Ord)]
pub struct Symbol(Rc<str>);

impl Symbol {
    /// Looks the text up in the intern table (reusing the existing allocation
    /// when possible) and returns a reference-counted handle.
    pub fn intern(name: &str) -> Self {
        SYMBOLS.with(|symbols| {
            let mut symbols = symbols.borrow_mut();
            if let Some(symbol) = symbols.get(name) {
                return symbol.clone();
            }
            let symbol = Symbol(Rc::from(name));
            symbols.insert(Box::from(name), symbol.clone());
            symbol
        })
    }

    pub fn new(name: impl Into<String>) -> Self {
        let name = name.into();
        Self::intern(&name)
    }

    pub fn get(&self) -> &str {
        self.0.as_ref()
    }

    pub fn as_str(&self) -> &str {
        self.0.as_ref()
    }

    pub fn set(&mut self, name: impl Into<String>) {
        // Java's `Symbol.set` only replaces this instance's buffer, it does not
        // update the intern table.
        self.0 = Rc::from(name.into());
    }
}

impl PartialEq for Symbol {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0) || self.0 == other.0
    }
}

impl Eq for Symbol {}

impl Hash for Symbol {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl fmt::Display for Symbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for Symbol {
    fn as_ref(&self) -> &str {
        self.0.as_ref()
    }
}

impl From<&str> for Symbol {
    fn from(value: &str) -> Self {
        Symbol::intern(value)
    }
}

impl From<String> for Symbol {
    fn from(value: String) -> Self {
        Symbol::intern(&value)
    }
}

impl PartialEq<str> for Symbol {
    fn eq(&self, other: &str) -> bool {
        &*self.0 == other
    }
}

impl PartialEq<&str> for Symbol {
    fn eq(&self, other: &&str) -> bool {
        &*self.0 == *other
    }
}
