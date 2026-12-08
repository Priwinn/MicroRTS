//! Lisp tokenizer and parser (`ai.ahtn.domain.LispParser`).
//!
//! This is a direct port of `LispTokenizer`, `LispElement` and `LispParser`.
//! The Java tokenizer's quirks are preserved: comments start with `;`, block
//! comments start with `#|` and end with `|#`, and an unclosed `#|` simply
//! consumes the rest of the input. `LispParser` also silently drops incomplete
//! lists at end of input (it does not report unbalanced parentheses), exactly
//! like Java.

use crate::error::{Error, Result};

/// One Lisp element. Atoms have no children; lists have children and an empty
/// element string (mirroring `LispElement`'s two constructors).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LispElement {
    Atom(String),
    List(Vec<LispElement>),
}

impl LispElement {
    /// Java `new LispElement(String)`.
    pub fn atom(element: impl Into<String>) -> Self {
        LispElement::Atom(element.into())
    }

    /// Java `new LispElement()`.
    pub fn list(children: Vec<LispElement>) -> Self {
        LispElement::List(children)
    }

    pub fn is_atom(&self) -> bool {
        matches!(self, LispElement::Atom(_))
    }

    pub fn element(&self) -> Option<&str> {
        match self {
            LispElement::Atom(s) => Some(s),
            LispElement::List(_) => None,
        }
    }

    pub fn children(&self) -> Option<&[LispElement]> {
        match self {
            LispElement::Atom(_) => None,
            LispElement::List(children) => Some(children),
        }
    }

    pub fn children_mut(&mut self) -> Option<&mut Vec<LispElement>> {
        match self {
            LispElement::Atom(_) => None,
            LispElement::List(children) => Some(children),
        }
    }

    /// Java `LispElement.toString(int tabs)`.
    pub fn to_indented_string(&self, tabs: usize) -> String {
        let tabstr = "  ".repeat(tabs);
        match self {
            LispElement::Atom(element) => format!("{tabstr}{element}"),
            LispElement::List(children) => {
                let mut out = String::new();
                out.push_str(&tabstr);
                out.push_str("(\n");
                for child in children {
                    out.push_str(&child.to_indented_string(tabs + 1));
                    out.push('\n');
                }
                out.push_str(&tabstr);
                out.push(')');
                out
            }
        }
    }
}

impl std::fmt::Display for LispElement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_indented_string(0))
    }
}

/// Port of `LispTokenizer`.
///
/// Java's tokenizer reads characters from a `BufferedReader`, pushes back at
/// most one character, and only continues while `BufferedReader.ready()` is
/// true. We use an owned character buffer. The pushback character is included
/// in readiness so a trailing `)` is not lost at end of input (Java's
/// `BufferedReader.ready()` normally still reports buffered data).
pub struct LispTokenizer {
    characters: Vec<char>,
    position: usize,
    pushed_back: Option<char>,
}

impl LispTokenizer {
    pub fn new(text: &str) -> Self {
        LispTokenizer {
            characters: text.chars().collect(),
            position: 0,
            pushed_back: None,
        }
    }

    fn ready(&self) -> bool {
        self.pushed_back.is_some() || self.position < self.characters.len()
    }

    fn next_character(&mut self) -> Option<char> {
        if let Some(c) = self.pushed_back.take() {
            return Some(c);
        }
        let c = self.characters.get(self.position).copied();
        if c.is_some() {
            self.position += 1;
        }
        c
    }

    fn skip_line(&mut self) {
        while let Some(c) = self.next_character() {
            if c == '\n' {
                break;
            }
        }
    }

    /// Java `LispTokenizer.nextToken()`.
    ///
    /// Returns `None` at end of input.
    ///
    /// Java bug reproduced by inspection: the method ends with
    /// `return currentToken.toString();`. If the file ends with whitespace (or
    /// a comment), `currentToken` is null and Java throws a
    /// `NullPointerException`. The shipped `data/ahtn/*.lisp` files end with
    /// CRLF, so a literal Java run fails to load them (verified with JDK 21).
    /// Rust must return `None` instead; reproducing the NPE would make every
    /// shipped domain unloadable.
    pub fn next_token(&mut self) -> Option<String> {
        if !self.ready() {
            return None;
        }

        let mut current_token: Option<String> = None;
        while let Some(c) = self.next_character() {
            match c {
                ';' => {
                    self.skip_line();
                    if let Some(token) = current_token.take() {
                        return Some(token);
                    }
                }
                ' ' | '\n' | '\r' | '\t' => {
                    if let Some(token) = current_token.take() {
                        return Some(token);
                    }
                }
                '(' | ')' => {
                    if let Some(token) = current_token {
                        self.pushed_back = Some(c);
                        return Some(token);
                    }
                    return Some(c.to_string());
                }
                _ => {
                    let token = current_token.get_or_insert_with(String::new);
                    token.push(c);
                    if token.len() >= 2 && token.ends_with("#|") {
                        token.truncate(token.len() - 2);
                        // This is the exact Java loop: stop at a '#' that
                        // immediately follows a '|' (i.e. the "|#" terminator).
                        let mut previous: Option<char> = None;
                        while self.ready() {
                            let Some(comment_char) = self.next_character() else {
                                break;
                            };
                            if comment_char == '#' && previous == Some('|') {
                                break;
                            }
                            previous = Some(comment_char);
                        }
                        if token.is_empty() {
                            current_token = None;
                        } else {
                            return current_token;
                        }
                    }
                }
            }
        }

        current_token
    }
}

/// Port of `LispParser`.
pub struct LispParser;

impl LispParser {
    pub fn parse_string(text: &str) -> Result<Vec<LispElement>> {
        let mut tokenizer = LispTokenizer::new(text);
        Self::parse(&mut tokenizer)
    }

    pub fn parse_lisp_file(file_name: &std::path::Path) -> Result<Vec<LispElement>> {
        let text = std::fs::read_to_string(file_name)
            .map_err(|e| Error::Invalid(format!("cannot read {}: {e}", file_name.display())))?;
        Self::parse_string(&text)
    }

    pub fn parse(tokenizer: &mut LispTokenizer) -> Result<Vec<LispElement>> {
        let mut roots = Vec::new();
        let mut stack: Vec<Vec<LispElement>> = Vec::new();

        while let Some(token) = tokenizer.next_token() {
            if token == "(" {
                stack.push(Vec::new());
            } else if token == ")" {
                let element = stack.pop().ok_or_else(|| {
                    Error::Invalid("unbalanced ')' in lisp token stream".to_string())
                })?;
                if let Some(parent) = stack.last_mut() {
                    parent.push(LispElement::List(element));
                } else {
                    roots.push(LispElement::List(element));
                }
            } else if let Some(parent) = stack.last_mut() {
                parent.push(LispElement::Atom(token));
            } else {
                roots.push(LispElement::Atom(token));
            }
        }

        // Java's LispParser drops any still-open lists without complaint.
        Ok(roots)
    }
}
