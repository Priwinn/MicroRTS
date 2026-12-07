//! JSON helpers. Java uses `com.eclipsesource.json` (minimal-json) with a few
//! formatting quirks; parsing is delegated to serde_json and writing is manual so
//! the wire format can match the Java implementation.

use crate::error::{Error, Result};
use serde_json::Value;

pub fn parse(input: &str) -> Result<Value> {
    Ok(serde_json::from_str(input)?)
}

pub fn get_object<'a>(v: &'a Value, key: &str) -> Result<&'a serde_json::Map<String, Value>> {
    v.get(key)
        .and_then(Value::as_object)
        .ok_or_else(|| Error::Json(format!("missing object field '{key}'")))
}

pub fn get_array<'a>(v: &'a Value, key: &str) -> Result<&'a Vec<Value>> {
    v.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| Error::Json(format!("missing array field '{key}'")))
}

pub fn get_str<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Json(format!("missing string field '{key}'")))
}

pub fn get_str_opt<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

pub fn get_i32(v: &Value, key: &str, default: i32) -> Result<i32> {
    match v.get(key) {
        None => Ok(default),
        Some(x) => x
            .as_i64()
            .map(|n| n as i32)
            .ok_or_else(|| Error::Json(format!("field '{key}' is not an integer"))),
    }
}

pub fn get_i64(v: &Value, key: &str, default: i64) -> Result<i64> {
    match v.get(key) {
        None => Ok(default),
        Some(x) => x
            .as_i64()
            .ok_or_else(|| Error::Json(format!("field '{key}' is not an integer"))),
    }
}

pub fn get_bool(v: &Value, key: &str, default: bool) -> Result<bool> {
    match v.get(key) {
        None => Ok(default),
        Some(x) => x
            .as_bool()
            .ok_or_else(|| Error::Json(format!("field '{key}' is not a boolean"))),
    }
}

/// Escapes a string the way `JsonWriter` would for the simple identifiers used
/// by microRTS. Newlines and control characters are also handled.
pub fn escape(s: &str, out: &mut String) {
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
}

pub fn string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    escape(s, &mut out);
    out.push('"');
    out
}
