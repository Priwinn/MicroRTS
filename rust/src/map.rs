//! Minimal reader for the `maps/*.xml` files shipped with microRTS.
//!
//! No external crates are used: the crate must build offline. Only the subset of
//! XML produced by the Java engine (and by the shipped maps) is supported.

use std::fs;
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlayerData {
    pub id: i32,
    pub resources: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitData {
    pub unit_type: String,
    pub id: i64,
    pub player: i32,
    pub x: i32,
    pub y: i32,
    pub resources: i32,
    pub hitpoints: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapData {
    pub width: i32,
    pub height: i32,
    pub terrain: Vec<u8>,
    pub players: Vec<PlayerData>,
    pub units: Vec<UnitData>,
}

impl MapData {
    pub fn load(path: &Path) -> Result<Self, String> {
        let xml = fs::read_to_string(path)
            .map_err(|e| format!("could not read map {}: {e}", path.display()))?;
        Self::parse(&xml)
    }

    pub fn parse(xml: &str) -> Result<Self, String> {
        let tokens = tokenize(xml)?;
        let mut map: Option<MapData> = None;
        let mut section = Section::None;

        for token in tokens {
            match token {
                Token::Start { name, attrs } => {
                    if is_named(&name, "PhysicalGameState") {
                        let width = required_int(&attrs, "width")?;
                        let height = required_int(&attrs, "height")?;
                        map = Some(MapData {
                            width,
                            height,
                            terrain: Vec::new(),
                            players: Vec::new(),
                            units: Vec::new(),
                        });
                    } else if name == "terrain" {
                        section = Section::Terrain;
                    } else if name == "players" {
                        section = Section::Players;
                    } else if name == "units" {
                        section = Section::Units;
                    } else if is_named(&name, "Player") && section == Section::Players {
                        map.as_mut().ok_or("player outside map")?.players.push(PlayerData {
                            id: required_int(&attrs, "ID")?,
                            resources: required_int(&attrs, "resources")?,
                        });
                    } else if is_named(&name, "Unit") && section == Section::Units {
                        map.as_mut().ok_or("unit outside map")?.units.push(UnitData {
                            unit_type: required_attr(&attrs, "type")?,
                            id: required_i64(&attrs, "ID")?,
                            player: required_int(&attrs, "player")?,
                            x: required_int(&attrs, "x")?,
                            y: required_int(&attrs, "y")?,
                            resources: required_int(&attrs, "resources")?,
                            hitpoints: required_int(&attrs, "hitpoints")?,
                        });
                    }
                }
                Token::End { name } => {
                    if name == "terrain" || name == "players" || name == "units" {
                        section = Section::None;
                    }
                }
                Token::Text(text) => {
                    if section == Section::Terrain {
                        let terrain_text: String = text.chars().filter(|c| !c.is_whitespace()).collect();
                        if !terrain_text.is_empty() {
                            map.as_mut().ok_or("terrain outside map")?.terrain =
                                decode_terrain(&terrain_text, (map.as_ref().unwrap().width * map.as_ref().unwrap().height) as usize)?;
                        }
                    }
                }
            }
        }

        let map = map.ok_or("no PhysicalGameState element found")?;
        if map.terrain.is_empty() {
            return Err("map has no terrain".to_string());
        }
        Ok(map)
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Section {
    None,
    Terrain,
    Players,
    Units,
}

#[derive(Debug)]
enum Token {
    Start {
        name: String,
        attrs: Vec<(String, String)>,
    },
    End {
        name: String,
    },
    Text(String),
}

fn is_named(name: &str, simple: &str) -> bool {
    name == simple || name.ends_with(&format!(".{simple}"))
}

fn required_attr(attrs: &[(String, String)], key: &str) -> Result<String, String> {
    attrs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.clone())
        .ok_or_else(|| format!("missing attribute {key}"))
}

fn required_int(attrs: &[(String, String)], key: &str) -> Result<i32, String> {
    required_attr(attrs, key)?.parse::<i32>().map_err(|e| format!("bad {key}: {e}"))
}

fn required_i64(attrs: &[(String, String)], key: &str) -> Result<i64, String> {
    required_attr(attrs, key)?.parse::<i64>().map_err(|e| format!("bad {key}: {e}"))
}

/// Mirrors `PhysicalGameState.getTerrainFromUnknownString` / `uncompressTerrain`.
fn decode_terrain(text: &str, size: usize) -> Result<Vec<u8>, String> {
    if text.contains('A') || text.contains('B') {
        let mut terrain: Vec<u8> = Vec::with_capacity(size);
        let mut counter = String::new();
        for ch in text.chars() {
            if ch == 'A' || ch == 'B' {
                if !counter.is_empty() {
                    let repetitions: usize = counter
                        .parse()
                        .map_err(|_| format!("bad terrain run length '{counter}'"))?;
                    let last = *terrain.last().ok_or("terrain run without preceding tile")?;
                    for _ in 1..repetitions {
                        terrain.push(last);
                    }
                    counter.clear();
                }
                terrain.push(if ch == 'A' { 0 } else { 1 });
            } else if ch.is_ascii_digit() {
                counter.push(ch);
            } else {
                return Err(format!("unexpected terrain character '{ch}'"));
            }
        }
        if !counter.is_empty() {
            let repetitions: usize = counter
                .parse()
                .map_err(|_| format!("bad terrain run length '{counter}'"))?;
            let last = *terrain.last().ok_or("terrain run without preceding tile")?;
            for _ in 1..repetitions {
                terrain.push(last);
            }
        }
        return Ok(terrain);
    }

    let mut terrain = Vec::with_capacity(size);
    for ch in text.chars().take(size) {
        if !ch.is_ascii_digit() {
            return Err(format!("unexpected terrain character '{ch}'"));
        }
        terrain.push(ch as u8 - b'0');
    }
    if terrain.len() != size {
        return Err(format!(
            "terrain has {} tiles, expected {size}",
            terrain.len()
        ));
    }
    Ok(terrain)
}

fn tokenize(xml: &str) -> Result<Vec<Token>, String> {
    // Strip comments (maps from the Java tools never nest them).
    let mut clean = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(start) = rest.find("<!--") {
        clean.push_str(&rest[..start]);
        let after = &rest[start + 4..];
        let end = after.find("-->").ok_or("unterminated XML comment")?;
        rest = &after[end + 3..];
    }
    clean.push_str(rest);

    let mut tokens = Vec::new();
    let mut pos = 0usize;
    while pos < clean.len() {
        let Some(open) = clean[pos..].find('<') else {
            push_text(&mut tokens, &clean[pos..]);
            break;
        };
        let open = pos + open;
        if open > pos {
            push_text(&mut tokens, &clean[pos..open]);
        }
        let close = clean[open..]
            .find('>')
            .ok_or("unterminated XML tag")?
            + open;
        let raw = clean[open + 1..close].trim();
        if let Some(name) = raw.strip_prefix('/') {
            tokens.push(Token::End {
                name: name.trim().to_string(),
            });
        } else if let Some(name) = raw.strip_prefix('?') {
            let _ = name; // XML declaration
        } else if raw.starts_with('!') {
            // DOCTYPE and friends are ignored.
        } else {
            let self_closing = raw.ends_with('/');
            let body = raw.trim_end_matches('/').trim_end();
            let (name, attrs) = split_tag(body)?;
            tokens.push(Token::Start { name, attrs });
            if self_closing {
                tokens.push(Token::End { name: body.split_whitespace().next().unwrap_or("").to_string() });
            }
        }
        pos = close + 1;
    }
    Ok(tokens)
}

fn push_text(tokens: &mut Vec<Token>, text: &str) {
    if !text.trim().is_empty() {
        tokens.push(Token::Text(text.to_string()));
    }
}

fn split_tag(raw: &str) -> Result<(String, Vec<(String, String)>), String> {
    let mut chars = raw.char_indices().peekable();
    let name_end = raw
        .find(|c: char| c.is_whitespace())
        .unwrap_or(raw.len());
    let name = raw[..name_end].to_string();
    let mut attrs = Vec::new();

    // Move past the element name before reading attributes.
    while chars.peek().map(|&(i, _)| i < name_end).unwrap_or(false) {
        chars.next();
    }

    while chars.peek().is_some() {
        // Skip whitespace.
        while let Some(&(_, c)) = chars.peek() {
            if c.is_whitespace() {
                chars.next();
            } else {
                break;
            }
        }
        let Some(&(start, _)) = chars.peek() else { break };
        let key_end = raw[start..]
            .find(|c: char| c.is_whitespace() || c == '=')
            .map(|i| start + i)
            .unwrap_or(raw.len());
        let key = &raw[start..key_end];
        // Advance the iterator to the end of the key.
        while chars.peek().map(|&(i, _)| i < key_end).unwrap_or(false) {
            chars.next();
        }
        // Skip whitespace and '='.
        while let Some(&(_, c)) = chars.peek() {
            if c.is_whitespace() || c == '=' {
                chars.next();
            } else {
                break;
            }
        }
        let Some(&(value_start, quote)) = chars.peek() else {
            return Err(format!("attribute {key} without value"));
        };
        if quote != '"' && quote != '\'' {
            return Err(format!("unquoted value for attribute {key}"));
        }
        chars.next();
        let value_begin = value_start + 1;
        let value_end = raw[value_begin..]
            .find(quote)
            .map(|i| value_begin + i)
            .ok_or("unterminated attribute value")?;
        while chars.peek().map(|&(i, _)| i <= value_end).unwrap_or(false) {
            chars.next();
        }
        attrs.push((key.to_string(), raw[value_begin..value_end].to_string()));
    }

    Ok((name, attrs))
}
