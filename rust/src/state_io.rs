//! Canonical state fingerprint and reader for the Java-generated golden files.
//!
//! The byte-for-byte fingerprint definition is duplicated in
//! `tools/equivalence/EquivalenceGolden.java`; both sides hash decimal ASCII
//! representations with FNV-1a/64.

use crate::actions::UnitAction;
use crate::engine::GameState;
use crate::types::{Fnv64, UnitTypeTable};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// `FNV-1a/64` over the canonical representation of a complete `GameState`.
pub fn fingerprint(gs: &GameState) -> String {
    let mut hash = Fnv64::new();
    hash.str("time=");
    hash.i32(gs.time);
    hash.str("|players=");
    for (i, player) in gs.pgs.players.iter().enumerate() {
        if i > 0 {
            hash.str(",");
        }
        hash.i32(player.resources);
    }
    hash.str("|units=");
    hash.usize(gs.pgs.order.len());
    hash.str("|");
    for &slot in &gs.pgs.order {
        let u = &gs.pgs.units[slot];
        hash.i64(u.id);
        hash.str(",");
        hash.i32(u.player);
        hash.str(",");
        hash.usize(u.type_id);
        hash.str(",");
        hash.i32(u.x);
        hash.str(",");
        hash.i32(u.y);
        hash.str(",");
        hash.i32(u.hitpoints);
        hash.str(",");
        hash.i32(u.resources);
        hash.str(";");
    }
    hash.str("|actions=");
    hash.usize(gs.assignment_order.len());
    hash.str("|");
    for &slot in &gs.assignment_order {
        let a = gs.assignments[slot].as_ref().unwrap();
        hash.i64(gs.pgs.units[slot].id);
        hash.str(",");
        hash.i32(a.time);
        hash.str(",");
        hash.i32(a.action.type_);
        hash.str(",");
        hash.i32(a.action.parameter);
        hash.str(",");
        hash.i32(a.action.x);
        hash.str(",");
        hash.i32(a.action.y);
        hash.str(",");
        if let Some(id) = a.action.unit_type {
            hash.usize(id);
        } else {
            hash.i32(-1);
        }
        hash.str(";");
    }
    hash.hex()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GoldenAction {
    pub player: i32,
    pub unit_id: i64,
    pub type_: i32,
    pub parameter: i32,
    pub x: i32,
    pub y: i32,
    pub unit_type: Option<String>,
}

impl GoldenAction {
    /// Parse an `action <player> ...` record (six action fields after `player`).
    pub fn from_tokens(tokens: &[&str], offset: usize) -> Result<Self, String> {
        if tokens.is_empty() {
            return Err("empty golden action".to_string());
        }
        let player = tokens[offset].parse().map_err(|_| "bad player")?;
        Self::from_fields(tokens, offset + 1, player)
    }

    /// Parse the six fields `unitID type parameter x y unitType`.
    pub fn from_fields(tokens: &[&str], offset: usize, player: i32) -> Result<Self, String> {
        if tokens.len() < offset + 6 {
            return Err(format!("short golden action at token {offset}"));
        }
        let unit_type = tokens[offset + 5];
        Ok(Self {
            player,
            unit_id: tokens[offset].parse().map_err(|_| "bad unit ID")?,
            type_: tokens[offset + 1].parse().map_err(|_| "bad action type")?,
            parameter: tokens[offset + 2].parse().map_err(|_| "bad parameter")?,
            x: tokens[offset + 3].parse().map_err(|_| "bad x")?,
            y: tokens[offset + 4].parse().map_err(|_| "bad y")?,
            unit_type: if unit_type == "-" {
                None
            } else {
                Some(unit_type.to_string())
            },
        })
    }

    pub fn unit_action(&self, utt: &UnitTypeTable) -> UnitAction {
        let unit_type = self.unit_type.as_ref().and_then(|name| utt.type_by_name(name));
        let (produce_time, cost) = unit_type
            .map(|id| (utt.unit_types[id].produce_time, utt.unit_types[id].cost))
            .unwrap_or((0, 0));
        UnitAction {
            type_: self.type_,
            parameter: self.parameter,
            x: self.x,
            y: self.y,
            unit_type,
            produce_time,
            cost,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GoldenFrame {
    pub time: i32,
    pub winner: i32,
    pub hash: String,
    pub actions: Vec<GoldenAction>,
}

#[derive(Clone, Debug)]
pub struct GoldenCandidate {
    pub frame: i32,
    pub player: i32,
    /// Candidate index corresponds to `PlayerActionGenerator.getNextAction`
    /// enumeration order.
    pub actions: Vec<Vec<GoldenAction>>,
}

#[derive(Clone, Debug)]
pub struct GoldenPO {
    pub frame: i32,
    pub player: i32,
    pub feature: usize,
    pub width: usize,
    pub height: usize,
    pub values: Vec<i32>,
}

#[derive(Clone, Debug)]
pub struct GoldenScenario {
    pub name: String,
    pub map: String,
    pub utt_version: i32,
    pub policy: i32,
    pub damage_seed: i64,
    pub conflict_seed: i64,
    pub choice_seed: i64,
    pub frames: Vec<GoldenFrame>,
    pub candidates: Vec<GoldenCandidate>,
    pub partial_observations: Vec<GoldenPO>,
}

#[derive(Clone, Debug, Default)]
pub struct GoldenFile {
    pub scenarios: Vec<GoldenScenario>,
}

impl GoldenFile {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("could not read golden file {}: {e}", path.display()))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let mut golden = Self::default();
        let mut current: Option<GoldenScenario> = None;
        let mut pending_candidate: Option<GoldenCandidate> = None;

        for (line_number, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let tokens: Vec<&str> = line.split_whitespace().collect();
            match tokens[0] {
                "scenario" => {
                    if tokens.len() < 9 {
                        return Err(format!("line {}: short scenario", line_number + 1));
                    }
                    flush_candidate(&mut pending_candidate, &mut current);
                    if let Some(scenario) = current.take() {
                        golden.scenarios.push(scenario);
                    }
                    current = Some(GoldenScenario {
                        name: tokens[1].to_string(),
                        map: tokens[2].to_string(),
                        utt_version: parse_i32(tokens[3])?,
                        policy: parse_i32(tokens[4])?,
                        damage_seed: parse_i64(tokens[5])?,
                        conflict_seed: parse_i64(tokens[6])?,
                        choice_seed: parse_i64(tokens[7])?,
                        frames: Vec::new(),
                        candidates: Vec::new(),
                        partial_observations: Vec::new(),
                    });
                }
                "frame" => {
                    if tokens.len() < 5 {
                        return Err(format!("line {}: short frame", line_number + 1));
                    }
                    let scenario = current.as_mut().ok_or("frame outside scenario")?;
                    scenario.frames.push(GoldenFrame {
                        time: parse_i32(tokens[1])?,
                        winner: parse_i32(tokens[2])?,
                        hash: tokens[3].to_string(),
                        actions: Vec::new(),
                    });
                }
                "action" => {
                    let scenario = current.as_mut().ok_or("action outside scenario")?;
                    let frame = scenario.frames.last_mut().ok_or("action outside frame")?;
                    frame.actions.push(GoldenAction::from_tokens(&tokens, 1)?);
                }
                "candidates" => {
                    if tokens.len() < 4 {
                        return Err(format!("line {}: short candidates", line_number + 1));
                    }
                    flush_candidate(&mut pending_candidate, &mut current);
                    let scenario = current.as_mut().ok_or("candidates outside scenario")?;
                    scenario.candidates.push(GoldenCandidate {
                        frame: parse_i32(tokens[1])?,
                        player: parse_i32(tokens[2])?,
                        actions: Vec::new(),
                    });
                    pending_candidate = Some(GoldenCandidate {
                        frame: parse_i32(tokens[1])?,
                        player: parse_i32(tokens[2])?,
                        actions: Vec::new(),
                    });
                }
                "candidate" => {
                    if tokens.len() < 3 {
                        return Err(format!("line {}: short candidate", line_number + 1));
                    }
                    let pending = pending_candidate.as_mut().ok_or("candidate outside dump")?;
                    let pair_count = parse_usize(tokens[2])?;
                    if tokens.len() < 3 + pair_count * 6 {
                        return Err(format!("line {}: short candidate action list", line_number + 1));
                    }
                    let mut actions = Vec::with_capacity(pair_count);
                    for i in 0..pair_count {
                        actions.push(GoldenAction::from_fields(&tokens, 3 + i * 6, -1)?);
                    }
                    pending.actions.push(actions);
                }
                "po" => {
                    if tokens.len() < 7 {
                        return Err(format!("line {}: short po record", line_number + 1));
                    }
                    let scenario = current.as_mut().ok_or("po outside scenario")?;
                    let values = tokens[6]
                        .split(',')
                        .filter(|v| !v.is_empty())
                        .map(parse_i32)
                        .collect::<Result<Vec<i32>, String>>()?;
                    scenario.partial_observations.push(GoldenPO {
                        frame: parse_i32(tokens[1])?,
                        player: parse_i32(tokens[2])?,
                        feature: parse_usize(tokens[3])?,
                        width: parse_usize(tokens[4])?,
                        height: parse_usize(tokens[5])?,
                        values,
                    });
                }
                other => return Err(format!("line {}: unknown record '{other}'", line_number + 1)),
            }
        }
        flush_candidate(&mut pending_candidate, &mut current);
        if let Some(scenario) = current {
            golden.scenarios.push(scenario);
        }
        Ok(golden)
    }

    pub fn scenario(&self, name: &str) -> &GoldenScenario {
        self.scenarios
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("no golden scenario named {name}"))
    }
}

fn flush_candidate(pending: &mut Option<GoldenCandidate>, current: &mut Option<GoldenScenario>) {
    if let Some(candidate) = pending.take() {
        if let Some(scenario) = current.as_mut() {
            if let Some(existing) = scenario
                .candidates
                .iter_mut()
                .find(|c| c.frame == candidate.frame && c.player == candidate.player)
            {
                existing.actions = candidate.actions;
            }
        }
    }
}

fn parse_i32(token: &str) -> Result<i32, String> {
    token.parse::<i32>().map_err(|_| format!("bad integer '{token}'"))
}

fn parse_i64(token: &str) -> Result<i64, String> {
    token.parse::<i64>().map_err(|_| format!("bad long '{token}'"))
}

fn parse_usize(token: &str) -> Result<usize, String> {
    token.parse::<usize>().map_err(|_| format!("bad count '{token}'"))
}

/// Look up frames with a scenario-independent index (used by parameterized tests).
pub fn scenarios_by_name(golden: &GoldenFile) -> HashMap<String, &GoldenScenario> {
    golden.scenarios.iter().map(|s| (s.name.clone(), s)).collect()
}
