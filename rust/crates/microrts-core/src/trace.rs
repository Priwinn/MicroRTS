//! Trace (replay) data structures and XML/JSON codecs.
//!
//! Mirrors `rts.Trace` and `rts.TraceEntry`. A trace stores one snapshot plus
//! the actions issued at each recorded cycle. The XML format used by the Java
//! implementation wraps the whole trace in a zip archive; the zip layer lives
//! in the `microrts-io` crate.

use crate::action::UnitAction;
use crate::error::{Error, Result};
use crate::game_state::GameState;
use crate::map::PhysicalGameState;
use crate::unit_type::UnitTypeTable;
use crate::xml::{parse_xml, XmlNode, XmlOut};
use serde_json::{json, Value};

/// One `(unit, action)` pair recorded in a trace entry.
///
/// The Java class stores a `Unit` reference. We store the ID and a snapshot of
/// the unit so the action can be replayed even when the live state cloned its
/// units. The snapshot is resolved against the live state in `issue_safe`.
#[derive(Clone, Debug)]
pub struct TraceAction {
    pub unit_id: i64,
    pub action: UnitAction,
}

impl TraceAction {
    pub fn new(unit_id: i64, action: UnitAction) -> Self {
        Self { unit_id, action }
    }
}

/// One recorded cycle: a full physical state plus the actions issued there.
#[derive(Clone, Debug)]
pub struct TraceEntry {
    pub time: i32,
    pub pgs: PhysicalGameState,
    pub actions: Vec<TraceAction>,
}

impl TraceEntry {
    pub fn new(time: i32, pgs: PhysicalGameState) -> Self {
        Self {
            time,
            pgs,
            actions: Vec::new(),
        }
    }

    pub fn add_unit_action(&mut self, unit_id: i64, action: UnitAction) {
        self.actions.push(TraceAction { unit_id, action });
    }

    /// The unit snapshot for an action, if the recorded entry contains it.
    pub fn unit(&self, id: i64) -> Option<&crate::unit::Unit> {
        self.pgs.get_unit(id)
    }

    pub fn from_xml_node(node: &XmlNode, utt: &UnitTypeTable) -> Result<Self> {
        let time = node.int_attr("time")?;
        let pgs_node = node
            .child("rts.PhysicalGameState")
            .ok_or_else(|| Error::Xml("TraceEntry missing rts.PhysicalGameState".to_string()))?;
        let pgs = PhysicalGameState::from_xml_node(pgs_node, utt)?;

        let mut actions = Vec::new();
        if let Some(actions_node) = node.child("actions") {
            for action_node in &actions_node.children {
                if action_node.name != "action" {
                    continue;
                }
                let unit_id = action_node
                    .required_attr("unitID")?
                    .trim()
                    .parse::<i64>()
                    .map_err(|_| Error::Xml("invalid action unitID".to_string()))?;
                let action_node = action_node.required_child("UnitAction")?;
                let action = UnitAction::from_xml_node(action_node, utt)?;
                actions.push(TraceAction { unit_id, action });
            }
        }

        Ok(Self { time, pgs, actions })
    }

    pub fn to_xml(&self, out: &mut XmlOut, utt: &UnitTypeTable) {
        // The reference writer emits `time = "N"` (with spaces around `=`).
        // Attribute semantics are identical; we keep the canonical form.
        out.tag_with_attrs("rts.TraceEntry", &[("time", self.time.to_string())]);
        // PhysicalGameState::to_xml creates its own writer state; reuse by
        // appending its nested output manually.
        out.raw(&self.pgs.to_xml(utt));
        out.tag("actions");
        for action in &self.actions {
            out.tag_with_attrs("action", &[("unitID", action.unit_id.to_string())]);
            action.action.to_xml(out, utt);
            out.close("action");
        }
        out.close("actions");
        out.close("rts.TraceEntry");
    }

    pub fn to_json_value(&self, utt: &UnitTypeTable) -> Value {
        json!({
            "time": self.time,
            "pgs": self.pgs.to_json_value(utt),
            "actions": self
                .actions
                .iter()
                .map(|action| json!({
                    "unitID": action.unit_id,
                    "action": action.action.to_json_value(utt),
                }))
                .collect::<Vec<_>>(),
        })
    }

    pub fn from_json_value(value: &Value, utt: &UnitTypeTable) -> Result<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| Error::Json("TraceEntry must be an object".to_string()))?;
        let time = object.get("time").and_then(Value::as_i64).unwrap_or(0) as i32;
        let pgs = PhysicalGameState::from_json_value(
            object
                .get("pgs")
                .ok_or_else(|| Error::Json("TraceEntry missing pgs".to_string()))?,
            utt,
        )?;
        let mut actions = Vec::new();
        if let Some(array) = object.get("actions").and_then(Value::as_array) {
            for value in array {
                let entry = value
                    .as_object()
                    .ok_or_else(|| Error::Json("trace action must be an object".to_string()))?;
                let unit_id = entry.get("unitID").and_then(Value::as_i64).unwrap_or(-1);
                let action = UnitAction::from_json_value(
                    entry
                        .get("action")
                        .ok_or_else(|| Error::Json("trace action missing action".to_string()))?,
                    utt,
                )?;
                actions.push(TraceAction { unit_id, action });
            }
        }
        Ok(Self { time, pgs, actions })
    }
}

/// A full replay trace, including the unit type table it was recorded with.
#[derive(Clone, Debug)]
pub struct Trace {
    pub utt: UnitTypeTable,
    pub entries: Vec<TraceEntry>,
    /// Same cache semantics as `Trace.getGameStateAtCycle_cache`.
    cache: Option<GameState>,
}

impl Trace {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self {
            utt,
            entries: Vec::new(),
            cache: None,
        }
    }

    pub fn get_entries(&self) -> &[TraceEntry] {
        &self.entries
    }

    pub fn get_unit_type_table(&self) -> &UnitTypeTable {
        &self.utt
    }

    pub fn add_entry(&mut self, entry: TraceEntry) {
        self.entries.push(entry);
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The time of the last recorded entry (`Trace.getLength`).
    pub fn length(&self) -> i32 {
        self.entries.last().map(|entry| entry.time).unwrap_or(0)
    }

    /// Winner according to the last recorded snapshot, or -1.
    pub fn winner(&self) -> i32 {
        self.entries
            .last()
            .map(|entry| entry.pgs.winner())
            .unwrap_or(-1)
    }

    pub fn from_xml_node(node: &XmlNode) -> Result<Self> {
        let utt_node = node
            .child("rts.units.UnitTypeTable")
            .ok_or_else(|| Error::Xml("Trace missing UnitTypeTable".to_string()))?;
        let utt = UnitTypeTable::from_xml_node(utt_node)?;
        let entries_node = node
            .child("entries")
            .ok_or_else(|| Error::Xml("Trace missing entries".to_string()))?;

        let mut trace = Trace::new(utt.clone());
        for entry_node in &entries_node.children {
            trace
                .entries
                .push(TraceEntry::from_xml_node(entry_node, &utt)?);
        }
        Ok(trace)
    }

    pub fn from_xml_str(xml: &str) -> Result<Self> {
        let node = parse_xml(xml.as_bytes())?;
        Self::from_xml_node(&node)
    }

    pub fn from_xml_bytes(bytes: &[u8]) -> Result<Self> {
        let node = parse_xml(bytes)?;
        Self::from_xml_node(&node)
    }

    pub fn to_xml(&self) -> String {
        let mut out = XmlOut::new();
        out.tag("rts.Trace");
        out.raw(&self.utt.to_xml());
        out.tag("entries");
        for entry in &self.entries {
            entry.to_xml(&mut out, &self.utt);
        }
        out.close("entries");
        out.close("rts.Trace");
        out.into_string()
    }

    pub fn from_json_str(json: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(json)?;
        Self::from_json_value(&value)
    }

    pub fn from_json_value(value: &Value) -> Result<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| Error::Json("Trace must be an object".to_string()))?;
        let utt = UnitTypeTable::from_json_value(
            object
                .get("utt")
                .ok_or_else(|| Error::Json("Trace missing utt".to_string()))?,
        )?;
        let mut trace = Trace::new(utt.clone());
        let entries = object
            .get("entries")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Json("Trace missing entries".to_string()))?;
        for entry in entries {
            trace
                .entries
                .push(TraceEntry::from_json_value(entry, &utt)?);
        }
        Ok(trace)
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "utt": self.utt.to_json_value(),
            "entries": self
                .entries
                .iter()
                .map(|entry| entry.to_json_value(&self.utt))
                .collect::<Vec<_>>(),
        })
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(&self.to_json_value()).expect("serde_json serialisation cannot fail")
    }

    /// Mirrors `Trace.getGameStateAtCycle`, including the ID-sync heuristic.
    pub fn game_state_at_cycle(&mut self, cycle: i32) -> Result<Option<GameState>> {
        let mut gs: Option<GameState> = None;

        for entry in &self.entries {
            if gs.is_none() {
                if let Some(cache) = &self.cache {
                    if cycle >= cache.get_time() {
                        if entry.time < cache.get_time() {
                            continue;
                        }
                        gs = Some(cache.clone_state());
                    } else {
                        gs = Some(GameState::new(entry.pgs.clone(), self.utt.clone()));
                    }
                } else {
                    gs = Some(GameState::new(entry.pgs.clone(), self.utt.clone()));
                }
            }

            let state = gs.as_mut().expect("game state initialized above");
            while state.get_time() < entry.time && state.get_time() < cycle {
                state.cycle();
            }

            sync_unit_ids(state, &entry.pgs);

            if state.get_time() == cycle {
                self.cache = Some(state.clone_state());
                return Ok(gs);
            }

            let mut pa0 = crate::player_action::PlayerAction::new();
            let mut pa1 = crate::player_action::PlayerAction::new();
            for trace_action in &entry.actions {
                if let Some(unit) = entry.pgs.get_unit(trace_action.unit_id) {
                    if unit.player == 0 {
                        pa0.add_unit_action(unit, trace_action.action.clone());
                    }
                    if unit.player == 1 {
                        pa1.add_unit_action(unit, trace_action.action.clone());
                    }
                }
            }
            state.issue_safe(&mut pa0);
            state.issue_safe(&mut pa1);

            if state.get_time() == cycle {
                self.cache = Some(state.clone_state());
                return Ok(gs);
            }
        }

        if let Some(state) = gs.as_mut() {
            while state.get_time() < cycle {
                state.cycle();
            }
            self.cache = Some(state.clone_state());
        }
        Ok(gs)
    }
}

/// The Java ID-synchronization heuristic: if a simulated unit and a recorded
/// unit share position and type but not ID, adopt the recorded ID.
pub fn sync_unit_ids(state: &mut GameState, recorded: &PhysicalGameState) {
    let updates: Vec<(i64, i64)> = state
        .get_units()
        .iter()
        .filter_map(|simulated| {
            recorded
                .get_units()
                .iter()
                .find(|other| {
                    simulated.x == other.x
                        && simulated.y == other.y
                        && simulated.unit_type == other.unit_type
                        && simulated.id != other.id
                })
                .map(|other| (simulated.id, other.id))
        })
        .collect();
    for (old_id, new_id) in updates {
        if let Some(unit) = state.get_physical_game_state_mut().get_unit_mut(old_id) {
            unit.id = new_id;
        }
    }
}
