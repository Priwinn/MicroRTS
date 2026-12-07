//! Trace recording and replay (`rts.Trace`, `rts.TraceEntry`).
//!
//! XML traces are the canonical interchange used by the Java master and the
//! differential harness. Zip traces are intentionally deferred.

use crate::action::{PlayerAction, UnitAction};
use crate::error::{Error, Result};
use crate::pgs::PhysicalGameState;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeTable};
use crate::xml::{self, XmlWriter};

/// One frame of a trace (`rts.TraceEntry`).
#[derive(Clone, Debug)]
pub struct TraceEntry {
    pub time: i32,
    pub pgs: PhysicalGameState,
    pub actions: Vec<(Unit, UnitAction)>,
}

impl TraceEntry {
    pub fn new(pgs: PhysicalGameState, time: i32) -> Self {
        TraceEntry {
            time,
            pgs,
            actions: Vec::new(),
        }
    }

    pub fn add_unit_action(&mut self, u: Unit, a: UnitAction) {
        self.actions.push((u, a));
    }

    /// Java substitutes a unit with the same class and position when the ID is
    /// not found in this entry's snapshot.
    pub fn add_player_action(&mut self, a: &PlayerAction) {
        for (u, action) in &a.actions {
            let mut unit = u.clone();
            if self.pgs.get_unit(unit.id).is_none() {
                if let Some(found) = self
                    .pgs
                    .units
                    .iter()
                    .find(|candidate| candidate.x == unit.x && candidate.y == unit.y)
                {
                    unit = found.clone();
                } else {
                    eprintln!("Inconsistent order: no unit for action {action}");
                }
            }
            self.actions.push((unit, action.clone()));
        }
    }

    pub fn get_physical_game_state(&self) -> &PhysicalGameState {
        &self.pgs
    }

    pub fn get_time(&self) -> i32 {
        self.time
    }

    pub fn write_xml(&self, w: &mut XmlWriter, utt: &UnitTypeTable) {
        w.open_attrs("rts.TraceEntry", &format!("time = \"{}\"", self.time));
        self.pgs.write_xml(w, utt, true, false);
        w.open("actions");
        for (u, a) in &self.actions {
            w.open_attrs("action", &format!("unitID=\"{}\"", u.id));
            a.to_xml_named(w, utt);
            w.close("action");
        }
        w.close("actions");
        w.close("rts.TraceEntry");
    }

    pub fn to_xml(&self, utt: &UnitTypeTable) -> String {
        let mut w = XmlWriter::new();
        self.write_xml(&mut w, utt);
        w.into_string()
    }

    pub fn to_json(&self, utt: &UnitTypeTable) -> String {
        let mut s = String::new();
        s.push_str("{\"time\":");
        s.push_str(&self.time.to_string());
        s.push_str(",\"pgs\":");
        self.pgs.write_json(&mut s, utt, true, false);
        s.push_str(",\"actions\":[");
        for (i, (u, a)) in self.actions.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str("{\"unitID\":");
            s.push_str(&u.id.to_string());
            s.push_str(", \"action\":");
            a.to_json(&mut s, utt);
            s.push('}');
        }
        s.push_str("]}");
        s
    }

    pub fn from_xml_node(n: roxmltree::Node<'_, '_>, utt: &UnitTypeTable) -> Result<Self> {
        let actions_node = xml::req_child(n, "actions")?;
        let time = xml::attr_i32(n, "time")?;
        let pgs_node = xml::req_child(n, "rts.PhysicalGameState")?;
        let pgs = PhysicalGameState::from_xml_node(pgs_node, utt)?;
        let mut entry = TraceEntry::new(pgs, time);
        for action_node in xml::element_children(actions_node) {
            let id = xml::attr_i64(action_node, "unitID")? as u64;
            let ua_node = xml::req_child(action_node, "UnitAction")?;
            let action = UnitAction::from_xml_node(ua_node, utt)?;
            if let Some(u) = entry.pgs.get_unit(id) {
                entry.actions.push((u.clone(), action));
            } else {
                eprintln!("Undefined unit ID {id} in action {action} at time {time}");
            }
        }
        Ok(entry)
    }
}

/// A full replay (`rts.Trace`).
#[derive(Clone, Debug)]
pub struct Trace {
    pub utt: UnitTypeTable,
    pub entries: Vec<TraceEntry>,
    cache: Option<GameState>,
}

impl Trace {
    pub fn new(utt: UnitTypeTable) -> Self {
        Trace {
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

    pub fn get_length(&self) -> Option<i32> {
        self.entries.last().map(|e| e.time)
    }

    pub fn winner(&self) -> i32 {
        match self.entries.last() {
            Some(e) => e.pgs.winner(),
            None => -1,
        }
    }

    pub fn add_entry(&mut self, entry: TraceEntry) {
        self.entries.push(entry);
    }

    pub fn to_xml_string(&self) -> String {
        let mut w = XmlWriter::new();
        w.open("rts.Trace");
        self.utt.write_xml(&mut w);
        w.open("entries");
        for entry in &self.entries {
            entry.write_xml(&mut w, &self.utt);
        }
        w.close("entries");
        w.close("rts.Trace");
        w.into_string()
    }

    pub fn write_xml_file(&self, path: &str) -> Result<()> {
        std::fs::write(path, self.to_xml_string())?;
        Ok(())
    }

    pub fn to_json_string(&self) -> String {
        let mut s = String::new();
        s.push_str("{\"utt\":");
        s.push_str(&self.utt.to_json_string());
        s.push_str(",\n\"entries\":[");
        for (i, entry) in self.entries.iter().enumerate() {
            if i > 0 {
                s.push_str(",\n");
            }
            s.push_str(&entry.to_json(&self.utt));
        }
        s.push_str("]}");
        s
    }

    pub fn from_xml_str(s: &str) -> Result<Self> {
        let doc = xml::parse(s)?;
        Self::from_xml_node(xml::root(&doc))
    }

    pub fn from_xml_node(n: roxmltree::Node<'_, '_>) -> Result<Self> {
        let utt_node = xml::req_child(n, "rts.units.UnitTypeTable")?;
        let utt = UnitTypeTable::from_xml_node(utt_node)?;
        let entries_node = xml::req_child(n, "entries")?;
        let mut trace = Trace::new(utt);
        for entry_node in xml::element_children(entries_node) {
            if entry_node.tag_name().name() == "rts.TraceEntry" {
                trace
                    .entries
                    .push(TraceEntry::from_xml_node(entry_node, &trace.utt)?);
            }
        }
        Ok(trace)
    }

    pub fn load(path: &str) -> Result<Self> {
        let data = std::fs::read_to_string(path)?;
        Self::from_xml_str(&data)
    }

    /// Java's `getGameStateAtCycle`, including its sequential cache. This is
    /// intentionally slow for random access but exact for replay.
    pub fn get_game_state_at_cycle(&mut self, cycle: i32) -> Result<GameState> {
        let cached = self.cache.clone();
        let mut gs: Option<GameState> = None;

        for te in &self.entries {
            if gs.is_none() {
                if let Some(cache) = &cached {
                    if cycle >= cache.time {
                        if te.time < cache.time {
                            continue;
                        } else {
                            gs = Some(cache.clone());
                        }
                    } else {
                        gs = Some(GameState::new(te.pgs.clone(), self.utt.clone()));
                    }
                } else {
                    gs = Some(GameState::new(te.pgs.clone(), self.utt.clone()));
                }
            }

            let g = gs.as_mut().unwrap();
            while g.time < te.time && g.time < cycle {
                g.cycle()?;
            }

            // Synchronize unit IDs by position and type, exactly like Java.
            {
                let units = &mut g.pgs_mut().units;
                for u1 in units.iter_mut() {
                    for u2 in &te.pgs.units {
                        if u1.x == u2.x
                            && u1.y == u2.y
                            && u1.type_id == u2.type_id
                            && u1.id != u2.id
                        {
                            u1.id = u2.id;
                        }
                    }
                }
            }

            if g.time == cycle {
                self.cache = gs;
                return Ok(self.cache.clone().unwrap());
            }

            let mut pa0 = PlayerAction::new();
            let mut pa1 = PlayerAction::new();
            for (u, a) in &te.actions {
                if u.player == 0 {
                    pa0.add_unit_action(u.clone(), a.clone());
                }
                if u.player == 1 {
                    pa1.add_unit_action(u.clone(), a.clone());
                }
            }
            g.issue_safe(&mut pa0)?;
            g.issue_safe(&mut pa1)?;

            if g.time == cycle {
                self.cache = gs;
                return Ok(self.cache.clone().unwrap());
            }
        }

        let mut g = gs.ok_or_else(|| Error::Invalid("trace has no entries".to_string()))?;
        while g.time < cycle {
            g.cycle()?;
        }
        self.cache = Some(g.clone());
        Ok(g)
    }

    /// Replays to the end of the trace.
    pub fn final_game_state(&mut self) -> Result<GameState> {
        let length = self
            .get_length()
            .ok_or_else(|| Error::Invalid("trace has no entries".to_string()))?;
        self.get_game_state_at_cycle(length)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::VERSION_ORIGINAL;

    #[test]
    fn trace_xml_round_trip() {
        let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
        let pgs = PhysicalGameState::load("../../../maps/8x8/basesWorkers8x8.xml", &utt).unwrap();
        let mut trace = Trace::new(utt.clone());
        trace.add_entry(TraceEntry::new(pgs.clone(), 0));
        let xml = trace.to_xml_string();
        let parsed = Trace::from_xml_str(&xml).unwrap();
        assert_eq!(parsed.entries.len(), 1);
        assert_eq!(parsed.entries[0].time, 0);
        assert!(parsed.entries[0].pgs.equivalents(&pgs));
        assert_eq!(parsed.utt.unit_types.len(), 7);
    }

    #[test]
    fn json_trace_contains_expected_shape() {
        let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
        let pgs = PhysicalGameState::load("../../../maps/8x8/basesWorkers8x8.xml", &utt).unwrap();
        let mut trace = Trace::new(utt);
        trace.add_entry(TraceEntry::new(pgs, 0));
        let json = trace.to_json_string();
        assert!(json.contains("\"entries\""));
        assert!(json.contains("\"utt\""));
        let _ = crate::json::parse(&json).unwrap();
    }
}
