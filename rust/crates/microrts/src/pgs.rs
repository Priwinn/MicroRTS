//! The physical game state / map (`rts.PhysicalGameState`).

use crate::error::{Error, Result};
use crate::json;
use crate::units::{Player, Unit, UnitTypeTable};
use crate::xml::{self, XmlWriter};
use serde_json::Value;
use std::fmt;
use std::sync::Arc;

pub const TERRAIN_NONE: i32 = 0;
pub const TERRAIN_WALL: i32 = 1;

/// The map and its mutable entities. Cloning shares the terrain array, matching
/// `PhysicalGameState.clone()` in Java.
#[derive(Debug)]
pub struct PhysicalGameState {
    width: i32,
    height: i32,
    terrain: Arc<Vec<i32>>,
    pub players: Vec<Player>,
    pub units: Vec<Unit>,
}

impl Clone for PhysicalGameState {
    fn clone(&self) -> Self {
        PhysicalGameState {
            width: self.width,
            height: self.height,
            terrain: Arc::clone(&self.terrain),
            players: self.players.clone(),
            units: self.units.clone(),
        }
    }

    /// Reuses the destination's unit/player allocations. Callers that keep a
    /// scratch state (MCTS rollouts) can use `clone_from` instead of `clone` to
    /// avoid two heap allocations per rollout.
    fn clone_from(&mut self, source: &Self) {
        self.width = source.width;
        self.height = source.height;
        self.terrain = Arc::clone(&source.terrain);
        self.players.clone_from(&source.players);
        self.units.clone_from(&source.units);
    }
}

impl PhysicalGameState {
    pub fn new(width: i32, height: i32) -> Self {
        PhysicalGameState {
            width,
            height,
            terrain: Arc::new(vec![TERRAIN_NONE; (width * height) as usize]),
            players: Vec::new(),
            units: Vec::new(),
        }
    }

    pub fn with_terrain(width: i32, height: i32, terrain: Vec<i32>) -> Self {
        PhysicalGameState {
            width,
            height,
            terrain: Arc::new(terrain),
            players: Vec::new(),
            units: Vec::new(),
        }
    }

    #[inline]
    pub fn width(&self) -> i32 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> i32 {
        self.height
    }

    pub fn set_width(&mut self, w: i32) {
        self.width = w;
    }

    pub fn set_height(&mut self, h: i32) {
        self.height = h;
    }

    #[inline]
    pub fn terrain(&self) -> &[i32] {
        &self.terrain
    }

    #[inline]
    pub fn get_terrain(&self, x: i32, y: i32) -> i32 {
        self.terrain[(x + y * self.width) as usize]
    }

    pub fn set_terrain(&mut self, x: i32, y: i32, v: i32) {
        Arc::make_mut(&mut self.terrain)[(x + y * self.width) as usize] = v;
    }

    pub fn set_terrain_vec(&mut self, t: Vec<i32>) {
        self.terrain = Arc::new(t);
    }

    pub fn add_player(&mut self, p: Player) -> Result<()> {
        if p.id != self.players.len() as i32 {
            return Err(Error::Invalid(
                "PhysicalGameState.addPlayer: player added in the wrong order".to_string(),
            ));
        }
        self.players.push(p);
        Ok(())
    }

    /// Adds a unit if its position is free. Mirrors the Java check (which does not
    /// validate bounds when assertions are disabled).
    pub fn add_unit(&mut self, u: Unit) -> Result<()> {
        if self
            .units
            .iter()
            .any(|existing| existing.x == u.x && existing.y == u.y)
        {
            return Err(Error::Invalid(format!(
                "PhysicalGameState.addUnit: added two units in position: ({}, {})",
                u.x, u.y
            )));
        }
        self.units.push(u);
        Ok(())
    }

    pub fn remove_unit(&mut self, slot: u64) -> Option<Unit> {
        if let Some(pos) = self.units.iter().position(|u| u.slot == slot) {
            Some(self.units.remove(pos))
        } else {
            None
        }
    }

    #[inline]
    pub fn index_of_slot(&self, slot: u64) -> Option<usize> {
        self.units.iter().position(|u| u.slot == slot)
    }

    #[inline]
    pub fn get_unit_by_slot(&self, slot: u64) -> Option<&Unit> {
        self.units.iter().find(|u| u.slot == slot)
    }

    #[inline]
    pub fn get_unit_by_slot_mut(&mut self, slot: u64) -> Option<&mut Unit> {
        self.units.iter_mut().find(|u| u.slot == slot)
    }

    pub fn get_unit(&self, id: u64) -> Option<&Unit> {
        self.units.iter().find(|u| u.id == id)
    }

    pub fn get_unit_mut(&mut self, id: u64) -> Option<&mut Unit> {
        self.units.iter_mut().find(|u| u.id == id)
    }

    #[inline]
    pub fn get_unit_at(&self, x: i32, y: i32) -> Option<&Unit> {
        self.units.iter().find(|u| u.x == x && u.y == y)
    }

    #[inline]
    pub fn get_player(&self, id: i32) -> Option<&Player> {
        if id < 0 {
            None
        } else {
            self.players.get(id as usize)
        }
    }

    pub fn get_player_mut(&mut self, id: i32) -> Option<&mut Player> {
        if id < 0 {
            None
        } else {
            self.players.get_mut(id as usize)
        }
    }

    pub fn get_units_around(&self, x: i32, y: i32, square_range: i32) -> Vec<&Unit> {
        self.get_units_around_rect(x, y, square_range, square_range)
    }

    pub fn get_units_around_rect(&self, x: i32, y: i32, width: i32, height: i32) -> Vec<&Unit> {
        self.units
            .iter()
            .filter(|u| (u.x - x).abs() <= width && (u.y - y).abs() <= height)
            .collect()
    }

    /// Units in a rectangle with the given top-left vertex. The top and left are
    /// inclusive; the bottom and right are exclusive.
    pub fn get_units_in_rectangle(
        &self,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) -> Result<Vec<&Unit>> {
        if width < 1 || height < 1 {
            return Err(Error::Invalid("Width and height must be >=1".to_string()));
        }
        Ok(self
            .units
            .iter()
            .filter(|u| x <= u.x && u.x < x + width && y <= u.y && u.y < y + height)
            .collect())
    }

    pub fn winner(&self) -> i32 {
        // Allocation-free equivalent of Java's `int[players.size()]` tally:
        // only in-range player ids are counted, and any second player with a
        // unit makes the result a draw (-1).
        let player_count = self.players.len();
        let mut winner = -1;
        for u in &self.units {
            if u.player < 0 || (u.player as usize) >= player_count {
                continue;
            }
            if winner == -1 {
                winner = u.player;
            } else if winner != u.player {
                return -1;
            }
        }
        winner
    }

    pub fn gameover(&self) -> bool {
        let player_count = self.players.len();
        let mut total_units = 0;
        let mut winner = -1;
        for u in &self.units {
            if u.player < 0 {
                continue;
            }
            total_units += 1;
            if (u.player as usize) >= player_count {
                continue;
            }
            if winner == -1 {
                winner = u.player;
            } else if winner != u.player {
                return false;
            }
        }
        if total_units == 0 {
            return true;
        }
        winner != -1
    }

    /// Equivalent to `PhysicalGameState.clone()`: units and players are copied,
    /// terrain is shared.
    pub fn clone_sharing_terrain(&self) -> Self {
        self.clone()
    }

    /// Equivalent to `cloneKeepingUnits` in the Java observable behavior. Rust
    /// clones unit values (rather than sharing references) so the clone can safely
    /// outlive the original; no Java caller mutates the shared units through the
    /// clone except by removing them from its own list.
    pub fn clone_keeping_units(&self) -> Self {
        self.clone()
    }

    pub fn clone_including_terrain(&self) -> Self {
        PhysicalGameState {
            width: self.width,
            height: self.height,
            terrain: Arc::new((*self.terrain).clone()),
            players: self.players.clone(),
            units: self.units.clone(),
        }
    }

    pub fn equivalents(&self, other: &Self) -> bool {
        if self.width != other.width || self.height != other.height {
            return false;
        }
        if self.players.len() != other.players.len() {
            return false;
        }
        for (a, b) in self.players.iter().zip(other.players.iter()) {
            if a.id != b.id || a.resources != b.resources {
                return false;
            }
        }
        if self.units.len() != other.units.len() {
            return false;
        }
        for (a, b) in self.units.iter().zip(other.units.iter()) {
            if a.type_id != b.type_id || a.hitpoints != b.hitpoints || a.x != b.x || a.y != b.y {
                return false;
            }
        }
        true
    }

    pub fn equivalents_including_terrain(&self, other: &Self) -> bool {
        self.equivalents(other) && self.terrain == other.terrain
    }

    /// Fills a flat row-major free-cell buffer, including terrain and units.
    /// `free.len()` must equal `width * height`.
    pub fn fill_all_free(&self, free: &mut [bool]) -> Result<()> {
        let expected = (self.width * self.height) as usize;
        if free.len() != expected {
            return Err(Error::Invalid(format!(
                "free-cell buffer has length {}, expected {}",
                free.len(),
                expected
            )));
        }
        for (cell, terrain) in free.iter_mut().zip(self.terrain.iter()) {
            *cell = *terrain == TERRAIN_NONE;
        }
        for u in &self.units {
            let position = (u.x + u.y * self.width) as usize;
            if let Some(cell) = free.get_mut(position) {
                *cell = false;
            }
        }
        Ok(())
    }

    /// x-major free matrix, exactly like the Java implementation.
    pub fn get_all_free(&self) -> Vec<Vec<bool>> {
        let mut free = vec![vec![true; self.height as usize]; self.width as usize];
        for x in 0..self.width {
            for y in 0..self.height {
                free[x as usize][y as usize] = self.get_terrain(x, y) == TERRAIN_NONE;
            }
        }
        for u in &self.units {
            free[u.x as usize][u.y as usize] = false;
        }
        free
    }

    /// Compresses terrain exactly like `PhysicalGameState.compressTerrain`,
    /// including the historical omission of a final run of length one.
    pub fn compress_terrain(&self) -> String {
        let terrain = &self.terrain;
        let mut out = String::new();
        let len = self.width * self.height;
        if len == 0 {
            return out;
        }
        let mut occurrences = 1;
        for i in 1..len as usize {
            if terrain[i] == terrain[i - 1] {
                occurrences += 1;
            } else {
                out.push(if terrain[i - 1] == 0 { 'A' } else { 'B' });
                if occurrences > 1 {
                    out.push_str(&occurrences.to_string());
                }
                occurrences = 1;
            }
        }
        if occurrences > 1 {
            out.push(if terrain[(len - 1) as usize] == 0 {
                'A'
            } else {
                'B'
            });
            out.push_str(&occurrences.to_string());
        }
        out
    }

    pub fn uncompress_terrain(t: &str) -> Vec<i32> {
        let mut terrain: Vec<i32> = Vec::new();
        let mut counter = String::new();
        for ch in t.chars() {
            if ch == 'A' || ch == 'B' {
                if !counter.is_empty() {
                    let n: i32 = counter.parse().expect("invalid terrain counter");
                    for _ in 0..n - 1 {
                        terrain.push(*terrain.last().expect("terrain counter without value"));
                    }
                    counter.clear();
                }
                terrain.push(if ch == 'A' { 0 } else { 1 });
            } else {
                counter.push(ch);
            }
        }
        if !counter.is_empty() {
            let n: i32 = counter.parse().expect("invalid terrain counter");
            for _ in 0..n - 1 {
                terrain.push(*terrain.last().expect("terrain counter without value"));
            }
        }
        terrain
    }

    pub fn terrain_from_unknown_string(t: &str, size: i32) -> Vec<i32> {
        if t.contains('A') || t.contains('B') {
            Self::uncompress_terrain(t)
        } else {
            let mut terrain = vec![0i32; size as usize];
            let chars: Vec<char> = t.chars().collect();
            for i in 0..size as usize {
                let c = chars[i];
                terrain[i] = c.to_digit(10).expect("uncompressed terrain must be digits") as i32;
            }
            terrain
        }
    }

    pub fn reset_all_units_hp(&mut self, utt: &UnitTypeTable) {
        for u in &mut self.units {
            u.hitpoints = utt.unit_types[u.type_id].hp;
        }
    }

    pub fn load(path: &str, utt: &UnitTypeTable) -> Result<Self> {
        let data = std::fs::read_to_string(path)?;
        Self::from_xml_str(&data, utt)
    }

    pub fn from_xml_str(s: &str, utt: &UnitTypeTable) -> Result<Self> {
        let doc = xml::parse(s)?;
        Self::from_xml_node(xml::root(&doc), utt)
    }

    pub fn from_xml_node(n: roxmltree::Node<'_, '_>, utt: &UnitTypeTable) -> Result<Self> {
        let terrain_node = xml::req_child(n, "terrain")?;
        let players_node = xml::req_child(n, "players")?;
        let units_node = xml::req_child(n, "units")?;

        let width = xml::attr_i32(n, "width")?;
        let height = xml::attr_i32(n, "height")?;
        let terrain = Self::terrain_from_unknown_string(&xml::text(terrain_node), width * height);
        let mut pgs = PhysicalGameState::with_terrain(width, height, terrain);

        for c in xml::element_children(players_node) {
            pgs.add_player(Player::from_xml_node(c)?)?;
        }
        for c in xml::element_children(units_node) {
            let u = Unit::from_xml_node(c, utt)?;
            if pgs.get_unit(u.id).is_some() {
                return Err(Error::Invalid(format!("Repeated unit ID {} in map!", u.id)));
            }
            pgs.add_unit(u)?;
        }
        Ok(pgs)
    }

    pub fn from_json_str(s: &str, utt: &UnitTypeTable) -> Result<Self> {
        let v = json::parse(s)?;
        Self::from_json_value(&v, utt)
    }

    pub fn from_json_value(v: &Value, utt: &UnitTypeTable) -> Result<Self> {
        let terrain_string = json::get_str(v, "terrain")?;
        let players = json::get_array(v, "players")?;
        let units = json::get_array(v, "units")?;
        let width = json::get_i32(v, "width", 8)?;
        let height = json::get_i32(v, "height", 8)?;
        let terrain = Self::terrain_from_unknown_string(terrain_string, width * height);
        let mut pgs = PhysicalGameState::with_terrain(width, height, terrain);
        for p in players {
            pgs.add_player(Player::from_json_value(p)?)?;
        }
        for u in units {
            pgs.add_unit(Unit::from_json_value(u, utt)?)?;
        }
        Ok(pgs)
    }

    pub fn to_xml(
        &self,
        utt: &UnitTypeTable,
        include_constants: bool,
        compress_terrain: bool,
    ) -> String {
        let mut w = XmlWriter::new();
        self.write_xml(&mut w, utt, include_constants, compress_terrain);
        w.into_string()
    }

    pub fn write_xml(
        &self,
        w: &mut XmlWriter,
        utt: &UnitTypeTable,
        include_constants: bool,
        compress_terrain: bool,
    ) {
        if include_constants {
            w.open_attrs(
                "rts.PhysicalGameState",
                &format!("width=\"{}\" height=\"{}\"", self.width, self.height),
            );
            if compress_terrain {
                w.value("terrain", &self.compress_terrain());
            } else {
                let mut tmp = String::with_capacity((self.width * self.height) as usize);
                for i in 0..(self.width * self.height) as usize {
                    tmp.push_str(&self.terrain[i].to_string());
                }
                w.value("terrain", &tmp);
            }
        } else {
            w.open("rts.PhysicalGameState");
        }
        w.open("players");
        for p in &self.players {
            p.to_xml(w);
        }
        w.close("players");
        w.open("units");
        for u in &self.units {
            u.to_xml(w, utt);
        }
        w.close("units");
        w.close("rts.PhysicalGameState");
    }

    pub fn to_json(
        &self,
        utt: &UnitTypeTable,
        include_constants: bool,
        compress_terrain: bool,
    ) -> String {
        let mut s = String::new();
        self.write_json(&mut s, utt, include_constants, compress_terrain);
        s
    }

    pub fn write_json(
        &self,
        out: &mut String,
        utt: &UnitTypeTable,
        include_constants: bool,
        compress_terrain: bool,
    ) {
        out.push('{');
        if include_constants {
            out.push_str("\"width\":");
            out.push_str(&self.width.to_string());
            out.push_str(",\"height\":");
            out.push_str(&self.height.to_string());
            out.push_str(",\"terrain\":\"");
            if compress_terrain {
                out.push_str(&self.compress_terrain());
            } else {
                for i in 0..(self.width * self.height) as usize {
                    out.push_str(&self.terrain[i].to_string());
                }
            }
            out.push_str("\",");
        }
        out.push_str("\"players\":[");
        for (i, p) in self.players.iter().enumerate() {
            p.write_json(out);
            if i < self.players.len() - 1 {
                out.push(',');
            }
        }
        out.push_str("],");
        out.push_str("\"units\":[");
        for (i, u) in self.units.iter().enumerate() {
            u.write_json(out, utt);
            if i < self.units.len() - 1 {
                out.push(',');
            }
        }
        out.push(']');
        out.push('}');
    }
}

impl fmt::Display for PhysicalGameState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "PhysicalGameState:")?;
        for p in &self.players {
            writeln!(f, "  {p}")?;
        }
        // Unit typename needs a UTT; print the raw fields when no table is available.
        for u in &self.units {
            writeln!(
                f,
                "  unit({})({}, ({},{}), {}, {})",
                u.id, u.player, u.x, u.y, u.hitpoints, u.resources
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::{UnitTypeTable, VERSION_ORIGINAL};

    #[test]
    fn load_small_map() {
        let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
        let pgs = PhysicalGameState::load("../../../maps/8x8/basesWorkers8x8.xml", &utt)
            .expect("map loads");
        assert_eq!(pgs.width(), 8);
        assert_eq!(pgs.height(), 8);
        assert_eq!(pgs.players.len(), 2);
        assert_eq!(pgs.players[0].resources, 5);
        assert_eq!(pgs.units.len(), 6);
        assert_eq!(pgs.units[0].id, 4);
        assert_eq!(pgs.units[0].type_id, 0);
        assert_eq!(pgs.get_unit(8).unwrap().x, 1);
    }

    #[test]
    fn compressed_terrain_round_trip() {
        let mut pgs = PhysicalGameState::new(11, 1);
        for x in 0..11 {
            pgs.set_terrain(x, 0, if (3..10).contains(&x) { 1 } else { 0 });
        }
        let compressed = pgs.compress_terrain();
        // The final run of one is omitted, exactly like Java.
        assert_eq!(compressed, "A3B7");
        let back = PhysicalGameState::uncompress_terrain(&compressed);
        assert_eq!(back.len(), 10);
        assert_eq!(&back[..3], &[0, 0, 0]);
        assert_eq!(&back[3..10], &[1, 1, 1, 1, 1, 1, 1]);
    }

    #[test]
    fn winner_and_gameover() {
        let mut pgs = PhysicalGameState::new(2, 1);
        pgs.add_player(Player::new(0, 0)).unwrap();
        pgs.add_player(Player::new(1, 0)).unwrap();
        assert!(pgs.gameover());
        let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
        let u = Unit::new(0, 3, 1, 0, 0, 0);
        pgs.add_unit(u).unwrap();
        // Java considers a match over as soon as only one player has units.
        assert!(pgs.gameover());
        assert_eq!(pgs.winner(), 0);
        let _ = utt;
    }
}
