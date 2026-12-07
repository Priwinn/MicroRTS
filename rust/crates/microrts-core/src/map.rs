//! Physical game state (the map).
//!
//! The terrain is reference-counted and shared between clones, matching the
//! Java implementation's `terrain` sharing in `PhysicalGameState.clone()`.

use crate::error::{Error, Result};
use crate::player::Player;
use crate::unit::Unit;
use crate::unit_type::UnitTypeTable;
use crate::xml::{XmlNode, XmlOut};
use serde_json::{json, Value};
use std::sync::Arc;

pub const TERRAIN_NONE: i32 = 0;
pub const TERRAIN_WALL: i32 = 1;

#[derive(Debug)]
pub struct PhysicalGameState {
    width: i32,
    height: i32,
    terrain: Arc<[i32]>,
    players: Vec<Player>,
    units: Vec<Unit>,
    /// Units removed during the current cycle. The reference implementation
    /// keeps them alive through in-flight `UnitActionAssignment`s; we preserve
    /// that behaviour without exposing them through normal getters.
    dead_units: Vec<Unit>,
    next_unit_id: i64,
}

impl Clone for PhysicalGameState {
    fn clone(&self) -> Self {
        // Java's clone only copies live units; removed units are gone.
        PhysicalGameState {
            width: self.width,
            height: self.height,
            terrain: Arc::clone(&self.terrain),
            players: self.players.clone(),
            units: self.units.clone(),
            dead_units: Vec::new(),
            next_unit_id: self.next_unit_id,
        }
    }
}

impl PhysicalGameState {
    pub fn new(width: i32, height: i32) -> Self {
        Self::with_terrain(
            width,
            height,
            vec![TERRAIN_NONE; (width * height).max(0) as usize],
        )
    }

    pub fn with_terrain(width: i32, height: i32, terrain: Vec<i32>) -> Self {
        Self {
            width,
            height,
            terrain: Arc::from(terrain),
            players: Vec::new(),
            units: Vec::new(),
            dead_units: Vec::new(),
            next_unit_id: 0,
        }
    }

    pub fn get_width(&self) -> i32 {
        self.width
    }

    pub fn get_height(&self) -> i32 {
        self.height
    }

    pub fn width(&self) -> i32 {
        self.width
    }

    pub fn height(&self) -> i32 {
        self.height
    }

    pub fn terrain(&self) -> &[i32] {
        &self.terrain
    }

    pub fn terrain_arc(&self) -> Arc<[i32]> {
        Arc::clone(&self.terrain)
    }

    pub fn get_terrain(&self, x: i32, y: i32) -> i32 {
        self.terrain[(x + y * self.width) as usize]
    }

    pub fn set_terrain(&mut self, x: i32, y: i32, value: i32) {
        Arc::make_mut(&mut self.terrain)[(x + y * self.width) as usize] = value;
    }

    pub fn set_terrain_all(&mut self, terrain: Vec<i32>) {
        self.terrain = Arc::from(terrain);
    }

    pub fn get_players(&self) -> &[Player] {
        &self.players
    }

    pub fn get_players_mut(&mut self) -> &mut [Player] {
        &mut self.players
    }

    pub fn player_count(&self) -> usize {
        self.players.len()
    }

    pub fn get_player(&self, id: i32) -> &Player {
        &self.players[id as usize]
    }

    pub fn get_player_mut(&mut self, id: i32) -> &mut Player {
        &mut self.players[id as usize]
    }

    pub fn add_player(&mut self, player: Player) -> Result<()> {
        if player.id != self.players.len() as i32 {
            return Err(Error::Invalid(
                "PhysicalGameState.addPlayer: player added in the wrong order".to_string(),
            ));
        }
        self.players.push(player);
        Ok(())
    }

    pub fn get_units(&self) -> &[Unit] {
        &self.units
    }

    pub fn get_units_mut(&mut self) -> &mut [Unit] {
        &mut self.units
    }

    pub fn unit_count(&self) -> usize {
        self.units.len()
    }

    pub fn get_unit(&self, id: i64) -> Option<&Unit> {
        self.units.iter().find(|unit| unit.id == id)
    }

    pub fn get_unit_mut(&mut self, id: i64) -> Option<&mut Unit> {
        self.units.iter_mut().find(|unit| unit.id == id)
    }

    /// Look up a unit even if it was removed earlier in the current cycle.
    pub(crate) fn get_unit_any(&self, id: i64) -> Option<&Unit> {
        self.units
            .iter()
            .chain(self.dead_units.iter())
            .find(|unit| unit.id == id)
    }

    pub(crate) fn get_unit_any_mut(&mut self, id: i64) -> Option<&mut Unit> {
        if let Some(index) = self.units.iter().position(|unit| unit.id == id) {
            return Some(&mut self.units[index]);
        }
        self.dead_units.iter_mut().find(|unit| unit.id == id)
    }

    pub fn get_unit_at(&self, x: i32, y: i32) -> Option<&Unit> {
        self.units.iter().find(|unit| unit.x == x && unit.y == y)
    }

    pub fn get_unit_at_mut(&mut self, x: i32, y: i32) -> Option<&mut Unit> {
        self.units
            .iter_mut()
            .find(|unit| unit.x == x && unit.y == y)
    }

    pub fn add_unit(&mut self, unit: Unit) -> Result<()> {
        if self
            .units
            .iter()
            .any(|existing| existing.x == unit.x && existing.y == unit.y)
        {
            return Err(Error::Invalid(format!(
                "PhysicalGameState.addUnit: added two units in position: ({}, {})",
                unit.x, unit.y
            )));
        }
        if unit.id >= self.next_unit_id {
            self.next_unit_id = unit.id + 1;
        }
        self.units.push(unit);
        Ok(())
    }

    /// Allocate an ID and add a newly produced unit.
    pub fn spawn_unit(
        &mut self,
        player: i32,
        unit_type: usize,
        x: i32,
        y: i32,
        resources: i32,
        utt: &UnitTypeTable,
    ) -> Result<i64> {
        let id = self.next_unit_id;
        self.next_unit_id += 1;
        let unit = Unit::new_with_id(id, player, unit_type, x, y, resources, utt)?;
        self.add_unit(unit)?;
        Ok(id)
    }

    pub fn remove_unit(&mut self, id: i64) -> Option<Unit> {
        let index = self.units.iter().position(|unit| unit.id == id)?;
        let unit = self.units.remove(index);
        self.dead_units.push(unit.clone());
        Some(unit)
    }

    pub fn next_unit_id(&self) -> i64 {
        self.next_unit_id
    }

    pub fn set_next_unit_id(&mut self, id: i64) {
        self.next_unit_id = id;
    }

    pub fn reserve_ids_through(&mut self, id: i64) {
        if id >= self.next_unit_id {
            self.next_unit_id = id + 1;
        }
    }

    pub fn get_units_around(&self, x: i32, y: i32, square_range: i32) -> Vec<&Unit> {
        self.units
            .iter()
            .filter(|unit| (unit.x - x).abs() <= square_range && (unit.y - y).abs() <= square_range)
            .collect()
    }

    pub fn get_units_around_rect(&self, x: i32, y: i32, width: i32, height: i32) -> Vec<&Unit> {
        self.units
            .iter()
            .filter(|unit| (unit.x - x).abs() <= width && (unit.y - y).abs() <= height)
            .collect()
    }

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
            .filter(|unit| x <= unit.x && unit.x < x + width && y <= unit.y && unit.y < y + height)
            .collect())
    }

    pub fn winner(&self) -> i32 {
        let mut unitcounts = vec![0i32; self.players.len()];
        for unit in &self.units {
            if unit.player >= 0 {
                unitcounts[unit.player as usize] += 1;
            }
        }
        let mut winner = -1;
        for (i, count) in unitcounts.iter().enumerate() {
            if *count > 0 {
                if winner == -1 {
                    winner = i as i32;
                } else {
                    return -1;
                }
            }
        }
        winner
    }

    pub fn gameover(&self) -> bool {
        let mut unitcounts = vec![0i32; self.players.len()];
        let mut totalunits = 0;
        for unit in &self.units {
            if unit.player >= 0 {
                unitcounts[unit.player as usize] += 1;
                totalunits += 1;
            }
        }
        if totalunits == 0 {
            return true;
        }
        let mut winner = -1;
        for (i, count) in unitcounts.iter().enumerate() {
            if *count > 0 {
                if winner == -1 {
                    winner = i as i32;
                } else {
                    return false;
                }
            }
        }
        winner != -1
    }

    pub fn clone_including_terrain(&self) -> PhysicalGameState {
        PhysicalGameState {
            width: self.width,
            height: self.height,
            terrain: Arc::from(self.terrain.to_vec()),
            players: self.players.clone(),
            units: self.units.clone(),
            dead_units: Vec::new(),
            next_unit_id: self.next_unit_id,
        }
    }

    pub fn equivalents(&self, other: &PhysicalGameState) -> bool {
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
            if a.unit_type != b.unit_type || a.hitpoints != b.hitpoints || a.x != b.x || a.y != b.y
            {
                return false;
            }
        }
        true
    }

    pub fn equivalents_including_terrain(&self, other: &PhysicalGameState) -> bool {
        self.equivalents(other) && self.terrain[..] == other.terrain[..]
    }

    pub fn get_all_free(&self) -> Vec<Vec<bool>> {
        let width = self.width.max(0) as usize;
        let height = self.height.max(0) as usize;
        let mut free = vec![vec![false; height]; width];
        for (x, column) in free.iter_mut().enumerate() {
            for (y, value) in column.iter_mut().enumerate() {
                *value = self.get_terrain(x as i32, y as i32) == TERRAIN_NONE;
            }
        }
        for unit in &self.units {
            free[unit.x as usize][unit.y as usize] = false;
        }
        free
    }

    pub fn reset_all_units_hp(&mut self, utt: &UnitTypeTable) {
        for unit in &mut self.units {
            unit.hitpoints = unit.unit_type(utt).hp;
        }
    }

    pub fn compress_terrain(&self) -> String {
        let mut out = String::new();
        if self.terrain.is_empty() {
            return out;
        }
        let mut occurrences = 1usize;
        for i in 1..self.terrain.len() {
            if self.terrain[i] == self.terrain[i - 1] {
                occurrences += 1;
            } else {
                out.push(if self.terrain[i - 1] == 0 { 'A' } else { 'B' });
                if occurrences > 1 {
                    out.push_str(&occurrences.to_string());
                }
                occurrences = 1;
            }
        }
        if occurrences > 1 {
            out.push(if self.terrain[self.terrain.len() - 1] == 0 {
                'A'
            } else {
                'B'
            });
            out.push_str(&occurrences.to_string());
        }
        out
    }

    pub fn terrain_string(&self) -> String {
        self.terrain
            .iter()
            .map(|value| if *value == 0 { '0' } else { '1' })
            .collect()
    }

    pub fn from_xml_node(node: &XmlNode, utt: &UnitTypeTable) -> Result<Self> {
        let width = node.int_attr("width")?;
        let height = node.int_attr("height")?;
        let terrain_node = node.required_child("terrain")?;
        let terrain = get_terrain_from_unknown_string(terrain_node.trimmed_text(), width, height)?;
        let mut pgs = Self::with_terrain(width, height, terrain);

        let players_node = node.required_child("players")?;
        for player_node in &players_node.children {
            if player_node.name != "rts.Player" {
                continue;
            }
            let player = Player::new(
                player_node.int_attr("ID")?,
                player_node.int_attr("resources")?,
            );
            pgs.add_player(player)?;
        }

        let units_node = node.required_child("units")?;
        for unit_node in &units_node.children {
            if unit_node.name != "rts.units.Unit" {
                continue;
            }
            let unit = Unit::from_xml_node(unit_node, utt)?;
            if pgs.get_unit(unit.id).is_some() {
                return Err(Error::Invalid(format!(
                    "Repeated unit ID {} in map!",
                    unit.id
                )));
            }
            pgs.add_unit(unit)?;
        }

        Ok(pgs)
    }

    pub fn from_xml_str(xml: &str, utt: &UnitTypeTable) -> Result<Self> {
        let node = crate::xml::parse_xml(xml.as_bytes())?;
        Self::from_xml_node(&node, utt)
    }

    pub fn from_json_value(value: &Value, utt: &UnitTypeTable) -> Result<Self> {
        let object = value
            .as_object()
            .ok_or_else(|| Error::Json("PhysicalGameState must be an object".to_string()))?;
        let width = object.get("width").and_then(Value::as_i64).unwrap_or(8) as i32;
        let height = object.get("height").and_then(Value::as_i64).unwrap_or(8) as i32;
        let terrain_string = object
            .get("terrain")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Json("PhysicalGameState missing terrain".to_string()))?;
        let terrain = get_terrain_from_unknown_string(terrain_string, width, height)?;
        let mut pgs = Self::with_terrain(width, height, terrain);

        let players = object
            .get("players")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Json("PhysicalGameState missing players".to_string()))?;
        for value in players {
            let player = value
                .as_object()
                .ok_or_else(|| Error::Json("player must be an object".to_string()))?;
            pgs.add_player(Player::new(
                player.get("ID").and_then(Value::as_i64).unwrap_or(-1) as i32,
                player.get("resources").and_then(Value::as_i64).unwrap_or(0) as i32,
            ))?;
        }

        let units = object
            .get("units")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Json("PhysicalGameState missing units".to_string()))?;
        for value in units {
            pgs.add_unit(Unit::from_json_value(value, utt)?)?;
        }
        Ok(pgs)
    }

    pub fn to_xml(&self, utt: &UnitTypeTable) -> String {
        let mut out = XmlOut::new();
        out.tag_with_attrs(
            "rts.PhysicalGameState",
            &[
                ("width", self.width.to_string()),
                ("height", self.height.to_string()),
            ],
        );
        out.tag_text("terrain", &self.terrain_string());
        out.tag_with_attrs("players", &[]);
        for player in &self.players {
            out.tag_with_attrs(
                "rts.Player",
                &[
                    ("ID", player.id.to_string()),
                    ("resources", player.resources.to_string()),
                ],
            );
            out.close("rts.Player");
        }
        out.close("players");
        out.tag_with_attrs("units", &[]);
        for unit in &self.units {
            unit.to_xml(&mut out, utt);
        }
        out.close("units");
        out.close("rts.PhysicalGameState");
        out.into_string()
    }

    pub fn to_json_value(&self, utt: &UnitTypeTable) -> Value {
        json!({
            "width": self.width,
            "height": self.height,
            "terrain": self.terrain_string(),
            "players": self.players.iter().map(Player::to_json_value).collect::<Vec<_>>(),
            "units": self.units.iter().map(|unit| unit.to_json_value(utt)).collect::<Vec<_>>(),
        })
    }
}

/// Mirrors `PhysicalGameState.getTerrainFromUnknownString`.
pub fn get_terrain_from_unknown_string(
    terrain_string: &str,
    width: i32,
    height: i32,
) -> Result<Vec<i32>> {
    let size = (width * height).max(0) as usize;
    if terrain_string.contains('A') || terrain_string.contains('B') {
        let terrain = uncompress_terrain(terrain_string)?;
        if terrain.len() != size {
            return Err(Error::Invalid(format!(
                "compressed terrain has {} cells, expected {size}",
                terrain.len()
            )));
        }
        return Ok(terrain);
    }

    let chars: Vec<char> = terrain_string.chars().collect();
    if chars.len() < size {
        return Err(Error::Invalid(format!(
            "terrain has {} characters, expected {size}",
            chars.len()
        )));
    }
    let mut terrain = Vec::with_capacity(size);
    for character in chars.iter().take(size) {
        let digit = character
            .to_digit(10)
            .ok_or_else(|| Error::Invalid("invalid terrain character".to_string()))?;
        terrain.push(digit as i32);
    }
    Ok(terrain)
}

/// Mirrors `PhysicalGameState.uncompressTerrain`.
pub fn uncompress_terrain(value: &str) -> Result<Vec<i32>> {
    let mut terrain: Vec<i32> = Vec::new();
    let mut counter = String::new();
    for ch in value.chars() {
        if ch == 'A' || ch == 'B' {
            if !counter.is_empty() {
                let count: usize = counter.parse().map_err(|_| {
                    Error::Invalid("invalid compressed terrain counter".to_string())
                })?;
                let last = *terrain.last().ok_or_else(|| {
                    Error::Invalid("compressed terrain starts with a counter".to_string())
                })?;
                for _ in 0..count.saturating_sub(1) {
                    terrain.push(last);
                }
                counter.clear();
            }
            terrain.push(if ch == 'A' { 0 } else { 1 });
        } else {
            counter.push(ch);
        }
    }
    if !counter.is_empty() {
        let count: usize = counter
            .parse()
            .map_err(|_| Error::Invalid("invalid compressed terrain counter".to_string()))?;
        let last = *terrain
            .last()
            .ok_or_else(|| Error::Invalid("compressed terrain is empty".to_string()))?;
        for _ in 0..count.saturating_sub(1) {
            terrain.push(last);
        }
    }
    Ok(terrain)
}
