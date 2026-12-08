use std::{fs, path::Path};

use crate::{unit_type::UnitTypeTable, EngineError, Player, Result, Unit, UnitId};

pub const TERRAIN_NONE: u8 = 0;
pub const TERRAIN_WALL: u8 = 1;

/// The physical map: immutable-size terrain, players, and ordered units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhysicalGameState {
    width: usize,
    height: usize,
    terrain: Vec<u8>,
    players: Vec<Player>,
    units: Vec<Unit>,
    next_unit_id: UnitId,
}

impl PhysicalGameState {
    pub fn new(width: usize, height: usize) -> Result<Self> {
        let size = width
            .checked_mul(height)
            .filter(|_| width > 0 && height > 0)
            .ok_or_else(|| EngineError::new("map dimensions must be positive and fit in memory"))?;
        Ok(Self {
            width,
            height,
            terrain: vec![TERRAIN_NONE; size],
            players: Vec::new(),
            units: Vec::new(),
            next_unit_id: 0,
        })
    }

    pub fn load(path: impl AsRef<Path>, unit_types: &UnitTypeTable) -> Result<Self> {
        let path = path.as_ref();
        let xml = fs::read_to_string(path).map_err(|error| {
            EngineError::new(format!("failed to read map {}: {error}", path.display()))
        })?;
        Self::from_xml(&xml, unit_types)
    }

    pub fn from_xml(xml: &str, unit_types: &UnitTypeTable) -> Result<Self> {
        let document = roxmltree::Document::parse(xml)?;
        let root = document.root_element();
        let width = parse_attribute::<usize>(root, "width")?;
        let height = parse_attribute::<usize>(root, "height")?;
        let size = width
            .checked_mul(height)
            .filter(|_| width > 0 && height > 0)
            .ok_or_else(|| EngineError::new("map dimensions must be positive and fit in memory"))?;

        let terrain_text = root
            .children()
            .find(|node| node.has_tag_name("terrain"))
            .and_then(|node| node.text())
            .ok_or_else(|| EngineError::new("map is missing <terrain>"))?
            .trim();
        let terrain = decode_terrain(terrain_text, size)?;

        let players_node = root
            .children()
            .find(|node| node.has_tag_name("players"))
            .ok_or_else(|| EngineError::new("map is missing <players>"))?;
        let mut state = Self {
            width,
            height,
            terrain,
            players: Vec::new(),
            units: Vec::new(),
            next_unit_id: 0,
        };

        for node in players_node.children().filter(|node| node.is_element()) {
            let id = parse_attribute::<i32>(node, "ID")?;
            let resources = parse_attribute::<i32>(node, "resources")?;
            state.add_player(Player::new(id, resources))?;
        }

        let units_node = root
            .children()
            .find(|node| node.has_tag_name("units"))
            .ok_or_else(|| EngineError::new("map is missing <units>"))?;
        for node in units_node.children().filter(|node| node.is_element()) {
            let type_name = node
                .attribute("type")
                .ok_or_else(|| EngineError::new("unit is missing its type"))?;
            let type_id = unit_types
                .unit_type_id_by_name(type_name)
                .ok_or_else(|| UnitTypeTable::unknown_type_error(type_name))?;
            let definition = unit_types
                .unit_type(type_id)
                .expect("type id was found in the table");
            let id = parse_attribute::<UnitId>(node, "ID")?;
            let player = parse_attribute::<i32>(node, "player")?;
            let x = parse_attribute::<usize>(node, "x")?;
            let y = parse_attribute::<usize>(node, "y")?;
            let resources = parse_attribute::<i32>(node, "resources")?;
            let hit_points = parse_attribute::<i32>(node, "hitpoints")?;
            let mut unit = Unit::new(id, player, definition, x, y, resources);
            unit.hit_points = hit_points;
            state.add_unit(unit)?;
        }

        Ok(state)
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn terrain(&self) -> &[u8] {
        &self.terrain
    }

    pub fn players(&self) -> &[Player] {
        &self.players
    }

    pub fn players_mut(&mut self) -> &mut [Player] {
        &mut self.players
    }

    pub fn units(&self) -> &[Unit] {
        &self.units
    }

    pub fn units_mut(&mut self) -> &mut [Unit] {
        &mut self.units
    }

    pub fn add_player(&mut self, player: Player) -> Result<()> {
        if player.id != self.players.len() as i32 {
            return Err(EngineError::new(
                "players must be added in increasing ID order starting at zero",
            ));
        }
        self.players.push(player);
        Ok(())
    }

    pub fn add_unit(&mut self, unit: Unit) -> Result<()> {
        if unit.x >= self.width || unit.y >= self.height {
            return Err(EngineError::new(format!(
                "unit {} is outside the {}x{} map at ({}, {})",
                unit.id, self.width, self.height, unit.x, unit.y
            )));
        }
        if self.units.iter().any(|existing| existing.id == unit.id) {
            return Err(EngineError::new(format!("duplicate unit ID {}", unit.id)));
        }
        if self
            .units
            .iter()
            .any(|existing| existing.x == unit.x && existing.y == unit.y)
        {
            return Err(EngineError::new(format!(
                "two units occupy position ({}, {})",
                unit.x, unit.y
            )));
        }
        self.next_unit_id = self.next_unit_id.max(unit.id.saturating_add(1));
        self.units.push(unit);
        Ok(())
    }

    pub fn allocate_unit_id(&mut self) -> UnitId {
        let id = self.next_unit_id;
        self.next_unit_id = self.next_unit_id.saturating_add(1);
        id
    }

    pub fn next_unit_id(&self) -> UnitId {
        self.next_unit_id
    }

    pub fn terrain_at(&self, x: usize, y: usize) -> Option<u8> {
        self.index(x, y).map(|position| self.terrain[position])
    }

    pub fn set_terrain(&mut self, x: usize, y: usize, terrain: u8) -> Result<()> {
        let position = self.index(x, y).ok_or_else(|| {
            EngineError::new(format!("terrain position ({x}, {y}) is outside the map"))
        })?;
        self.terrain[position] = terrain;
        Ok(())
    }

    pub fn player(&self, id: i32) -> Option<&Player> {
        usize::try_from(id)
            .ok()
            .and_then(|index| self.players.get(index))
    }

    pub fn player_mut(&mut self, id: i32) -> Option<&mut Player> {
        usize::try_from(id)
            .ok()
            .and_then(|index| self.players.get_mut(index))
    }

    pub fn unit(&self, id: UnitId) -> Option<&Unit> {
        self.units.iter().find(|unit| unit.id == id)
    }

    pub fn unit_mut(&mut self, id: UnitId) -> Option<&mut Unit> {
        self.units.iter_mut().find(|unit| unit.id == id)
    }

    pub fn unit_at(&self, x: usize, y: usize) -> Option<&Unit> {
        self.units.iter().find(|unit| unit.x == x && unit.y == y)
    }

    pub fn remove_unit(&mut self, id: UnitId) -> Option<Unit> {
        self.units
            .iter()
            .position(|unit| unit.id == id)
            .map(|index| self.units.remove(index))
    }

    pub fn position(&self, x: usize, y: usize) -> Option<usize> {
        self.index(x, y)
    }

    pub fn coordinates(&self, position: usize) -> Option<(usize, usize)> {
        (position < self.terrain.len()).then(|| (position % self.width, position / self.width))
    }

    pub fn free(&self, x: usize, y: usize) -> bool {
        self.terrain_at(x, y) == Some(TERRAIN_NONE) && self.unit_at(x, y).is_none()
    }

    /// Returns flat row-major occupancy: `free[y * width + x]`.
    pub fn all_free(&self) -> Vec<bool> {
        self.terrain
            .iter()
            .enumerate()
            .map(|(position, terrain)| {
                *terrain == TERRAIN_NONE
                    && !self
                        .units
                        .iter()
                        .any(|unit| unit.position(self.width) == position)
            })
            .collect()
    }

    pub fn units_around(&self, x: usize, y: usize, range_x: usize, range_y: usize) -> Vec<&Unit> {
        self.units
            .iter()
            .filter(|unit| unit.x.abs_diff(x) <= range_x && unit.y.abs_diff(y) <= range_y)
            .collect()
    }

    pub fn units_in_rectangle(
        &self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
    ) -> Result<Vec<&Unit>> {
        if width == 0 || height == 0 {
            return Err(EngineError::new(
                "rectangle width and height must be at least one",
            ));
        }
        let right = x.saturating_add(width);
        let bottom = y.saturating_add(height);
        Ok(self
            .units
            .iter()
            .filter(|unit| x <= unit.x && unit.x < right && y <= unit.y && unit.y < bottom)
            .collect())
    }

    pub fn winner(&self) -> i32 {
        let mut unit_counts = vec![0usize; self.players.len()];
        for unit in &self.units {
            if let Ok(player) = usize::try_from(unit.player) {
                if let Some(count) = unit_counts.get_mut(player) {
                    *count += 1;
                }
            }
        }

        let mut winner = None;
        for (player, count) in unit_counts.into_iter().enumerate() {
            if count > 0 {
                if winner.is_some() {
                    return -1;
                }
                winner = Some(player as i32);
            }
        }
        winner.unwrap_or(-1)
    }

    pub fn gameover(&self) -> bool {
        self.units.iter().all(|unit| unit.player < 0) || self.winner() >= 0
    }

    /// Strong state comparison for parity checks, including unit identity and ownership.
    pub fn equivalent(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.terrain == other.terrain
            && self.players == other.players
            && self.units == other.units
    }

    fn index(&self, x: usize, y: usize) -> Option<usize> {
        (x < self.width && y < self.height).then(|| x + y * self.width)
    }
}

fn parse_attribute<T>(node: roxmltree::Node<'_, '_>, name: &str) -> Result<T>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    let value = node.attribute(name).ok_or_else(|| {
        EngineError::new(format!(
            "{} is missing attribute '{name}'",
            node.tag_name().name()
        ))
    })?;
    value.parse().map_err(|error| {
        EngineError::new(format!(
            "invalid '{name}' value '{value}' on {}: {error}",
            node.tag_name().name()
        ))
    })
}

pub(crate) fn decode_terrain(text: &str, expected_size: usize) -> Result<Vec<u8>> {
    let mut terrain = Vec::with_capacity(expected_size);
    if text.contains('A') || text.contains('B') {
        let bytes = text.as_bytes();
        let mut index = 0;
        while index < bytes.len() {
            let value = match bytes[index] {
                b'A' => TERRAIN_NONE,
                b'B' => TERRAIN_WALL,
                other => {
                    return Err(EngineError::new(format!(
                        "invalid compressed terrain marker '{}'",
                        char::from(other)
                    )))
                }
            };
            index += 1;
            let count_start = index;
            while index < bytes.len() && bytes[index].is_ascii_digit() {
                index += 1;
            }
            let count = if count_start == index {
                1
            } else {
                text[count_start..index].parse::<usize>().map_err(|error| {
                    EngineError::new(format!("invalid terrain run length: {error}"))
                })?
            };
            if count == 0 {
                return Err(EngineError::new("terrain run length must be positive"));
            }
            if terrain.len().saturating_add(count) > expected_size {
                return Err(EngineError::new("terrain expands beyond map dimensions"));
            }
            terrain.resize(terrain.len() + count, value);
        }
    } else {
        for byte in text.bytes() {
            match byte {
                b'0' => terrain.push(TERRAIN_NONE),
                b'1' => terrain.push(TERRAIN_WALL),
                other if other.is_ascii_whitespace() => {}
                other => {
                    return Err(EngineError::new(format!(
                        "invalid terrain value '{}'",
                        char::from(other)
                    )))
                }
            }
            if terrain.len() > expected_size {
                return Err(EngineError::new("terrain exceeds map dimensions"));
            }
        }
    }

    if terrain.len() != expected_size {
        return Err(EngineError::new(format!(
            "terrain has {} cells but map dimensions require {expected_size}",
            terrain.len()
        )));
    }
    Ok(terrain)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{UnitTypeTable, TERRAIN_WALL};

    #[test]
    fn parses_uncompressed_and_rle_terrain() {
        assert_eq!(decode_terrain("0011", 4).unwrap(), vec![0, 0, 1, 1]);
        assert_eq!(decode_terrain("A2B2", 4).unwrap(), vec![0, 0, 1, 1]);
        assert_eq!(decode_terrain("A3B", 4).unwrap(), vec![0, 0, 0, 1]);
    }

    #[test]
    fn loads_map_preserving_java_unit_order_and_ids() {
        let table = UnitTypeTable::new();
        let map_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("maps/8x8/basesWorkers8x8.xml");
        let state = PhysicalGameState::load(map_path, &table).unwrap();

        assert_eq!((state.width(), state.height()), (8, 8));
        assert_eq!(state.players(), &[Player::new(0, 5), Player::new(1, 5)]);
        assert_eq!(
            state.units().iter().map(|unit| unit.id).collect::<Vec<_>>(),
            vec![4, 5, 6, 7, 8, 9]
        );
        assert_eq!(state.next_unit_id(), 10);
        assert_eq!(
            state.units()[2].unit_type,
            table.unit_type_id_by_name("Base").unwrap()
        );
        assert!(state.terrain().iter().all(|tile| *tile == TERRAIN_NONE));
        assert_eq!(state.winner(), -1);
        assert!(!state.gameover());
    }

    #[test]
    fn rejects_bad_dimensions_terrain_and_duplicate_occupancy() {
        assert!(PhysicalGameState::new(0, 2).is_err());
        let table = UnitTypeTable::new();
        let malformed =
            "<map width=\"2\" height=\"2\"><terrain>000</terrain><players/><units/></map>";
        assert!(PhysicalGameState::from_xml(malformed, &table).is_err());

        let mut state = PhysicalGameState::new(2, 2).unwrap();
        state
            .add_unit(Unit::new(1, 0, table.unit_type(3).unwrap(), 0, 0, 0))
            .unwrap();
        assert!(state
            .add_unit(Unit::new(2, 1, table.unit_type(3).unwrap(), 0, 0, 0))
            .is_err());
        state.set_terrain(1, 1, TERRAIN_WALL).unwrap();
        assert_eq!(state.terrain_at(1, 1), Some(TERRAIN_WALL));
    }
}
