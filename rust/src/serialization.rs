use serde_json::{json, Map, Value};

use crate::{
    action::{
        Direction, TYPE_ATTACK_LOCATION, TYPE_HARVEST, TYPE_MOVE, TYPE_NONE, TYPE_PRODUCE,
        TYPE_RETURN,
    },
    game_state::UnitActionAssignment,
    EngineError, GameState, PhysicalGameState, Player, PlayerAction, Result, Unit, UnitAction,
    UnitTypeTable,
};

impl PhysicalGameState {
    /// Loads a map/state JSON object using the Java field names.
    pub fn from_json(input: &str, unit_types: &UnitTypeTable) -> Result<Self> {
        let value: Value = serde_json::from_str(input)
            .map_err(|error| EngineError::new(format!("invalid game-state JSON: {error}")))?;
        Self::from_json_value(&value, unit_types)
    }

    pub fn from_json_value(value: &Value, unit_types: &UnitTypeTable) -> Result<Self> {
        let fields = object(value, "physical game state")?;
        let width = unsigned_field(fields, "width", 8)? as usize;
        let height = unsigned_field(fields, "height", 8)? as usize;
        let cell_count = width
            .checked_mul(height)
            .ok_or_else(|| EngineError::new("map dimensions overflow"))?;
        let terrain_string = string_field(fields, "terrain")?;
        let terrain = crate::physical_game_state::decode_terrain(terrain_string, cell_count)?;

        let mut state = PhysicalGameState::new(width, height)?;
        for (position, tile) in terrain.into_iter().enumerate() {
            state.set_terrain(position % width, position / width, tile)?;
        }

        let players = array_field(fields, "players")?;
        for player_value in players {
            let player_fields = object(player_value, "player")?;
            state.add_player(Player::new(
                signed_field(player_fields, "ID", None)?,
                signed_field(player_fields, "resources", Some(0))?,
            ))?;
        }

        let units = array_field(fields, "units")?;
        for unit_value in units {
            let unit_fields = object(unit_value, "unit")?;
            let name = string_field(unit_fields, "type")?;
            let type_id = unit_types
                .unit_type_id_by_name(name)
                .ok_or_else(|| UnitTypeTable::unknown_type_error(name))?;
            let definition = unit_types
                .unit_type(type_id)
                .expect("unit type ID was looked up from this table");
            let mut parsed = Unit::new(
                unsigned_field(unit_fields, "ID", 0)?,
                signed_field(unit_fields, "player", Some(-1))?,
                definition,
                unsigned_field(unit_fields, "x", 0)? as usize,
                unsigned_field(unit_fields, "y", 0)? as usize,
                signed_field(unit_fields, "resources", Some(0))?,
            );
            parsed.hit_points = signed_field(unit_fields, "hitpoints", Some(1))?;
            state.add_unit(parsed)?;
        }
        Ok(state)
    }

    pub fn to_json(&self, unit_types: &UnitTypeTable) -> Result<String> {
        self.to_json_with_options(unit_types, true, false)
    }

    pub fn to_json_with_options(
        &self,
        unit_types: &UnitTypeTable,
        include_constants: bool,
        compress_terrain: bool,
    ) -> Result<String> {
        serde_json::to_string(&self.to_json_value(
            unit_types,
            include_constants,
            compress_terrain,
        )?)
        .map_err(|error| EngineError::new(format!("failed to serialize physical state: {error}")))
    }

    pub(crate) fn to_json_value(
        &self,
        unit_types: &UnitTypeTable,
        include_constants: bool,
        compress_terrain: bool,
    ) -> Result<Value> {
        let mut object = Map::new();
        if include_constants {
            object.insert("width".to_owned(), json!(self.width()));
            object.insert("height".to_owned(), json!(self.height()));
            let terrain = if compress_terrain {
                compress_terrain_runs(self.terrain())
            } else {
                self.terrain()
                    .iter()
                    .map(|tile| char::from(b'0' + *tile))
                    .collect()
            };
            object.insert("terrain".to_owned(), json!(terrain));
        }

        let players: Vec<_> = self
            .players()
            .iter()
            .map(|player| json!({ "ID": player.id, "resources": player.resources }))
            .collect();
        let units = self
            .units()
            .iter()
            .map(|unit| {
                let name = unit_types
                    .unit_type(unit.unit_type)
                    .ok_or_else(|| EngineError::new("unit has an unknown type"))?
                    .name
                    .clone();
                Ok(json!({
                    "type": name,
                    "ID": unit.id,
                    "player": unit.player,
                    "x": unit.x,
                    "y": unit.y,
                    "resources": unit.resources,
                    "hitpoints": unit.hit_points
                }))
            })
            .collect::<Result<Vec<_>>>()?;
        object.insert("players".to_owned(), json!(players));
        object.insert("units".to_owned(), json!(units));
        Ok(Value::Object(object))
    }
}

impl UnitAction {
    pub fn from_json(input: &str, unit_types: &UnitTypeTable) -> Result<Self> {
        let value: Value = serde_json::from_str(input)
            .map_err(|error| EngineError::new(format!("invalid unit-action JSON: {error}")))?;
        Self::from_json_value(&value, unit_types)
    }

    pub fn from_json_value(value: &Value, unit_types: &UnitTypeTable) -> Result<Self> {
        let action = object(value, "unit action")?;
        let action_type = signed_field(action, "type", Some(TYPE_NONE))?;
        let parameter = signed_field(action, "parameter", Some(-1))?;
        match action_type {
            TYPE_NONE => Ok(Self::None {
                duration: parameter,
            }),
            TYPE_MOVE => Ok(Self::Move {
                direction: parse_direction(parameter)?,
            }),
            TYPE_HARVEST => Ok(Self::Harvest {
                direction: parse_direction(parameter)?,
            }),
            TYPE_RETURN => Ok(Self::Return {
                direction: parse_direction(parameter)?,
            }),
            TYPE_PRODUCE => {
                let name = string_field(action, "unitType")?;
                let unit_type = unit_types
                    .unit_type_id_by_name(name)
                    .ok_or_else(|| UnitTypeTable::unknown_type_error(name))?;
                Ok(Self::Produce {
                    direction: parse_direction(parameter)?,
                    unit_type,
                })
            }
            TYPE_ATTACK_LOCATION => Ok(Self::AttackLocation {
                x: unsigned_field(action, "x", 0)? as usize,
                y: unsigned_field(action, "y", 0)? as usize,
            }),
            other => Err(EngineError::new(format!(
                "unknown unit action type {other}"
            ))),
        }
    }

    pub fn to_json_value(&self, unit_types: &UnitTypeTable) -> Result<Value> {
        let mut object = Map::new();
        object.insert("type".to_owned(), json!(self.action_type()));
        match self {
            Self::None { duration } => {
                if *duration != -1 {
                    object.insert("parameter".to_owned(), json!(duration));
                }
            }
            Self::Move { direction } | Self::Harvest { direction } | Self::Return { direction } => {
                object.insert("parameter".to_owned(), json!(direction.java_value()));
            }
            Self::Produce {
                direction,
                unit_type,
            } => {
                let name = unit_types
                    .unit_type(*unit_type)
                    .ok_or_else(|| EngineError::new(format!("unknown unit type id {unit_type}")))?
                    .name
                    .clone();
                object.insert("parameter".to_owned(), json!(direction.java_value()));
                object.insert("unitType".to_owned(), json!(name));
            }
            Self::AttackLocation { x, y } => {
                object.insert("x".to_owned(), json!(x));
                object.insert("y".to_owned(), json!(y));
            }
        }
        Ok(Value::Object(object))
    }

    pub fn to_json(&self, unit_types: &UnitTypeTable) -> Result<String> {
        serde_json::to_string(&self.to_json_value(unit_types)?)
            .map_err(|error| EngineError::new(format!("failed to serialize unit action: {error}")))
    }
}

impl PlayerAction {
    pub fn from_json(input: &str, state: &GameState) -> Result<Self> {
        let value: Value = serde_json::from_str(input)
            .map_err(|error| EngineError::new(format!("invalid player-action JSON: {error}")))?;
        Self::from_json_value(&value, state)
    }

    pub fn from_json_value(value: &Value, state: &GameState) -> Result<Self> {
        let entries = value
            .as_array()
            .ok_or_else(|| EngineError::new("player action must be a JSON array"))?;
        let mut player_action = PlayerAction::new();
        for entry in entries {
            let object = object(entry, "player action entry")?;
            let unit_id = unsigned_field(object, "unitID", 0)?;
            if state.unit(unit_id).is_none() {
                return Err(EngineError::new(format!(
                    "player action references missing unit {unit_id}"
                )));
            }
            let action = object
                .get("unitAction")
                .ok_or_else(|| EngineError::new("player action entry is missing unitAction"))?;
            player_action.add_unit_action(
                unit_id,
                UnitAction::from_json_value(action, state.unit_type_table())?,
            );
        }
        Ok(player_action)
    }

    pub fn to_json(&self, unit_types: &UnitTypeTable) -> Result<String> {
        let entries = self
            .actions
            .iter()
            .map(|(unit_id, action)| {
                Ok(json!({
                    "unitID": unit_id,
                    "unitAction": action.to_json_value(unit_types)?
                }))
            })
            .collect::<Result<Vec<_>>>()?;
        serde_json::to_string(&entries).map_err(|error| {
            EngineError::new(format!("failed to serialize player action: {error}"))
        })
    }
}

impl GameState {
    pub fn from_json(input: &str, unit_types: UnitTypeTable) -> Result<Self> {
        let value: Value = serde_json::from_str(input)
            .map_err(|error| EngineError::new(format!("invalid game-state JSON: {error}")))?;
        Self::from_json_value(&value, unit_types)
    }

    pub fn from_json_value(value: &Value, unit_types: UnitTypeTable) -> Result<Self> {
        let fields = object(value, "game state")?;
        let physical_state = fields
            .get("pgs")
            .ok_or_else(|| EngineError::new("game state is missing pgs"))?;
        let physical_state = PhysicalGameState::from_json_value(physical_state, &unit_types)?;
        let mut game_state = GameState::new(physical_state, unit_types);
        game_state.set_time_for_loading(signed_field(fields, "time", Some(0))?);

        if let Some(actions) = fields.get("actions") {
            let actions = actions
                .as_array()
                .ok_or_else(|| EngineError::new("game-state actions must be a JSON array"))?;
            for entry in actions {
                let assignment = object(entry, "unit action assignment")?;
                let unit_id = unsigned_field(assignment, "ID", 0)?;
                let time = signed_field(assignment, "time", Some(0))?;
                let action_value = assignment
                    .get("action")
                    .ok_or_else(|| EngineError::new("unit action assignment is missing action"))?;
                let action =
                    UnitAction::from_json_value(action_value, game_state.unit_type_table())?;
                game_state.add_assignment_for_loading(UnitActionAssignment {
                    unit_id,
                    action,
                    time,
                })?;
            }
        }
        Ok(game_state)
    }

    pub fn to_json(&self) -> Result<String> {
        self.to_json_with_options(true, false)
    }

    pub fn to_json_with_options(
        &self,
        include_constants: bool,
        compress_terrain: bool,
    ) -> Result<String> {
        let physical_state = self.physical_game_state().to_json_value(
            self.unit_type_table(),
            include_constants,
            compress_terrain,
        )?;
        let mut actions = Vec::with_capacity(self.unit_action_assignments().len());
        for assignment in self.unit_action_assignments() {
            actions.push(json!({
                "ID": assignment.unit_id,
                "time": assignment.time,
                "action": assignment.action.to_json_value(self.unit_type_table())?
            }));
        }
        serde_json::to_string(&json!({
            "time": self.time(),
            "pgs": physical_state,
            "actions": actions
        }))
        .map_err(|error| EngineError::new(format!("failed to serialize game state: {error}")))
    }
}

fn object<'a>(value: &'a Value, description: &str) -> Result<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| EngineError::new(format!("{description} must be a JSON object")))
}

fn array_field<'a>(object: &'a Map<String, Value>, key: &str) -> Result<&'a [Value]> {
    object
        .get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| EngineError::new(format!("missing or invalid '{key}' array")))
}

fn string_field<'a>(object: &'a Map<String, Value>, key: &str) -> Result<&'a str> {
    object
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| EngineError::new(format!("missing or invalid '{key}' string")))
}

fn unsigned_field(object: &Map<String, Value>, key: &str, default: u64) -> Result<u64> {
    match object.get(key) {
        Some(value) => value
            .as_u64()
            .ok_or_else(|| EngineError::new(format!("invalid unsigned '{key}' value"))),
        None => Ok(default),
    }
}

fn signed_field(object: &Map<String, Value>, key: &str, default: Option<i32>) -> Result<i32> {
    match object.get(key) {
        Some(value) => value
            .as_i64()
            .and_then(|value| i32::try_from(value).ok())
            .ok_or_else(|| EngineError::new(format!("invalid signed '{key}' value"))),
        None => default.ok_or_else(|| EngineError::new(format!("missing '{key}' value"))),
    }
}

fn parse_direction(value: i32) -> Result<Direction> {
    Direction::from_java(value)
        .ok_or_else(|| EngineError::new(format!("invalid direction value {value}")))
}

fn compress_terrain_runs(terrain: &[u8]) -> String {
    let mut compressed = String::new();
    let mut start = 0;
    while start < terrain.len() {
        let value = terrain[start];
        let mut end = start + 1;
        while end < terrain.len() && terrain[end] == value {
            end += 1;
        }
        compressed.push(if value == 0 { 'A' } else { 'B' });
        let count = end - start;
        if count > 1 {
            compressed.push_str(&count.to_string());
        }
        start = end;
    }
    compressed
}

#[cfg(test)]
mod tests {
    use crate::{
        Direction, GameState, PhysicalGameState, Player, PlayerAction, Unit, UnitAction,
        UnitTypeTable,
    };

    #[test]
    fn game_state_json_round_trip_preserves_map_units_and_active_actions() {
        let unit_types = UnitTypeTable::new();
        let worker = unit_types.unit_type_by_name("Worker").unwrap();
        let mut pgs = PhysicalGameState::new(4, 3).unwrap();
        pgs.add_player(Player::new(0, 7)).unwrap();
        pgs.add_player(Player::new(1, 2)).unwrap();
        pgs.add_unit(Unit::new(7, 0, worker, 1, 1, 0)).unwrap();
        let mut state = GameState::new(pgs, unit_types.clone());
        let mut action = PlayerAction::new();
        action.add_unit_action(
            7,
            UnitAction::Move {
                direction: Direction::Right,
            },
        );
        state.issue_safe(&mut action).unwrap();
        state.cycle().unwrap();

        let encoded = state.to_json_with_options(true, true).unwrap();
        let decoded = GameState::from_json(&encoded, unit_types).unwrap();
        assert!(state.equivalent(&decoded));
        assert_eq!(decoded.time(), 1);
        assert_eq!(decoded.unit_action(7), state.unit_action(7));
    }

    #[test]
    fn unit_and_player_action_json_use_java_wire_field_names() {
        let table = UnitTypeTable::new();
        let action = UnitAction::Produce {
            direction: Direction::Left,
            unit_type: table.unit_type_id_by_name("Worker").unwrap(),
        };
        let json = action.to_json(&table).unwrap();
        assert!(json.contains("\"type\":4"));
        assert!(json.contains("\"parameter\":3"));
        assert!(json.contains("\"unitType\":\"Worker\""));
        assert_eq!(UnitAction::from_json(&json, &table).unwrap(), action);

        let pgs = PhysicalGameState::new(2, 2).unwrap();
        let state = GameState::new(pgs, table.clone());
        let mut pa = PlayerAction::new();
        pa.add_unit_action(44, UnitAction::None { duration: 10 });
        let wire = pa.to_json(&table).unwrap();
        assert!(wire.contains("\"unitID\":44"));
        assert!(PlayerAction::from_json(&wire, &state).is_err());
    }

    #[test]
    fn compressed_terrain_round_trips_single_cell_runs() {
        let table = UnitTypeTable::new();
        let mut pgs = PhysicalGameState::new(3, 1).unwrap();
        pgs.set_terrain(1, 0, 1).unwrap();
        let encoded = pgs.to_json_with_options(&table, true, true).unwrap();
        let decoded = PhysicalGameState::from_json(&encoded, &table).unwrap();
        assert_eq!(decoded.terrain(), &[0, 1, 0]);
    }
}
