use std::ops::Deref;

use crate::{EngineError, GameState, Result};

/// Feature maps in `[feature][y][x]` order, matching Java's vector observation.
pub type VectorObservation = Vec<Vec<Vec<i32>>>;

/// State filtered to the cells currently visible to one player.
#[derive(Clone, Debug)]
pub struct PartiallyObservableGameState {
    state: GameState,
    observer: i32,
}

impl PartiallyObservableGameState {
    pub fn new(game_state: &GameState, observer: i32) -> Result<Self> {
        if game_state.physical_game_state().player(observer).is_none() {
            return Err(EngineError::new(format!(
                "unknown observer player {observer}"
            )));
        }
        let mut partial = Self {
            state: game_state.clone(),
            observer,
        };
        let hidden: Vec<_> = partial
            .state
            .units()
            .iter()
            .filter(|unit| unit.player != observer && !partial.observable(unit.x, unit.y))
            .map(|unit| unit.id)
            .collect();
        for unit_id in hidden {
            partial.state.remove_unit(unit_id);
        }
        Ok(partial)
    }

    pub fn observer(&self) -> i32 {
        self.observer
    }

    pub fn game_state(&self) -> &GameState {
        &self.state
    }

    pub fn into_game_state(self) -> GameState {
        self.state
    }

    pub fn observable(&self, x: usize, y: usize) -> bool {
        self.state.units().iter().any(|unit| {
            if unit.player != self.observer {
                return false;
            }
            let Some(unit_type) = self.state.unit_type_table().unit_type(unit.unit_type) else {
                return false;
            };
            let dx = unit.x as i64 - x as i64;
            let dy = unit.y as i64 - y as i64;
            let radius = unit_type.sight_radius as i64;
            dx * dx + dy * dy <= radius * radius
        })
    }

    /// Builds the Java-compatible eight-layer partially observable feature tensor.
    pub fn vector_observation(&self, player: usize) -> Result<VectorObservation> {
        if player > 1 {
            return Err(EngineError::new(
                "vector observations support the two-player rules table",
            ));
        }
        let pgs = self.state.physical_game_state();
        let width = pgs.width();
        let height = pgs.height();
        let mut observation = vec![vec![vec![0; width]; height]; 8];
        let mut friendly_units = Vec::new();
        let mut enemy_units = Vec::new();

        for unit in pgs.units() {
            observation[0][unit.y][unit.x] = unit.hit_points;
            observation[1][unit.y][unit.x] = unit.resources;
            if unit.player >= 0 {
                observation[2][unit.y][unit.x] = ((unit.player + player as i32) % 2) + 1;
                let unit_type = self
                    .state
                    .unit_type_table()
                    .unit_type(unit.unit_type)
                    .ok_or_else(|| EngineError::new("unit has an unknown type"))?;
                let target = if unit.player == player as i32 {
                    &mut friendly_units
                } else {
                    &mut enemy_units
                };
                target.push((unit.x, unit.y, unit_type.sight_radius));
            }
            observation[3][unit.y][unit.x] = unit.unit_type as i32 + 1;
            if let Some(action) = self.state.unit_action(unit.id) {
                observation[4][unit.y][unit.x] = action.action_type();
            }
        }

        for (y, row) in observation[5].iter_mut().enumerate() {
            for (x, cell) in row.iter_mut().enumerate() {
                *cell = pgs.terrain()[y * width + x] as i32;
            }
        }

        calculate_visibility(&friendly_units, &mut observation[6]);
        calculate_visibility(&enemy_units, &mut observation[7]);
        Ok(observation)
    }
}

impl Deref for PartiallyObservableGameState {
    type Target = GameState;

    fn deref(&self) -> &Self::Target {
        &self.state
    }
}

fn calculate_visibility(units: &[(usize, usize, i32)], visibility: &mut [Vec<i32>]) {
    for (unit_x, unit_y, sight_radius) in units {
        let radius = *sight_radius as i64;
        let radius_squared = radius * radius;
        for (y, row) in visibility.iter_mut().enumerate() {
            for (x, cell) in row.iter_mut().enumerate() {
                let dx = *unit_x as i64 - x as i64;
                let dy = *unit_y as i64 - y as i64;
                if dx * dx + dy * dy <= radius_squared {
                    *cell = 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{GameState, PhysicalGameState, Player, Unit, UnitTypeTable};

    use super::PartiallyObservableGameState;

    fn state() -> GameState {
        let unit_types = UnitTypeTable::new();
        let worker = unit_types.unit_type_by_name("Worker").unwrap();
        let resource = unit_types.unit_type_by_name("Resource").unwrap();
        let mut pgs = PhysicalGameState::new(8, 8).unwrap();
        pgs.add_player(Player::new(0, 0)).unwrap();
        pgs.add_player(Player::new(1, 0)).unwrap();
        pgs.add_unit(Unit::new(0, 0, worker, 1, 1, 0)).unwrap();
        pgs.add_unit(Unit::new(1, 1, worker, 3, 1, 0)).unwrap();
        pgs.add_unit(Unit::new(2, 1, worker, 7, 7, 0)).unwrap();
        pgs.add_unit(Unit::new(3, -1, resource, 2, 2, 10)).unwrap();
        GameState::new(pgs, unit_types)
    }

    #[test]
    fn partial_state_hides_distant_enemies_but_retains_neutral_resources() {
        let full = state();
        let partial = PartiallyObservableGameState::new(&full, 0).unwrap();
        assert!(partial.unit(1).is_some());
        assert!(partial.unit(2).is_none());
        assert!(partial.unit(3).is_some());
        assert!(partial.observable(4, 1));
        assert!(!partial.observable(5, 2));
        assert!(
            full.unit(2).is_some(),
            "filtering must not mutate the source state"
        );
    }

    #[test]
    fn partial_vector_observation_matches_java_feature_layer_order() {
        let full = state();
        let partial = PartiallyObservableGameState::new(&full, 0).unwrap();
        let observation = partial.vector_observation(0).unwrap();
        assert_eq!(observation.len(), 8);
        assert_eq!(observation[0][1][1], 1);
        assert_eq!(observation[2][1][1], 1);
        assert_eq!(observation[2][1][3], 2);
        assert_eq!(observation[3][1][1], 4);
        assert_eq!(observation[1][2][2], 10);
        assert_eq!(observation[3][2][2], 1);
        assert_eq!(observation[6][1][4], 1);
        assert_eq!(observation[7][1][5], 1);
        assert_eq!(observation[7][7][7], 0);
    }
}
