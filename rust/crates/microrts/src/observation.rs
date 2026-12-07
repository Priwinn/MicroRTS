//! Vector observations (`GameState.getVectorObservation` and
//! `PartiallyObservableGameState`).

use crate::state::GameState;
use std::ops::{Deref, DerefMut};

pub const NUM_VECTOR_OBSERVATION_FEATURE_MAPS: usize = 6;
pub const NUM_VECTOR_OBSERVATION_FEATURE_MAPS_PARTIAL_OBS: usize = 8;

pub type Observation = Vec<Vec<Vec<i32>>>;

impl GameState {
    /// Fully observable observation, indexed `[feature][y][x]`.
    pub fn get_vector_observation(&self, player: usize) -> Observation {
        assert!(player < 2, "player index out of range");
        let pgs = self.pgs();
        let height = pgs.height() as usize;
        let width = pgs.width() as usize;
        let mut obs = vec![vec![vec![0i32; width]; height]; NUM_VECTOR_OBSERVATION_FEATURE_MAPS];

        for u in &pgs.units {
            let x = u.x as usize;
            let y = u.y as usize;
            obs[0][y][x] = u.hitpoints;
            obs[1][y][x] = u.resources;
            if u.player >= 0 {
                obs[2][y][x] = ((u.player + player as i32) % 2) + 1;
            }
            obs[3][y][x] = u.type_id as i32 + 1;
            if let Some(a) = self.get_action_assignment(u) {
                obs[4][y][x] = a.action.action_type;
            }
        }
        for y in 0..height {
            for x in 0..width {
                obs[5][y][x] = pgs.terrain()[y * width + x];
            }
        }
        obs
    }
}

/// A partially observable game state. It owns a filtered copy of a `GameState`
/// and can still be used for stepping, just like the Java subclass.
#[derive(Debug)]
pub struct PartiallyObservableGameState {
    pub state: GameState,
    pub observer: i32,
}

impl PartiallyObservableGameState {
    pub fn new(gs: &GameState, player: i32) -> Self {
        let mut state = GameState {
            time: gs.time,
            pgs: std::sync::Arc::new(gs.pgs().clone_keeping_units()),
            utt: gs.utt_arc(),
            unit_actions: gs.unit_actions.clone(),
            unit_cancellation_counter: gs.unit_cancellation_counter,
        };

        let mut to_delete = Vec::new();
        for u in &state.pgs().units {
            if u.player != player && !state.observable_in_po(player, u.x, u.y) {
                to_delete.push(u.slot);
            }
        }
        for slot in to_delete {
            state.remove_unit(slot);
        }

        PartiallyObservableGameState {
            state,
            observer: player,
        }
    }

    pub fn observable(&self, x: i32, y: i32) -> bool {
        self.state.observable_in_po(self.observer, x, y)
    }

    /// Partial observation with eight feature maps, indexed `[feature][y][x]`.
    pub fn get_vector_observation(&self, player: usize) -> Observation {
        assert!(player < 2, "player index out of range");
        let gs = &self.state;
        let pgs = gs.pgs();
        let height = pgs.height() as usize;
        let width = pgs.width() as usize;
        let mut obs = vec![
            vec![vec![0i32; width]; height];
            NUM_VECTOR_OBSERVATION_FEATURE_MAPS_PARTIAL_OBS
        ];

        let mut friendly_units: Vec<(i32, i32, i32)> = Vec::new();
        let mut enemy_units: Vec<(i32, i32, i32)> = Vec::new();

        for u in &pgs.units {
            let x = u.x as usize;
            let y = u.y as usize;
            obs[0][y][x] = u.hitpoints;
            obs[1][y][x] = u.resources;
            if u.player >= 0 {
                obs[2][y][x] = ((u.player + player as i32) % 2) + 1;
                let radius = gs.utt().unit_types[u.type_id].sight_radius;
                if u.player == player as i32 {
                    friendly_units.push((u.x, u.y, radius));
                } else {
                    enemy_units.push((u.x, u.y, radius));
                }
            }
            obs[3][y][x] = u.type_id as i32 + 1;
            if let Some(a) = gs.get_action_assignment(u) {
                obs[4][y][x] = a.action.action_type;
            }
        }

        for y in 0..height {
            for x in 0..width {
                obs[5][y][x] = pgs.terrain()[y * width + x];
            }
        }

        let player_vis = calculate_visibility(&friendly_units, width, height);
        let opponent_vis = calculate_visibility(&enemy_units, width, height);
        obs[6] = player_vis;
        obs[7] = opponent_vis;
        obs
    }

    pub fn get_state(&self) -> &GameState {
        &self.state
    }
}

impl Clone for PartiallyObservableGameState {
    /// Java clones the fully observable state and constructs a new partial view.
    fn clone(&self) -> Self {
        PartiallyObservableGameState::new(&self.state.clone(), self.observer)
    }
}

impl Deref for PartiallyObservableGameState {
    type Target = GameState;

    fn deref(&self) -> &Self::Target {
        &self.state
    }
}

impl DerefMut for PartiallyObservableGameState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.state
    }
}

fn calculate_visibility(
    units: &[(i32, i32, i32)],
    width: usize,
    height: usize,
) -> Vec<Vec<i32>> {
    let mut visibility = vec![vec![0i32; width]; height];
    for (ux, uy, sight_radius) in units {
        let r2 = sight_radius * sight_radius;
        for dy in -*sight_radius..=*sight_radius {
            for dx in -*sight_radius..=*sight_radius {
                let x = *ux + dx;
                let y = *uy + dy;
                if x >= 0
                    && y >= 0
                    && (x as usize) < width
                    && (y as usize) < height
                    && dx * dx + dy * dy <= r2
                {
                    visibility[y as usize][x as usize] = 1;
                }
            }
        }
    }
    visibility
}

// Helpers are implemented as extension methods to keep the partial-state
// constructor readable while Unit remains a plain data structure.
impl GameState {
    pub fn observable_in_po(&self, observer: i32, x: i32, y: i32) -> bool {
        for u in &self.pgs().units {
            if u.player == observer {
                let dx = u.x - x;
                let dy = u.y - y;
                let sight = self.utt().unit_types[u.type_id].sight_radius;
                if dx * dx + dy * dy <= sight * sight {
                    return true;
                }
            }
        }
        false
    }
}
