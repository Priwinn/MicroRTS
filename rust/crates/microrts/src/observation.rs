//! Vector observations (`GameState.getVectorObservation` and
//! `PartiallyObservableGameState`).
//!
//! Java caches the observation arrays in the game state and fills them on every
//! call. Rust mirrors that with a `RefCell` cache and exposes a borrowing method
//! for zero-copy reads, plus an owned convenience method.

use crate::state::{GameState, ObservationCache};
use std::cell::{RefCell, RefMut};
use std::ops::{Deref, DerefMut};

pub const NUM_VECTOR_OBSERVATION_FEATURE_MAPS: usize = 6;
pub const NUM_VECTOR_OBSERVATION_FEATURE_MAPS_PARTIAL_OBS: usize = 8;

/// `[feature][y][x]`, the Java-compatible layout.
pub type Observation = Vec<Vec<Vec<i32>>>;

/// `[feature][y * width + x]`, the flat layout used by the fast observation
/// path (and by Hy4-Flash). This avoids the nested allocation pattern while
/// preserving exactly the same feature values.
pub type FlatObservation = Vec<Vec<i32>>;

fn zeros(features: usize, width: usize, height: usize) -> Observation {
    vec![vec![vec![0i32; width]; height]; features]
}

impl GameState {
    /// Fully observable observation, indexed `[feature][y][x]`. The returned
    /// value borrows the state's cache; clone it if an owned value is needed.
    pub fn get_vector_observation_ref(&self, player: usize) -> RefMut<'_, Observation> {
        assert!(player < 2, "player index out of range");
        let pgs = self.pgs();
        let width = pgs.width() as usize;
        let height = pgs.height() as usize;

        let cell = &self.vector_observation[player];
        let mut cache = cell.borrow_mut();
        let obs =
            cache.get_or_insert_with(|| zeros(NUM_VECTOR_OBSERVATION_FEATURE_MAPS, width, height));

        // Layer 5 is the terrain layer and is fully overwritten below, so only
        // the unit/action layers need clearing.
        for layer in &mut obs[..NUM_VECTOR_OBSERVATION_FEATURE_MAPS - 1] {
            for row in layer.iter_mut() {
                row.fill(0);
            }
        }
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
        let terrain = pgs.terrain();
        let wall = &mut obs[5];
        for y in 0..height {
            wall[y].copy_from_slice(&terrain[y * width..(y + 1) * width]);
        }

        RefMut::map(cache, |c| c.as_mut().unwrap())
    }

    /// Owned version of `get_vector_observation_ref`.
    pub fn get_vector_observation(&self, player: usize) -> Observation {
        self.get_vector_observation_ref(player).clone()
    }

    /// Fast flat observation: `[feature][y * width + x]`.
    ///
    /// This returns owned planes, but avoids the nested `Vec<Vec<i32>>` fills
    /// used by the Java-shaped API. The values are identical to
    /// `get_vector_observation`.
    pub fn get_vector_observation_flat(&self, player: usize) -> FlatObservation {
        assert!(player < 2, "player index out of range");
        let pgs = self.pgs();
        let width = pgs.width() as usize;
        let height = pgs.height() as usize;
        let cells = width * height;
        let mut obs = vec![vec![0i32; cells]; NUM_VECTOR_OBSERVATION_FEATURE_MAPS];

        for u in &pgs.units {
            let index = (u.x as usize) + (u.y as usize) * width;
            obs[0][index] = u.hitpoints;
            obs[1][index] = u.resources;
            if u.player >= 0 {
                obs[2][index] = ((u.player + player as i32) % 2) + 1;
            }
            obs[3][index] = u.type_id as i32 + 1;
            if let Some(a) = self.get_action_assignment(u) {
                obs[4][index] = a.action.action_type;
            }
        }
        obs[5].copy_from_slice(pgs.terrain());
        obs
    }
}

/// A partially observable game state. It owns a filtered copy of a `GameState`
/// and can still be used for stepping, just like the Java subclass.
#[derive(Debug)]
pub struct PartiallyObservableGameState {
    pub state: GameState,
    pub observer: i32,
    pub vector_observation: ObservationCache,
}

impl PartiallyObservableGameState {
    pub fn new(gs: &GameState, player: i32) -> Self {
        let mut state = GameState {
            time: gs.time,
            pgs: std::sync::Arc::new(gs.pgs().clone_keeping_units()),
            utt: gs.utt_arc(),
            unit_actions: gs.unit_actions.clone(),
            unit_cancellation_counter: gs.unit_cancellation_counter,
            vector_observation: [RefCell::new(None), RefCell::new(None)],
            observer: Some(player),
        };

        // Java's POGS constructor removes every hidden unit (and its assignment)
        // from the cloned state. Retain in place instead of calling
        // `remove_unit` once per hidden unit, which shifted the unit vector and
        // rescanned the assignment list each time.
        let pgs = std::sync::Arc::make_mut(&mut state.pgs);
        pgs.units
            .retain(|u| u.player == player || gs.observable_in_po(player, u.x, u.y));
        let pgs = &state.pgs;
        state
            .unit_actions
            .retain(|assignment| pgs.index_of_slot(assignment.slot).is_some());

        PartiallyObservableGameState {
            state,
            observer: player,
            vector_observation: [RefCell::new(None), RefCell::new(None)],
        }
    }

    pub fn observable(&self, x: i32, y: i32) -> bool {
        self.state.observable_in_po(self.observer, x, y)
    }

    /// Partial observation with eight feature maps, indexed `[feature][y][x]`.
    pub fn get_vector_observation_ref(&self, player: usize) -> RefMut<'_, Observation> {
        assert!(player < 2, "player index out of range");
        let gs = &self.state;
        let pgs = gs.pgs();
        let height = pgs.height() as usize;
        let width = pgs.width() as usize;

        let cell = &self.vector_observation[player];
        let mut cache = cell.borrow_mut();
        let obs = cache.get_or_insert_with(|| {
            zeros(
                NUM_VECTOR_OBSERVATION_FEATURE_MAPS_PARTIAL_OBS,
                width,
                height,
            )
        });
        // Layers 5 (terrain), 6 and 7 (visibility) are fully replaced below.
        for layer in &mut obs[..5] {
            for row in layer.iter_mut() {
                row.fill(0);
            }
        }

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

        let terrain = pgs.terrain();
        let wall = &mut obs[5];
        for y in 0..height {
            wall[y].copy_from_slice(&terrain[y * width..(y + 1) * width]);
        }

        fill_visibility_rows(&mut obs[6], &friendly_units, width, height);
        fill_visibility_rows(&mut obs[7], &enemy_units, width, height);

        RefMut::map(cache, |c| c.as_mut().unwrap())
    }

    pub fn get_vector_observation(&self, player: usize) -> Observation {
        self.get_vector_observation_ref(player).clone()
    }

    /// Fast flat partial observation: `[feature][y * width + x]`.
    pub fn get_vector_observation_flat(&self, player: usize) -> FlatObservation {
        assert!(player < 2, "player index out of range");
        let gs = &self.state;
        let pgs = gs.pgs();
        let width = pgs.width() as usize;
        let height = pgs.height() as usize;
        let cells = width * height;
        let mut obs = vec![vec![0i32; cells]; NUM_VECTOR_OBSERVATION_FEATURE_MAPS_PARTIAL_OBS];
        let mut friendly_units: Vec<(i32, i32, i32)> = Vec::new();
        let mut enemy_units: Vec<(i32, i32, i32)> = Vec::new();

        for u in &pgs.units {
            let index = (u.x as usize) + (u.y as usize) * width;
            obs[0][index] = u.hitpoints;
            obs[1][index] = u.resources;
            if u.player >= 0 {
                obs[2][index] = ((u.player + player as i32) % 2) + 1;
                let radius = gs.utt().unit_types[u.type_id].sight_radius;
                if u.player == player as i32 {
                    friendly_units.push((u.x, u.y, radius));
                } else {
                    enemy_units.push((u.x, u.y, radius));
                }
            }
            obs[3][index] = u.type_id as i32 + 1;
            if let Some(a) = gs.get_action_assignment(u) {
                obs[4][index] = a.action.action_type;
            }
        }
        obs[5].copy_from_slice(pgs.terrain());
        // Fill the two visibility planes in place instead of replacing them
        // with freshly allocated row vectors on every call.
        fill_visibility_flat(&mut obs[6], &friendly_units, width, height);
        fill_visibility_flat(&mut obs[7], &enemy_units, width, height);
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

fn fill_visibility_rows(
    rows: &mut [Vec<i32>],
    units: &[(i32, i32, i32)],
    width: usize,
    height: usize,
) {
    for row in rows.iter_mut() {
        row.fill(0);
    }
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
                    rows[y as usize][x as usize] = 1;
                }
            }
        }
    }
}

fn fill_visibility_flat(
    visibility: &mut [i32],
    units: &[(i32, i32, i32)],
    width: usize,
    height: usize,
) {
    visibility.fill(0);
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
                    visibility[(y as usize) * width + x as usize] = 1;
                }
            }
        }
    }
}

// Helper used by the partial-state constructor while `Unit` stays a plain data
// structure.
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
