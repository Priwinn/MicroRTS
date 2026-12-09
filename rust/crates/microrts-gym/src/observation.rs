//! Gym-RTS observation encoding.
//!
//! Layout is `[y][x][channel]` (row-major), matching the `(h, w, c)` Gym
//! observation convention. The first 29 channels are the standard full
//! observation; partial observability appends two visibility channels.

use microrts::pgs::{TERRAIN_NONE, TERRAIN_WALL};
use microrts::state::GameState;

/// Number of channels for a full observation with the standard 7 unit types.
pub const FULL_CHANNELS: usize = 29;
/// Number of channels for a partial observation with the standard 7 unit types.
pub const PARTIAL_CHANNELS: usize = 31;

/// Channel offsets for a given number of unit types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObservationLayout {
    pub type_count: usize,
    pub channels: usize,
    pub action_offset: usize,
    pub terrain_offset: usize,
    pub visibility_offset: usize,
}

impl ObservationLayout {
    pub fn new(type_count: usize, partial_obs: bool) -> Self {
        let action_offset = 14 + type_count;
        let terrain_offset = action_offset + 6;
        let visibility_offset = terrain_offset + 2;
        let channels = visibility_offset + if partial_obs { 2 } else { 0 };
        Self {
            type_count,
            channels,
            action_offset,
            terrain_offset,
            visibility_offset,
        }
    }
}

/// Reusable observation buffer.
#[derive(Clone, Debug)]
pub struct Observation {
    pub data: Vec<u8>,
    pub height: usize,
    pub width: usize,
    pub channels: usize,
}

impl Observation {
    pub fn new(height: usize, width: usize, channels: usize) -> Self {
        Self {
            data: vec![0; height * width * channels],
            height,
            width,
            channels,
        }
    }

    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.height, self.width, self.channels)
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize, channel: usize) -> u8 {
        self.data[(y * self.width + x) * self.channels + channel]
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }

    pub fn fill_zero(&mut self) {
        self.data.fill(0);
    }
}

/// Writes the observation for `player` into `obs`.
///
/// Unit ownership is relative to the observer (`own` = channel 11,
/// `opponent` = channel 12). Terrain is channel 27 (free) / 28 (wall) for the
/// standard table. The two optional visibility channels are appended for
/// partial observability.
pub fn encode_observation(gs: &GameState, player: i32, partial_obs: bool, obs: &mut Observation) {
    let layout = ObservationLayout::new(gs.utt().unit_types.len(), partial_obs);
    debug_assert_eq!(layout.channels, obs.channels);
    obs.data.fill(0);

    let pgs = gs.pgs();
    let width = pgs.width() as usize;
    let height = pgs.height() as usize;
    debug_assert_eq!(width, obs.width);
    debug_assert_eq!(height, obs.height);
    let channels = obs.channels;

    // Terrain first; units only add their own planes.
    let terrain = pgs.terrain();
    for y in 0..height {
        for x in 0..width {
            let base = (y * width + x) * channels;
            let value = terrain[y * width + x];
            if value == TERRAIN_NONE {
                obs.data[base + layout.terrain_offset] = 1;
            } else if value == TERRAIN_WALL {
                obs.data[base + layout.terrain_offset + 1] = 1;
            }
        }
    }

    for unit in &pgs.units {
        if partial_obs && unit.player != player && !gs.observable_in_po(player, unit.x, unit.y) {
            continue;
        }
        let base = (unit.y as usize * width + unit.x as usize) * channels;

        // Hit-point bucket: 0, 1, 2, 3, >=4.
        let hp = unit.hitpoints.clamp(0, 4) as usize;
        obs.data[base + hp] = 1;

        // Resource bucket: 0, 1, 2, 3, >=4.
        let resources = unit.resources.clamp(0, 4) as usize;
        obs.data[base + 5 + resources] = 1;

        // Owner: none (10), own relative to observer (11), opponent (12).
        if unit.player >= 0 {
            let relative = (unit.player - player).rem_euclid(2) as usize;
            obs.data[base + 11 + relative] = 1;
        }

        // Unit type: none (13), then type_id + 1.
        let type_channel = 13 + unit.type_id + 1;
        if type_channel < layout.action_offset {
            obs.data[base + type_channel] = 1;
        }

        // Current action: none, move, harvest, return, produce, attack.
        if let Some(assignment) = gs.get_action_assignment(unit) {
            let action_type = assignment.action.action_type;
            if (0..6).contains(&action_type) {
                obs.data[base + layout.action_offset + action_type as usize] = 1;
            }
        }
    }

    if partial_obs {
        // The opponent-visibility plane is derived only from enemy units the
        // agent can actually see, so hidden units cannot leak through it.
        let visible_enemies: Vec<(i32, i32, i32)> = pgs
            .units
            .iter()
            .filter(|unit| {
                unit.player >= 0
                    && unit.player != player
                    && gs.observable_in_po(player, unit.x, unit.y)
            })
            .map(|unit| {
                let sight = gs.utt().unit_types[unit.type_id].sight_radius;
                (unit.x, unit.y, sight)
            })
            .collect();
        for y in 0..height {
            for x in 0..width {
                let base = (y * width + x) * channels;
                obs.data[base + layout.visibility_offset] =
                    u8::from(gs.observable_in_po(player, x as i32, y as i32));
                let enemy_visible = visible_enemies.iter().any(|(ux, uy, sight)| {
                    let dx = *ux - x as i32;
                    let dy = *uy - y as i32;
                    dx * dx + dy * dy <= sight * sight
                });
                obs.data[base + layout.visibility_offset + 1] = u8::from(enemy_visible);
            }
        }
    }

    // Partial visibility planes are fully written above.
}
