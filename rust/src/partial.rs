//! `rts.PartiallyObservableGameState` — a view that hides units outside the
//! observer's combined sight radius.

use crate::engine::{GameState, PhysicalGameState};

/// Mirrors Java's eight feature maps.
pub const NUM_PARTIAL_FEATURE_MAPS: usize = 8;

#[derive(Clone, Debug)]
pub struct PartiallyObservableGameState {
    pub gs: GameState,
    pub observer: i32,
}

impl PartiallyObservableGameState {
    /// Java builds the view with `cloneKeepingUnits` (shared unit objects),
    /// copies the assignments, then removes invisible non-owned units. Rust
    /// deep-clones the units instead; the observable state is identical.
    pub fn new(gs: &GameState, observer: i32) -> Self {
        let mut view = gs.clone();
        let unseen: Vec<usize> = view
            .pgs
            .order
            .iter()
            .copied()
            .filter(|&slot| {
                let unit = &view.pgs.units[slot];
                unit.player != observer && !observable_in(&view.pgs, &view.utt, observer, unit.x, unit.y)
            })
            .collect();
        for slot in unseen {
            view.remove_unit(slot);
        }
        Self {
            gs: view,
            observer,
        }
    }

    pub fn observable(&self, x: i32, y: i32) -> bool {
        observable_in(&self.gs.pgs, &self.gs.utt, self.observer, x, y)
    }

    /// `getVectorObservation(player)` with 8 planes: hp, resources, owner,
    /// type+1, action type, walls, friendly visibility, enemy visibility.
    pub fn vector_observation(&self, player: usize) -> [Vec<i32>; 8] {
        let size = (self.gs.pgs.width * self.gs.pgs.height) as usize;
        let mut planes: [Vec<i32>; 8] = std::array::from_fn(|_| vec![0; size]);
        let mut friendly: Vec<(i32, i32, i32)> = Vec::new();
        let mut enemy: Vec<(i32, i32, i32)> = Vec::new();

        for &slot in &self.gs.pgs.order {
            let unit = &self.gs.pgs.units[slot];
            let index = (unit.x + unit.y * self.gs.pgs.width) as usize;
            planes[0][index] = unit.hitpoints;
            planes[1][index] = unit.resources;
            if unit.player >= 0 {
                planes[2][index] = ((unit.player + player as i32) % 2) + 1;
                let radius = self.gs.utt.unit_types[unit.type_id].sight_radius;
                if unit.player == player as i32 {
                    friendly.push((unit.x, unit.y, radius));
                } else {
                    enemy.push((unit.x, unit.y, radius));
                }
            }
            planes[3][index] = unit.type_id as i32 + 1;
            if let Some(action) = self.gs.get_unit_action(slot) {
                planes[4][index] = action.type_;
            }
        }

        planes[5].copy_from_slice(
            &self.gs.pgs.terrain[..size].iter().map(|&v| v as i32).collect::<Vec<_>>(),
        );
        let (friendly_visibility, enemy_visibility) = calculate_visibility(
            &friendly,
            &enemy,
            self.gs.pgs.width,
            self.gs.pgs.height,
        );
        planes[6].copy_from_slice(&friendly_visibility);
        planes[7].copy_from_slice(&enemy_visibility);
        planes
    }
}

fn observable_in(pgs: &PhysicalGameState, utt: &crate::types::UnitTypeTable, observer: i32, x: i32, y: i32) -> bool {
    for &slot in &pgs.order {
        let unit = &pgs.units[slot];
        if unit.player == observer {
            let radius = utt.unit_types[unit.type_id].sight_radius;
            let dx = unit.x - x;
            let dy = unit.y - y;
            if dx * dx + dy * dy <= radius * radius {
                return true;
            }
        }
    }
    false
}

fn calculate_visibility(
    friendly: &[(i32, i32, i32)],
    enemy: &[(i32, i32, i32)],
    width: i32,
    height: i32,
) -> (Vec<i32>, Vec<i32>) {
    let mut result = (vec![0i32; (width * height) as usize], vec![0i32; (width * height) as usize]);
    for (units, visibility) in [(friendly, &mut result.0), (enemy, &mut result.1)] {
        for &(ux, uy, radius) in units {
            let radius_squared = radius * radius;
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    let x = ux + dx;
                    let y = uy + dy;
                    if x >= 0 && x < width && y >= 0 && y < height && dx * dx + dy * dy <= radius_squared {
                        visibility[(x + y * width) as usize] = 1;
                    }
                }
            }
        }
    }
    result
}
