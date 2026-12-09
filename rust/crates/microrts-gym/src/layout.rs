//! Action layout shared by the mask encoder and action decoder.

use microrts::units::UnitTypeTable;

pub const ACTION_TYPE_COUNT: usize = 6;
const MOVE_COUNT: usize = 4;
const HARVEST_COUNT: usize = 4;
const RETURN_COUNT: usize = 4;
const PRODUCE_DIR_COUNT: usize = 4;

/// Component layout for the per-cell multi-discrete action.
///
/// The components are:
/// `[action_type(6), move(4), harvest(4), return(4), produce_dir(4),
/// produce_type(n), attack((2r+1)^2)]`.
#[derive(Clone, Debug)]
pub struct ActionLayout {
    pub dims: [usize; 7],
    pub action_dim: usize,
    pub attack_range: i32,
    pub attack_side: usize,
    pub type_offset: usize,
    pub move_offset: usize,
    pub harvest_offset: usize,
    pub return_offset: usize,
    pub produce_dir_offset: usize,
    pub produce_type_offset: usize,
    pub attack_offset: usize,
}

impl ActionLayout {
    pub fn new(utt: &UnitTypeTable) -> Self {
        let produce_types = utt.unit_types.len();
        let attack_range = utt.max_attack_range();
        let attack_side = (2 * attack_range + 1) as usize;
        let dims = [
            ACTION_TYPE_COUNT,
            MOVE_COUNT,
            HARVEST_COUNT,
            RETURN_COUNT,
            PRODUCE_DIR_COUNT,
            produce_types,
            attack_side * attack_side,
        ];
        let type_offset = 0;
        let move_offset = type_offset + dims[0];
        let harvest_offset = move_offset + dims[1];
        let return_offset = harvest_offset + dims[2];
        let produce_dir_offset = return_offset + dims[3];
        let produce_type_offset = produce_dir_offset + dims[4];
        let attack_offset = produce_type_offset + dims[5];
        let action_dim = attack_offset + dims[6];
        Self {
            dims,
            action_dim,
            attack_range,
            attack_side,
            type_offset,
            move_offset,
            harvest_offset,
            return_offset,
            produce_dir_offset,
            produce_type_offset,
            attack_offset,
        }
    }

    /// Encodes a relative attack offset into the flat attack component.
    #[inline]
    pub fn attack_index(&self, dx: i32, dy: i32) -> Option<usize> {
        let range = self.attack_range;
        if dx < -range || dx > range || dy < -range || dy > range {
            return None;
        }
        Some(((dx + range) as usize) * self.attack_side + (dy + range) as usize)
    }

    /// Decodes a flat attack component into a relative offset.
    #[inline]
    pub fn attack_delta(&self, index: usize) -> Option<(i32, i32)> {
        if index >= self.dims[6] {
            return None;
        }
        let range = self.attack_range;
        let dx = (index / self.attack_side) as i32 - range;
        let dy = (index % self.attack_side) as i32 - range;
        Some((dx, dy))
    }
}
