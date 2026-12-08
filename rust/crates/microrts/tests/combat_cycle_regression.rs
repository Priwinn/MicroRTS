//! Regression for the Java quirk that killed Hy4-Flash on melee maps:
//! `cycle()` collects ready assignments before executing any of them, so a unit
//! killed by an earlier ready action still executes its already-collected
//! action. DSV4 matches Java; this test locks the 2,000-frame combat digest.

use std::collections::HashSet;
use std::path::Path;

use microrts::action::{
    PlayerAction, UnitAction, DIRECTION_OFFSET_X, DIRECTION_OFFSET_Y, TYPE_MOVE, TYPE_PRODUCE,
};
use microrts::units::{Unit, UnitTypeTable};
use microrts::{GameState, PhysicalGameState};

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

fn mix(mut h: u64) -> u64 {
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d049bb133111eb);
    h ^= h >> 31;
    h
}

fn choose_index(seed: i64, time: i32, player: i32, unit_id: u64, n: usize) -> usize {
    let h = (seed as u64)
        ^ ((time as i64 as u64).wrapping_mul(0x9e3779b97f4a7c15))
        ^ ((player as i64 as u64).wrapping_mul(0xbf58476d1ce4e5b9))
        ^ unit_id.wrapping_mul(0x94d049bb133111eb);
    (mix(h) % n as u64) as usize
}

fn target(unit: &Unit, action: &UnitAction, width: i32, height: i32) -> Option<usize> {
    if action.action_type != TYPE_MOVE && action.action_type != TYPE_PRODUCE {
        return None;
    }
    let direction = action.parameter;
    if !(0..4).contains(&direction) {
        return None;
    }
    let x = unit.x + DIRECTION_OFFSET_X[direction as usize];
    let y = unit.y + DIRECTION_OFFSET_Y[direction as usize];
    if x < 0 || y < 0 || x >= width || y >= height {
        return None;
    }
    Some((x + y * width) as usize)
}

fn advance(state: &mut GameState, frames: i32, seed: i64) {
    let width = state.pgs().width();
    let height = state.pgs().height();
    let mut done = 0;
    while done < frames && !state.gameover() {
        let mut targets = HashSet::new();
        for assignment in &state.unit_actions {
            if let Some(unit) = state.pgs().get_unit_by_slot(assignment.slot) {
                if let Some(cell) = target(unit, &assignment.action, width, height) {
                    targets.insert(cell);
                }
            }
        }
        for player in 0..2 {
            let mut player_action = PlayerAction::new();
            for unit in state.get_units() {
                if unit.player != player || state.get_action_assignment(unit).is_some() {
                    continue;
                }
                let actions = state.get_unit_actions(unit);
                let mut candidates = Vec::with_capacity(actions.len());
                for candidate in actions {
                    if candidate.action_type == TYPE_PRODUCE {
                        continue;
                    }
                    if candidate.action_type == TYPE_MOVE
                        && target(unit, &candidate, width, height)
                            .is_some_and(|cell| targets.contains(&cell))
                    {
                        continue;
                    }
                    candidates.push(candidate);
                }
                let index = choose_index(seed, state.get_time(), player, unit.id, candidates.len());
                let chosen = candidates[index].clone();
                if let Some(cell) = target(unit, &chosen, width, height) {
                    targets.insert(cell);
                }
                player_action.add_unit_action(unit.clone(), chosen);
            }
            state.issue_safe(&mut player_action).unwrap();
        }
        state.cycle().unwrap();
        done += 1;
    }
}

struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Self(FNV_OFFSET)
    }
    fn feed(&mut self, value: u64) {
        for i in 0..8 {
            self.0 ^= (value >> (8 * i)) & 0xff;
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }
    fn feed_str(&mut self, value: &str) {
        self.feed(value.len() as u64);
        for byte in value.bytes() {
            self.0 ^= byte as u64;
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }
}

fn digest(state: &GameState) -> u64 {
    let utt = state.utt();
    let mut hash = Digest::new();
    hash.feed(state.get_time() as i64 as u64);
    hash.feed(state.winner() as i64 as u64);
    hash.feed(state.pgs().players.len() as u64);
    for player in &state.pgs().players {
        hash.feed(player.id as i64 as u64);
        hash.feed(player.resources as i64 as u64);
    }
    hash.feed(state.get_units().len() as u64);
    for unit in state.get_units() {
        hash.feed(unit.id);
        hash.feed(unit.player as i64 as u64);
        hash.feed_str(
            &utt.get_unit_type(unit.type_id)
                .map(|t| t.name.clone())
                .unwrap_or_default(),
        );
        hash.feed(unit.x as i64 as u64);
        hash.feed(unit.y as i64 as u64);
        hash.feed(unit.hitpoints as i64 as u64);
        hash.feed(unit.resources as i64 as u64);
        if let Some(assignment) = state.get_action_assignment(unit) {
            hash.feed(1);
            hash.feed(assignment.time as i64 as u64);
            let action = &assignment.action;
            hash.feed(action.action_type as i64 as u64);
            hash.feed(action.parameter as i64 as u64);
            hash.feed(action.x as i64 as u64);
            hash.feed(action.y as i64 as u64);
            hash.feed_str(
                &action
                    .unit_type
                    .and_then(|id| utt.get_unit_type(id))
                    .map(|t| t.name.clone())
                    .unwrap_or_default(),
            );
        } else {
            hash.feed(0);
        }
    }
    hash.0
}

#[test]
fn melee_2000_frames_matches_java_after_deaths() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let map = root.join("maps/melee14x12Mixed18.xml");
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    let mut state = GameState::new(pgs, utt);
    advance(&mut state, 2000, 12_345);

    assert_eq!(state.get_time(), 2000);
    assert_eq!(state.winner(), -1);
    assert_eq!(digest(&state), 6_019_503_509_181_922_451);
}
