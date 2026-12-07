//! Focused tests for the RL vector-action layout and win/loss reward.
//!
//! The full mask layout is covered by the Java differential fixture in
//! `state_dump.rs`; these tests target the decode paths that fixture does not
//! exercise (produce and attack-location) plus the terminal reward.

use microrts_core::reward::{RewardFunctionInterface, WinLossRewardFunction};
use microrts_core::{
    GameState, PhysicalGameState, TraceEntry, UnitAction, UnitTypeTable, TYPE_ATTACK_LOCATION,
    TYPE_PRODUCE,
};
use std::path::PathBuf;

fn repository_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_state(map: &str) -> (UnitTypeTable, GameState) {
    let utt = UnitTypeTable::default();
    let path = repository_root().join(map);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let pgs = PhysicalGameState::from_xml_str(&text, &utt).unwrap();
    (utt.clone(), GameState::new(pgs, utt))
}

#[test]
fn vector_produce_decodes_direction_and_unit_type() {
    let (utt, gs) = load_state("maps/8x8/basesWorkers8x8.xml");
    let base = gs
        .get_physical_game_state()
        .get_units()
        .iter()
        .find(|unit| unit.player == 0 && unit.unit_type(&utt).name == "Base")
        .expect("map has a base of player 0");
    let produce = base
        .get_unit_actions(&gs)
        .into_iter()
        .find(|action| action.action_type == TYPE_PRODUCE)
        .expect("base can legally produce a worker");
    let unit_type = produce.unit_type.expect("produce action has a unit type");

    // [location, produce, -1, -1, -1, direction, unit type, 0, 0]
    let vector = [
        0,
        TYPE_PRODUCE,
        -1,
        -1,
        -1,
        produce.parameter,
        unit_type as i32,
        0,
        0,
    ];
    let action = UnitAction::from_vector_action(&vector, &utt, &gs, base, 3);
    assert_eq!(action, produce);
    assert_eq!(action.parameter, produce.parameter);
    assert_eq!(action.unit_type, Some(unit_type));
}

#[test]
fn vector_attack_decodes_absolute_target() {
    let (utt, gs) = load_state("maps/melee14x12Mixed18.xml");
    let max_attack_range = utt.get_max_attack_range() * 2 + 1;
    let center = max_attack_range / 2;
    let unit = gs
        .get_physical_game_state()
        .get_units()
        .iter()
        .find(|unit| unit.player >= 0)
        .expect("map has at least one player unit");

    // Encode the unit's own cell; decode must round-trip to the same target.
    let index = center * max_attack_range + center;
    let vector = [0, TYPE_ATTACK_LOCATION, -1, -1, -1, -1, -1, index, 0];
    let action = UnitAction::from_vector_action(&vector, &utt, &gs, unit, max_attack_range);
    assert_eq!(action.action_type, TYPE_ATTACK_LOCATION);
    assert_eq!((action.x, action.y), (unit.x, unit.y));

    // Encode the cell one right and one down.
    let index = (center + 1) * max_attack_range + (center + 1);
    let vector = [0, TYPE_ATTACK_LOCATION, -1, -1, -1, -1, -1, index, 0];
    let action = UnitAction::from_vector_action(&vector, &utt, &gs, unit, max_attack_range);
    assert_eq!((action.x, action.y), (unit.x + 1, unit.y + 1));
}

#[test]
fn win_loss_reward_reports_terminal_outcome() {
    let (utt, gs) = load_state("maps/8x8/basesWorkers8x8.xml");
    let mut pgs = gs.get_physical_game_state().clone();
    let player_one_units: Vec<i64> = pgs
        .get_units()
        .iter()
        .filter(|unit| unit.player == 1)
        .map(|unit| unit.id)
        .collect();
    for id in player_one_units {
        pgs.remove_unit(id);
    }
    assert!(pgs.gameover());
    assert_eq!(pgs.winner(), 0);
    let after_gs = GameState::new(pgs.clone(), utt);
    let entry = TraceEntry {
        time: 0,
        pgs,
        actions: Vec::new(),
    };

    let mut reward = WinLossRewardFunction::default();
    reward.compute_reward(0, 1, &entry, &after_gs);
    assert_eq!(reward.get_reward(), 1.0);
    assert!(reward.is_done());

    let mut reward = WinLossRewardFunction::default();
    reward.compute_reward(1, 0, &entry, &after_gs);
    assert_eq!(reward.get_reward(), -1.0);
    assert!(reward.is_done());
}
