use std::path::Path;

use microrts::action::TYPE_MOVE;
use microrts::ai::abstraction::AbstractionLayerAI;
use microrts::pathfinding::AStarPathFinder;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

fn map(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps")
        .join(name)
        .to_string_lossy()
        .to_string()
}

#[test]
fn abstraction_layer_translates_a_move() {
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(&map("8x8/basesWorkers8x8.xml"), &utt).unwrap();
    let state = GameState::new(pgs, utt);
    let unit = state
        .get_units()
        .iter()
        .find(|u| u.player == 0)
        .unwrap()
        .clone();
    let mut ai = AbstractionLayerAI::new(AStarPathFinder::default());
    ai.move_to(&unit, 4, 4);
    let action = ai.translate_actions(0, &state);
    assert!(!action.is_empty());
    assert!(action
        .actions
        .iter()
        .any(|(_, a)| a.action_type == TYPE_MOVE));
}

#[test]
fn building_position_respects_reserved_cells() {
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(&map("8x8/basesWorkers8x8.xml"), &utt).unwrap();
    let ai = AbstractionLayerAI::new(AStarPathFinder::default());
    let first = ai.find_building_position(&[], 2, 1, &pgs);
    assert!(first >= 0);
    let reserved = vec![first as usize];
    let second = ai.find_building_position(&reserved, 2, 1, &pgs);
    assert!(second >= 0);
    assert_ne!(first, second);
}
