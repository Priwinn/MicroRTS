use std::path::Path;

use microrts::ai::minimax::RTMinimax;
use microrts::ai::AI;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

#[test]
fn minimax_returns_an_action_on_a_small_lookahead() {
    let utt = UnitTypeTable::new(1, 1);
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    let gs = GameState::new(pgs, utt);
    let mut ai = RTMinimax::new(1);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert_eq!(ai.clone_box().name(), "RTMinimax");
}
