use std::path::Path;

use microrts::ai::mcts::{NaiveMCTS, UCT};
use microrts::ai::{AIWithComputationBudget, AI};
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

fn state() -> GameState {
    let utt = UnitTypeTable::new(1, 1);
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    GameState::new(pgs, utt)
}

#[test]
fn uct_returns_an_action_and_respects_budget() {
    let gs = state();
    let mut ai = UCT::new(4, 5);
    ai.set_time_budget(-1);
    ai.set_iterations_budget(4);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert_eq!(ai.iterations_budget(), 4);
    assert_eq!(ai.clone_box().name(), "UCT");
}

#[test]
fn naive_mcts_returns_an_action() {
    let gs = state();
    let mut ai = NaiveMCTS::new(3);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert_eq!(ai.clone_box().name(), "NaiveMCTS");
}
