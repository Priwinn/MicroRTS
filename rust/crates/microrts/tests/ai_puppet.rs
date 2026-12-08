use std::path::Path;

use microrts::ai::puppet::{PuppetNoPlan, PuppetSearchAB, PuppetSearchMCTS};
use microrts::ai::AI;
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
fn puppet_controllers_return_actions() {
    let gs = state();
    let utt = UnitTypeTable::new(1, 1);
    let mut no_plan = PuppetNoPlan::new(&utt);
    assert!(!no_plan.get_action(0, &gs).unwrap().is_empty());
    assert_eq!(no_plan.clone_box().name(), "PuppetNoPlan");

    let mut search = PuppetSearchAB::new(&utt);
    search.lookahead = 5;
    assert!(!search.get_action(0, &gs).unwrap().is_empty());
    assert_eq!(search.clone_box().name(), "PuppetSearchAB");

    let mut mcts = PuppetSearchMCTS::new(3);
    assert!(!mcts.get_action(0, &gs).unwrap().is_empty());
    assert_eq!(mcts.clone_box().name(), "PuppetSearchMCTS");
}
