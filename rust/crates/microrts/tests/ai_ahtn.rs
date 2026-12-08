use std::path::Path;

use microrts::ai::ahtn::{Domain, AHTNAI};
use microrts::ai::AI;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

#[test]
fn shipped_domains_parse() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    for name in [
        "microrts-ahtn-definition-flexible-single-target-portfolio.lisp",
        "microrts-ahtn-definition-lowest-level.lisp",
    ] {
        let domain = Domain::from_file(&root.join("data/ahtn").join(name)).unwrap();
        assert!(!domain.operators.is_empty(), "{name} has no operators");
        assert!(!domain.methods.is_empty(), "{name} has no methods");
    }
}

#[test]
fn ahtn_ai_returns_an_action_on_the_initial_state() {
    let utt = UnitTypeTable::new(1, 1);
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    let gs = GameState::new(pgs, utt.clone());
    let mut ai = AHTNAI::new(utt).unwrap();
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert!(
        ai.planned_operators() > 0,
        "the shipped AHTN domain should produce a plan, not just the fallback"
    );
    assert_eq!(ai.clone_box().name(), "AHTNAI");
}
