use std::path::Path;

use microrts::action::{UnitAction, TYPE_PRODUCE};
use microrts::ai::evaluation::{
    EvaluationFunction, LanchesterEvaluationFunction, SimpleEvaluationFunction,
    SimpleOptEvaluationFunction, SimpleSqrtEvaluationFunction,
};
use microrts::ai::reward::{
    ProduceWorkerRewardFunction, ResourceGatherRewardFunction, RewardFunction,
    WinLossRewardFunction,
};
use microrts::trace::TraceEntry;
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
fn evaluation_functions_are_finite_and_ordered() {
    let gs = state();
    let simple = SimpleEvaluationFunction::default();
    let opt = SimpleOptEvaluationFunction::default();
    let sqrt = SimpleSqrtEvaluationFunction::default();
    let normalized = SimpleSqrtEvaluationFunction::number3();
    let lanchester = LanchesterEvaluationFunction;
    assert!(simple.evaluate(0, 1, &gs).is_finite());
    assert!(opt.evaluate(0, 1, &gs).is_finite());
    assert!(sqrt.evaluate(0, 1, &gs).is_finite());
    let n = normalized.evaluate(0, 1, &gs);
    assert!((-1.0..=1.0).contains(&n));
    assert!(lanchester.evaluate(0, 1, &gs).is_finite());
    assert!(simple.upper_bound(&gs) > 0.0);
    assert_eq!(normalized.upper_bound(&gs), 1.0);
}

#[test]
fn produce_and_resource_rewards_are_computed() {
    let gs = state();
    let base = gs
        .get_units()
        .iter()
        .find(|u| u.player == 0 && u.type_id == gs.utt().index_of_name("Base").unwrap())
        .unwrap()
        .clone();
    let worker = gs.utt().index_of_name("Worker").unwrap();
    let mut te = TraceEntry::new(gs.pgs().clone(), gs.get_time());
    te.add_unit_action(base, UnitAction::with_unit_type(TYPE_PRODUCE, 0, worker));
    let mut produce = ProduceWorkerRewardFunction::default();
    produce.compute_reward(0, 1, &te, &gs);
    assert_eq!(produce.reward(), 1.0);
    assert!(!produce.is_done());

    let mut gather = ResourceGatherRewardFunction::default();
    gather.compute_reward(0, 1, &te, &gs);
    assert_eq!(gather.reward(), 0.0);
    assert!(!gather.is_done());

    let mut win = WinLossRewardFunction::default();
    win.compute_reward(0, 1, &te, &gs);
    assert_eq!(win.reward(), 0.0);
}
