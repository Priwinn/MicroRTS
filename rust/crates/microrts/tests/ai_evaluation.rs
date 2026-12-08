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
use microrts::units::{Player, UnitTypeTable};
use microrts::{GameState, PhysicalGameState};

fn state() -> GameState {
    let utt = UnitTypeTable::new(1, 1);
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    GameState::new(pgs, utt)
}

fn melee_state() -> GameState {
    let utt = UnitTypeTable::new(1, 1);
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps/melee14x12Mixed18.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    GameState::new(pgs, utt)
}

fn set_hp(gs: &mut GameState, id: u64, hp: i32) {
    gs.pgs_mut()
        .units
        .iter_mut()
        .find(|u| u.id == id)
        .unwrap_or_else(|| panic!("unit {id}"))
        .hitpoints = hp;
}

fn set_resources(gs: &mut GameState, id: u64, resources: i32) {
    gs.pgs_mut()
        .units
        .iter_mut()
        .find(|u| u.id == id)
        .unwrap_or_else(|| panic!("unit {id}"))
        .resources = resources;
}

fn assert_bits(actual: f32, expected_bits: u32, label: &str) {
    assert_eq!(
        actual.to_bits(),
        expected_bits,
        "{label}: got {actual} (0x{:08x}), want {expected_bits:#010x}",
        actual.to_bits()
    );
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

/// Golden values from the Java reference on `basesWorkers8x8.xml` (UTT v1).
///
/// The damaged state is: unit 6 (player 0 Base) at 5/10 HP, unit 9 (player 1
/// Worker) at 0/1 HP, and unit 8 (player 0 Worker) carrying 3 resources.
#[test]
fn bases_workers_evaluation_matches_java_golden_values() {
    let simple = SimpleEvaluationFunction::default();
    let opt = SimpleOptEvaluationFunction::default();
    let sqrt1 = SimpleSqrtEvaluationFunction::default();
    let sqrt2 = SimpleSqrtEvaluationFunction::number2();
    let sqrt3 = SimpleSqrtEvaluationFunction::number3();
    let lanchester = LanchesterEvaluationFunction;

    let pristine = state();
    assert_bits(
        simple.evaluate(0, 1, &pristine),
        0x00000000,
        "simple pristine",
    );
    assert_bits(opt.evaluate(0, 1, &pristine), 0x00000000, "opt pristine");
    assert_bits(
        sqrt1.evaluate(0, 1, &pristine),
        0x00000000,
        "sqrt1 pristine",
    );
    assert_bits(
        sqrt2.evaluate(0, 1, &pristine),
        0x00000000,
        "sqrt2 pristine",
    );
    assert_bits(
        sqrt3.evaluate(0, 1, &pristine),
        0x00000000,
        "sqrt3 pristine",
    );
    assert_bits(
        lanchester.evaluate(0, 1, &pristine),
        0x00000000,
        "lanchester pristine",
    );
    assert_bits(simple.upper_bound(&pristine), 0x450c0000, "simple ub");
    assert_bits(opt.upper_bound(&pristine), 0x418acecd, "opt ub");
    assert_bits(sqrt1.upper_bound(&pristine), 0x450c0000, "sqrt1 ub");
    assert_bits(sqrt2.upper_bound(&pristine), 0x450c0000, "sqrt2 ub");
    assert_bits(sqrt3.upper_bound(&pristine), 0x3f800000, "sqrt3 ub");
    assert_bits(
        lanchester.upper_bound(&pristine),
        0x40000000,
        "lanchester ub",
    );
    assert_bits(sqrt1.base_score(0, &pristine), 0x44070000, "sqrt1 base 0");
    assert_bits(sqrt2.base_score(0, &pristine), 0x43853edc, "sqrt2 base 0");
    assert_bits(sqrt3.base_score(0, &pristine), 0x44070000, "sqrt3 base 0");
    assert_bits(
        lanchester.base_score(0, &pristine),
        0x403e9d9c,
        "lanchester base 0",
    );

    let mut damaged = state();
    set_hp(&mut damaged, 6, 5);
    set_hp(&mut damaged, 9, 0);
    set_resources(&mut damaged, 8, 3);
    assert_bits(
        simple.evaluate(0, 1, &damaged),
        0xc3020000,
        "simple damaged",
    );
    assert_bits(opt.evaluate(0, 1, &damaged), 0x3f137808, "opt damaged");
    assert_bits(sqrt1.evaluate(0, 1, &damaged), 0xc3a50000, "sqrt1 damaged");
    assert_bits(sqrt2.evaluate(0, 1, &damaged), 0x4203ce74, "sqrt2 damaged");
    assert_bits(sqrt3.evaluate(0, 1, &damaged), 0xbefc2dda, "sqrt3 damaged");
    assert_bits(
        lanchester.evaluate(0, 1, &damaged),
        0x3e969208,
        "lanchester damaged",
    );
    assert_bits(
        simple.upper_bound(&damaged),
        0x45138000,
        "simple damaged ub",
    );
    assert_bits(opt.upper_bound(&damaged), 0x41923e73, "opt damaged ub");
    assert_bits(sqrt1.upper_bound(&damaged), 0x45138000, "sqrt1 damaged ub");
    assert_bits(sqrt2.upper_bound(&damaged), 0x45138000, "sqrt2 damaged ub");
    assert_bits(
        sqrt1.base_score(0, &damaged),
        0x432a0000,
        "sqrt1 damaged base 0",
    );
    assert_bits(
        sqrt2.base_score(0, &damaged),
        0x4381b8ab,
        "sqrt2 damaged base 0",
    );
    assert_bits(
        sqrt3.base_score(0, &damaged),
        0x432a0000,
        "sqrt3 damaged base 0",
    );
    assert_bits(
        lanchester.base_score(0, &damaged),
        0x4059ce23,
        "lanchester damaged base 0",
    );
}

/// Golden values from the Java reference on `melee14x12Mixed18.xml` (UTT v1)
/// after damaging and loading units of every combat type on both sides.
#[test]
fn melee_evaluation_matches_java_golden_values() {
    let simple = SimpleEvaluationFunction::default();
    let opt = SimpleOptEvaluationFunction::default();
    let sqrt1 = SimpleSqrtEvaluationFunction::default();
    let sqrt2 = SimpleSqrtEvaluationFunction::number2();
    let sqrt3 = SimpleSqrtEvaluationFunction::number3();
    let lanchester = LanchesterEvaluationFunction;

    let mut gs = melee_state();
    set_hp(&mut gs, 148, 1);
    set_hp(&mut gs, 154, 3);
    set_hp(&mut gs, 160, 1);
    set_resources(&mut gs, 148, 2);
    set_resources(&mut gs, 149, 1);
    set_hp(&mut gs, 166, 2);
    set_hp(&mut gs, 172, 7);
    set_hp(&mut gs, 178, 1);
    set_resources(&mut gs, 166, 3);

    assert_bits(simple.evaluate(0, 1, &gs), 0xc2c80000, "simple melee");
    assert_bits(opt.evaluate(0, 1, &gs), 0xbf464c00, "opt melee");
    assert_bits(sqrt1.evaluate(0, 1, &gs), 0xc2a00000, "sqrt1 melee");
    assert_bits(sqrt2.evaluate(0, 1, &gs), 0xc1d47780, "sqrt2 melee");
    assert_bits(sqrt3.evaluate(0, 1, &gs), 0xbcf2b9e0, "sqrt3 melee");
    assert_bits(
        lanchester.evaluate(0, 1, &gs),
        0xbf800000,
        "lanchester melee",
    );
    assert_bits(simple.upper_bound(&gs), 0x44c30000, "simple melee ub");
    assert_bits(opt.upper_bound(&gs), 0x414156e6, "opt melee ub");
    assert_bits(sqrt1.upper_bound(&gs), 0x44c30000, "sqrt1 melee ub");
    assert_bits(sqrt2.upper_bound(&gs), 0x44c30000, "sqrt2 melee ub");
    assert_bits(
        lanchester.base_score(0, &gs),
        0x439e334c,
        "lanchester base 0",
    );
    assert_bits(
        lanchester.base_score(1, &gs),
        0x43ae9b5e,
        "lanchester base 1",
    );
}

/// Lanchester uses the second weight column for 128-wide maps.
#[test]
fn lanchester_width_128_branch_matches_java() {
    let utt = UnitTypeTable::new(1, 1);
    let mut pgs = PhysicalGameState::new(128, 12);
    pgs.add_player(Player::new(0, 7)).unwrap();
    pgs.add_player(Player::new(1, 9)).unwrap();
    let worker = utt.index_of_name("Worker").unwrap();
    let light = utt.index_of_name("Light").unwrap();
    let worker_hp = utt.get_unit_type(worker).unwrap().hp;
    let light_hp = utt.get_unit_type(light).unwrap().hp;
    pgs.add_unit(microrts::units::Unit::with_id(
        0, 0, worker, worker_hp, 0, 0, 1,
    ))
    .unwrap();
    pgs.add_unit(microrts::units::Unit::with_id(
        1, 0, light, light_hp, 1, 0, 0,
    ))
    .unwrap();
    pgs.add_unit(microrts::units::Unit::with_id(
        2, 1, worker, worker_hp, 2, 0, 0,
    ))
    .unwrap();
    pgs.add_unit(microrts::units::Unit::with_id(
        3, 1, light, light_hp, 3, 0, 0,
    ))
    .unwrap();
    let gs = GameState::new(pgs, utt);
    let lanchester = LanchesterEvaluationFunction;
    assert_bits(
        lanchester.evaluate(0, 1, &gs),
        0xbeba357a,
        "lanche 128 eval",
    );
    assert_bits(
        lanchester.base_score(0, &gs),
        0x403a1300,
        "lanche 128 base 0",
    );
    assert_bits(
        lanchester.base_score(1, &gs),
        0x406adbe6,
        "lanche 128 base 1",
    );
}
