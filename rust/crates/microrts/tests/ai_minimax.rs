use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use microrts::ai::evaluation::{
    EvaluationFunction, SimpleSqrtEvaluationFunction as SharedSimpleSqrt,
};
use microrts::ai::minimax::java_evaluation::{
    SimpleSqrtEvaluationFunction2, SimpleSqrtEvaluationFunction3,
};
use microrts::ai::minimax::{
    IDRTMinimax, IDRTMinimaxRandomized, RTMinimax, RTMinimaxRandomized, ABCD, IDABCD,
};
use microrts::ai::{make_ai_with_utt, AI};
use microrts::ai::{AIWithComputationBudget, InterruptibleAI};

use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

fn map_path(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps")
        .join(name)
        .to_string_lossy()
        .into_owned()
}

fn new_game() -> (GameState, UnitTypeTable) {
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(&map_path("8x8/basesWorkers8x8.xml"), &utt).unwrap();
    (GameState::new(pgs, utt.clone()), utt)
}

fn hash_feed(hash: &mut u64, value: u64) {
    for i in 0..8 {
        *hash ^= (value >> (8 * i)) & 0xff;
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn hash_feed_str(hash: &mut u64, value: &str) {
    hash_feed(hash, value.len() as u64);
    for byte in value.bytes() {
        *hash ^= byte as u64;
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn action_hash(action: &microrts::PlayerAction, utt: &UnitTypeTable) -> u64 {
    let mut hash = FNV_OFFSET;
    for (unit, unit_action) in &action.actions {
        hash_feed(&mut hash, unit.id);
        hash_feed(&mut hash, unit_action.action_type as i64 as u64);
        hash_feed(&mut hash, unit_action.parameter as i64 as u64);
        hash_feed(&mut hash, unit_action.x as i64 as u64);
        hash_feed(&mut hash, unit_action.y as i64 as u64);
        let name = unit_action
            .unit_type
            .and_then(|id| utt.get_unit_type(id))
            .map(|t| t.name.clone())
            .unwrap_or_default();
        hash_feed_str(&mut hash, &name);
    }
    hash
}

#[test]
fn minimax_returns_an_action_on_a_small_lookahead() {
    let (gs, _) = new_game();
    let mut ai = RTMinimax::new(1);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert_eq!(ai.clone_box().name(), "RTMinimax");
}

#[test]
fn rt_minimax_first_action_matches_java() {
    let (gs, utt) = new_game();
    let mut ai = RTMinimax::new(50);
    let action = ai.get_action(0, &gs).unwrap();
    // Java master, seed 12345, basesWorkers8x8, player 0 vs PassiveAI.
    assert_eq!(action_hash(&action, &utt), 14616692530764277666);
}

#[test]
fn abcd_first_action_matches_java() {
    let (gs, utt) = new_game();
    let mut ai = ABCD::with_utt(&utt);
    let action = ai.get_action(0, &gs).unwrap();
    // Java master, seed 12345, basesWorkers8x8, player 0 vs PassiveAI.
    assert_eq!(action_hash(&action, &utt), 9123000606862402758);
}

#[test]
fn shared_sqrt_evaluation_uses_integer_hit_point_division() {
    let (mut gs, _) = new_game();
    {
        let pgs = gs.pgs_mut();
        let base = pgs
            .units
            .iter_mut()
            .find(|u| u.player == 0 && u.hitpoints == 10)
            .expect("player 0 base");
        base.hitpoints = 5;
    }
    let java_eval = SimpleSqrtEvaluationFunction3::new().evaluate(0, 1, &gs);
    let shared_eval = SharedSimpleSqrt::number3().evaluate(0, 1, &gs);
    // Java: (5*20 + 0 + 1*40) vs (5*20 + 10*40 + 1*40) -> 280/680 - 1.
    assert_eq!(shared_eval.to_bits(), 0xbf16_9696);
    assert_eq!(shared_eval.to_bits(), java_eval.to_bits());
}

#[test]
fn sqrt_evaluation2_matches_java_hit_point_formula() {
    let (mut gs, _) = new_game();
    {
        let pgs = gs.pgs_mut();
        let base = pgs
            .units
            .iter_mut()
            .find(|u| u.player == 0 && u.hitpoints == 10)
            .expect("player 0 base");
        base.hitpoints = 5;
    }
    let eval = SimpleSqrtEvaluationFunction2::new().evaluate(0, 1, &gs);
    // sqrt(hp)/maxHP is used here, so an undamaged base is sqrt(10)/10.
    let expected_s1 = 5.0f32 * 20.0 + 40.0 * 10.0 * (5.0f32).sqrt() / 10.0 + 40.0;
    let expected_s2 = 5.0f32 * 20.0 + 40.0 * 10.0 * (10.0f32).sqrt() / 10.0 + 40.0;
    assert!(
        (eval - (expected_s1 - expected_s2)).abs() < 1e-3,
        "eval={eval} expected={}",
        expected_s1 - expected_s2
    );
}

#[test]
fn abcd_is_deterministic() {
    let (gs, utt) = new_game();
    let mut first = ABCD::with_utt(&utt);
    let mut second = ABCD::with_utt(&utt);
    let a = first.get_action(0, &gs).unwrap();
    let b = second.get_action(0, &gs).unwrap();
    assert_eq!(action_hash(&a, &utt), action_hash(&b, &utt));
}

#[test]
fn idabcd_runs_with_a_fixed_iteration_budget() {
    let (gs, utt) = new_game();
    let mut ai = IDABCD::with_playout(
        0,
        100,
        Box::new(microrts::ai::minimax::worker_rush_playout::WorkerRushPlayout::new(utt.clone())),
        100,
        Arc::new(SimpleSqrtEvaluationFunction3::new()),
        true,
    );
    ai.set_time_budget(0);
    ai.set_iterations_budget(100);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert_eq!(ai.time_budget(), 0);
    assert_eq!(ai.iterations_budget(), 100);
    let stats = ai.statistics_string().unwrap();
    assert!(stats.contains("avg depth:"));
    assert!(stats.contains("max potential branching factor:"));
}

#[test]
fn idrt_minimax_fixed_lookahead_search_is_deterministic() {
    let (gs, utt) = new_game();
    let run = || {
        let mut ai = IDRTMinimax::with_time_budget(0);
        ai.start_new_computation(0, gs.clone()).unwrap();
        ai.time_bounded_real_time_minimax_ab_outside_stack(
            &gs,
            0,
            1,
            gs.get_time() + 2,
            Instant::now() + Duration::from_secs(30),
            true,
        )
    };
    let first = run().expect("fixed-lookahead search result");
    let second = run().expect("fixed-lookahead search result");
    assert!(!first.is_empty());
    assert_eq!(action_hash(&first, &utt), action_hash(&second, &utt));
}

#[test]
fn idrt_minimax_fixed_horizon_matches_java() {
    let (gs, utt) = new_game();
    let run = |horizon: i32| {
        let mut ai = IDRTMinimax::new();
        ai.get_action_fixed_horizon(0, &gs, horizon).unwrap()
    };
    // Java master: AiDump with AI_IDRTMINIMAX_HORIZON set, seed 12345,
    // basesWorkers8x8, player 0 vs PassiveAI. A 16-cycle horizon is too
    // shallow to see the winning push, so the two horizons must agree with
    // Java on different actions.
    assert_eq!(action_hash(&run(16), &utt), 4227533169844313414);
    assert_eq!(action_hash(&run(32), &utt), 9123000606862402758);
}

#[test]
fn idrt_minimax_fixed_horizon_stream_is_repeatable() {
    let run = || {
        let (mut gs, utt) = new_game();
        let mut ai = IDRTMinimax::new();
        let mut hashes = Vec::new();
        for _ in 0..12 {
            if gs.can_execute_any_action(0) {
                let saved = microrts::rng::current_next_unit_id();
                let mut action = ai.get_action_fixed_horizon(0, &gs, 8).unwrap();
                // Mirror AiDump's AI_ISOLATE_UNIT_IDS: search-created units
                // must not perturb real-game unit IDs.
                microrts::rng::reset_next_unit_id(saved);
                hashes.push(action_hash(&action, &utt));
                gs.issue_safe(&mut action).unwrap();
            } else {
                hashes.push(FNV_OFFSET);
            }
            if gs.cycle().unwrap() {
                break;
            }
        }
        hashes
    };
    let first = run();
    let second = run();
    assert!(first.iter().any(|hash| *hash != FNV_OFFSET));
    assert_eq!(first, second);
}

#[test]
fn idrt_minimax_randomized_behaves_like_its_parent_during_play() {
    // Java quirk: getAction inherits IDRTMinimax.computeDuringOneGameFrame,
    // which calls the non-randomized search. The randomized search is exposed
    // separately and tested below; normal play only needs the same wiring.
    let mut randomized = IDRTMinimaxRandomized::with_time_budget_and_repeats(0, 10);
    randomized.base.rng = microrts::rng::JavaRandom::new(7);
    assert_eq!(randomized.clone_box().name(), "IDRTMinimaxRandomized");
    assert!(randomized
        .get_parameters()
        .iter()
        .any(|p| p.name == "Repeats"));
    assert_eq!(
        RTMinimaxRandomized::new().clone_box().name(),
        "RTMinimaxRandomized"
    );
}

#[test]
fn randomized_stack_search_is_seeded() {
    let (gs, utt) = new_game();
    let run = || {
        let mut ai = IDRTMinimaxRandomized::with_time_budget_and_repeats(0, 3);
        ai.base.rng = microrts::rng::JavaRandom::new(99);
        ai.start_new_computation(0, gs.clone()).unwrap();
        ai.time_bounded_real_time_minimax_randomized_ab_outside_stack(
            &gs,
            0,
            1,
            gs.get_time(),
            Instant::now() + Duration::from_secs(30),
            true,
        )
    };
    let first = run().expect("randomized fixed-lookahead result");
    let second = run().expect("randomized fixed-lookahead result");
    assert_eq!(action_hash(&first, &utt), action_hash(&second, &utt));
}

#[test]
fn minimax_family_is_registered() {
    let utt = UnitTypeTable::new(1, 1);
    for name in [
        "ai.minimax.RTMiniMax.RTMinimax",
        "ai.minimax.RTMiniMax.IDRTMinimax",
        "ai.minimax.RTMiniMax.IDRTMinimaxRandomized",
        "ai.minimax.ABCD.ABCD",
        "ai.minimax.ABCD.IDABCD",
    ] {
        let ai = make_ai_with_utt(name, 1, &utt).unwrap();
        assert!(!ai.name().is_empty());
    }
}
