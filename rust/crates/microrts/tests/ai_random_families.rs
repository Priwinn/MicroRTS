//! Regression tests for the randomized AI families.

use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use microrts::ai::abstraction::{
    EMRDeterministico, EconomyMilitaryRush, EconomyRush, EconomyRushBurster, SimpleEconomyRush,
};
use microrts::ai::core::AIWithComputationBudget;
use microrts::ai::montecarlo::MonteCarlo;
use microrts::ai::{RandomBiasedSingleUnitAI, AI};
use microrts::units::{UnitTypeTable, VERSION_ORIGINAL};
use microrts::{GameState, PhysicalGameState, PlayerAction};

const MAP: &str = "maps/8x8/basesWorkers8x8.xml";

/// `MonteCarlo` follows Java and uses the process-global
/// `PlayerActionGenerator` RNG for `randomizeOrder`. Tests in one Cargo test
/// binary run in parallel threads, so any test that exercises that path must
/// hold this lock or those streams will interleave.
static GENERATOR_RNG_LOCK: Mutex<()> = Mutex::new(());

fn lock_generator_rng() -> MutexGuard<'static, ()> {
    GENERATOR_RNG_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn state() -> GameState {
    let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(MAP);
    let pgs = PhysicalGameState::load(path.to_str().unwrap(), &utt).unwrap();
    GameState::new(pgs, utt)
}

fn assert_legal(gs: &GameState, player: i32, action: &PlayerAction) {
    for (unit, _) in &action.actions {
        assert_eq!(unit.player, player);
    }
    let mut trial = gs.clone();
    let mut copy = action.clone();
    trial
        .issue_safe(&mut copy)
        .expect("randomized AI returned an illegal player action");
}

fn assert_same_action(expected: &PlayerAction, actual: &PlayerAction) {
    assert_eq!(expected.actions.len(), actual.actions.len());
    assert_eq!(expected.r.resources_used, actual.r.resources_used);

    // `ResourceUsage.positions_used` is a Java `List`, but its only consumer
    // (`consistentWith`) does membership checks: order carries no semantics.
    let mut expected_positions = expected.r.positions_used.clone();
    let mut actual_positions = actual.r.positions_used.clone();
    expected_positions.sort_unstable();
    actual_positions.sort_unstable();
    assert_eq!(expected_positions, actual_positions);

    for ((expected_unit, expected_action), (actual_unit, actual_action)) in
        expected.actions.iter().zip(&actual.actions)
    {
        assert_eq!(expected_unit.slot, actual_unit.slot);
        assert!(
            expected_action.java_eq(actual_action),
            "{expected_action:?} != {actual_action:?}"
        );
    }
}

#[test]
fn economy_rush_reserves_the_base_train_and_still_harvests() {
    let gs = state();
    let mut ai = EconomyRush::with_seed(UnitTypeTable::new(VERSION_ORIGINAL, 1), 12345);
    let action = ai.get_action(0, &gs).unwrap();
    assert_legal(&gs, 0, &action);

    let worker_type = gs.utt().index_of_name("Worker").unwrap();
    let mut base_action = None;
    let mut worker_action = None;
    for (unit, unit_action) in &action.actions {
        if unit.type_id == worker_type {
            worker_action = Some(unit_action);
        } else if gs
            .utt()
            .get_unit_type(unit.type_id)
            .is_some_and(|t| t.is_stockpile)
        {
            base_action = Some(unit_action);
        }
    }

    let base_action = base_action.expect("base action missing");
    assert_eq!(base_action.action_type, microrts::action::TYPE_PRODUCE);
    assert_eq!(base_action.unit_type, Some(worker_type));

    // Java's EconomyRush sees the base's one-resource train and therefore does
    // not also start a barracks; the worker harvests instead of returning NONE.
    let worker_action = worker_action.expect("worker action missing");
    assert_eq!(worker_action.action_type, microrts::action::TYPE_MOVE);
    assert_eq!(
        action.resource_usage().get_resources_used(0),
        gs.utt().get_unit_type(worker_type).unwrap().cost
    );
}

#[test]
fn economy_variants_are_seed_reproducible() {
    let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
    let gs = state();
    let mut variants: Vec<(&str, Box<dyn AI>)> = vec![
        (
            "EconomyRush",
            Box::new(EconomyRush::with_seed(utt.clone(), 7)),
        ),
        (
            "SimpleEconomyRush",
            Box::new(SimpleEconomyRush::with_seed(utt.clone(), 7)),
        ),
        (
            "EconomyMilitaryRush",
            Box::new(EconomyMilitaryRush::with_seed(utt.clone(), 7)),
        ),
        (
            "EconomyRushBurster",
            Box::new(EconomyRushBurster::with_seed(utt.clone(), 7)),
        ),
        (
            "EMRDeterministico",
            Box::new(EMRDeterministico::with_seed(utt.clone(), 7)),
        ),
    ];
    for (name, ai) in &mut variants {
        let mut clone = ai.clone_box();
        let first = ai.get_action(0, &gs).unwrap();
        let second = clone.get_action(0, &gs).unwrap();
        assert_same_action(&first, &second);
        assert_legal(&gs, 0, &first);
        assert!(!first.is_empty(), "{name} returned an empty action");
    }
}

#[test]
fn random_biased_single_unit_is_seed_reproducible_and_legal() {
    let gs = state();
    let mut a = RandomBiasedSingleUnitAI::new(12345);
    let mut b = RandomBiasedSingleUnitAI::new(12345);
    let first = a.get_action(0, &gs).unwrap();
    let second = b.get_action(0, &gs).unwrap();
    assert_same_action(&first, &second);
    assert_legal(&gs, 0, &first);
}

#[test]
fn scoped_java_class_names_are_registered() {
    let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
    for name in [
        "ai.RandomAI",
        "ai.RandomBiasedAI",
        "ai.RandomBiasedSingleUnitAI",
        "ai.abstraction.EconomyRush",
        "ai.abstraction.SimpleEconomyRush",
        "ai.abstraction.EconomyMilitaryRush",
        "ai.abstraction.EconomyRushBurster",
        "ai.abstraction.EMRDeterministico",
        "ai.mcts.uct.UCT",
        "ai.mcts.uct.UCTFirstPlayUrgency",
        "ai.mcts.uct.DownsamplingUCT",
        "ai.mcts.uct.UCTUnitActions",
        "ai.mcts.naivemcts.NaiveMCTS",
        "ai.mcts.naivemcts.TwoPhaseNaiveMCTS",
        "ai.mcts.naivemcts.TwoPhaseNaiveMCTSPerNode",
        "ai.mcts.informedmcts.InformedNaiveMCTS",
        "ai.mcts.believestatemcts.BS1_NaiveMCTS",
        "ai.mcts.believestatemcts.BS2_NaiveMCTS",
        "ai.mcts.believestatemcts.BS3_NaiveMCTS",
        "ai.mcts.mlps.MLPSMCTS",
        "ai.portfolio.PortfolioAI",
        "ai.montecarlo.MonteCarlo",
        "ai.stochastic.UnitActionProbabilityDistributionAI",
        "ai.puppet.PuppetSearchMCTS",
        "ai.minimax.RTMiniMax.IDRTMinimaxRandomized",
    ] {
        microrts::ai::make_ai_with_utt(name, 12345, &utt)
            .unwrap_or_else(|error| panic!("{name} did not resolve: {error}"));
    }
}

#[test]
fn monte_carlo_java_defaults_match_the_reference() {
    let ai = MonteCarlo::java_default_with_seed(12345);
    assert_eq!(ai.time_budget(), 100);
    assert_eq!(ai.iterations_budget(), -1);
    assert_eq!(ai.lookahead, 100);
    assert_eq!(ai.max_actions, -1);
}

#[test]
fn monte_carlo_returns_empty_when_the_player_cannot_act() {
    let mut gs = state();
    let mut idle = PlayerAction::new();
    idle.fill_with_nones(&gs, 0, 10);
    gs.issue_safe(&mut idle).unwrap();
    assert!(!gs.can_execute_any_action(0));

    let mut ai = MonteCarlo::java_default_with_seed(12345);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(action.is_empty());
}

#[test]
fn monte_carlo_zero_budgets_do_not_hang_or_panic() {
    let _guard = lock_generator_rng();
    let gs = state();
    let mut ai = MonteCarlo::with_parameters(0, 0, 5, 20, 3);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert_legal(&gs, 0, &action);
}

#[test]
fn monte_carlo_fixed_iterations_are_seed_reproducible() {
    let _guard = lock_generator_rng();
    let gs = state();
    let mut a = MonteCarlo::with_parameters(-1, 3, 5, 20, 42);
    let mut b = MonteCarlo::with_parameters(-1, 3, 5, 20, 42);
    // `randomizeOrder` uses Java's process-global `PlayerActionGenerator.r`.
    microrts::rng::set_generator_seed(42);
    let first = a.get_action(0, &gs).unwrap();
    microrts::rng::set_generator_seed(42);
    let second = b.get_action(0, &gs).unwrap();
    assert_same_action(&first, &second);
    assert_legal(&gs, 0, &first);
}
