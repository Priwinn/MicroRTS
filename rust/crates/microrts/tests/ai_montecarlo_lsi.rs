use std::path::Path;
use std::sync::Arc;

use microrts::action::{PlayerAction, UnitAction};
use microrts::ai::evaluation::EvaluationFunction;
use microrts::ai::montecarlo::lsi::sampling::Sampling;
use microrts::ai::montecarlo::lsi::{
    AgentOrderingType, EstimateReuseType, EstimateType, EvaluateType, GenerateType, RelaxationType,
    LSI,
};
use microrts::ai::{AIWithComputationBudget, RandomBiasedAI, AI};
use microrts::rng::JavaRandom;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

fn utt() -> UnitTypeTable {
    UnitTypeTable::new(1, 1)
}

fn state() -> GameState {
    let utt = utt();
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    GameState::new(pgs, utt)
}

fn lsi(
    estimate_type: EstimateType,
    evaluate_type: EvaluateType,
    elite_reuse: bool,
    seed: i64,
) -> LSI {
    LSI::with_config(
        16,
        5,
        0.25,
        estimate_type,
        EstimateReuseType::All,
        GenerateType::PerAgent,
        AgentOrderingType::Entropy,
        evaluate_type,
        elite_reuse,
        RelaxationType::None,
        2,
        false,
        Box::new(RandomBiasedAI::new(seed)),
        Arc::new(microrts::ai::evaluation::SimpleSqrtEvaluationFunction::number3()),
        seed,
    )
}

fn signature(action: &PlayerAction) -> Vec<(u64, i32, i32, i32, i32, Option<usize>)> {
    action
        .actions
        .iter()
        .map(|(unit, unit_action)| {
            (
                unit.id,
                unit_action.action_type,
                unit_action.parameter,
                unit_action.x,
                unit_action.y,
                unit_action.unit_type,
            )
        })
        .collect()
}

struct EmptyAI;

impl AI for EmptyAI {
    fn reset(&mut self) {}
    fn get_action(&mut self, _player: i32, _gs: &GameState) -> microrts::Result<PlayerAction> {
        Ok(PlayerAction::new())
    }
    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(EmptyAI)
    }
    fn name(&self) -> &'static str {
        "EmptyAI"
    }
}

struct FixedEvaluation(f32);

impl EvaluationFunction for FixedEvaluation {
    fn evaluate(&self, _maxplayer: i32, _minplayer: i32, _gs: &GameState) -> f32 {
        self.0
    }
    fn upper_bound(&self, _gs: &GameState) -> f32 {
        self.0
    }
    fn name(&self) -> &'static str {
        "FixedEvaluation"
    }
}

#[test]
fn lsi_is_registered_by_java_class_name_and_short_name() {
    for name in ["LSI", "ai.montecarlo.lsi.LSI"] {
        let ai = microrts::ai::make_ai(name, 1).unwrap();
        assert_eq!(ai.name(), "LSI");
    }
}

#[test]
fn lsi_default_configuration_returns_a_legal_action() {
    let gs = state();
    let mut ai = lsi(EstimateType::RandomTail, EvaluateType::Halving, false, 7);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    for (unit, unit_action) in &action.actions {
        assert!(gs.get_unit(unit.id).is_some());
        assert!((0..6).contains(&unit_action.action_type));
    }
    assert_eq!(ai.name(), "LSI");
    assert!(ai.statistics_string().unwrap().starts_with('1'));
}

#[test]
fn lsi_seeded_estimator_and_halving_are_reproducible() {
    let gs = state();
    let mut first = lsi(
        EstimateType::RandomTail,
        EvaluateType::Halving,
        false,
        12345,
    );
    let mut second = lsi(
        EstimateType::RandomTail,
        EvaluateType::Halving,
        false,
        12345,
    );
    let first_action = first.get_action(0, &gs).unwrap();
    let second_action = second.get_action(0, &gs).unwrap();
    assert_eq!(signature(&first_action), signature(&second_action));
    assert_eq!(
        first.sampling.simulation_count(),
        second.sampling.simulation_count()
    );
}

#[test]
fn lsi_supports_best_evaluation() {
    let gs = state();
    let mut ai = lsi(EstimateType::RandomTail, EvaluateType::Best, false, 9);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
}

#[test]
fn lsi_supports_noop_tail_generation() {
    let gs = state();
    let mut ai = lsi(EstimateType::NoopTail, EvaluateType::Halving, false, 9);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
}

#[test]
fn lsi_supports_elite_reuse_halving() {
    let gs = state();
    let mut ai = lsi(
        EstimateType::RandomTailElite,
        EvaluateType::HalvingElite,
        true,
        11,
    );
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
}

#[test]
fn lsi_clone_and_reset_preserve_configuration_without_sharing_epoch_state() {
    let mut ai = lsi(EstimateType::RandomTail, EvaluateType::Halving, false, 3);
    ai.set_iterations_budget(16);
    let cloned = ai.clone_budgeted();
    assert_eq!(cloned.name(), "LSI");
    assert_eq!(cloned.time_budget(), -1);
    assert_eq!(cloned.iterations_budget(), 16);

    let gs = state();
    let before = ai.get_action(0, &gs).unwrap();
    ai.reset();
    let after = ai.get_action(0, &gs).unwrap();
    assert!(!before.is_empty());
    assert!(!after.is_empty());
    assert_eq!(ai.clone_box().name(), "LSI");
}

#[test]
fn sampling_scores_an_action_with_the_java_decay() {
    let eval: Arc<dyn EvaluationFunction> = Arc::new(FixedEvaluation(7.0));
    let mut sampling = Sampling::new(
        AgentOrderingType::Entropy,
        0,
        Box::new(EmptyAI),
        Arc::clone(&eval),
        1,
    );
    let gs = state();
    let score = sampling
        .evaluate_player_action(0, &gs, &PlayerAction::new(), 1)
        .unwrap();
    assert_eq!(score, 7.0);
    assert_eq!(sampling.simulation_count(), 1);
}

#[test]
fn sampling_entropy_and_weighted_choice_match_java_shapes() {
    assert_eq!(Sampling::entropy(&[1.0, 0.0]), 0.0);
    assert!((Sampling::entropy(&[0.5, 0.5]) - 1.0).abs() < 1e-12);
    let mut rng = JavaRandom::new(2);
    assert_eq!(Sampling::weighted_index(&mut rng, &[0.0, 0.0]), 1);
    assert_eq!(
        Sampling::log(8.0, 2.0),
        3.0,
        "Sampling.log is base-2 like Java"
    );
}

#[test]
fn lsi_accepts_a_minimal_player_action_generator_state() {
    let gs = state();
    let mut ai = lsi(EstimateType::Random, EvaluateType::Halving, false, 4);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert!(action
        .actions
        .iter()
        .all(|(_, UnitAction { action_type, .. })| *action_type != 6));
}
