//! Focused tests for the corrected AHTN variant (`AHTNAIFixed`).
//!
//! The faithful `AHTNAI` tests live in `ai_ahtn.rs` and are not changed here.
//! These tests exercise each classification from the quirk audit and one
//! legality smoke game on `basesWorkers8x8`.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use microrts::action::{DIRECTION_UP, TYPE_NONE};
use microrts::ai::ahtn::{
    AHTNAIFixed, AHTNFixes, Binding, MethodDecomposition, Parameter, PredefinedOperators,
    PredefinedPredicates, Symbol, Term, Variable,
};
use microrts::ai::evaluation::{
    EvaluationFunction, SimpleSqrtEvaluationFunction, SimpleSqrtEvaluationFunction3Fixed,
};
use microrts::ai::{make_ai_with_utt, PassiveAI, AI};
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

fn repo_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// AHTN mirrors Java's process-wide planner statistics and playout counter, so
/// planner-invoking tests must not overlap with each other.
static AHTN_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn state_8x8(utt: &UnitTypeTable) -> GameState {
    let map = repo_root().join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), utt).unwrap();
    GameState::new(pgs, utt.clone())
}

#[test]
fn fixed_can_produce_resolves_second_parameter() {
    let utt = UnitTypeTable::new(1, 1);
    let gs = state_8x8(&utt);
    let faithful = AHTNFixes::none();
    let fixed = AHTNFixes::all();

    // Base produces Worker. Faithful Java looks up `p1` (Base) as the produced
    // type, so `Base.produces.contains(Base)` is false and the match is lost.
    let term = Term::from_string("(can-produce Base Worker)").unwrap();
    assert!(
        PredefinedPredicates::first_match_with_fixes(&term, &gs, faithful).is_none(),
        "faithful can-produce should keep the p1/p2 bug"
    );
    assert!(
        PredefinedPredicates::all_matches_with_fixes(&term, &gs, faithful)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        PredefinedPredicates::first_match_with_fixes(&term, &gs, fixed),
        Some(Vec::new())
    );
    assert_eq!(
        PredefinedPredicates::all_matches_with_fixes(&term, &gs, fixed).unwrap(),
        vec![Vec::new()]
    );

    // A variable producer needs the same corrected lookup:
    // `(can-produce ?x Light)` must bind ?x to the only producer, Barracks.
    let term = Term::from_string("(can-produce ?x Light)").unwrap();
    assert!(
        PredefinedPredicates::first_match_with_fixes(&term, &gs, faithful).is_none(),
        "faithful can-produce resolves the variable `p1` as a type name"
    );
    let matches = PredefinedPredicates::all_matches_with_fixes(&term, &gs, fixed).unwrap();
    assert_eq!(
        matches,
        vec![vec![Binding::new(
            Variable::new("?x"),
            Parameter::SymbolConstant(Symbol::new("Barracks")),
        )]]
    );
}

#[test]
fn fixed_direction_first_match_binds_variable() {
    let utt = UnitTypeTable::new(1, 1);
    let gs = state_8x8(&utt);
    let faithful = AHTNFixes::none();
    let fixed = AHTNFixes::all();

    let term = Term::from_string("(direction ?d)").unwrap();
    assert!(
        PredefinedPredicates::first_match_with_fixes(&term, &gs, faithful).is_none(),
        "faithful direction.firstMatch returns null for variables"
    );
    assert_eq!(
        PredefinedPredicates::first_match_with_fixes(&term, &gs, fixed),
        Some(vec![Binding::new(
            Variable::new("?d"),
            Parameter::IntegerConstant(DIRECTION_UP),
        )])
    );

    // `all_matches` already enumerated the four directions; the fix must not
    // change it.
    let faithful_all = PredefinedPredicates::all_matches_with_fixes(&term, &gs, faithful).unwrap();
    let fixed_all = PredefinedPredicates::all_matches_with_fixes(&term, &gs, fixed).unwrap();
    assert_eq!(faithful_all.len(), 4);
    assert_eq!(faithful_all, fixed_all);
    assert_eq!(
        faithful_all[0][0].p,
        Parameter::IntegerConstant(DIRECTION_UP)
    );

    // Constant directions behave the same in both modes.
    let up = Term::from_string("(direction 0)").unwrap();
    let invalid = Term::from_string("(direction 4)").unwrap();
    assert_eq!(
        PredefinedPredicates::first_match_with_fixes(&up, &gs, faithful),
        Some(Vec::new())
    );
    assert_eq!(
        PredefinedPredicates::first_match_with_fixes(&up, &gs, fixed),
        Some(Vec::new())
    );
    assert!(PredefinedPredicates::first_match_with_fixes(&invalid, &gs, fixed).is_none());
}

fn wait_completion_cycle(fixes: AHTNFixes, wait_cycles: i32) -> i32 {
    let utt = UnitTypeTable::new(1, 1);
    let mut gs = state_8x8(&utt);
    let term = Term::from_string(&format!("(!wait {wait_cycles})")).unwrap();
    let operator = Rc::new(RefCell::new(MethodDecomposition::new_operator(term)));

    for cycle in 0..10 {
        assert_eq!(gs.get_time(), cycle);
        if PredefinedOperators::execute_with_fixes(&operator, &mut gs, fixes).unwrap() {
            return cycle;
        }
        gs.cycle().unwrap();
    }
    panic!("!wait never completed");
}

#[test]
fn fixed_wait_counts_from_operator_start_cycle() {
    // `updatedTermCycle` is -1 for operator-only decomposition nodes. Faithful
    // AHTN subtracts from -1, so `!wait 3` completes at cycle 2 instead of 3.
    assert_eq!(wait_completion_cycle(AHTNFixes::none(), 3), 2);
    assert_eq!(wait_completion_cycle(AHTNFixes::all(), 3), 3);
    // A one-cycle wait behaves the same in both modes (the first execution
    // tick starts the clock, completion is reported on the next cycle).
    assert_eq!(wait_completion_cycle(AHTNFixes::none(), 1), 1);
    assert_eq!(wait_completion_cycle(AHTNFixes::all(), 1), 1);
}

#[test]
fn fixed_evaluation_uses_float_hit_point_ratio() {
    let utt = UnitTypeTable::new(1, 1);
    let mut gs = state_8x8(&utt);
    let faithful = SimpleSqrtEvaluationFunction::number3();
    let corrected = SimpleSqrtEvaluationFunction3Fixed::default();

    // Undamaged units have ratio 1 either way, so the evaluations agree.
    assert_eq!(
        faithful.evaluate(0, 1, &gs),
        corrected.evaluate(0, 1, &gs),
        "an undamaged board should evaluate identically"
    );
    assert_eq!(corrected.name(), "SimpleSqrtEvaluationFunction3Fixed");

    // Damaging player 0's Base to half HP: Java's integer division yields
    // sqrt(5 / 10) == 0 for the Base, the corrected evaluator yields sqrt(0.5).
    let base_id = utt.index_of_name("Base").unwrap();
    let base = gs
        .pgs_mut()
        .units
        .iter_mut()
        .find(|unit| unit.player == 0 && unit.type_id == base_id)
        .expect("basesWorkers8x8 has a player 0 Base");
    base.hitpoints = 5;

    let faithful_score = faithful.base_score(0, &gs);
    let corrected_score = corrected.base_score(0, &gs);
    assert_eq!(faithful_score, 140.0);
    assert!(
        (corrected_score - 422.8427).abs() < 0.01,
        "corrected base score was {corrected_score}"
    );
    assert!(
        corrected.evaluate(0, 1, &gs) > faithful.evaluate(0, 1, &gs),
        "the damaged Base must contribute a positive HP bonus after the fix"
    );
}

#[test]
fn fixed_registry_names_and_clone_preserve_fixes() {
    let utt = UnitTypeTable::new(1, 1);
    for name in ["AHTNAIFixed", "ai.fixed.ahtn.AHTNAIFixed"] {
        let ai = make_ai_with_utt(name, 0, &utt).unwrap();
        assert_eq!(ai.name(), "AHTNAIFixed", "registry name {name}");
    }

    let ai = AHTNAIFixed::new(utt.clone()).unwrap();
    assert_eq!(ai.fixes(), AHTNFixes::all());
    assert_eq!(
        ai.get_evaluation_function().name(),
        "SimpleSqrtEvaluationFunction3Fixed"
    );
    assert_eq!(ai.clone_box().name(), "AHTNAIFixed");

    // A partial correction set keeps the faithful evaluator and is preserved
    // by clone_box.
    let partial = AHTNFixes {
        direction_first_match: true,
        ..AHTNFixes::none()
    };
    let ai = AHTNAIFixed::with_fixes(utt, partial).unwrap();
    assert_eq!(ai.fixes(), partial);
    assert_eq!(
        ai.get_evaluation_function().name(),
        "SimpleSqrtEvaluationFunction3"
    );
    let cloned = ai.clone_box();
    assert_eq!(cloned.name(), "AHTNAIFixed");
}

#[test]
fn fixed_variant_plays_legal_8x8_smoke_game() {
    let _guard = AHTN_TEST_LOCK.lock().unwrap();
    let utt = UnitTypeTable::new(1, 1);
    let mut gs = state_8x8(&utt);
    let mut ai = AHTNAIFixed::new(utt.clone()).unwrap();
    // Bounded deterministic search: no wall-clock budget, 100 playouts per
    // decision (the canonical fixed-work mode), no playout lookahead.
    ai.set_time_budget(0);
    ai.set_iterations_budget(100);
    ai.set_playout_lookahead(0);
    let mut opponent = PassiveAI;
    ai.reset_with_utt(&utt);
    opponent.reset_with_utt(&utt);

    let mut saw_action = false;
    for _ in 0..20 {
        let mut action = ai.get_action(0, &gs).unwrap();
        let mut idle = opponent.get_action(1, &gs).unwrap();
        // `issue_safe` validates the whole PlayerAction against the state.
        gs.issue_safe(&mut action).unwrap();
        gs.issue_safe(&mut idle).unwrap();
        saw_action |= action
            .actions
            .iter()
            .any(|(_, unit_action)| unit_action.action_type != TYPE_NONE);
        if gs.cycle().unwrap() {
            break;
        }
    }

    assert!(
        saw_action,
        "the fixed AHTN should issue at least one non-idle action"
    );
    assert!(
        ai.planned_operators() > 0,
        "the adversarial planner should produce a plan"
    );
    assert!(
        ai.actions_being_executed()
            .iter()
            .all(|decomposition| decomposition.borrow().get_term().is_some()),
        "scheduled decompositions must be valid operators"
    );
}
