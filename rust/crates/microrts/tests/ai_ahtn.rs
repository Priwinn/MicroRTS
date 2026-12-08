use std::path::Path;

use microrts::action::{
    DIRECTION_DOWN, DIRECTION_RIGHT, TYPE_ATTACK_LOCATION, TYPE_HARVEST, TYPE_MOVE, TYPE_NONE,
    TYPE_PRODUCE, TYPE_RETURN,
};
use microrts::ai::ahtn::{
    convert_to_operator_list, get_best_plan_iterative_deepening, Domain,
    JavaSimpleSqrtEvaluationFunction3, Parameter, Symbol, Term, Variable, AHTNAI,
};
use microrts::ai::{PassiveAI, AI};
use microrts::rng;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

fn repo_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// AHTN mirrors Java's process-wide planner statistics and playout counter, so
/// planner-invoking tests must not overlap: Rust's test harness otherwise runs
/// them on parallel threads, which is impossible in a single-threaded Java run.
static AHTN_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn shipped_domains_parse() {
    let root = repo_root();
    for name in [
        "microrts-ahtn-definition-flexible-portfolio.lisp",
        "microrts-ahtn-definition-flexible-single-target-portfolio.lisp",
        "microrts-ahtn-definition-low-level.lisp",
        "microrts-ahtn-definition-lowest-level.lisp",
        "microrts-ahtn-definition-portfolio.lisp",
    ] {
        let domain = Domain::from_file(&root.join("data/ahtn").join(name)).unwrap();
        assert!(!domain.operators.is_empty(), "{name} has no operators");
        assert!(!domain.methods.is_empty(), "{name} has no methods");
        assert!(
            domain
                .operators
                .iter()
                .any(|operator| operator.head.functor == "!produce"),
            "{name} should define the !produce operator"
        );
        assert!(
            domain
                .methods
                .iter()
                .any(|method| method.head.functor == "destroy-player"),
            "{name} should define methods for destroy-player"
        );
        let destroy_player_methods = domain
            .get_method_indices_for_goal(&Symbol::new("destroy-player"))
            .expect("methodsPerGoal should contain destroy-player");
        assert!(!destroy_player_methods.is_empty());
    }
}

#[test]
fn domain_parser_handles_comments_and_singleton_wildcards() {
    let domain = Domain::parse(
        r#"
        (defdomain parser-test
            (
                ;; a line comment
                (:operator (!noop) (true))
                #| a block comment |#
                (:method only-method (goal ?only-used-once)
                    (:sequence
                        (:!condition (true))
                        (:operator (!noop))
                    )
                )
            )
        )
        "#,
    )
    .unwrap();

    assert_eq!(domain.name, "parser-test");
    assert_eq!(domain.operators.len(), 1);
    assert_eq!(domain.operators[0].head.functor, "!noop");
    assert_eq!(domain.methods.len(), 1);
    // Java removes method variables that appear exactly once by replacing
    // them with the `?_` wildcard.
    assert_eq!(
        domain.methods[0].head.parameters[0],
        Parameter::Variable(Variable::new("?_"))
    );
}

#[test]
fn ahtn_ai_returns_a_real_planned_operator_and_action() {
    let _guard = AHTN_TEST_LOCK.lock().unwrap();
    let utt = UnitTypeTable::new(1, 1);
    let map = repo_root().join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    let gs = GameState::new(pgs, utt.clone());
    let mut ai = AHTNAI::new(utt).unwrap();
    // Keep the test deterministic and fast; the Java default is 100 ms.
    ai.set_time_budget(200);

    let action = ai.get_action(0, &gs).unwrap();

    assert!(
        ai.planned_operators() > 0,
        "the adversarial planner should produce a plan"
    );
    assert!(
        !ai.actions_being_executed().is_empty(),
        "the plan should contain operators scheduled at the current cycle"
    );

    let operator_names: Vec<String> = ai
        .actions_being_executed()
        .iter()
        .map(|decomposition| {
            decomposition
                .borrow()
                .get_term()
                .expect("operators always have a term")
                .functor
                .to_string()
        })
        .collect();
    assert!(
        operator_names.iter().all(|name| name.starts_with('!')),
        "scheduled decompositions should be predefined operators, got {operator_names:?}"
    );
    assert!(
        operator_names.iter().any(|name| {
            matches!(
                name.as_str(),
                "!move-into-harvest-range"
                    | "!harvest"
                    | "!move-into-return-range"
                    | "!return"
                    | "!produce"
                    | "!move-into-attack-range"
                    | "!attack"
                    | "!move"
                    | "!idle"
            )
        }),
        "expected a real domain operator, got {operator_names:?}"
    );

    // `fillWithNones` makes the PlayerAction non-empty even on failure, so
    // check for a substantive action instead.
    assert!(
        action.actions.iter().any(|(_, unit_action)| matches!(
            unit_action.action_type,
            TYPE_MOVE | TYPE_HARVEST | TYPE_RETURN | TYPE_PRODUCE | TYPE_ATTACK_LOCATION
        )),
        "expected at least one non-idle action, got {:?}",
        action.actions
    );

    assert_eq!(ai.clone_box().name(), "AHTNAI");
}

#[test]
fn planner_matches_java_reference_plan() {
    let _guard = AHTN_TEST_LOCK.lock().unwrap();
    let utt = UnitTypeTable::new(1, 1);
    let map = repo_root().join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    let gs = GameState::new(pgs, utt.clone());
    let domain = Domain::from_file(
        &repo_root()
            .join("data/ahtn/microrts-ahtn-definition-flexible-single-target-portfolio.lisp"),
    )
    .unwrap();
    let goal1 = Term::from_string("(destroy-player 0 1)").unwrap();
    let goal2 = Term::from_string("(destroy-player 1 0)").unwrap();
    let plan = get_best_plan_iterative_deepening(
        &goal1,
        &goal2,
        0,
        200,
        -1,
        0,
        &gs,
        &domain,
        &JavaSimpleSqrtEvaluationFunction3,
        None,
    )
    .unwrap()
    .unwrap();

    let term = |text: &str| Term::from_string(text).unwrap();
    // Reference output produced by the Java AHTN planner (JDK 21) with the
    // same state, domain, evaluation function and no playout lookahead. Only
    // cycle 0 is compared because later slices contain units created during
    // planning, and this crate's public unit IDs come from a process-wide
    // counter while Java starts a fresh counter per VM.
    let expected_max = vec![
        term("(!produce 6 0 Worker)"),
        term("(!move-into-harvest-range 8 4)"),
        term("(!fill-with-idles 0)"),
        term("(!wait-for-free-unit 0)"),
    ];
    let expected_min = vec![
        term("(!produce 7 0 Worker)"),
        term("(!move-into-harvest-range 9 5)"),
        term("(!fill-with-idles 1)"),
        term("(!wait-for-free-unit 1)"),
    ];

    let max_plan = convert_to_operator_list(plan.0.as_ref().unwrap());
    let min_plan = convert_to_operator_list(plan.1.as_ref().unwrap());
    assert_eq!(max_plan[0].0, 0);
    assert_eq!(max_plan[0].1, expected_max);
    assert_eq!(min_plan[0].0, 0);
    assert_eq!(min_plan[0].1, expected_min);
}

#[test]
fn ahtn_lowest_level_domain_plans_with_predefined_functions() {
    let _guard = AHTN_TEST_LOCK.lock().unwrap();
    let utt = UnitTypeTable::new(1, 1);
    let map = repo_root().join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    let gs = GameState::new(pgs, utt.clone());
    let domain = repo_root().join("data/ahtn/microrts-ahtn-definition-lowest-level.lisp");
    let mut ai = AHTNAI::with_domain(utt, &domain).unwrap();
    ai.set_time_budget(500);

    let action = ai.get_action(0, &gs).unwrap();
    assert!(ai.planned_operators() > 0);
    assert!(
        ai.actions_being_executed().iter().any(|decomposition| {
            decomposition
                .borrow()
                .get_term()
                .is_some_and(|term| term.functor == "!move")
        }),
        "the lowest-level plan should use !move with neighbor-position"
    );
    assert!(action
        .actions
        .iter()
        .any(|(_, unit_action)| unit_action.action_type != TYPE_NONE));
}

/// Regression for the melee action divergence: at cycle 20 the Java AHTN AI
/// issues `move(right)` for unit 165 (Ranged). The old shared evaluation used a
/// floating-point HP ratio, while Java's `SimpleSqrtEvaluationFunction3` does
/// integer division before `sqrt`; damaged-unit playouts then favored a
/// different plan and unit 165 moved down instead.
#[test]
fn ahtn_melee_unit_165_choice_matches_java() {
    let _guard = AHTN_TEST_LOCK.lock().unwrap();
    let utt = UnitTypeTable::new(1, 1);
    let map = repo_root().join("maps/melee14x12Mixed18.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    rng::reset_next_unit_id(0);
    rng::set_all_seeds(1);

    let mut gs = GameState::new(pgs, utt.clone());
    let mut ai = AHTNAI::new(utt.clone()).unwrap();
    ai.set_time_budget(0);
    ai.set_iterations_budget(100);
    let mut passive = PassiveAI;
    ai.reset_with_utt(&utt);
    passive.reset_with_utt(&utt);

    while gs.get_time() < 20 {
        let mut action0 = ai.get_action(0, &gs).unwrap();
        let mut action1 = passive.get_action(1, &gs).unwrap();
        gs.issue_safe(&mut action0).unwrap();
        gs.issue_safe(&mut action1).unwrap();
        gs.cycle().unwrap();
    }

    let action = ai.get_action(0, &gs).unwrap();
    let action_for = |unit_id: u64| {
        action
            .actions
            .iter()
            .find(|(unit, _)| unit.id == unit_id)
            .map(|(_, unit_action)| unit_action)
    };

    // Java reference at ACT 20 0.
    let unit160 = action_for(160).expect("unit 160 should have an action");
    assert_eq!(unit160.action_type, TYPE_MOVE);
    assert_eq!(unit160.parameter, DIRECTION_RIGHT);
    let unit164 = action_for(164).expect("unit 164 should have an action");
    assert_eq!(unit164.action_type, TYPE_MOVE);
    assert_eq!(unit164.parameter, DIRECTION_DOWN);
    let unit165 = action_for(165).expect("unit 165 should have an action");
    assert_eq!(unit165.action_type, TYPE_MOVE);
    assert_eq!(
        unit165.parameter, DIRECTION_RIGHT,
        "unit 165 must move right, matching Java"
    );
    for unit_id in 161..=163 {
        assert_eq!(
            action_for(unit_id).map(|unit_action| unit_action.action_type),
            Some(TYPE_NONE)
        );
    }
}

/// Regression for the late 8x8 divergence. At cycle 190 Java's AHTN plan
/// issues `move(right)` for worker 12 and `move(down)` for worker 14. Rust
/// previously chose up/right because AHTN's WorkerRush playout kept a stale
/// Harvest action for the reserved worker after the player's base had been
/// destroyed; Java instead falls back to attacking with that worker.
#[test]
fn ahtn_8x8_cycle_190_choice_matches_java() {
    use microrts::ai::abstraction::WorkerRush;

    let _guard = AHTN_TEST_LOCK.lock().unwrap();
    let utt = UnitTypeTable::new(1, 1);
    rng::reset_next_unit_id(0);
    rng::set_all_seeds(12345);
    let map = repo_root().join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();

    let mut gs = GameState::new(pgs, utt.clone());
    let mut ai = AHTNAI::new(utt.clone()).unwrap();
    ai.set_time_budget(0);
    ai.set_iterations_budget(100);
    let mut opponent = WorkerRush::new(utt.clone());
    ai.reset_with_utt(&utt);
    opponent.reset_with_utt(&utt);

    while gs.get_time() < 190 {
        for player in 0..2 {
            let saved_next_id = rng::current_next_unit_id();
            let mut action = if player == 0 {
                ai.get_action(0, &gs).unwrap()
            } else {
                opponent.get_action(1, &gs).unwrap()
            };
            // Matches the harness's AI_ISOLATE_UNIT_IDS mode.
            rng::reset_next_unit_id(saved_next_id);
            gs.issue_safe(&mut action).unwrap();
        }
        gs.cycle().unwrap();
    }

    let action = ai.get_action(0, &gs).unwrap();
    let action_for = |unit_id: u64| {
        action
            .actions
            .iter()
            .find(|(unit, _)| unit.id == unit_id)
            .map(|(_, unit_action)| unit_action)
    };
    // Java reference at ACT 190 0.
    assert_eq!(
        action_for(12).map(|action| (action.action_type, action.parameter)),
        Some((TYPE_MOVE, DIRECTION_RIGHT))
    );
    assert_eq!(
        action_for(14).map(|action| (action.action_type, action.parameter)),
        Some((TYPE_MOVE, DIRECTION_DOWN))
    );
}

#[test]
fn ahtn_ai_survives_several_execution_cycles() {
    let _guard = AHTN_TEST_LOCK.lock().unwrap();
    let utt = UnitTypeTable::new(1, 1);
    let map = repo_root().join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    let mut gs = GameState::new(pgs, utt.clone());
    let mut ai = AHTNAI::new(utt).unwrap();
    ai.set_time_budget(20);
    for _ in 0..4 {
        let mut action = ai.get_action(0, &gs).unwrap();
        let mut idle = microrts::action::PlayerAction::new();
        idle.fill_with_nones(&gs, 1, 10);
        gs.issue(&mut action);
        gs.issue(&mut idle);
        gs.cycle().unwrap();
    }
}
