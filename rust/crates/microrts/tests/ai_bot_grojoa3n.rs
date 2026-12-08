use std::path::Path;
use std::sync::Mutex;

use microrts::action::UnitAction;
use microrts::ai::bots::grojoa3n::{GuidedA3NW, GuidedRojoA3N, Rojo};
use microrts::ai::{make_ai, make_ai_with_utt, AIWithComputationBudget, AI};
use microrts::rng;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState, PlayerAction};

static TEST_LOCK: Mutex<()> = Mutex::new(());

fn map(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps")
        .join(name)
        .to_string_lossy()
        .to_string()
}

fn load(name: &str) -> (UnitTypeTable, GameState) {
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(&map(name), &utt).unwrap();
    (utt.clone(), GameState::new(pgs, utt))
}

fn action_signature(action: &PlayerAction, utt: &UnitTypeTable) -> Vec<String> {
    action
        .actions
        .iter()
        .map(|(unit, unit_action)| {
            format!(
                "{}:{},{},{},{},{}",
                unit.id,
                unit_action.action_type,
                unit_action.parameter,
                unit_action.x,
                unit_action.y,
                unit_action
                    .unit_type
                    .map(|id| utt.unit_types[id].name.clone())
                    .unwrap_or_else(|| "-".to_string())
            )
        })
        .collect()
}

fn make_guided(utt: &UnitTypeTable, seed: i64, iterations: i32) -> GuidedRojoA3N {
    let mut ai = GuidedRojoA3N::with_seed(utt, seed);
    ai.set_time_budget(-1);
    ai.set_iterations_budget(iterations);
    ai.set_playout_lookahead(20);
    ai.set_max_tree_depth(2);
    ai
}

fn play_guided(
    map_name: &str,
    seed: i64,
    max_cycles: i32,
    iterations: i32,
) -> (Vec<Vec<String>>, i32, i32) {
    rng::reset_next_unit_id(0);
    rng::set_all_seeds(seed);
    let (utt, mut gs) = load(map_name);
    let mut bot = make_guided(&utt, seed, iterations);
    let mut passive = make_ai_with_utt("ai.PassiveAI", seed, &utt).unwrap();
    let mut decisions = Vec::new();
    let mut gameover = false;
    while !gameover && gs.get_time() < max_cycles {
        for player in 0..2 {
            let mut action = if player == 0 {
                bot.get_action(player, &gs).unwrap()
            } else {
                passive.get_action(player, &gs).unwrap()
            };
            if player == 0 && gs.can_execute_any_action(0) {
                decisions.push(action_signature(&action, &utt));
            }
            // The Java competition harness uses issueSafe; tree actions can
            // reference search-only unit objects, which issueSafe substitutes
            // by position.
            gs.issue_safe(&mut action).unwrap();
        }
        gameover = gs.cycle().unwrap();
    }
    (decisions, gs.get_time(), gs.winner())
}

#[test]
fn registry_exposes_jar_class_names() {
    let _guard = TEST_LOCK.lock().unwrap();
    for name in [
        "GuidedRojoA3N",
        "ai.competition.GRojoA3N.GuidedRojoA3N",
        "Rojo",
        "ai.competition.rojobot.Rojo",
        "GuidedA3NW",
        "ai.CMAB.GuidedA3NW",
    ] {
        let ai = make_ai(name, 7).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(!ai.name().is_empty());
        assert_eq!(ai.name(), ai.clone_box().name());
    }
    assert!(GuidedRojoA3N::with_budget(100, 200)
        .get_action(0, &load("8x8/basesWorkers8x8A.xml").1)
        .is_err());
}

#[test]
fn guided_returns_legal_actions_and_clones() {
    let _guard = TEST_LOCK.lock().unwrap();
    let (utt, gs) = load("8x8/basesWorkers8x8A.xml");
    let mut bot = make_guided(&utt, 11, 2);
    let action = bot.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    for (unit, unit_action) in &action.actions {
        if let Some(real) = gs.pgs().get_unit_by_slot(unit.slot) {
            assert!(
                real.can_execute_action(unit_action, gs.pgs(), gs.utt()),
                "illegal action {unit_action:?} for {real:?}"
            );
        }
    }

    let cloned = bot.clone_box();
    assert_eq!(cloned.name(), "GuidedRojoA3N");
    let mut cloned = cloned;
    let cloned_action = cloned.get_action(0, &gs).unwrap();
    assert!(!cloned_action.is_empty());
}

#[test]
fn iteration_budget_is_respected() {
    let _guard = TEST_LOCK.lock().unwrap();
    let (utt, gs) = load("8x8/basesWorkers8x8A.xml");
    let mut bot = make_guided(&utt, 3, 3);
    let action = bot.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    let base = bot.base_ai().unwrap();
    assert_eq!(base.total_runs, 3);
    assert_eq!(base.total_cycles_executed, 1);
    assert!(base.max_actions_so_far >= 1);
    assert!(bot.statistics_string().is_some());
}

#[test]
fn guided_a3n_controller_budget_and_reset() {
    let _guard = TEST_LOCK.lock().unwrap();
    let (utt, gs) = load("8x8/basesWorkers8x8A.xml");
    let mut controller = GuidedA3NW::with_utt_seed(&utt, 21);
    controller.set_time_budget(-1);
    controller.set_iterations_budget(2);
    controller.max_simulation_time = 20;
    assert_eq!(controller.iterations_budget(), 2);
    assert_eq!(controller.time_budget(), -1);
    let action = controller.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert!(controller.statistics_string().is_some());
    controller.reset();
    assert_eq!(controller.total_runs, 0);
    assert!(controller.get_tree().is_none());
}

#[test]
fn seeded_runs_are_reproducible() {
    let _guard = TEST_LOCK.lock().unwrap();
    let first = play_guided("8x8/basesWorkers8x8A.xml", 12345, 80, 4);
    let second = play_guided("8x8/basesWorkers8x8A.xml", 12345, 80, 4);
    assert_eq!(first.0, second.0);
    assert_eq!(first.1, second.1);
    assert_eq!(first.2, second.2);
}

#[test]
fn rojo_script_actions_match_java_reference() {
    let _guard = TEST_LOCK.lock().unwrap();
    let (utt, mut gs) = load("8x8/basesWorkers8x8A.xml");
    let mut rojo = Rojo::with_seed(&utt, 0);
    let mut passive = make_ai_with_utt("ai.PassiveAI", 0, &utt).unwrap();
    let mut decisions = Vec::new();
    let mut gameover = false;
    while !gameover && gs.get_time() < 45 {
        for player in 0..2 {
            let mut action = if player == 0 {
                rojo.get_action(player, &gs).unwrap()
            } else {
                passive.get_action(player, &gs).unwrap()
            };
            if player == 0 && gs.can_execute_any_action(0) {
                decisions.push((gs.get_time(), action_signature(&action, &utt)));
            }
            gs.issue_safe(&mut action).unwrap();
        }
        gameover = gs.cycle().unwrap();
    }

    // Captured from the jar with the same map (IDs 6 and 8 are explicit in the
    // XML, so this does not depend on the process-global unit counter).
    assert_eq!(
        decisions,
        vec![
            (
                0,
                vec!["6:4,2,0,0,Worker".to_string(), "8:1,3,0,0,-".to_string()]
            ),
            (10, vec!["8:2,0,0,0,-".to_string()]),
            (30, vec!["8:1,1,0,0,-".to_string()]),
            (40, vec!["8:3,1,0,0,-".to_string()]),
        ]
    );
}

#[test]
fn smoke_games_finish_without_errors() {
    let _guard = TEST_LOCK.lock().unwrap();
    for (name, cycles) in [
        ("8x8/basesWorkers8x8A.xml", 200),
        ("8x8/FourBasesWorkers8x8.xml", 140),
        ("16x16/basesWorkers16x16A.xml", 160),
        ("16x16/TwoBasesBarracks16x16.xml", 160),
        ("NoWhereToRun9x8.xml", 160),
        ("DoubleGame24x24.xml", 120),
    ] {
        let (utt, mut gs) = load(name);
        let mut bot = make_guided(&utt, 99, 3);
        let mut passive = make_ai_with_utt("ai.PassiveAI", 99, &utt).unwrap();
        let mut gameover = false;
        let mut decisions = 0;
        while !gameover && gs.get_time() < cycles {
            for player in 0..2 {
                let mut action = if player == 0 {
                    bot.get_action(player, &gs)
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                } else {
                    passive.get_action(player, &gs).unwrap()
                };
                if player == 0 && gs.can_execute_any_action(0) {
                    decisions += 1;
                }
                gs.issue_safe(&mut action)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            gameover = gs.cycle().unwrap();
        }
        assert!(decisions > 0, "{name}: bot never acted");
        assert!(gs.get_time() > 0);
    }
}

#[test]
fn rojo_and_guided_construct_on_all_supported_map_shapes() {
    let _guard = TEST_LOCK.lock().unwrap();
    let maps = [
        "8x8/basesWorkers8x8A.xml",
        "8x8/FourBasesWorkers8x8.xml",
        "16x16/basesWorkers16x16A.xml",
        "16x16/TwoBasesBarracks16x16.xml",
        "NoWhereToRun9x8.xml",
        "DoubleGame24x24.xml",
        "BWDistantResources32x32.xml",
        "GardenOfWar64x64.xml",
    ];
    for name in maps {
        let (utt, gs) = load(name);
        let mut rojo = Rojo::with_seed(&utt, 1);
        assert!(rojo.get_action(0, &gs).is_ok(), "{name}");
        let mut guided = make_guided(&utt, 1, 1);
        assert!(guided.get_action(0, &gs).is_ok(), "{name}");
    }
}

#[test]
fn a3n_generator_splits_controlled_and_script_units() {
    let _guard = TEST_LOCK.lock().unwrap();
    let (utt, gs) = load("8x8/basesWorkers8x8A.xml");
    let mut bot = make_guided(&utt, 17, 1);
    let _ = bot.get_action(0, &gs).unwrap();
    let base = bot.base_ai().unwrap();
    let tree = base.get_tree().expect("tree");
    let root = &tree[0];
    let table = root.unit_action_table.as_ref().expect("root table");
    assert_eq!(table.len(), 2, "one manager unit + one script unit");
    // ManagerClosestEnemy picks Base 6 (closer to the enemy); it gets the full
    // legal-action list. Worker 8 is outside the asymmetric set and therefore
    // gets only Rojo's script action.
    assert_eq!(table[0].u.id, 6);
    assert!(table[0].actions.len() > 1);
    assert_eq!(table[1].u.id, 8);
    assert_eq!(table[1].actions.len(), 1);
    assert!(root.move_generator.is_some());
    assert!(!root.children_map.is_empty(), "the search expanded a child");
    assert_eq!(base.total_runs, 1);
}

#[test]
fn action_type_ids_stay_in_range() {
    let _guard = TEST_LOCK.lock().unwrap();
    let (utt, gs) = load("8x8/basesWorkers8x8A.xml");
    let mut bot = make_guided(&utt, 5, 2);
    let action = bot.get_action(0, &gs).unwrap();
    for (_, unit_action) in action.actions {
        assert!((0..=5).contains(&unit_action.action_type));
        check_action(&unit_action);
    }
}

fn check_action(action: &UnitAction) {
    match action.action_type {
        0 => assert!(action.parameter >= 0),
        1..=3 => assert!((0..=3).contains(&action.parameter)),
        4 => {
            assert!((0..=3).contains(&action.parameter));
            assert!(action.unit_type.is_some());
        }
        5 => assert!(action.x >= 0 && action.y >= 0),
        _ => panic!("unknown action type"),
    }
}
