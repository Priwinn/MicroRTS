use std::path::Path;
use std::sync::Arc;

use microrts::ai::abstraction::shared_path_finder;
use microrts::ai::evaluation::SimpleSqrtEvaluationFunction;
use microrts::ai::portfolio::portfoliogreedysearch::{
    UnitScript, UnitScriptAttack, UnitScriptBuild, UnitScriptHarvest, UnitScriptIdle,
    UnitScriptTrain, UnitScriptsAI, PGSAI,
};
use microrts::ai::{AIWithComputationBudget, AI};
use microrts::pathfinding::AStarPathFinder;
use microrts::rng;
use microrts::units::{Player, Unit, UnitTypeTable};
use microrts::{GameState, PhysicalGameState, PlayerAction};

fn utt() -> UnitTypeTable {
    UnitTypeTable::new(1, 1)
}

fn map_state() -> GameState {
    let utt = utt();
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    GameState::new(pgs, utt)
}

fn unit_of_type(gs: &GameState, player: i32, name: &str) -> Unit {
    gs.get_units()
        .iter()
        .find(|unit| {
            unit.player == player
                && gs
                    .utt()
                    .get_unit_type(unit.type_id)
                    .is_some_and(|unit_type| unit_type.name == name)
        })
        .unwrap()
        .clone()
}

fn action_signature(action: &PlayerAction) -> Vec<(u64, i32, i32, i32, i32, Option<usize>)> {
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

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

fn feed(hash: &mut u64, value: u64) {
    for i in 0..8 {
        *hash ^= (value >> (8 * i)) & 0xff;
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn feed_str(hash: &mut u64, value: &str) {
    feed(hash, value.len() as u64);
    for byte in value.bytes() {
        *hash ^= byte as u64;
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn action_hash(action: &PlayerAction, utt: &UnitTypeTable) -> u64 {
    let mut hash = FNV_OFFSET;
    for (unit, unit_action) in &action.actions {
        feed(&mut hash, unit.id);
        feed(&mut hash, unit_action.action_type as i64 as u64);
        feed(&mut hash, unit_action.parameter as i64 as u64);
        feed(&mut hash, unit_action.x as i64 as u64);
        feed(&mut hash, unit_action.y as i64 as u64);
        feed_str(
            &mut hash,
            &unit_action
                .unit_type
                .and_then(|id| utt.get_unit_type(id))
                .map(|unit_type| unit_type.name.clone())
                .unwrap_or_default(),
        );
    }
    hash
}

fn state_hash(gs: &GameState) -> u64 {
    let mut hash = FNV_OFFSET;
    feed(&mut hash, gs.get_time() as i64 as u64);
    feed(&mut hash, gs.winner() as i64 as u64);
    feed(
        &mut hash,
        gs.get_player(0).map(|player| player.resources).unwrap_or(0) as i64 as u64,
    );
    feed(
        &mut hash,
        gs.get_player(1).map(|player| player.resources).unwrap_or(0) as i64 as u64,
    );
    feed(&mut hash, gs.get_units().len() as u64);
    for unit in gs.get_units() {
        feed(&mut hash, unit.id);
        feed(&mut hash, unit.player as i64 as u64);
        feed_str(
            &mut hash,
            &gs.utt()
                .get_unit_type(unit.type_id)
                .map(|unit_type| unit_type.name.clone())
                .unwrap_or_default(),
        );
        feed(&mut hash, unit.x as i64 as u64);
        feed(&mut hash, unit.y as i64 as u64);
        feed(&mut hash, unit.hitpoints as i64 as u64);
        feed(&mut hash, unit.resources as i64 as u64);
    }
    feed(&mut hash, gs.unit_actions.len() as u64);
    for assignment in &gs.unit_actions {
        let id = gs
            .pgs()
            .get_unit_by_slot(assignment.slot)
            .map(|unit| unit.id)
            .unwrap_or(u64::MAX);
        feed(&mut hash, id);
        feed(&mut hash, assignment.time as i64 as u64);
        feed(&mut hash, assignment.action.action_type as i64 as u64);
        feed(&mut hash, assignment.action.parameter as i64 as u64);
        feed(&mut hash, assignment.action.x as i64 as u64);
        feed(&mut hash, assignment.action.y as i64 as u64);
        feed_str(
            &mut hash,
            &assignment
                .action
                .unit_type
                .and_then(|id| gs.utt().get_unit_type(id))
                .map(|unit_type| unit_type.name.clone())
                .unwrap_or_default(),
        );
    }
    hash
}

#[test]
fn pgs_is_registered_by_java_class_name_and_short_name() {
    for name in ["PGSAI", "ai.portfolio.portfoliogreedysearch.PGSAI"] {
        let ai = microrts::ai::make_ai(name, 1).unwrap();
        assert_eq!(ai.name(), "PGSAI");
    }
}

#[test]
fn pgs_matches_the_java_action_and_state_stream() {
    rng::reset_next_unit_id(0);
    let utt = utt();
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    let mut gs = GameState::new(pgs, utt.clone());
    let mut ai = PGSAI::with_params(
        -1,
        20,
        5,
        1,
        0,
        Arc::new(SimpleSqrtEvaluationFunction::number3()),
        utt.clone(),
        shared_path_finder(AStarPathFinder::default()),
    );

    // Generated with the Java PGSAI using the same fixed budget. Values are the
    // unsigned rendering of Java's signed 64-bit FNV-1a hashes.
    assert_eq!(state_hash(&gs), 1983625625834097430);
    let mut stream = Vec::new();
    for _ in 0..3 {
        for player in 0..2 {
            let mut action = ai.get_action(player, &gs).unwrap();
            stream.push(action_hash(&action, &utt));
            gs.issue_safe(&mut action).unwrap();
        }
        gs.cycle().unwrap();
        stream.push(state_hash(&gs));
    }
    assert_eq!(
        stream,
        vec![
            14231438058977830689,
            3768126628744136662,
            11107482236195929020,
            14695981039346656037,
            14695981039346656037,
            2103862901363190823,
            14695981039346656037,
            14695981039346656037,
            18446694566769261030,
        ]
    );
}

#[test]
fn pgs_melee_cycle_135_matches_java_playout_evaluation() {
    // Regression for the 250-cycle melee gap: Java's
    // SimpleSqrtEvaluationFunction3 divides `int` hit points by `int` max hit
    // points before `sqrt`, so damaged units score zero. Before the shared Rust
    // evaluation was corrected it divided in floating point and, on this state,
    // gave unit 162's idle script a strictly higher playout score than Java
    // does. Java PGSAI(20 playouts, lookahead 5, I=1, R=0) vs LightRush emits
    // this action hash at cycle 135; the float-HP behavior picked a different
    // script for unit 162 (idle attack at (4,9)).
    rng::reset_next_unit_id(0);
    let utt = utt();
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps/melee14x12Mixed18.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    let mut gs = GameState::new(pgs, utt.clone());
    let mut pgs_ai = PGSAI::with_limits(&utt, 20, 5, 1, 0);
    let mut opponent = microrts::ai::abstraction::LightRush::new(utt.clone());
    pgs_ai.reset_with_utt(&utt);
    opponent.reset_with_utt(&utt);

    let mut action_135 = None;
    while gs.get_time() < 136 {
        for player in 0..2 {
            let mut action = if player == 0 {
                pgs_ai.get_action(player, &gs)
            } else {
                opponent.get_action(player, &gs)
            }
            .unwrap();
            if player == 0 && gs.get_time() == 135 {
                action_135 = Some(action_hash(&action, &utt));
            }
            gs.issue_safe(&mut action).unwrap();
        }
        gs.cycle().unwrap();
    }

    assert_eq!(action_135, Some(14649086968950654520));
}

#[test]
fn pgs_default_scripts_follow_java_type_lists() {
    let gs = map_state();
    let mut ai = PGSAI::new(utt());
    ai.set_time_budget(-1);
    ai.set_iterations_budget(0);

    let worker = unit_of_type(&gs, 0, "Worker");
    let base = unit_of_type(&gs, 0, "Base");
    assert_eq!(
        ai.default_script_for(&worker, &gs).unwrap().class_name(),
        "UnitScriptHarvest"
    );
    assert_eq!(
        ai.default_script_for(&base, &gs).unwrap().class_name(),
        "UnitScriptTrain"
    );
    assert_eq!(ai.name(), "PGSAI");
}

#[test]
fn pgs_build_position_ignores_terrain_like_java() {
    let utt = utt();
    let mut pgs = PhysicalGameState::new(3, 3);
    pgs.add_player(Player::new(0, 10)).unwrap();
    let worker = utt.index_of_name("Worker").unwrap();
    pgs.add_unit(Unit::new(0, worker, 1, 0, 0, 0)).unwrap();
    pgs.set_terrain(0, 1, microrts::pgs::TERRAIN_WALL);

    let unit = pgs.get_unit_at(0, 0).unwrap();
    // (0,1) is a wall, but Java only checks `getUnitAt`, so it wins the tie
    // against (1,0) because the scan is x-major and the comparison is strict.
    assert_eq!(UnitScriptBuild::find_building_position(unit, &pgs), 3);
}

#[test]
fn unit_script_instances_target_the_closest_java_unit() {
    let gs = map_state();
    let pf = shared_path_finder(AStarPathFinder::default());
    let worker = unit_of_type(&gs, 0, "Worker");

    let harvest = UnitScriptHarvest::new(pf.clone(), gs.utt());
    let mut harvest_instance = harvest.instantiate(&worker, &gs).unwrap();
    assert_eq!(harvest_instance.class_name(), "UnitScriptHarvest");
    assert!(matches!(
        harvest_instance.get_action(&worker, &gs),
        Some(ref action) if action.action_type == microrts::action::TYPE_HARVEST
            || action.action_type == microrts::action::TYPE_MOVE
            || action.action_type == microrts::action::TYPE_RETURN
    ));

    let attack = UnitScriptAttack::new(pf.clone());
    let mut attack_instance = attack.instantiate(&worker, &gs).unwrap();
    assert_eq!(attack_instance.class_name(), "UnitScriptAttack");
    assert!(attack_instance.get_action(&worker, &gs).is_some());

    let build = UnitScriptBuild::new(pf.clone(), gs.utt().index_of_name("Barracks"));
    assert!(build.instantiate(&worker, &gs).is_some());

    let train = UnitScriptTrain::new(gs.utt().index_of_name("Worker"));
    let base = unit_of_type(&gs, 0, "Base");
    let mut train_instance = train.instantiate(&base, &gs).unwrap();
    assert_eq!(train_instance.class_name(), "UnitScriptTrain");
    assert!(matches!(
        train_instance.get_action(&base, &gs),
        Some(ref action) if action.action_type == microrts::action::TYPE_PRODUCE
            && action.unit_type == gs.utt().index_of_name("Worker")
    ));

    let idle = UnitScriptIdle::new();
    let mut idle_instance = idle.instantiate(&worker, &gs).unwrap();
    assert_eq!(idle_instance.class_name(), "UnitScriptIdle");
    let _ = idle_instance.get_action(&worker, &gs);
}

#[test]
fn unit_scripts_ai_uses_fallback_and_fills_missing_actions() {
    let gs = map_state();
    let worker = unit_of_type(&gs, 0, "Worker");
    let type_id = worker.type_id;
    let scripts = vec![None];
    let all_scripts = std::collections::HashMap::from([(
        type_id,
        vec![Box::new(UnitScriptIdle::new()) as Box<dyn UnitScript>],
    )]);
    let mut ai = UnitScriptsAI::new(
        scripts,
        vec![worker.clone()],
        all_scripts,
        Box::new(UnitScriptIdle::new()),
    );
    let mut action = ai.get_action(0, &gs).unwrap();
    // The worker gets the idle fallback and the base is filled with a NONE.
    assert_eq!(action.actions.len(), 2);
    assert!(action
        .actions
        .iter()
        .all(|(_, unit_action)| unit_action.action_type == microrts::action::TYPE_NONE));
    // The worker and the base both take the fallback path and are cached.
    assert_eq!(ai.scripts.len(), 2);
    action.clear();
    ai.reset();
}

#[test]
fn pgs_is_deterministic_for_a_fixed_playout_budget() {
    let gs = map_state();
    let utt = utt();
    let make = || {
        let mut ai = PGSAI::with_params(
            -1,
            4,
            5,
            1,
            0,
            Arc::new(SimpleSqrtEvaluationFunction::number3()),
            utt.clone(),
            shared_path_finder(AStarPathFinder::default()),
        );
        ai.set_iterations_budget(4);
        ai
    };
    let mut first = make();
    let mut second = make();
    let first_action = first.get_action(0, &gs).unwrap();
    let second_action = second.get_action(0, &gs).unwrap();
    assert_eq!(
        action_signature(&first_action),
        action_signature(&second_action)
    );
    assert!(first_action
        .actions
        .iter()
        .all(|(_, action)| action.action_type != microrts::action::TYPE_NONE));
    // The budget is checked per unit, not per candidate script. On this map the
    // base contributes two playouts and the worker overshoots with five more.
    assert_eq!(first.nplayouts, 7);

    first.reset();
    let repeated = first.get_action(0, &gs).unwrap();
    assert_eq!(action_signature(&first_action), action_signature(&repeated));
}

#[test]
fn pgs_clone_preserves_configuration_but_not_playout_count() {
    let mut ai = PGSAI::with_params(
        -1,
        3,
        7,
        2,
        1,
        Arc::new(SimpleSqrtEvaluationFunction::number3()),
        utt(),
        shared_path_finder(AStarPathFinder::default()),
    );
    ai.set_iterations_budget(3);
    let cloned = ai.clone_budgeted();
    assert_eq!(cloned.time_budget(), -1);
    assert_eq!(cloned.iterations_budget(), 3);
    assert_eq!(ai.lookahead, 7);
    assert_eq!(ai.i, 2);
    assert_eq!(ai.r, 1);
    assert_eq!(cloned.name(), "PGSAI");
    assert_eq!(ai.clone_box().name(), "PGSAI");
}

#[test]
fn pgs_returns_empty_when_the_game_is_over_or_no_unit_is_ready() {
    let mut gs = map_state();
    let mut ai = PGSAI::new(utt());
    ai.set_iterations_budget(0);
    let units: Vec<Unit> = gs
        .get_units()
        .iter()
        .filter(|unit| unit.player == 0)
        .cloned()
        .collect();
    for unit in units {
        gs.issue(&mut PlayerAction {
            actions: vec![(unit, microrts::action::UnitAction::none(100))],
            r: Default::default(),
        });
    }
    assert!(ai.get_action(0, &gs).unwrap().is_empty());
}

#[test]
fn unit_script_clone_box_preserves_the_concrete_script() {
    let gs = map_state();
    let worker = unit_of_type(&gs, 0, "Worker");
    let script = UnitScriptIdle::new();
    let instance = script.instantiate(&worker, &gs).unwrap();
    assert_eq!(instance.clone_box().class_name(), "UnitScriptIdle");
}
