use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use microrts::action::{TYPE_NONE, TYPE_PRODUCE};
use microrts::ai::bots::tiamat::{
    reset_adaptable_strat_type_state, BasicExpandedConfigurableScript, ScriptsCreator,
    SssScriptChoiceRandom, Tiamat, TiamatConfig,
};
use microrts::ai::{AIWithComputationBudget, AI};
use microrts::units::UnitTypeTable;
use microrts::{rng, Game, GameSettings, GameState, PhysicalGameState, PlayerAction};

fn utt() -> UnitTypeTable {
    UnitTypeTable::new(1, 1)
}

fn map_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps")
        .join(name)
}

fn state(name: &str) -> GameState {
    let utt = utt();
    let pgs = PhysicalGameState::load(map_path(name).to_str().unwrap(), &utt).unwrap();
    GameState::new(pgs, utt)
}

fn fast_config(seed: i64) -> TiamatConfig {
    TiamatConfig {
        seed,
        // Deterministic, cheap decision: skip the playout loop and SSS search.
        inner_time_budget: 0,
        lookahead: 0,
        sum_playouts: 1,
        ..TiamatConfig::default()
    }
}

type ActionSignature = Vec<(u64, i32, i32, i32, i32, Option<usize>)>;

fn action_signature(action: &PlayerAction) -> ActionSignature {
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
        let unit_id = gs
            .pgs()
            .get_unit_by_slot(assignment.slot)
            .map(|unit| unit.id)
            .unwrap_or(u64::MAX);
        feed(&mut hash, unit_id);
        feed(&mut hash, assignment.time as i64 as u64);
        feed(&mut hash, assignment.action.action_type as i64 as u64);
        feed(&mut hash, assignment.action.parameter as i64 as u64);
        feed(&mut hash, assignment.action.x as i64 as u64);
        feed(&mut hash, assignment.action.y as i64 as u64);
    }
    hash
}

fn assert_legal_player_action(gs: &GameState, player: i32, action: &PlayerAction) {
    let mut seen = HashSet::new();
    for (unit, unit_action) in &action.actions {
        assert_eq!(unit.player, player);
        assert!(
            seen.insert(unit.slot),
            "duplicate action for unit {}",
            unit.id
        );
        if unit_action.action_type != TYPE_NONE {
            assert!(
                gs.is_unit_action_allowed(unit, unit_action),
                "illegal action {:?} for unit {}",
                unit_action,
                unit.id
            );
        }
    }
}

#[test]
fn tiamat_is_registered_by_short_and_java_names() {
    for name in ["Tiamat", "ai.competition.tiamat.Tiamat"] {
        let ai = microrts::ai::make_ai(name, 7).unwrap();
        assert_eq!(ai.name(), "Tiamat");
        assert_eq!(ai.clone_box().name(), "Tiamat");
    }
}

#[test]
fn construction_exposes_java_budget_and_parameter_defaults() {
    let ai = Tiamat::new(utt());
    assert_eq!(ai.name(), "Tiamat");
    assert_eq!(ai.time_budget(), 100);
    assert_eq!(ai.iterations_budget(), 200);
    let params = ai.get_parameters();
    let names: Vec<&str> = params.iter().map(|param| param.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "TimeBudget",
            "IterationsBudget",
            "PlayoutLookahead",
            "EvaluationFunction",
            "PathFinding",
        ]
    );
    assert_eq!(
        params[2].default_value,
        microrts::ai::ParameterValue::Int(200)
    );
}

#[test]
fn budget_only_constructor_matches_the_java_null_utt_quirk() {
    let mut ai = Tiamat::with_budget_only(7, 9);
    assert_eq!(ai.time_budget(), 7);
    assert_eq!(ai.iterations_budget(), 9);
    let gs = state("8x8/basesWorkers8x8.xml");
    // Java would throw a NullPointerException when this instance tries to
    // build ScriptsCreator with a null UnitTypeTable.
    assert!(ai.get_action(0, &gs).is_err());
    assert_eq!(ai.clone_box().name(), "Tiamat");
}

#[test]
fn scripts_creator_has_the_exact_reduced_set_order_used_by_tiamat() {
    let creator = ScriptsCreator::new(&utt(), 300).unwrap();
    assert_eq!(creator.scripts_complete_set().len(), 448);
    assert_eq!(creator.scripts_mix_reduced_set().len(), 300);
    let keys: Vec<String> = creator
        .scripts_mix_reduced_set()
        .iter()
        .map(BasicExpandedConfigurableScript::java_to_string)
        .collect();
    assert_eq!(
        keys[0],
        "BasicExpandedConfigurableScript(3,18,0,0,1,2,2,-1,-1,)"
    );
    assert_eq!(
        keys[48],
        "BasicExpandedConfigurableScript(3,18,0,0,1,4,2,-1,-1,)"
    );
    assert_eq!(
        keys[203],
        "BasicExpandedConfigurableScript(6,20,0,0,1,4,4,-1,2,)"
    );
    assert_eq!(
        keys[270],
        "BasicExpandedConfigurableScript(12,20,0,1,1,4,4,-1,2,)"
    );
    assert_eq!(
        keys[297],
        "BasicExpandedConfigurableScript(4,20,0,1,5,4,4,-1,2,)"
    );
    assert_eq!(
        keys[299],
        "BasicExpandedConfigurableScript(6,20,2,2,1,4,4,-1,4,)"
    );
}

#[test]
fn all_map_size_branches_build_scripts_and_return_legal_actions() {
    let creator = ScriptsCreator::new(&utt(), 300).unwrap();
    let all_keys: Vec<String> = creator
        .scripts_mix_reduced_set()
        .iter()
        .map(BasicExpandedConfigurableScript::java_to_string)
        .collect();

    // The six branches in Tiamat.inicializeIA and the exact IDs they decode.
    for (map, indices) in [
        ("8x8/basesWorkers8x8.xml", vec![48, 0]),
        ("NoWhereToRun9x8.xml", vec![203, 3]),
        ("16x16/basesWorkers16x16.xml", vec![1, 270]),
        ("24x24/basesWorkers24x24.xml", vec![93, 45, 264, 211, 42]),
        ("basesWorkers32x32A.xml", vec![1, 285, 244, 272, 198]),
        ("melee4x4light2.xml", vec![297, 158, 256]),
    ] {
        let gs = state(map);
        let expected: Vec<String> = indices
            .iter()
            .map(|index| all_keys[*index].clone())
            .collect();
        for player in 0..2 {
            reset_adaptable_strat_type_state();
            let mut ai = Tiamat::with_config(utt(), fast_config(11));
            let action = ai.get_action(player, &gs).unwrap();
            assert_legal_player_action(&gs, player, &action);
            assert!(!action.is_empty(), "no action on {map}");
            assert_eq!(ai.base_ai().unwrap().script_keys(), expected, "{map}");
        }
    }
}

#[test]
fn tiamat_uses_the_portfolio_to_train_from_the_initial_base() {
    let gs = state("8x8/basesWorkers8x8.xml");
    reset_adaptable_strat_type_state();
    let mut ai = Tiamat::with_config(utt(), fast_config(1));
    let action = ai.get_action(0, &gs).unwrap();
    assert_legal_player_action(&gs, 0, &action);
    assert!(
        action
            .actions
            .iter()
            .any(|(_, unit_action)| unit_action.action_type == TYPE_PRODUCE),
        "Tiamat did not produce a worker from the initial base"
    );
}

#[test]
fn outer_budget_setters_do_not_forward_to_the_inner_sss() {
    let gs = state("8x8/basesWorkers8x8.xml");
    let mut ai = Tiamat::with_config(
        utt(),
        TiamatConfig {
            time_budget: 123,
            iterations_budget: 45,
            inner_time_budget: 3,
            lookahead: 10,
            sum_playouts: 2,
            seed: 5,
        },
    );
    ai.set_time_budget(9);
    assert_eq!(ai.time_budget(), 9);
    let action = ai.get_action(0, &gs).unwrap();
    assert_legal_player_action(&gs, 0, &action);
    let base = ai.base_ai().unwrap();
    assert_eq!(base.time_budget(), 3);
    assert_eq!(base.playout_lookahead(), 10);
    assert_eq!(base.qtd_sum_playouts(), 2);
}

#[test]
fn decision_respects_a_small_inner_time_budget() {
    let gs = state("8x8/basesWorkers8x8.xml");
    let mut ai = Tiamat::with_config(
        utt(),
        TiamatConfig {
            inner_time_budget: 2,
            lookahead: 10,
            sum_playouts: 2,
            seed: 3,
            ..TiamatConfig::default()
        },
    );
    let started = Instant::now();
    let action = ai.get_action(0, &gs).unwrap();
    assert!(started.elapsed() < Duration::from_secs(3));
    assert_legal_player_action(&gs, 0, &action);
}

fn deterministic_stream(seed: i64) -> (Vec<ActionSignature>, u64) {
    reset_adaptable_strat_type_state();
    rng::reset_next_unit_id(0);
    rng::set_all_seeds(seed);
    let utt = utt();
    let pgs = PhysicalGameState::load(map_path("8x8/basesWorkers8x8.xml").to_str().unwrap(), &utt)
        .unwrap();
    let mut gs = GameState::new(pgs, utt.clone());
    let mut player0 = Tiamat::with_config(utt.clone(), fast_config(seed));
    let mut player1 = Tiamat::with_config(utt, fast_config(seed));
    let mut signatures = Vec::new();
    for _ in 0..4 {
        let mut action0 = player0.get_action(0, &gs).unwrap();
        signatures.push(action_signature(&action0));
        gs.issue_safe(&mut action0).unwrap();
        let mut action1 = player1.get_action(1, &gs).unwrap();
        signatures.push(action_signature(&action1));
        gs.issue_safe(&mut action1).unwrap();
        gs.cycle().unwrap();
    }
    (signatures, state_hash(&gs))
}

#[test]
fn seeded_fast_decisions_are_reproducible() {
    let first = deterministic_stream(12345);
    let second = deterministic_stream(12345);
    assert_eq!(first, second);
}

#[test]
fn clone_is_an_independent_tiamat_with_legal_actions() {
    let gs = state("8x8/basesWorkers8x8.xml");
    let mut ai = Tiamat::with_config(utt(), fast_config(99));
    let action = ai.get_action(0, &gs).unwrap();
    assert_legal_player_action(&gs, 0, &action);
    let mut clone = ai.clone_box();
    assert_eq!(clone.name(), "Tiamat");
    let clone_action = clone.get_action(1, &gs).unwrap();
    assert_legal_player_action(&gs, 1, &clone_action);
}

#[test]
fn tiamat_smoke_games_finish_on_8x8_16x16_and_24x24() {
    for map in [
        "8x8/basesWorkers8x8.xml",
        "16x16/basesWorkers16x16.xml",
        "24x24/basesWorkers24x24.xml",
    ] {
        reset_adaptable_strat_type_state();
        let settings = GameSettings {
            map: map_path(map).to_string_lossy().to_string(),
            max_cycles: 12,
            ai1: "Tiamat".to_string(),
            ai2: "passive".to_string(),
            ..GameSettings::default()
        };
        let tiamat = Tiamat::with_config(utt(), fast_config(31));
        let mut game = Game::with_ais(
            settings,
            Box::new(tiamat),
            Box::new(microrts::ai::PassiveAI),
        )
        .unwrap();
        let result = game.run().unwrap();
        assert!(result.time <= 12, "{map} ran for {} cycles", result.time);
        // Tiamat must not leave obviously invalid actions behind.
        assert!(game.gs.integrity_check());
    }
}

#[test]
fn sss_clone_preserves_the_java_empty_portfolio_quirk() {
    let utt = utt();
    let creator = ScriptsCreator::new(&utt, 300).unwrap();
    let scripts = creator
        .scripts_mix_reduced_set()
        .iter()
        .map(|script| {
            std::rc::Rc::new(std::cell::RefCell::new(
                microrts::ai::bots::tiamat::PortfolioScript::new(
                    script.java_to_string(),
                    Box::new(script.clone()),
                ),
            ))
        })
        .collect::<Vec<_>>();
    let sss = SssScriptChoiceRandom::new_with_scripts(utt, scripts, "test", 1, 1, 1, 1);
    let cloned = sss.clone_box();
    assert_eq!(cloned.name(), "SSSmRTSScriptChoiceRandom");
    let gs = state("8x8/basesWorkers8x8.xml");
    let mut cloned = cloned;
    // Java's clone calls the constructor that leaves the script list empty.
    assert!(cloned.get_action(0, &gs).is_err());
}
