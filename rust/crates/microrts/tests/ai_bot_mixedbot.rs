//! Construction, budget, legality, seeded-reproducibility and smoke tests for
//! the ported `ai.JZ.MixedBot` (`lib/bots/MixedBot.jar`).
//!
//! MixedBot is wall-clock driven in Java, so exact action-stream parity with
//! the jar is only expected when both implementations happen to run the same
//! number of search iterations. The structural tests below pin down the parts
//! that are deterministic (weights, budgets, script enumeration, seeded search
//! with a fixed iteration count), and the smoke games check legality and game
//! progress with a deliberately small internal budget.

use std::path::Path;

use microrts::ai::bots::mixedbot::capivara::CmabAssymetricMCTS;
use microrts::ai::bots::mixedbot::scripts::{
    BasicExpandedConfigurableScript, ScriptConfig, ScriptsCreator,
};
use microrts::ai::bots::mixedbot::{
    dynamic_weights, reduced_game_state, split_budgets, ImprovedCapivara, ImprovedStrategyTactics,
    ImprovedTiamat, MixedBot,
};
use microrts::ai::evaluation::SimpleSqrtEvaluationFunction;
use microrts::ai::{make_ai_with_utt, AIWithComputationBudget, RandomBiasedAI, AI};
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

fn map_path(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps")
        .join(name)
        .to_string_lossy()
        .to_string()
}

fn state(name: &str) -> GameState {
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(&map_path(name), &utt).unwrap();
    GameState::new(pgs, utt)
}

fn action_hash(action: &microrts::PlayerAction) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for (unit, unit_action) in &action.actions {
        for value in [
            unit.id,
            unit_action.action_type as i64 as u64,
            unit_action.parameter as i64 as u64,
            unit_action.x as i64 as u64,
            unit_action.y as i64 as u64,
        ] {
            for i in 0..8 {
                hash ^= (value >> (8 * i)) & 0xff;
                hash = hash.wrapping_mul(0x100000001b3);
            }
        }
    }
    hash
}

#[test]
fn mixedbot_registry_construction_and_clone() {
    let utt = UnitTypeTable::new(1, 1);
    for name in ["MixedBot", "ai.JZ.MixedBot"] {
        let ai = make_ai_with_utt(name, 7, &utt).unwrap();
        assert_eq!(ai.name(), "MixedBot");
        assert_eq!(ai.clone_box().name(), "MixedBot");
    }
    let bot = MixedBot::with_seed(utt, 7);
    assert_eq!(bot.java_class(), "ai.JZ.MixedBot");
    assert_eq!(bot.playout_lookahead(), 200);
    assert_eq!(bot.clone_budgeted().name(), "MixedBot");
}

#[test]
fn budgets_and_dynamic_allocation_match_java() {
    let utt = UnitTypeTable::new(1, 1);
    let mut bot = MixedBot::with_seed(utt, 3);
    assert_eq!(bot.time_budget(), 100);
    assert_eq!(bot.iterations_budget(), 200);
    bot.set_time_budget(77);
    bot.set_iterations_budget(11);
    assert_eq!(bot.time_budget(), 77);
    assert_eq!(bot.iterations_budget(), 11);

    // Table from MixedBot.inicializeAI.
    assert_eq!(dynamic_weights(30, 70, 0, 0), (30, 70));
    assert_eq!(dynamic_weights(60, 40, 0, 0), (60, 40));
    assert_eq!(dynamic_weights(40, 60, 0, 10), (100, 0));
    assert_eq!(dynamic_weights(40, 60, 5, 10), (50, 50));
    assert_eq!(dynamic_weights(40, 60, 10, 10), (40, 60));
    assert_eq!(dynamic_weights(80, 20, 0, 10), (100, 0));
    assert_eq!(dynamic_weights(80, 20, 10, 10), (80, 20));
    assert_eq!(dynamic_weights(20, 80, 0, 5), (100, 0));
    assert_eq!(dynamic_weights(20, 80, 5, 5), (20, 80));

    assert_eq!(split_budgets(100, 30, 70), (25, 65));
    assert_eq!(split_budgets(100, 100, 0), (95, 0));
    assert_eq!(split_budgets(60, 20, 80), (7, 43));
}

#[test]
fn script_creator_reduced_set_matches_jar_indices() {
    let utt = UnitTypeTable::new(1, 1);
    let creator = ScriptsCreator::new(&utt, 300);
    assert_eq!(creator.complete.len(), 448);
    assert_eq!(creator.reduced.len(), 300);
    // Every id referenced by ImprovedTiamat/ImprovedCapivara, dumped from the
    // jar with ai.JZ.configurablescript.ScriptsCreator.
    let cases: &[(usize, ScriptConfig)] = &[
        (0, ScriptConfig::new(18, 0, 0, 1, 2, -1, 2, -1, 3)),
        (1, ScriptConfig::new(18, 0, 0, 1, 2, -1, 2, -1, 4)),
        (3, ScriptConfig::new(18, 0, 0, 1, 2, -1, 2, -1, 6)),
        (42, ScriptConfig::new(18, 0, 1, 7, 2, -1, 2, -1, 5)),
        (45, ScriptConfig::new(18, 0, 1, 7, 2, -1, 2, -1, 11)),
        (48, ScriptConfig::new(18, 0, 0, 1, 4, -1, 2, -1, 3)),
        (93, ScriptConfig::new(18, 0, 1, 7, 4, -1, 2, -1, 11)),
        (158, ScriptConfig::new(19, 1, 1, -1, -1, 4, 2, -1, 5)),
        (198, ScriptConfig::new(19, 0, 1, -1, -1, 2, 4, -1, 5)),
        (203, ScriptConfig::new(20, 0, 0, 1, 4, -1, 4, 2, 6)),
        (211, ScriptConfig::new(20, 0, 0, 1, 4, -1, 4, 3, 6)),
        (244, ScriptConfig::new(20, 0, 0, 5, 4, -1, 4, 3, 10)),
        (256, ScriptConfig::new(20, 0, 0, 5, 4, -1, 4, 5, 3)),
        (264, ScriptConfig::new(20, 0, 1, 1, 4, -1, 4, 2, 3)),
        (270, ScriptConfig::new(20, 0, 1, 1, 4, -1, 4, 2, 12)),
        (272, ScriptConfig::new(20, 0, 1, 1, 4, -1, 4, 3, 3)),
        (285, ScriptConfig::new(20, 0, 1, 1, 4, -1, 4, 4, 11)),
        (297, ScriptConfig::new(20, 0, 1, 5, 4, -1, 4, 2, 4)),
    ];
    for (index, expected) in cases {
        assert_eq!(&creator.reduced[*index], expected, "index {index}");
    }
    let script = BasicExpandedConfigurableScript::from_config(utt, &creator.reduced[48]);
    assert_eq!(
        script.java_string(),
        "BasicExpandedConfigurableScript(3,18,0,0,1,4,2,-1,-1,)"
    );
}

#[test]
fn reduced_state_uses_per_unit_enemy_visibility() {
    let gs = state("8x8/basesWorkers8x8.xml");
    let reduced = reduced_game_state(&gs);
    // On this map the two starting workers are close enough to see each other,
    // while the two bases are outside each other's sight.
    assert!(reduced.get_units().len() < gs.get_units().len());
    assert_eq!(reduced.get_time(), gs.get_time());
    for unit in reduced.get_units() {
        assert!(
            gs.pgs().get_unit_by_slot(unit.slot).is_some(),
            "reduced state invented a unit"
        );
    }
}

fn check_action_legality(gs: &GameState, player: i32, action: &microrts::PlayerAction) {
    for (unit, unit_action) in &action.actions {
        assert_eq!(unit.player, player, "action for another player's unit");
        assert!(
            gs.pgs().get_unit_by_slot(unit.slot).is_some(),
            "action for a unit that is not in the real state"
        );
        if unit_action.action_type == microrts::action::TYPE_NONE {
            continue;
        }
        assert!(
            gs.is_unit_action_allowed(unit, unit_action),
            "illegal action {unit_action:?} for unit {}",
            unit.id
        );
    }
}

fn run_smoke(map: &str, opponent: &str, cycles: i32, seed: i64, budget: i32) -> i32 {
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(&map_path(map), &utt).unwrap();
    let mut gs = GameState::new(pgs, utt.clone());
    let mut bot = MixedBot::with_seed(utt.clone(), seed);
    bot.set_search_budget_override(Some(budget));
    let mut enemy = make_ai_with_utt(opponent, seed + 1, &utt).unwrap();
    bot.reset();
    enemy.reset();
    let mut non_empty = 0;
    while gs.get_time() < cycles {
        for player in 0..2 {
            let action = if player == 0 {
                bot.get_action(0, &gs).unwrap()
            } else {
                enemy.get_action(1, &gs).unwrap()
            };
            check_action_legality(&gs, player, &action);
            if !action.is_empty() {
                non_empty += 1;
            }
            let mut action = action;
            gs.issue_safe(&mut action).unwrap();
        }
        if gs.cycle().unwrap() {
            break;
        }
    }
    assert!(gs.get_time() > 0, "{map}: game did not advance");
    assert!(non_empty > 0, "{map}: no actions were produced");
    gs.get_time()
}

#[test]
fn smoke_games_produce_legal_actions() {
    run_smoke("8x8/basesWorkers8x8.xml", "PassiveAI", 60, 1, 20);
    run_smoke(
        "12x12/basesWorkers12x12.xml",
        "ai.abstraction.LightRush",
        40,
        2,
        20,
    );
    run_smoke("NoWhereToRun9x8.xml", "POHeavyRush", 40, 3, 20);
}

#[test]
fn zero_budget_first_action_is_seeded_and_reproducible() {
    let gs = state("8x8/basesWorkers8x8.xml");
    let utt = UnitTypeTable::new(1, 1);
    let mut a = MixedBot::with_seed(utt.clone(), 42);
    a.set_search_budget_override(Some(0));
    let mut b = MixedBot::with_seed(utt, 42);
    b.set_search_budget_override(Some(0));
    let first_a = a.get_action(0, &gs).unwrap();
    let first_b = b.get_action(0, &gs).unwrap();
    assert_eq!(action_hash(&first_a), action_hash(&first_b));
    // The first action is strategy-only with a zero budget; it is not empty on
    // this opening position.
    assert!(!first_a.is_empty());
}

#[test]
fn strategy_tactics_split_is_live_and_legal() {
    let utt = UnitTypeTable::new(1, 1);
    let mut gs = state("melee4x4Mixed2.xml");
    // Put one enemy within sight of a player-0 unit so ReducedGameState keeps
    // both sides (the stock melee map starts out of sight).
    {
        let pgs = gs.pgs_mut();
        let enemy = pgs.units.iter_mut().find(|u| u.player == 1).unwrap();
        enemy.x = 0;
        enemy.y = 2;
    }
    let mut tactics = ImprovedStrategyTactics::new(
        ImprovedTiamat::new(utt.clone(), 5),
        ImprovedCapivara::new(utt.clone(), 6),
        50,
        50,
        0,
        7,
    );
    tactics.set_time_budget(30);
    tactics.pre_game_analysis(&gs, 0).unwrap();
    tactics.start_new_computation(0, &gs).unwrap();
    // Both players are visible on this small melee map, so the tactics layer is
    // enabled (the Java split gives it a positive budget).
    assert!(tactics.tactics_ai().time_budget() > 0);
    let action = tactics.get_best_action_so_far().unwrap();
    assert!(!action.is_empty());
    check_action_legality(&gs, 0, &action);

    // On a large separated map the reduced state has no players visible, so
    // the strategy-only branch disables tactics.
    let large = state("basesWorkers32x32A.xml");
    let mut strategy_only = ImprovedStrategyTactics::new(
        ImprovedTiamat::new(utt.clone(), 8),
        ImprovedCapivara::new(utt.clone(), 9),
        20,
        80,
        5,
        10,
    );
    strategy_only.set_time_budget(10);
    strategy_only.pre_game_analysis(&large, 0).unwrap();
    strategy_only.start_new_computation(0, &large).unwrap();
    assert_eq!(strategy_only.tactics_ai().time_budget(), 0);
}

fn cmab(utt: &UnitTypeTable, seed: i64) -> CmabAssymetricMCTS {
    let creator = ScriptsCreator::new(utt, 300);
    let scripts: Vec<Box<dyn AI>> = creator
        .reduced
        .iter()
        .take(2)
        .map(|config| {
            Box::new(BasicExpandedConfigurableScript::from_config(
                utt.clone(),
                config,
            )) as Box<dyn AI>
        })
        .collect();
    CmabAssymetricMCTS::new(
        utt.clone(),
        10_000,
        -1,
        100,
        1,
        0.3,
        0.0,
        0.4,
        0,
        Box::new(RandomBiasedAI::new(seed ^ 0x1234)),
        std::sync::Arc::new(SimpleSqrtEvaluationFunction::number3()),
        true,
        "ManagerClosestEnemy",
        1,
        scripts,
        "",
        seed,
    )
}

#[test]
fn cmab_search_is_seeded_and_returns_legal_actions() {
    let gs = state("8x8/basesWorkers8x8.xml");
    let utt = UnitTypeTable::new(1, 1);
    let mut first = cmab(&utt, 99);
    first.set_iterations_budget(25);
    let action_a = first.get_action(0, &gs).unwrap();
    let mut second = cmab(&utt, 99);
    second.set_iterations_budget(25);
    let action_b = second.get_action(0, &gs).unwrap();
    assert_eq!(action_hash(&action_a), action_hash(&action_b));
    check_action_legality(&gs, 0, &action_a);
    assert!(!action_a.is_empty());
}
