//! Focused tests for the corrected `IzanagiFixed`, `MixedBotFixed` and
//! `TiamatFixed` variants.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use microrts::action::{PlayerAction, TYPE_NONE};
use microrts::ai::bots::izanagi::IzanagiFixed;
use microrts::ai::bots::izanagi_cmab::CmabAssymetricMCTS;
use microrts::ai::bots::izanagi_portfolio::ScriptPortfolioAI;
use microrts::ai::bots::izanagi_scripts::ScriptsCreator as IzanagiScriptsCreator;
use microrts::ai::bots::mixedbot::capivara::CmabAssymetricMCTS as MixedCmab;
use microrts::ai::bots::mixedbot::{
    reduced_game_state, reduced_game_state_fixed, ImprovedCapivara, ImprovedTiamat, MixedBotFixed,
};
use microrts::ai::bots::tiamat::{
    PortfolioScript, ScriptsCreator as TiamatScriptsCreator, SssScriptChoiceRandom, TiamatConfig,
    TiamatFixed,
};
use microrts::ai::evaluation::SimpleSqrtEvaluationFunction;
use microrts::ai::{
    make_ai_with_utt, AIWithComputationBudget, ParameterSpecification, ParameterValue,
    RandomBiasedAI, AI,
};
use microrts::error::Result;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

fn utt() -> UnitTypeTable {
    UnitTypeTable::new(1, 1)
}

fn load(map: &str) -> GameState {
    let utt = utt();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps")
        .join(map);
    let pgs = PhysicalGameState::load(path.to_str().unwrap(), &utt).unwrap();
    GameState::new(pgs, utt)
}

fn assert_legal(gs: &GameState, player: i32, action: &PlayerAction) {
    for (unit, unit_action) in &action.actions {
        let live = gs
            .pgs()
            .get_unit_by_slot(unit.slot)
            .unwrap_or_else(|| panic!("action for dead unit {}", unit.id));
        assert_eq!(live.player, player);
        if unit_action.action_type != TYPE_NONE {
            assert!(
                gs.is_unit_action_allowed(live, unit_action),
                "illegal action {unit_action:?} for unit {}",
                unit.id
            );
        }
    }
}

/// An AI that never proposes anything, used to force the empty-portfolio /
/// missing-script paths.
struct EmptyAI;

impl AI for EmptyAI {
    fn reset(&mut self) {}
    fn get_action(&mut self, _player: i32, _gs: &GameState) -> Result<PlayerAction> {
        Ok(PlayerAction::new())
    }
    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(EmptyAI)
    }
    fn name(&self) -> &'static str {
        "EmptyAI"
    }
    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        Vec::new()
    }
}

#[test]
fn fixed_variants_are_registered_by_short_and_namespaced_names() {
    let utt = utt();
    for (name, expected) in [
        ("IzanagiFixed", "IzanagiFixed"),
        ("ai.fixed.izanagi.Izanagi", "IzanagiFixed"),
        ("MixedBotFixed", "MixedBotFixed"),
        ("ai.fixed.mixedbot.MixedBot", "MixedBotFixed"),
        ("TiamatFixed", "TiamatFixed"),
        ("ai.fixed.tiamat.Tiamat", "TiamatFixed"),
    ] {
        let ai = make_ai_with_utt(name, 7, &utt).unwrap();
        assert_eq!(ai.name(), expected, "{name}");
        assert_eq!(ai.clone_box().name(), expected, "{name} clone");
    }
}

#[test]
fn izanagi_fixed_reset_drops_stale_search_and_initializes_on_demand() {
    let gs = load("8x8/basesWorkers8x8.xml");
    let mut ai = IzanagiFixed::with_search_iterations(gs.utt().clone(), 1, 7);
    let action = ai.get_action(0, &gs).unwrap();
    assert_legal(&gs, 0, &action);
    assert_eq!(ai.base_ai_name(), Some("CmabAssymetricMCTS"));

    ai.reset();
    assert_eq!(ai.base_ai_name(), None);

    ai.start_new_computation(0, &gs);
    let action = ai.get_best_action_so_far().unwrap();
    assert_legal(&gs, 0, &action);
    assert!(!action.is_empty());
    assert_eq!(ai.base_ai_name(), Some("CmabAssymetricMCTS"));

    let lookahead = ai
        .get_parameters()
        .into_iter()
        .find(|parameter| parameter.name == "PlayoutLookahead")
        .unwrap();
    assert_eq!(lookahead.default_value, ParameterValue::Int(100));
}

#[test]
fn izanagi_fixed_forwards_budgets_to_the_base_ai() {
    let gs = load("8x8/basesWorkers8x8.xml");
    let mut ai = IzanagiFixed::with_search_iterations(gs.utt().clone(), 1, 3);
    ai.set_time_budget(7);
    ai.set_iterations_budget(4);
    let action = ai.get_action(0, &gs).unwrap();
    assert_legal(&gs, 0, &action);
    assert_eq!(ai.base_time_budget(), Some(7));
    assert_eq!(ai.time_budget(), 7);
    assert_eq!(ai.iterations_budget(), 4);
}

#[test]
fn cmab_fixed_statistics_have_no_nan_before_any_decision() {
    let utt = utt();
    let creator = IzanagiScriptsCreator::new(&utt, 300);
    let make = |fixed: bool| {
        let scripts = vec![Box::new(creator.mix_reduced_set[48].fresh_clone()) as Box<dyn AI>];
        let mut ai = CmabAssymetricMCTS::java_asymmetric(
            -1,
            0,
            10,
            1,
            0.3,
            0.0,
            0.4,
            0,
            Box::new(RandomBiasedAI::new(1)),
            Arc::new(SimpleSqrtEvaluationFunction::number3()),
            true,
            "ManagerClosestEnemy",
            1,
            scripts,
            "test",
            1,
        )
        .unwrap();
        if fixed {
            ai.enable_fixed_edge_cases();
        }
        ai
    };

    let faithful = make(false);
    assert!(faithful.statistics_string().contains("NaN"));
    let fixed = make(true);
    let stats = fixed.statistics_string();
    assert!(!stats.contains("NaN"), "{stats}");
    assert!(!stats.contains("inf"), "{stats}");
}

#[test]
fn portfolio_fixed_empty_and_missing_actions_are_safe() {
    let gs = load("8x8/basesWorkers8x8.xml");
    let utt = gs.utt().clone();

    let mut empty = ScriptPortfolioAI::sss_random_fixed(utt.clone(), Vec::new(), "test", 1, 1, 0);
    let action = empty.get_action(0, &gs).unwrap();
    assert!(action.is_empty());

    // A script that proposes nothing must still leave every ready unit with an
    // explicit wait action.
    let mut silent = ScriptPortfolioAI::light_sss_fixed(
        utt,
        vec![Box::new(EmptyAI) as Box<dyn AI>],
        1,
        "test",
        0,
    );
    let action = silent.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert_legal(&gs, 0, &action);
    for unit in gs.get_units().iter().filter(|unit| unit.player == 0) {
        let present = action
            .actions
            .iter()
            .find(|(action_unit, _)| action_unit.slot == unit.slot)
            .unwrap_or_else(|| panic!("unit {} has no explicit action", unit.id));
        assert_eq!(present.1.action_type, TYPE_NONE);
    }
}

#[test]
fn mixedbot_fixed_reduced_state_uses_the_units_own_sight() {
    let mut gs = load("8x8/basesWorkers8x8.xml");
    let base_slot;
    let worker_slot;
    {
        let table = gs.utt().clone();
        let pgs = gs.pgs_mut();
        let base = pgs
            .units
            .iter()
            .find(|unit| {
                unit.player == 0
                    && table
                        .get_unit_type(unit.type_id)
                        .map(|unit_type| unit_type.name == "Base")
                        .unwrap_or(false)
            })
            .unwrap()
            .clone();
        let worker = pgs
            .units
            .iter()
            .find(|unit| {
                unit.player == 1
                    && table
                        .get_unit_type(unit.type_id)
                        .map(|unit_type| unit_type.name == "Worker")
                        .unwrap_or(false)
            })
            .unwrap()
            .clone();
        base_slot = base.slot;
        worker_slot = worker.slot;
        pgs.units
            .retain(|unit| unit.slot == base_slot || unit.slot == worker_slot);
        let base = pgs
            .units
            .iter_mut()
            .find(|unit| unit.slot == base_slot)
            .unwrap();
        base.x = 0;
        base.y = 0;
        let worker = pgs
            .units
            .iter_mut()
            .find(|unit| unit.slot == worker_slot)
            .unwrap();
        worker.x = 5;
        worker.y = 0;
    }

    let faithful = reduced_game_state(&gs);
    assert!(
        !faithful
            .get_units()
            .iter()
            .any(|unit| unit.slot == base_slot),
        "faithful code checks the enemy's sight radius"
    );

    let fixed = reduced_game_state_fixed(&gs);
    assert!(
        fixed.get_units().iter().any(|unit| unit.slot == base_slot),
        "fixed code checks the base's own sight radius"
    );
}

#[test]
fn mixedbot_fixed_forwards_budget_and_returns_first_action() {
    let gs = load("8x8/basesWorkers8x8.xml");
    let mut bot = MixedBotFixed::with_seed(gs.utt().clone(), 11);
    bot.set_time_budget(30);
    let action = bot.get_action(0, &gs).unwrap();
    assert_legal(&gs, 0, &action);
    assert!(!action.is_empty(), "fixed first action must not be empty");
    // 8x8 weights are 30/70 with decay 0: 30*30/100-5 = 4, 30*70/100-5 = 16.
    assert_eq!(bot.strategy_time_budget(), Some(4));
    assert_eq!(bot.tactics_time_budget(), Some(16));
    assert_eq!(bot.time_budget(), 30);
}

#[test]
fn tiamat_fixed_forwards_budget_drops_stale_base_and_clones_scripts() {
    let gs = load("8x8/basesWorkers8x8.xml");
    let utt = gs.utt().clone();
    let mut ai = TiamatFixed::with_config(
        utt.clone(),
        TiamatConfig {
            inner_time_budget: 5,
            lookahead: 10,
            sum_playouts: 1,
            seed: 3,
            ..TiamatConfig::default()
        },
    );
    ai.set_time_budget(7);
    assert_eq!(ai.time_budget(), 7);
    let action = ai.get_action(0, &gs).unwrap();
    assert_legal(&gs, 0, &action);
    assert_eq!(ai.base_ai().unwrap().time_budget(), 7);
    assert_eq!(ai.base_ai().unwrap().playout_lookahead(), 10);
    ai.reset();
    assert!(ai.base_ai().is_none());

    // The fixed SSS clone keeps its script portfolio.
    let creator = TiamatScriptsCreator::new(&utt, 300).unwrap();
    let script = creator.scripts_mix_reduced_set()[48].clone();
    let scripts = vec![Rc::new(RefCell::new(PortfolioScript::new(
        script.java_to_string(),
        Box::new(script),
    )))];
    let sss =
        SssScriptChoiceRandom::new_with_scripts_fixed(utt.clone(), scripts, "test", 1, 1, 1, 3);
    let mut clone = sss.clone_box();
    let action = clone.get_action(0, &gs).unwrap();
    assert_legal(&gs, 0, &action);
    assert!(!action.is_empty());
}

#[test]
fn fixed_variants_play_legal_8x8_smoke_games() {
    let map = "8x8/basesWorkers8x8.xml";

    // IzanagiFixed vs PassiveAI.
    let izanagi_utt = utt();
    let mut gs = load(map);
    let mut bot = IzanagiFixed::with_search_iterations(izanagi_utt, 1, 21);
    let mut passive = microrts::ai::PassiveAI;
    for _ in 0..20 {
        if gs.get_time() >= 20 || gs.gameover() {
            break;
        }
        if gs.can_execute_any_action(0) {
            let mut action = bot.get_action(0, &gs).unwrap();
            assert_legal(&gs, 0, &action);
            gs.issue(&mut action);
        }
        if gs.can_execute_any_action(1) {
            let mut action = passive.get_action(1, &gs).unwrap();
            gs.issue(&mut action);
        }
        gs.cycle().unwrap();
    }
    assert!(gs.get_time() > 0 && gs.integrity_check());

    // MixedBotFixed vs PassiveAI with a small search budget.
    let mixed_utt = utt();
    let mut gs = load(map);
    let mut bot = MixedBotFixed::with_seed(mixed_utt, 22);
    bot.set_search_budget_override(Some(2));
    let mut passive = microrts::ai::PassiveAI;
    for _ in 0..20 {
        if gs.get_time() >= 20 || gs.gameover() {
            break;
        }
        if gs.can_execute_any_action(0) {
            let mut action = bot.get_action(0, &gs).unwrap();
            assert_legal(&gs, 0, &action);
            gs.issue(&mut action);
        }
        if gs.can_execute_any_action(1) {
            let mut action = passive.get_action(1, &gs).unwrap();
            gs.issue(&mut action);
        }
        gs.cycle().unwrap();
    }
    assert!(gs.get_time() > 0 && gs.integrity_check());

    // TiamatFixed vs PassiveAI with a tiny inner budget.
    let utt = utt();
    let mut gs = load(map);
    let mut bot = TiamatFixed::with_config(
        utt,
        TiamatConfig {
            inner_time_budget: 1,
            lookahead: 2,
            sum_playouts: 1,
            seed: 23,
            ..TiamatConfig::default()
        },
    );
    let mut passive = microrts::ai::PassiveAI;
    for _ in 0..20 {
        if gs.get_time() >= 20 || gs.gameover() {
            break;
        }
        if gs.can_execute_any_action(0) {
            let mut action = bot.get_action(0, &gs).unwrap();
            assert_legal(&gs, 0, &action);
            gs.issue(&mut action);
        }
        if gs.can_execute_any_action(1) {
            let mut action = passive.get_action(1, &gs).unwrap();
            gs.issue(&mut action);
        }
        gs.cycle().unwrap();
    }
    assert!(gs.get_time() > 0 && gs.integrity_check());
}

#[test]
fn fixed_inner_first_actions_are_not_empty() {
    let gs = load("8x8/basesWorkers8x8.xml");
    let utt = gs.utt().clone();

    let mut tiamat = ImprovedTiamat::new_fixed(utt.clone(), 5);
    tiamat.set_time_budget(1);
    tiamat.start_new_computation(0, &gs);
    let action = tiamat.get_best_action_so_far().unwrap();
    assert_legal(&gs, 0, &action);
    assert!(!action.is_empty());

    let mut capivara = ImprovedCapivara::new_fixed(utt, 6);
    capivara.set_time_budget(1);
    capivara.start_new_computation(0, &gs);
    let action = capivara.get_best_action_so_far().unwrap();
    assert_legal(&gs, 0, &action);
    assert!(!action.is_empty());
}

#[test]
fn mixed_cmab_fixed_has_guarded_statistics() {
    let utt = utt();
    let creator = microrts::ai::bots::mixedbot::scripts::ScriptsCreator::new(&utt, 300);
    let scripts: Vec<Box<dyn AI>> = creator
        .reduced
        .iter()
        .take(1)
        .map(|config| {
            Box::new(
                microrts::ai::bots::mixedbot::scripts::BasicExpandedConfigurableScript::from_config(
                    utt.clone(),
                    config,
                ),
            ) as Box<dyn AI>
        })
        .collect();
    let mut ai = MixedCmab::new(
        utt,
        10_000,
        -1,
        100,
        1,
        0.3,
        0.0,
        0.4,
        0,
        Box::new(RandomBiasedAI::new(1)),
        Arc::new(SimpleSqrtEvaluationFunction::number3()),
        true,
        "ManagerClosestEnemy",
        1,
        scripts,
        "test",
        1,
    );
    ai.enable_fixed_edge_cases();
    let stats = ai.statistics_string();
    assert!(!stats.contains("NaN"), "{stats}");
}
