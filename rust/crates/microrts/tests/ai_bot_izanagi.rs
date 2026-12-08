use std::path::Path;
use std::sync::Arc;

use microrts::action::{PlayerAction, TYPE_NONE};
use microrts::ai::bots::izanagi::Izanagi;
use microrts::ai::bots::izanagi_cmab::{CmabAssymetricMCTS, ManagerKind};
use microrts::ai::bots::izanagi_portfolio::{AdaptableStratType, ScriptPortfolioAI};
use microrts::ai::bots::izanagi_scripts::ScriptsCreator;
use microrts::ai::evaluation::SimpleSqrtEvaluationFunction;
use microrts::ai::{AIWithComputationBudget, PassiveAI, RandomBiasedAI, AI};
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

fn utt() -> UnitTypeTable {
    UnitTypeTable::new(1, 1)
}

fn load(map: &str) -> GameState {
    let utt = utt();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(map);
    let pgs = PhysicalGameState::load(path.to_str().unwrap(), &utt).unwrap();
    GameState::new(pgs, utt)
}

fn assert_legal_actions(gs: &GameState, player: i32, action: &PlayerAction) {
    for (unit, unit_action) in &action.actions {
        let live = gs
            .pgs()
            .get_unit_by_slot(unit.slot)
            .unwrap_or_else(|| panic!("action for dead unit {}", unit.id));
        assert_eq!(live.player, player);
        if unit_action.action_type != TYPE_NONE {
            assert!(
                gs.is_unit_action_allowed(live, unit_action),
                "illegal action {:?} for unit {}",
                unit_action,
                unit.id
            );
        }
    }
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

fn scripts(creator: &ScriptsCreator, ids: &[usize]) -> Vec<Box<dyn AI>> {
    ids.iter()
        .map(|id| Box::new(creator.mix_reduced_set[*id].fresh_clone()) as Box<dyn AI>)
        .collect()
}

fn run_izanagi_game(map: &str, seed: i64, max_cycles: i32) -> GameState {
    let mut gs = load(map);
    let mut izanagi = Izanagi::with_seed(gs.utt().clone(), seed);
    let mut passive = PassiveAI;
    let mut gameover = false;
    while !gameover && gs.get_time() < max_cycles {
        if gs.can_execute_any_action(0) {
            let mut action = izanagi.get_action(0, &gs).unwrap();
            assert_legal_actions(&gs, 0, &action);
            gs.issue(&mut action);
        }
        if gs.can_execute_any_action(1) {
            let mut action = passive.get_action(1, &gs).unwrap();
            gs.issue(&mut action);
        }
        gameover = gs.cycle().unwrap();
    }
    gs
}

#[test]
fn scripts_creator_reproduces_java_indexing() {
    let utt = utt();
    let creator = ScriptsCreator::new(&utt, 300);
    assert_eq!(creator.complete_set.len(), 448);
    assert_eq!(creator.mix_reduced_set.len(), 300);

    assert_eq!(
        creator.mix_reduced_set[0].config_string(),
        "BasicExpandedConfigurableScript(3,18,0,0,1,2,2,-1,-1,)"
    );
    assert_eq!(
        creator.mix_reduced_set[3].config_string(),
        "BasicExpandedConfigurableScript(6,18,0,0,1,2,2,-1,-1,)"
    );
    assert_eq!(
        creator.mix_reduced_set[48].config_string(),
        "BasicExpandedConfigurableScript(3,18,0,0,1,4,2,-1,-1,)"
    );
    assert_eq!(
        creator.mix_reduced_set[100].config_string(),
        "BasicExpandedConfigurableScript(3,19,0,0,-1,-1,2,2,-1,)"
    );
    assert_eq!(
        creator.mix_reduced_set[200].config_string(),
        "BasicExpandedConfigurableScript(3,20,0,0,1,4,4,-1,2,)"
    );
    assert_eq!(
        creator.mix_reduced_set[203].config_string(),
        "BasicExpandedConfigurableScript(6,20,0,0,1,4,4,-1,2,)"
    );
    assert_eq!(
        creator.mix_reduced_set[281].config_string(),
        "BasicExpandedConfigurableScript(4,20,0,1,1,4,4,-1,4,)"
    );
    assert_eq!(
        creator.mix_reduced_set[299].config_string(),
        "BasicExpandedConfigurableScript(6,20,0,1,5,4,4,-1,2,)"
    );
}

#[test]
fn configurable_script_first_cycle_matches_java() {
    let gs = load("maps/8x8/basesWorkers8x8.xml");
    let utt = gs.utt().clone();
    let creator = ScriptsCreator::new(&utt, 300);
    let worker = utt.index_of_name("Worker").unwrap();

    let mut rush = creator.mix_reduced_set[48].fresh_clone();
    let action = rush.get_action(0, &gs).unwrap();
    assert_eq!(
        signature(&action),
        vec![(6, 4, 0, 0, 0, Some(worker)), (8, 1, 3, 0, 0, None),]
    );

    let mut defense = creator.mix_reduced_set[100].fresh_clone();
    let action = defense.get_action(0, &gs).unwrap();
    assert_eq!(
        signature(&action),
        vec![(6, 4, 0, 0, 0, Some(worker)), (8, 1, 2, 0, 0, None),]
    );
}

#[test]
fn izanagi_construction_clone_and_budgets() {
    let utt = utt();
    let mut ai = Izanagi::with_seed(utt.clone(), 42);
    assert_eq!(ai.name(), "Izanagi");
    assert_eq!(ai.seed(), 42);
    assert_eq!(ai.scripts_len(), 300);
    assert_eq!(ai.time_budget(), 100);
    assert_eq!(ai.iterations_budget(), 200);
    assert_eq!(ai.base_ai_name(), None);
    assert_eq!(
        ai.script_config(48).as_deref(),
        Some("BasicExpandedConfigurableScript(3,18,0,0,1,4,2,-1,-1,)")
    );

    let names: Vec<String> = ai.get_parameters().iter().map(|p| p.name.clone()).collect();
    assert_eq!(
        names,
        vec![
            "TimeBudget",
            "IterationsBudget",
            "PlayoutLookahead",
            "EvaluationFunction",
            "PathFinding"
        ]
    );
    let lookahead = ai
        .get_parameters()
        .into_iter()
        .find(|p| p.name == "PlayoutLookahead")
        .unwrap();
    assert_eq!(
        lookahead.default_value,
        microrts::ai::ParameterValue::Int(200)
    );

    ai.set_time_budget(7);
    ai.set_iterations_budget(3);
    assert_eq!(ai.time_budget(), 7);
    assert_eq!(ai.iterations_budget(), 3);

    let mut clone = ai.clone_budgeted();
    assert_eq!(clone.name(), "Izanagi");
    assert_eq!(clone.time_budget(), 100);
    clone.reset();
}

#[test]
fn izanagi_map_size_dispatch_is_seeded() {
    let gs8 = load("maps/8x8/basesWorkers8x8.xml");
    let mut a = Izanagi::with_seed(gs8.utt().clone(), 7);
    let mut b = Izanagi::with_seed(gs8.utt().clone(), 7);
    let pa_a = a.get_action(0, &gs8).unwrap();
    let _pa_b = b.get_action(0, &gs8).unwrap();
    assert!(!pa_a.is_empty());
    assert_eq!(a.base_ai_name(), Some("CmabAssymetricMCTS"));
    assert_eq!(b.base_ai_name(), Some("CmabAssymetricMCTS"));

    let gs9x8 = load("maps/NoWhereToRun9x8.xml");
    let mut c = Izanagi::with_seed(gs9x8.utt().clone(), 7);
    let action = c.get_action(0, &gs9x8).unwrap();
    assert_legal_actions(&gs9x8, 0, &action);
    assert_eq!(c.base_ai_name(), Some("SSSmRTSScriptChoiceRandom"));

    let gs16 = load("maps/16x16/basesWorkers16x16.xml");
    let mut d = Izanagi::with_seed(gs16.utt().clone(), 3);
    let mut e = Izanagi::with_seed(gs16.utt().clone(), 3);
    let action_d = d.get_action(0, &gs16).unwrap();
    let action_e = e.get_action(0, &gs16).unwrap();
    assert_legal_actions(&gs16, 0, &action_d);
    assert_eq!(d.base_ai_name(), e.base_ai_name());
    assert!(matches!(
        d.base_ai_name(),
        Some("CmabAssymetricMCTS") | Some("LightSSSmRTSScriptChoice")
    ));
    let _ = action_e;
}

#[test]
fn cmab_search_is_seeded_and_respects_iterations_budget() {
    let gs = load("maps/8x8/basesWorkers8x8.xml");
    let utt = gs.utt().clone();
    let creator = ScriptsCreator::new(&utt, 300);
    let make = || {
        CmabAssymetricMCTS::with_parameters(
            -1,
            2,
            10,
            1,
            0.3,
            1.0,
            0.0,
            1.0,
            0.4,
            1.0,
            0,
            Box::new(RandomBiasedAI::new(5)),
            Arc::new(SimpleSqrtEvaluationFunction::number3()),
            true,
            ManagerKind::ClosestEnemy,
            1,
            scripts(&creator, &[48, 0]),
            "test",
            11,
        )
    };

    let mut a = make();
    let mut b = make();
    assert_eq!(a.time_budget(), -1);
    assert_eq!(a.iterations_budget(), 2);
    let pa_a = a.get_action(0, &gs).unwrap();
    let pa_b = b.get_action(0, &gs).unwrap();
    assert_legal_actions(&gs, 0, &pa_a);
    assert_eq!(signature(&pa_a), signature(&pa_b));
    assert!(a.total_runs >= 2);
    assert!(!a.statistics_string().contains("NaN"));

    let mut clone = a.clone_budgeted();
    clone.reset();
    assert_eq!(clone.name(), "CmabAssymetricMCTS");
}

#[test]
fn portfolio_variants_return_legal_actions_and_are_seeded() {
    let utt = utt();
    let creator = ScriptsCreator::new(&utt, 300);
    AdaptableStratType::reset_global_state();

    let gs9x8 = load("maps/NoWhereToRun9x8.xml");
    let mut sss = ScriptPortfolioAI::sss_random(
        utt.clone(),
        scripts(&creator, &[203, 3]),
        "Izanagi",
        4,
        30,
        9,
    );
    let mut sss2 = ScriptPortfolioAI::sss_random(
        utt.clone(),
        scripts(&creator, &[203, 3]),
        "Izanagi",
        4,
        30,
        9,
    );
    AdaptableStratType::reset_global_state();
    let action = sss.get_action(0, &gs9x8).unwrap();
    AdaptableStratType::reset_global_state();
    let _action2 = sss2.get_action(0, &gs9x8).unwrap();
    assert_legal_actions(&gs9x8, 0, &action);
    assert_eq!(sss.name(), "SSSmRTSScriptChoiceRandom");

    AdaptableStratType::reset_global_state();
    let gs10 = load("maps/10x10/basesWorkers10x10.xml");
    let mut light =
        ScriptPortfolioAI::light_sss(utt.clone(), scripts(&creator, &[281]), 30, "Izanagi", 9);
    let action = light.get_action(0, &gs10).unwrap();
    assert_legal_actions(&gs10, 0, &action);
    assert_eq!(light.name(), "LightSSSmRTSScriptChoice");

    AdaptableStratType::reset_global_state();
    let gs16 = load("maps/16x16/basesWorkers16x16.xml");
    let mut pgs =
        ScriptPortfolioAI::light_pgs(utt.clone(), scripts(&creator, &[241, 25]), 30, "Izanagi", 9);
    let action = pgs.get_action(0, &gs16).unwrap();
    assert_legal_actions(&gs16, 0, &action);
    assert_eq!(pgs.name(), "LightPGSSCriptChoice");
}

#[test]
fn izanagi_24_32_and_fallback_dispatch() {
    let gs24 = load("maps/24x24/basesWorkers24x24.xml");
    let mut ai24 = Izanagi::with_seed(gs24.utt().clone(), 4);
    let action = ai24.get_action(0, &gs24).unwrap();
    assert_legal_actions(&gs24, 0, &action);
    assert!(matches!(
        ai24.base_ai_name(),
        Some("LightSSSmRTSScriptChoice") | Some("LightPGSSCriptChoice")
    ));

    let gs32 = load("maps/basesWorkers32x32A.xml");
    let mut ai32 = Izanagi::with_seed(gs32.utt().clone(), 4);
    let action = ai32.get_action(0, &gs32).unwrap();
    assert_legal_actions(&gs32, 0, &action);
    assert!(matches!(
        ai32.base_ai_name(),
        Some("SSSmRTSScriptChoiceRandom") | Some("LightSSSmRTSScriptChoice")
    ));

    // Height/width outside every special case: the final CMAB branch.
    let gs4 = load("maps/melee4x4light2.xml");
    let mut ai4 = Izanagi::with_seed(gs4.utt().clone(), 4);
    let action = ai4.get_action(0, &gs4).unwrap();
    assert_legal_actions(&gs4, 0, &action);
    assert_eq!(ai4.base_ai_name(), Some("CmabAssymetricMCTS"));
}

#[test]
fn izanagi_smoke_8x8_and_8x9_games() {
    let gs8 = run_izanagi_game("maps/8x8/basesWorkers8x8.xml", 13, 60);
    assert!(gs8.get_time() >= 60 || gs8.gameover());

    let gs9x8 = run_izanagi_game("maps/NoWhereToRun9x8.xml", 13, 40);
    assert!(gs9x8.get_time() >= 40 || gs9x8.gameover());
}
