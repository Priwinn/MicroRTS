use std::path::Path;

use microrts::action::{
    DIRECTION_DOWN, DIRECTION_UP, TYPE_ATTACK_LOCATION, TYPE_HARVEST, TYPE_MOVE, TYPE_PRODUCE,
};
use microrts::ai::abstraction::{
    CRush_V1, CRush_V2, POHeavyRush, POLightRush, PORangedRush, POWorkerRush, WorkerRushPlusPlus,
};
use microrts::ai::{make_ai_with_utt, AI};
use microrts::observation::PartiallyObservableGameState;
use microrts::units::{Player, Unit, UnitTypeTable};
use microrts::{Game, GameSettings, GameState, PhysicalGameState};

fn map(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps")
        .join(name)
        .to_string_lossy()
        .to_string()
}

fn state(name: &str) -> GameState {
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(&map(name), &utt).unwrap();
    GameState::new(pgs, utt)
}

fn unit_type(utt: &UnitTypeTable, name: &str) -> usize {
    utt.index_of_name(name).unwrap()
}

fn add_unit(
    pgs: &mut PhysicalGameState,
    utt: &UnitTypeTable,
    player: i32,
    type_name: &str,
    x: i32,
    y: i32,
) {
    let type_id = unit_type(utt, type_name);
    let hp = utt.unit_types[type_id].hp;
    pgs.add_unit(Unit::new(player, type_id, hp, x, y, 0))
        .unwrap();
}

#[test]
fn new_abstraction_variants_are_registered_by_name() {
    let utt = UnitTypeTable::new(1, 1);
    let cases = [
        (
            "WorkerRushPlusPlus",
            "ai.abstraction.WorkerRushPlusPlus",
            "WorkerRushPlusPlus",
        ),
        ("CRush_V1", "ai.abstraction.cRush.CRush_V1", "CRush_V1"),
        ("CRush_V2", "ai.abstraction.cRush.CRush_V2", "CRush_V2"),
        (
            "POWorkerRush",
            "ai.abstraction.partialobservability.POWorkerRush",
            "POWorkerRush",
        ),
        (
            "POLightRush",
            "ai.abstraction.partialobservability.POLightRush",
            "POLightRush",
        ),
        (
            "POHeavyRush",
            "ai.abstraction.partialobservability.POHeavyRush",
            "POHeavyRush",
        ),
        (
            "PORangedRush",
            "ai.abstraction.partialobservability.PORangedRush",
            "PORangedRush",
        ),
    ];
    for (short, java, expected) in cases {
        let ai = make_ai_with_utt(short, 0, &utt).unwrap();
        assert_eq!(ai.name(), expected);
        let ai = make_ai_with_utt(java, 0, &utt).unwrap();
        assert_eq!(ai.name(), expected);
    }
}

#[test]
fn new_abstraction_variants_return_legal_actions() {
    let utt = UnitTypeTable::new(1, 1);
    let gs = state("8x8/basesWorkers8x8.xml");
    let mut ais: Vec<Box<dyn AI>> = vec![
        Box::new(WorkerRushPlusPlus::new(utt.clone())),
        Box::new(CRush_V1::new(utt.clone())),
        Box::new(CRush_V2::new(utt.clone())),
        Box::new(POWorkerRush::new(utt.clone())),
        Box::new(POLightRush::new(utt.clone())),
        Box::new(POHeavyRush::new(utt.clone())),
        Box::new(PORangedRush::new(utt.clone())),
    ];
    for ai in &mut ais {
        let action = ai.get_action(0, &gs).unwrap();
        assert!(!action.is_empty(), "{} returned no action", ai.name());
        assert!(
            action.actions.iter().all(|(unit, _)| unit.player == 0),
            "{} returned an action for the wrong player",
            ai.name()
        );
        assert_eq!(ai.clone_box().name(), ai.name());
    }
}

#[test]
fn worker_rush_plus_plus_trains_from_the_initial_base() {
    let utt = UnitTypeTable::new(1, 1);
    let gs = state("8x8/basesWorkers8x8.xml");
    let mut ai = WorkerRushPlusPlus::new(utt);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(action
        .actions
        .iter()
        .any(|(_, action)| action.action_type == TYPE_PRODUCE));
}

#[test]
fn new_abstraction_variants_run_headless_matches() {
    for (ai, map_name) in [
        ("WorkerRushPlusPlus", "8x8/basesWorkers8x8.xml"),
        ("CRush_V1", "8x8/basesWorkers8x8.xml"),
        ("CRush_V2", "24x24/basesWorkers24x24.xml"),
        ("POWorkerRush", "8x8/basesWorkers8x8.xml"),
        ("POLightRush", "8x8/basesWorkers8x8.xml"),
        ("POHeavyRush", "8x8/basesWorkers8x8.xml"),
        ("PORangedRush", "8x8/basesWorkers8x8.xml"),
    ] {
        let settings = GameSettings {
            map: map(map_name),
            max_cycles: 40,
            ai1: ai.to_string(),
            ai2: "passive".to_string(),
            ..Default::default()
        };
        let mut game = Game::new(settings).unwrap();
        let result = game.run().unwrap();
        assert_eq!(result.time, 40, "{ai} did not run to the cycle limit");
    }
}

#[test]
fn po_variants_explore_when_no_enemy_is_visible() {
    let utt = UnitTypeTable::new(1, 1);
    let mut pgs = PhysicalGameState::new(8, 8);
    pgs.add_player(Player::new(0, 0)).unwrap();
    pgs.add_player(Player::new(1, 0)).unwrap();
    // A lone Light with sight radius 2; the enemy base at (7, 7) is hidden.
    add_unit(&mut pgs, &utt, 0, "Light", 1, 1);
    add_unit(&mut pgs, &utt, 1, "Base", 7, 7);
    let gs = GameState::new(pgs, utt.clone());

    let view = PartiallyObservableGameState::new(&gs, 0);
    assert_eq!(view.partial_observer(), Some(0));
    assert!(view.get_units().iter().all(|unit| unit.player != 1));

    let mut ai = POWorkerRush::new(utt);
    let action = ai.get_action(0, &view).unwrap();
    assert!(
        action
            .actions
            .iter()
            .any(|(_, action)| action.action_type == TYPE_MOVE),
        "the PO AI did not explore when all enemies were hidden"
    );

    // In a fully observable state the same AI keeps the base-class behavior
    // (it attacks the visible enemy instead of exploring).
    let mut ai = POWorkerRush::new(UnitTypeTable::new(1, 1));
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
}

#[test]
fn worker_rush_harvest_worker_falls_back_to_combat_like_java() {
    // This is the worker-behavior edge that the old simplified RushAI missed:
    // WorkerRush's single harvest worker is put back into the free-worker list
    // when it cannot harvest (cargo with no base, or no resource and no base),
    // and then attacks. The previously failing PO-vs-WorkerRush partial game
    // diverged precisely because the simplified worker stayed idle instead.
    for cargo in [0, 1] {
        let utt = UnitTypeTable::new(1, 1);
        let mut pgs = PhysicalGameState::new(8, 8);
        pgs.add_player(Player::new(0, 0)).unwrap();
        pgs.add_player(Player::new(1, 0)).unwrap();
        let worker_type = unit_type(&utt, "Worker");
        let worker = Unit::new(0, worker_type, utt.unit_types[worker_type].hp, 1, 1, cargo);
        let worker_id = worker.id;
        pgs.add_unit(worker).unwrap();
        add_unit(&mut pgs, &utt, 1, "Light", 6, 6);
        let gs = GameState::new(pgs, utt.clone());

        let mut ai = make_ai_with_utt("WorkerRushJava", 0, &utt).unwrap();
        let action = ai.get_action(0, &gs).unwrap();
        assert!(
            action
                .actions
                .iter()
                .any(|(unit, action)| unit.id == worker_id && action.action_type == TYPE_MOVE),
            "cargo={cargo}: the harvest worker did not fall back to attacking"
        );
    }
}

#[test]
fn worker_defense_matches_java_at_cycle_210() {
    microrts::rng::reset_next_unit_id(0);
    microrts::rng::set_all_seeds(12345);
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(&map("8x8/basesWorkers8x8.xml"), &utt).unwrap();
    let mut gs = GameState::new(pgs, utt.clone());
    let mut ai1 = make_ai_with_utt("WorkerDefenseJava", 12345, &utt).unwrap();
    let mut ai2 = make_ai_with_utt("LightRushJava", 13345, &utt).unwrap();
    ai1.reset_with_utt(&utt);
    ai2.reset_with_utt(&utt);

    let mut cycle_210: Vec<(i32, i32, i32, i32, i32)> = Vec::new();
    while gs.get_time() < 250 {
        let mut pa1 = ai1.get_action(0, &gs).unwrap();
        let mut pa2 = ai2.get_action(1, &gs).unwrap();
        if gs.get_time() == 210 {
            cycle_210 = pa1
                .actions
                .iter()
                .map(|(unit, action)| {
                    let live = gs.pgs().get_unit_by_slot(unit.slot).unwrap();
                    (
                        live.x,
                        live.y,
                        action.action_type,
                        action.parameter,
                        if action.action_type == TYPE_ATTACK_LOCATION {
                            action.x * 16 + action.y
                        } else {
                            0
                        },
                    )
                })
                .collect();
        }
        gs.issue_safe(&mut pa1).unwrap();
        gs.issue_safe(&mut pa2).unwrap();
        gs.cycle().unwrap();
    }

    // This is the exact ordered action stream at the cycle where the old
    // configurable defense path first diverged from Java.
    assert_eq!(
        cycle_210,
        vec![
            (0, 1, TYPE_HARVEST, DIRECTION_UP, 0),
            (3, 2, TYPE_MOVE, DIRECTION_DOWN, 0),
            (4, 3, TYPE_MOVE, DIRECTION_DOWN, 0),
            (3, 4, TYPE_MOVE, DIRECTION_DOWN, 0),
            (5, 2, TYPE_MOVE, DIRECTION_DOWN, 0),
        ]
    );
}

#[test]
fn crush_ranged_actions_run_without_a_barracks_or_base() {
    let utt = UnitTypeTable::new(1, 1);
    let mut pgs = PhysicalGameState::new(20, 20);
    pgs.add_player(Player::new(0, 0)).unwrap();
    pgs.add_player(Player::new(1, 0)).unwrap();
    add_unit(&mut pgs, &utt, 0, "Ranged", 1, 1);
    add_unit(&mut pgs, &utt, 0, "Ranged", 2, 2);
    add_unit(&mut pgs, &utt, 1, "Heavy", 8, 8);
    let mut gs = GameState::new(pgs, utt.clone());
    gs.time = 500;

    // V1 uses RangedAttack and tolerates a null barracks.
    let mut v1 = CRush_V1::new(utt.clone());
    let action = v1.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());

    // V2 uses CRanged_Tactic; the formation branch is reached because the
    // second ranged unit is closer to the target and timeToAttack is false.
    let mut v2 = CRush_V2::new(utt);
    let action = v2.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
}
