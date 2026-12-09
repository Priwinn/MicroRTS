//! Focused tests for the corrected (`*Fixed`) abstraction and bot variants.
//!
//! The faithful ports are unchanged; these tests exercise only the corrected
//! building-position search, cRush target scans, Coac building placement and
//! mayari move/build validation.

use std::path::Path;

use microrts::action::{
    PlayerAction, ResourceUsage, UnitAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_RIGHT,
    DIRECTION_UP, TYPE_MOVE, TYPE_NONE, TYPE_PRODUCE,
};
use microrts::ai::abstraction::{
    AbstractionLayerAI, CRangedTacticAction, CRush_V1, CRush_V1Fixed, UnitMemory,
};
use microrts::ai::bots::{CoacAI, CoacAIFixed};
use microrts::ai::{make_ai_with_utt, PassiveAI, AI};
use microrts::pathfinding::AStarPathFinder;
use microrts::pgs::TERRAIN_WALL;
use microrts::units::{Player, Unit, UnitTypeTable};
use microrts::{GameState, PhysicalGameState, UnitActionAssignment};

fn repo(path: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(path)
        .to_string_lossy()
        .to_string()
}

fn utt() -> UnitTypeTable {
    UnitTypeTable::new(1, 1)
}

fn load_state(map: &str) -> GameState {
    let utt = utt();
    let pgs = PhysicalGameState::load(&repo(map), &utt).unwrap();
    GameState::new(pgs, utt)
}

fn empty_state(width: i32, height: i32, resources0: i32, resources1: i32) -> GameState {
    let utt = utt();
    let mut pgs = PhysicalGameState::new(width, height);
    pgs.add_player(Player::new(0, resources0)).unwrap();
    pgs.add_player(Player::new(1, resources1)).unwrap();
    GameState::new(pgs, utt)
}

fn unit_action<'a>(action: &'a PlayerAction, unit: &Unit) -> &'a UnitAction {
    action
        .get_action(unit)
        .unwrap_or_else(|| panic!("no action for unit {}", unit.id))
}

#[test]
fn fixed_building_position_respects_pending_move_reservations() {
    let utt = utt();
    let worker_type = utt.index_of_name("Worker").unwrap();
    let base_type = utt.index_of_name("Base").unwrap();

    let mut gs = empty_state(8, 8, 0, 0);
    let mover = {
        let pgs = gs.pgs_mut();
        // The builder's own cell and the two blocked cells above it.
        pgs.set_terrain(1, 1, TERRAIN_WALL);
        pgs.set_terrain(2, 1, TERRAIN_WALL);
        pgs.add_unit(Unit::new(0, worker_type, 1, 2, 2, 0)).unwrap();
        let mover = Unit::new(0, worker_type, 1, 3, 0, 0);
        pgs.add_unit(mover.clone()).unwrap();
        pgs.add_unit(Unit::new(1, base_type, 10, 7, 7, 0)).unwrap();
        mover
    };

    // A move already issued into (3, 1): Java's `findBuildingPosition` (which
    // only sees `PhysicalGameState.getAllFree`) treats it as free.
    let slot = gs
        .get_units()
        .iter()
        .find(|u| u.id == mover.id)
        .unwrap()
        .slot;
    gs.unit_actions.push(UnitActionAssignment::new(
        slot,
        UnitAction::with_parameter(TYPE_MOVE, DIRECTION_DOWN),
        0,
    ));

    let layer = AbstractionLayerAI::new(AStarPathFinder::default());
    let faithful = layer.find_building_position(&[], 2, 2, gs.pgs());
    assert_eq!(
        faithful,
        3 + 8,
        "faithful search picks the pending move target"
    );

    let fixed = layer.find_building_position_fixed(&[], 2, 2, &gs);
    assert_ne!(fixed, faithful);
    assert!(fixed >= 0);
    let fx = fixed % 8;
    let fy = fixed / 8;
    assert!(
        gs.get_all_free()[fx as usize][fy as usize],
        "fixed search must pick a cell free after reservations"
    );
}

#[test]
fn fixed_build_refuses_a_missing_position() {
    let utt = utt();
    let worker_type = utt.index_of_name("Worker").unwrap();

    let mut pgs = PhysicalGameState::new(2, 2);
    pgs.add_player(Player::new(0, 100)).unwrap();
    pgs.add_player(Player::new(1, 100)).unwrap();
    pgs.set_terrain(1, 0, TERRAIN_WALL);
    pgs.set_terrain(0, 1, TERRAIN_WALL);
    pgs.set_terrain(1, 1, TERRAIN_WALL);
    pgs.add_unit(Unit::new(0, worker_type, 1, 0, 0, 0)).unwrap();
    let gs = GameState::new(pgs, utt.clone());
    let unit = gs.get_units()[0].clone();
    let base_type = utt.index_of_name("Base").unwrap();

    let mut faithful = AbstractionLayerAI::new(AStarPathFinder::default());
    let mut reserved = Vec::new();
    assert!(faithful.java_build_if_not_already_building(
        &unit,
        base_type,
        0,
        0,
        &mut reserved,
        gs.pgs()
    ));
    match faithful.get_abstract_action(unit.slot) {
        Some(microrts::ai::abstraction::AbstractAction::Build { x, y, .. }) => {
            assert_eq!(*x, -1);
            assert_eq!(*y, 0);
        }
        _ => panic!("Java queues a Build at (-1, 0)"),
    }
    assert_eq!(reserved, vec![usize::MAX]);

    let mut fixed = AbstractionLayerAI::new(AStarPathFinder::default());
    let mut reserved = Vec::new();
    assert!(!fixed.build_if_not_already_building_fixed(&unit, base_type, 0, 0, &mut reserved, &gs));
    assert!(fixed.get_abstract_action(unit.slot).is_none());
    assert!(reserved.is_empty());
}

#[test]
fn fixed_rush_defense_and_crush_registry_names() {
    let utt = utt();
    let cases = [
        ("WorkerRushFixed", "ai.fixed.abstraction.WorkerRushFixed"),
        ("LightRushFixed", "ai.fixed.abstraction.LightRushFixed"),
        ("HeavyRushFixed", "ai.fixed.abstraction.HeavyRushFixed"),
        ("RangedRushFixed", "ai.fixed.abstraction.RangedRushFixed"),
        (
            "WorkerDefenseFixed",
            "ai.fixed.abstraction.WorkerDefenseFixed",
        ),
        (
            "LightDefenseFixed",
            "ai.fixed.abstraction.LightDefenseFixed",
        ),
        (
            "HeavyDefenseFixed",
            "ai.fixed.abstraction.HeavyDefenseFixed",
        ),
        (
            "RangedDefenseFixed",
            "ai.fixed.abstraction.RangedDefenseFixed",
        ),
        ("CRush_V1Fixed", "ai.fixed.abstraction.CRush_V1Fixed"),
        ("CRush_V2Fixed", "ai.fixed.abstraction.CRush_V2Fixed"),
        (
            "WorkerRushPlusPlusFixed",
            "ai.fixed.abstraction.WorkerRushPlusPlusFixed",
        ),
        (
            "POWorkerRushFixed",
            "ai.fixed.abstraction.POWorkerRushFixed",
        ),
        ("POLightRushFixed", "ai.fixed.abstraction.POLightRushFixed"),
        ("POHeavyRushFixed", "ai.fixed.abstraction.POHeavyRushFixed"),
        (
            "PORangedRushFixed",
            "ai.fixed.abstraction.PORangedRushFixed",
        ),
        ("CoacAIFixed", "ai.fixed.coac.CoacAIFixed"),
        ("MayariFixed", "ai.fixed.mayari.MayariFixed"),
    ];
    for (short, scoped) in cases {
        let a = make_ai_with_utt(short, 7, &utt).expect("short name");
        let b = make_ai_with_utt(scoped, 7, &utt).expect("scoped name");
        assert_eq!(a.name(), short);
        assert_eq!(b.name(), short);
    }
}

#[test]
fn fixed_rush_and_defense_smoke_games_are_legal() {
    let fixed_names = [
        "WorkerRushFixed",
        "LightRushFixed",
        "HeavyRushFixed",
        "RangedRushFixed",
        "WorkerDefenseFixed",
        "LightDefenseFixed",
        "HeavyDefenseFixed",
        "RangedDefenseFixed",
        "CRush_V1Fixed",
        "CRush_V2Fixed",
        "WorkerRushPlusPlusFixed",
        "POWorkerRushFixed",
        "POLightRushFixed",
        "POHeavyRushFixed",
        "PORangedRushFixed",
    ];
    for name in fixed_names {
        let utt = utt();
        let gs = load_state("maps/8x8/basesWorkers8x8.xml");
        let mut ai = make_ai_with_utt(name, 12345, &utt).unwrap();
        let mut passive = PassiveAI;
        let mut gs = gs;
        while gs.get_time() < 40 {
            for player in 0..2 {
                let mut action = if player == 0 {
                    ai.get_action(player, &gs)
                } else {
                    passive.get_action(player, &gs)
                }
                .unwrap();
                assert!(action.integrity_check(), "{name}: bad PlayerAction");
                for (unit, ua) in &action.actions {
                    if ua.action_type != TYPE_NONE {
                        assert!(
                            gs.is_unit_action_allowed(unit, ua),
                            "{name}: illegal action {ua:?} for unit {} at t={}",
                            unit.id,
                            gs.get_time()
                        );
                    }
                }
                gs.issue_safe(&mut action).unwrap();
            }
            gs.cycle().unwrap();
        }
    }
}

#[test]
fn crush_fixed_uses_separate_nearest_barracks_distance() {
    let utt = utt();
    let ranged = utt.index_of_name("Ranged").unwrap();
    let heavy = utt.index_of_name("Heavy").unwrap();
    let barracks = utt.index_of_name("Barracks").unwrap();

    let mut pgs = PhysicalGameState::new(8, 8);
    pgs.add_player(Player::new(0, 0)).unwrap();
    pgs.add_player(Player::new(1, 0)).unwrap();
    let ranged_unit = Unit::new(0, ranged, 1, 4, 4, 0);
    pgs.add_unit(ranged_unit.clone()).unwrap();
    // Far barracks first, then a nearer enemy, then a nearer barracks. Java's
    // shared `closestDistance` rejects the last barracks.
    pgs.add_unit(Unit::new(0, barracks, 4, 0, 4, 0)).unwrap();
    pgs.add_unit(Unit::new(1, heavy, 4, 5, 4, 0)).unwrap();
    pgs.add_unit(Unit::new(0, barracks, 4, 1, 4, 0)).unwrap();
    let gs = GameState::new(pgs, utt.clone());
    let ranged_unit = gs
        .get_units()
        .iter()
        .find(|u| u.type_id == ranged)
        .unwrap()
        .clone();

    let mut faithful = CRush_V1::new(utt.clone());
    let faithful_action = faithful.get_action(0, &gs).unwrap();
    let faithful_ua = unit_action(&faithful_action, &ranged_unit);
    assert_eq!(faithful_ua.action_type, TYPE_MOVE);
    assert_eq!(faithful_ua.parameter, DIRECTION_LEFT);

    let mut fixed = CRush_V1Fixed::new(utt.clone());
    let fixed_action = fixed.get_action(0, &gs).unwrap();
    let fixed_ua = unit_action(&fixed_action, &ranged_unit);
    assert_eq!(
        fixed_ua.action_type, TYPE_NONE,
        "the nearer barracks is already within retreat range"
    );
}

#[test]
fn c_ranged_tactic_fixed_excludes_neutral_bases() {
    let utt = utt();
    let worker = utt.index_of_name("Worker").unwrap();
    let ranged = utt.index_of_name("Ranged").unwrap();
    let base = utt.index_of_name("Base").unwrap();

    let mut pgs = PhysicalGameState::new(8, 8);
    pgs.add_player(Player::new(0, 0)).unwrap();
    pgs.add_player(Player::new(1, 0)).unwrap();
    let actor = Unit::new(0, worker, 1, 1, 1, 0);
    pgs.add_unit(actor.clone()).unwrap();
    pgs.add_unit(Unit::new(0, ranged, 1, 6, 1, 0)).unwrap();
    let target = Unit::new(1, worker, 1, 1, 6, 0);
    pgs.add_unit(target.clone()).unwrap();
    pgs.add_unit(Unit::new(1, worker, 1, 7, 6, 0)).unwrap();
    let neutral = Unit::new(-1, base, 10, 7, 0, 0);
    pgs.add_unit(neutral.clone()).unwrap();
    let gs = GameState::new(pgs, utt.clone());
    let actor = gs
        .get_units()
        .iter()
        .find(|u| u.id == actor.id)
        .unwrap()
        .clone();
    let target = gs
        .get_units()
        .iter()
        .find(|u| u.id == target.id)
        .unwrap()
        .clone();
    let neutral = gs
        .get_units()
        .iter()
        .find(|u| u.player == -1)
        .unwrap()
        .clone();

    let run = |fixed: bool| {
        let mut action = CRangedTacticAction {
            unit: actor.slot,
            target: UnitMemory::new(&target),
            home: None,
            enemy_base: Some(UnitMemory::new(&neutral)),
            player: 0,
            pf: microrts::ai::abstraction::shared_path_finder(AStarPathFinder::default()),
            fixed,
        };
        action
            .execute_with(&gs, &mut ResourceUsage::default(), None)
            .expect("a move is expected")
    };

    let faithful = run(false);
    let fixed = run(true);
    assert_eq!(faithful.action_type, TYPE_MOVE);
    assert_eq!(
        faithful.parameter, DIRECTION_RIGHT,
        "moves right towards the ally at (6,1)"
    );
    assert_eq!(fixed.action_type, TYPE_MOVE);
    assert_eq!(
        fixed.parameter, DIRECTION_DOWN,
        "neutral base no longer hides the attack decision"
    );
}

#[test]
fn coac_fixed_barracks_position_respects_terrain() {
    let utt = utt();
    let worker_type = utt.index_of_name("Worker").unwrap();
    let base_type = utt.index_of_name("Base").unwrap();
    let barracks_type = utt.index_of_name("Barracks").unwrap();

    let mut pgs = PhysicalGameState::new(8, 8);
    pgs.add_player(Player::new(0, 20)).unwrap();
    pgs.add_player(Player::new(1, 0)).unwrap();
    pgs.add_unit(Unit::new(0, base_type, 10, 2, 2, 0)).unwrap();
    let worker = Unit::new(0, worker_type, 1, 3, 3, 0);
    pgs.add_unit(worker.clone()).unwrap();
    pgs.add_unit(Unit::new(1, base_type, 10, 7, 7, 0)).unwrap();
    // The only candidate Java accepts for the barracks is a wall cell; the
    // other three neighbours are occupied by neutral units.
    pgs.set_terrain(3, 2, TERRAIN_WALL);
    for (x, y) in [(3, 4), (4, 3), (2, 3)] {
        pgs.add_unit(Unit::new(-1, worker_type, 1, x, y, 0))
            .unwrap();
    }
    let gs = GameState::new(pgs, utt.clone());
    let worker = gs
        .get_units()
        .iter()
        .find(|u| u.id == worker.id)
        .unwrap()
        .clone();

    let mut faithful = CoacAI::new(&utt);
    let faithful_action = faithful.get_action(0, &gs).unwrap();
    let faithful_ua = unit_action(&faithful_action, &worker);
    assert_eq!(faithful_ua.action_type, TYPE_PRODUCE);
    assert_eq!(faithful_ua.unit_type, Some(barracks_type));
    assert_eq!(faithful_ua.parameter, DIRECTION_UP, "builds into the wall");

    let mut fixed = CoacAIFixed::new(&utt);
    let fixed_action = fixed.get_action(0, &gs).unwrap();
    let fixed_ua = unit_action(&fixed_action, &worker);
    assert_ne!(
        fixed_ua.action_type, TYPE_PRODUCE,
        "the fixed variant must not build into a wall"
    );
}

#[test]
fn coac_and_mayari_fixed_smoke_games_are_legal() {
    for name in ["CoacAIFixed", "MayariFixed"] {
        let utt = utt();
        let gs = load_state("maps/8x8/basesWorkers8x8.xml");
        let mut ai = make_ai_with_utt(name, 12345, &utt).unwrap();
        let mut passive = PassiveAI;
        let mut gs = gs;
        while gs.get_time() < 80 {
            for player in 0..2 {
                let mut action = if player == 0 {
                    ai.get_action(player, &gs)
                } else {
                    passive.get_action(player, &gs)
                }
                .unwrap();
                assert!(action.integrity_check(), "{name}: bad PlayerAction");
                for (unit, ua) in &action.actions {
                    if ua.action_type != TYPE_NONE {
                        assert!(
                            gs.is_unit_action_allowed(unit, ua),
                            "{name}: illegal action {ua:?} for unit {} at t={}",
                            unit.id,
                            gs.get_time()
                        );
                    }
                }
                gs.issue_safe(&mut action).unwrap();
            }
            gs.cycle().unwrap();
        }
    }
}
