//! Focused regression tests for the Java semantic traps that are not covered
//! by the trace, generator, observation, reward, or conflict fixtures.

use microrts_core::map::uncompress_terrain;
use microrts_core::{
    GameState, PhysicalGameState, PlayerAction, UnitAction, UnitTypeTable, DIRECTION_NONE,
    TYPE_ATTACK_LOCATION, TYPE_HARVEST, TYPE_MOVE, TYPE_NONE, TYPE_PRODUCE, VERSION_ORIGINAL,
    VERSION_ORIGINAL_FINETUNED,
};
use std::path::PathBuf;

fn repository_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load(map: &str) -> (UnitTypeTable, PhysicalGameState) {
    let utt = UnitTypeTable::default();
    let path = repository_root().join(map);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let pgs = PhysicalGameState::from_xml_str(&text, &utt).unwrap();
    (utt, pgs)
}

#[test]
fn get_all_free_uses_java_orientation_for_non_square_maps() {
    let (_, pgs) = load("maps/NoWhereToRun9x8.xml");
    assert_ne!(pgs.get_width(), pgs.get_height());
    let free = pgs.get_all_free();
    assert_eq!(free.len(), pgs.get_width() as usize);
    for (x, column) in free.iter().enumerate() {
        assert_eq!(column.len(), pgs.get_height() as usize);
        for (y, value) in column.iter().enumerate() {
            let expected = pgs.get_terrain(x as i32, y as i32) == 0
                && pgs.get_unit_at(x as i32, y as i32).is_none();
            assert_eq!(*value, expected, "free[{x}][{y}]");
        }
    }
}

#[test]
fn compress_terrain_drops_a_final_run_of_one_like_java() {
    let cases: Vec<(Vec<i32>, &str)> = vec![
        (vec![0], ""),
        (vec![0, 1], "A"),
        (vec![0, 0, 1], "A2"),
        (vec![1, 1, 0, 0, 0], "B2A3"),
        (vec![0, 1, 0, 1, 0, 1], "ABABA"),
    ];
    for (terrain, expected) in cases {
        let width = terrain.len() as i32;
        let pgs = PhysicalGameState::with_terrain(width, 1, terrain);
        assert_eq!(pgs.compress_terrain(), expected);
    }

    assert_eq!(uncompress_terrain("A").unwrap(), vec![0]);
    assert_eq!(uncompress_terrain("A2").unwrap(), vec![0, 0]);
    assert_eq!(uncompress_terrain("B2A3").unwrap(), vec![1, 1, 0, 0, 0]);
}

#[test]
fn winner_and_gameover_ignore_neutral_units() {
    let (_, pgs) = load("maps/8x8/basesWorkers8x8.xml");
    assert_eq!(pgs.winner(), -1);
    assert!(!pgs.gameover());

    let mut pgs_without_player1 = pgs.clone();
    let player_one: Vec<i64> = pgs_without_player1
        .get_units()
        .iter()
        .filter(|unit| unit.player == 1)
        .map(|unit| unit.id)
        .collect();
    for id in player_one {
        pgs_without_player1.remove_unit(id);
    }
    assert_eq!(pgs_without_player1.winner(), 0);
    assert!(pgs_without_player1.gameover());

    let mut empty = pgs;
    let ids: Vec<i64> = empty.get_units().iter().map(|unit| unit.id).collect();
    for id in ids {
        empty.remove_unit(id);
    }
    assert_eq!(empty.winner(), -1);
    assert!(empty.gameover());
}

#[test]
fn equivalents_ignores_ids_and_carried_resources_but_not_positions() {
    let (_, pgs) = load("maps/8x8/basesWorkers8x8.xml");
    let mut changed = pgs.clone();
    for unit in changed.get_units_mut() {
        unit.id += 100;
        unit.resources += 5;
    }
    assert!(pgs.equivalents(&changed));

    let mut moved = pgs.clone();
    moved.get_units_mut()[0].x += 1;
    assert!(!pgs.equivalents(&moved));

    let mut richer_players = pgs.clone();
    richer_players.get_players_mut()[0].resources += 1;
    assert!(!pgs.equivalents(&richer_players));

    let mut different_terrain = pgs.clone();
    let x = different_terrain.get_width() - 1;
    let y = different_terrain.get_height() - 1;
    different_terrain.set_terrain(x, y, 1);
    assert!(pgs.equivalents(&different_terrain));
    assert!(!pgs.equivalents_including_terrain(&different_terrain));
}

#[test]
fn clone_changing_utt_only_updates_full_hp_units() {
    let utt_v1 = UnitTypeTable::new(VERSION_ORIGINAL);
    let path = repository_root().join("maps/melee14x12Mixed18.xml");
    let text = std::fs::read_to_string(&path).unwrap();
    let pgs = PhysicalGameState::from_xml_str(&text, &utt_v1).unwrap();
    let heavy = pgs
        .get_units()
        .iter()
        .find(|unit| unit.player == 0 && unit.unit_type(&utt_v1).name == "Heavy")
        .expect("map has a Heavy");
    let heavy_id = heavy.id;
    let old_hp = heavy.hitpoints;
    assert_eq!(old_hp, utt_v1.get_unit_type(heavy.unit_type).unwrap().hp);

    let utt_v2 = UnitTypeTable::new(VERSION_ORIGINAL_FINETUNED);
    let new_hp = utt_v2.get_unit_type_by_name("Heavy").unwrap().hp;
    assert_ne!(
        old_hp, new_hp,
        "test requires a max HP change between versions"
    );

    let gs = GameState::new(pgs.clone(), utt_v1.clone());
    let full = gs
        .clone_changing_utt(utt_v2.clone())
        .expect("cloneChangingUTT");
    let converted = full.get_physical_game_state().get_unit(heavy_id).unwrap();
    assert_eq!(converted.hitpoints, new_hp);
    assert_eq!(converted.unit_type(&utt_v2).name, "Heavy");

    let mut damaged_pgs = pgs;
    damaged_pgs
        .get_units_mut()
        .iter_mut()
        .find(|unit| unit.id == heavy_id)
        .unwrap()
        .hitpoints = old_hp - 1;
    let damaged = GameState::new(damaged_pgs, utt_v1)
        .clone_changing_utt(utt_v2.clone())
        .expect("cloneChangingUTT");
    let damaged_unit = damaged
        .get_physical_game_state()
        .get_unit(heavy_id)
        .unwrap();
    assert_eq!(damaged_unit.hitpoints, old_hp - 1);
}

#[test]
fn fill_with_nones_uses_pgs_order_and_skips_assigned_units() {
    let (utt, pgs) = load("maps/8x8/basesWorkers8x8.xml");
    let gs = GameState::new(pgs, utt);
    let mut action = PlayerAction::new();
    action.fill_with_nones(&gs, 0, 1);
    let entries: Vec<(i64, i32)> = action
        .actions
        .iter()
        .map(|entry| (entry.unit.id, entry.action.action_type))
        .collect();
    assert_eq!(entries, vec![(6, TYPE_NONE), (8, TYPE_NONE)]);
    assert!(action
        .actions
        .iter()
        .all(|entry| entry.action.parameter == 1));

    let length = action.actions.len();
    action.fill_with_nones(&gs, 0, 1);
    assert_eq!(action.actions.len(), length, "no duplicate assignments");

    // Once a unit is busy it must not receive a default NONE.
    let mut busy = GameState::new(
        gs.get_physical_game_state().clone(),
        gs.get_unit_type_table().clone(),
    );
    let worker = busy.get_unit(8).unwrap().clone();
    let mut worker_action = PlayerAction::new();
    worker_action.add_unit_action(&worker, UnitAction::with_parameter(TYPE_NONE, 10));
    busy.issue(&worker_action);
    let mut action = PlayerAction::new();
    action.fill_with_nones(&busy, 0, 1);
    let entries: Vec<i64> = action.actions.iter().map(|entry| entry.unit.id).collect();
    assert_eq!(entries, vec![6]);
}

#[test]
fn player_action_integrity_checks_player_ownership_only() {
    let (_, pgs) = load("maps/8x8/basesWorkers8x8.xml");
    let mut pa = PlayerAction::new();
    assert!(pa.integrity_check());
    let unit0 = pgs.get_unit(6).unwrap();
    pa.add_unit_action(unit0, UnitAction::with_parameter(TYPE_NONE, 10));
    assert!(pa.integrity_check());
    // Duplicate units are not rejected.
    pa.add_unit_action(unit0, UnitAction::with_parameter(TYPE_NONE, 10));
    assert!(pa.integrity_check());
    let unit1 = pgs.get_unit(7).unwrap();
    pa.add_unit_action(unit1, UnitAction::with_parameter(TYPE_NONE, 10));
    assert!(!pa.integrity_check());
}

#[test]
fn unit_action_equality_is_type_specific() {
    assert_eq!(
        UnitAction::with_parameter(TYPE_MOVE, 1),
        UnitAction::with_parameter(TYPE_MOVE, 1)
    );
    assert_ne!(
        UnitAction::with_parameter(TYPE_MOVE, 1),
        UnitAction::with_parameter(TYPE_HARVEST, 1)
    );
    assert_ne!(
        UnitAction::with_parameter(TYPE_MOVE, 1),
        UnitAction::with_parameter(TYPE_MOVE, 2)
    );
    assert_ne!(
        UnitAction::with_unit_type(TYPE_PRODUCE, 0, 1),
        UnitAction::with_unit_type(TYPE_PRODUCE, 0, 2)
    );
    assert_eq!(
        UnitAction::with_unit_type(TYPE_PRODUCE, 3, 1),
        UnitAction::with_unit_type(TYPE_PRODUCE, 3, 1)
    );
    assert_eq!(
        UnitAction::attack_location(3, 4),
        UnitAction::attack_location(3, 4)
    );
    assert_ne!(
        UnitAction::attack_location(3, 4),
        UnitAction::attack_location(4, 3)
    );
    assert_eq!(
        UnitAction::with_parameter(TYPE_NONE, 10),
        UnitAction::with_parameter(TYPE_NONE, 10)
    );
    assert_ne!(
        UnitAction::with_parameter(TYPE_NONE, 10),
        UnitAction::with_parameter(TYPE_NONE, 1)
    );
    let mut action = UnitAction::with_parameter(TYPE_MOVE, DIRECTION_NONE);
    action.x = 99;
    assert_eq!(
        action,
        UnitAction::with_parameter(TYPE_MOVE, DIRECTION_NONE)
    );
    assert_eq!(TYPE_ATTACK_LOCATION, 5);
}

#[test]
fn unit_id_allocation_matches_java_next_id_rules() {
    let (utt, mut pgs) = load("maps/8x8/basesWorkers8x8.xml");
    let max_id = pgs.get_units().iter().map(|unit| unit.id).max().unwrap();
    assert_eq!(pgs.next_unit_id(), max_id + 1);

    // Removing the highest-ID unit does not lower the allocator.
    pgs.remove_unit(max_id);
    assert_eq!(pgs.next_unit_id(), max_id + 1);

    let worker = utt.index_of("Worker").unwrap();
    let spawned = pgs.spawn_unit(0, worker, 3, 3, 0, &utt).unwrap();
    assert_eq!(spawned, max_id + 1);
    assert_eq!(pgs.next_unit_id(), max_id + 2);

    pgs.reserve_ids_through(50);
    assert_eq!(pgs.next_unit_id(), 51);
}
