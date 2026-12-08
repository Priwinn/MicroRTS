use microrts_core::map::MapData;
use microrts_core::types::{
    Fnv64, JavaRandom, UnitTypeTable, CANCEL_BOTH, VERSION_NON_DETERMINISTIC,
    VERSION_ORIGINAL_FINETUNED,
};
use std::path::PathBuf;

fn map_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("maps").join(name)
}

#[test]
fn java_random_matches_java_reference_vectors() {
    // Values produced by `new Random(0)` / `new Random(42)` on the JDK.
    let mut r0 = JavaRandom::new(0);
    assert_eq!(r0.next_int(), -1155484576);
    assert_eq!(r0.next_int_bound(10), 8);

    let mut r42 = JavaRandom::new(42);
    assert_eq!(r42.next_int(), -1170105035);
    assert_eq!(r42.next_int_bound(2), 0);
}

#[test]
fn fnv_matches_java_fnv_1a() {
    let mut hash = Fnv64::new();
    hash.str("hello");
    assert_eq!(hash.hex(), "a430d84680aabd0b");
}

#[test]
fn utt_v1_matches_java_defaults() {
    let utt = UnitTypeTable::new();
    assert_eq!(utt.move_conflict_resolution_strategy, CANCEL_BOTH);
    assert_eq!(utt.unit_types.len(), 7);
    let names: Vec<_> = utt.unit_types.iter().map(|ut| ut.name.as_str()).collect();
    assert_eq!(
        names,
        ["Resource", "Base", "Barracks", "Worker", "Light", "Heavy", "Ranged"]
    );
    for (i, ut) in utt.unit_types.iter().enumerate() {
        assert_eq!(ut.id, i);
    }

    let resource = &utt.unit_types[0];
    assert!(resource.is_resource);
    assert!(!resource.can_move && !resource.can_attack);
    assert_eq!(resource.sight_radius, 0);

    let base = &utt.unit_types[1];
    assert_eq!((base.cost, base.hp, base.produce_time), (10, 10, 250));
    assert!(base.is_stockpile && !base.can_move && !base.can_attack);

    let worker = &utt.unit_types[3];
    assert_eq!(worker.move_time, 10);
    assert_eq!(worker.attack_time, 5);
    assert_eq!(worker.harvest_time, 20);
    assert_eq!(worker.return_time, 10);
    assert_eq!(worker.harvest_amount, 1);
    assert!(worker.can_harvest && worker.can_move && worker.can_attack);

    let heavy = &utt.unit_types[5];
    assert_eq!((heavy.cost, heavy.hp, heavy.move_time), (2, 4, 12));
    assert_eq!((heavy.min_damage, heavy.max_damage), (4, 4));

    assert_eq!(utt.unit_types[6].attack_range, 3);
    assert_eq!(utt.max_attack_range(), 3);

    assert_eq!(utt.unit_types[1].produces, vec![3]);
    assert_eq!(utt.unit_types[2].produces, vec![4, 5, 6]);
    assert_eq!(utt.unit_types[3].produces, vec![1, 2]);
    assert_eq!(utt.unit_types[4].produced_by, vec![2]);
}

#[test]
fn utt_v2_and_v3_match_java_balance_tables() {
    let v2 = UnitTypeTable::with_version(VERSION_ORIGINAL_FINETUNED);
    assert_eq!(v2.unit_types[1].produce_time, 200);
    assert_eq!(v2.unit_types[2].produce_time, 100);
    assert_eq!(v2.unit_types[5].produce_time, 120);
    assert_eq!((v2.unit_types[5].cost, v2.unit_types[5].hp), (3, 8));
    assert_eq!(v2.unit_types[5].move_time, 10);

    let v3 = UnitTypeTable::with_version(VERSION_NON_DETERMINISTIC);
    assert_eq!(v3.unit_types[1].produce_time, 10);
    assert_eq!((v3.unit_types[3].min_damage, v3.unit_types[3].max_damage), (0, 2));
    assert_eq!((v3.unit_types[4].min_damage, v3.unit_types[4].max_damage), (1, 3));
    assert_eq!((v3.unit_types[5].min_damage, v3.unit_types[5].max_damage), (0, 6));
    assert_eq!((v3.unit_types[6].min_damage, v3.unit_types[6].max_damage), (1, 2));
}

#[test]
fn loads_shipped_maps() {
    let bases = MapData::load(&map_path("bases8x8.xml")).unwrap();
    assert_eq!((bases.width, bases.height), (8, 8));
    assert_eq!(bases.terrain.len(), 64);
    assert!(bases.terrain.iter().all(|&t| t == 0));
    assert_eq!(bases.players.len(), 2);
    assert_eq!((bases.players[0].id, bases.players[0].resources), (0, 5));
    assert_eq!((bases.players[1].id, bases.players[1].resources), (1, 5));
    assert_eq!(bases.units.len(), 4);
    assert_eq!(bases.units[2].unit_type, "Base");
    assert_eq!((bases.units[2].id, bases.units[2].player), (2, 0));
    assert_eq!((bases.units[2].x, bases.units[2].y), (2, 1));
    assert_eq!(bases.units[2].hitpoints, 10);

    let barricades = MapData::load(&map_path("barricades24x24.xml")).unwrap();
    assert_eq!((barricades.width, barricades.height), (24, 24));
    assert_eq!(barricades.terrain.len(), 576);
    assert!(barricades.terrain.iter().any(|&t| t == 1));
    assert!(barricades.units.iter().any(|u| u.unit_type == "Worker"));
    assert!(barricades.units.iter().any(|u| u.unit_type == "Ranged"));
}

#[test]
fn decodes_compressed_terrain() {
    let xml = r#"<rts.PhysicalGameState width="3" height="2">
      <terrain>A3B2A</terrain><players></players><units></units>
    </rts.PhysicalGameState>"#;
    let map = MapData::parse(xml).unwrap();
    assert_eq!(map.terrain, vec![0, 0, 0, 1, 1, 0]);
}
