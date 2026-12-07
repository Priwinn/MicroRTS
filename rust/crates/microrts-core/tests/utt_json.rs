//! Differential test for JSON unit type tables, including the legacy parser
//! quirks documented in the migration plan (harvest time read from
//! `produceTime`, `returnTime` ignored, defaults for missing fields).

use microrts_core::UnitTypeTable;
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

fn parse_bool(value: &str) -> bool {
    match value {
        "true" => true,
        "false" => false,
        other => panic!("invalid boolean {other}"),
    }
}

fn parse_list(value: &str) -> Vec<usize> {
    let inner = value.trim_matches(|c| c == '[' || c == ']');
    if inner.is_empty() {
        Vec::new()
    } else {
        inner
            .split(',')
            .map(|entry| entry.parse().unwrap())
            .collect()
    }
}

#[derive(Debug)]
struct ExpectedType {
    index: usize,
    id: usize,
    name: String,
    cost: i32,
    hp: i32,
    min_damage: i32,
    max_damage: i32,
    attack_range: i32,
    produce_time: i32,
    move_time: i32,
    attack_time: i32,
    harvest_time: i32,
    return_time: i32,
    harvest_amount: i32,
    sight_radius: i32,
    is_resource: bool,
    is_stockpile: bool,
    can_harvest: bool,
    can_move: bool,
    can_attack: bool,
    produces: Vec<usize>,
    produced_by: Vec<usize>,
}

#[test]
fn json_utt_matches_java_quirks() {
    let fixture_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/utt_json.txt");
    let fixture = std::fs::read_to_string(&fixture_path).unwrap();
    let fixture = fixture.trim_start_matches('\u{feff}');
    let json_path = repository_root().join("utts/TestUnitTypeTable.json");
    let json = std::fs::read_to_string(&json_path).unwrap();
    let table = UnitTypeTable::from_json_str(&json).unwrap();

    let lines: Vec<&str> = fixture
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    let conflict: i32 = lines[0].strip_prefix("CONFLICT ").unwrap().parse().unwrap();
    assert_eq!(
        table.move_conflict_resolution_strategy, conflict,
        "conflict strategy"
    );

    let mut expected = Vec::new();
    for line in &lines[1..] {
        if *line == "END" {
            break;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(parts[0], "TYPE");
        assert_eq!(parts.len(), 23, "unexpected fixture type line: {line}");
        expected.push(ExpectedType {
            index: parts[1].parse().unwrap(),
            id: parts[2].parse().unwrap(),
            name: parts[3].to_string(),
            cost: parts[4].parse().unwrap(),
            hp: parts[5].parse().unwrap(),
            min_damage: parts[6].parse().unwrap(),
            max_damage: parts[7].parse().unwrap(),
            attack_range: parts[8].parse().unwrap(),
            produce_time: parts[9].parse().unwrap(),
            move_time: parts[10].parse().unwrap(),
            attack_time: parts[11].parse().unwrap(),
            harvest_time: parts[12].parse().unwrap(),
            return_time: parts[13].parse().unwrap(),
            harvest_amount: parts[14].parse().unwrap(),
            sight_radius: parts[15].parse().unwrap(),
            is_resource: parse_bool(parts[16]),
            is_stockpile: parse_bool(parts[17]),
            can_harvest: parse_bool(parts[18]),
            can_move: parse_bool(parts[19]),
            can_attack: parse_bool(parts[20]),
            produces: parse_list(parts[21]),
            produced_by: parse_list(parts[22]),
        });
    }
    assert_eq!(expected.len(), table.get_unit_types().len());

    for expected in expected {
        let actual = &table.get_unit_types()[expected.index];
        assert_eq!(actual.id, expected.id, "unit type {} id", expected.name);
        assert_eq!(actual.name, expected.name);
        assert_eq!(actual.cost, expected.cost);
        assert_eq!(actual.hp, expected.hp);
        assert_eq!(actual.min_damage, expected.min_damage);
        assert_eq!(actual.max_damage, expected.max_damage);
        assert_eq!(actual.attack_range, expected.attack_range);
        assert_eq!(actual.produce_time, expected.produce_time);
        assert_eq!(actual.move_time, expected.move_time);
        assert_eq!(actual.attack_time, expected.attack_time);
        assert_eq!(
            actual.harvest_time, expected.harvest_time,
            "unit type {} harvestTime (read from produceTime)",
            expected.name
        );
        assert_eq!(
            actual.return_time, expected.return_time,
            "unit type {} returnTime (ignored by JSON loader)",
            expected.name
        );
        assert_eq!(actual.harvest_amount, expected.harvest_amount);
        assert_eq!(actual.sight_radius, expected.sight_radius);
        assert_eq!(actual.is_resource, expected.is_resource);
        assert_eq!(actual.is_stockpile, expected.is_stockpile);
        assert_eq!(actual.can_harvest, expected.can_harvest);
        assert_eq!(actual.can_move, expected.can_move);
        assert_eq!(actual.can_attack, expected.can_attack);
        assert_eq!(
            actual.produces, expected.produces,
            "unit type {} produces",
            expected.name
        );
        assert_eq!(
            actual.produced_by, expected.produced_by,
            "unit type {} producedBy",
            expected.name
        );
    }
}
