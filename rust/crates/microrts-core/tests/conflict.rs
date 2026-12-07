//! Differential test for all three move-conflict resolution policies.
//!
//! `tools/reference/ConflictDump.java` places two opposing workers so that
//! both move into the same cell in the same game cycle, then records the
//! resulting assignments, cancellation counter, and final positions for each
//! policy and conflict RNG seed.

use microrts_core::{
    GameState, PhysicalGameState, PlayerAction, UnitAction, UnitTypeTable, DIRECTION_DOWN,
    DIRECTION_UP, MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING,
    MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH, MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM, TYPE_MOVE,
    VERSION_ORIGINAL,
};
use std::path::PathBuf;

#[derive(Debug)]
struct Case {
    policy: i32,
    seed: i64,
    issue: String,
    cycle_time: i32,
    cycle_counter: i32,
    cycle_assignments: String,
    final_time: i32,
    final_positions: String,
}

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

fn parse_fixture(text: &str) -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        match tag {
            "POLICY" => {
                let policy = parts.next().unwrap().parse().unwrap();
                assert_eq!(parts.next(), Some("SEED"));
                let seed = parts.next().unwrap().parse().unwrap();
                cases.push(Case {
                    policy,
                    seed,
                    issue: String::new(),
                    cycle_time: 0,
                    cycle_counter: 0,
                    cycle_assignments: String::new(),
                    final_time: 0,
                    final_positions: String::new(),
                });
            }
            "ISSUE" => {
                cases.last_mut().unwrap().issue = parts.collect::<Vec<_>>().join(" ");
            }
            "CYCLE" => {
                let case = cases.last_mut().unwrap();
                case.cycle_time = parts.next().unwrap().parse().unwrap();
                case.cycle_counter = parts.next().unwrap().parse().unwrap();
                case.cycle_assignments = parts.collect::<Vec<_>>().join(" ");
            }
            "FINAL" => {
                let case = cases.last_mut().unwrap();
                case.final_time = parts.next().unwrap().parse().unwrap();
                case.final_positions = parts.collect::<Vec<_>>().join(" ");
            }
            "END" => {}
            other => panic!("unknown fixture tag {other}"),
        }
    }
    cases
}

fn assignments(gs: &GameState) -> String {
    gs.get_unit_actions_map()
        .values()
        .map(|assignment| {
            format!(
                "{}:{}:{}:{}",
                assignment.unit_id,
                assignment.action.action_type,
                assignment.action.parameter,
                assignment.time
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn positions(gs: &GameState) -> String {
    gs.get_physical_game_state()
        .get_units()
        .iter()
        .map(|unit| format!("{}:{}:{}", unit.id, unit.x, unit.y))
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn move_conflict_policies_match_java_fixture() {
    let fixture_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/conflicts.txt");
    let text = std::fs::read_to_string(&fixture_path).unwrap();
    let cases = parse_fixture(text.trim_start_matches('\u{feff}'));
    assert_eq!(cases.len(), 12, "expected twelve conflict cases");

    let root = repository_root();
    let map_text = std::fs::read_to_string(root.join("maps/8x8/basesWorkers8x8.xml")).unwrap();

    for case in cases {
        assert!(
            matches!(
                case.policy,
                MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH
                    | MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM
                    | MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING
            ),
            "unknown policy {}",
            case.policy
        );
        let utt = UnitTypeTable::new_with_conflict(VERSION_ORIGINAL, case.policy);
        let pgs = PhysicalGameState::from_xml_str(&map_text, &utt).unwrap();
        let worker0 = pgs
            .get_units()
            .iter()
            .find(|unit| unit.player == 0 && unit.unit_type(&utt).name == "Worker")
            .unwrap()
            .id;
        let worker1 = pgs
            .get_units()
            .iter()
            .find(|unit| unit.player == 1 && unit.unit_type(&utt).name == "Worker")
            .unwrap()
            .id;
        let mut pgs = pgs;
        for unit in pgs.get_units_mut() {
            if unit.id == worker0 {
                unit.x = 1;
                unit.y = 1;
            } else if unit.id == worker1 {
                unit.x = 1;
                unit.y = 3;
            }
        }

        let mut gs = GameState::with_seeds(
            pgs,
            UnitTypeTable::new_with_conflict(VERSION_ORIGINAL, case.policy),
            0,
            case.seed,
        );
        let mut pa0 = PlayerAction::new();
        let mut pa1 = PlayerAction::new();
        {
            let unit = gs.get_unit(worker0).unwrap().clone();
            pa0.add_unit_action(&unit, UnitAction::with_parameter(TYPE_MOVE, DIRECTION_DOWN));
            let unit = gs.get_unit(worker1).unwrap().clone();
            pa1.add_unit_action(&unit, UnitAction::with_parameter(TYPE_MOVE, DIRECTION_UP));
        }
        gs.issue(&pa0);
        gs.issue(&pa1);

        assert_eq!(
            assignments(&gs),
            case.issue,
            "policy {} seed {}: issue assignments",
            case.policy,
            case.seed
        );

        gs.cycle();
        assert_eq!(gs.get_time(), case.cycle_time, "cycle time");
        assert_eq!(
            gs.unit_cancelation_counter(),
            case.cycle_counter,
            "policy {} seed {}: cancellation counter",
            case.policy,
            case.seed
        );
        assert_eq!(
            assignments(&gs),
            case.cycle_assignments,
            "policy {} seed {}: assignments after one cycle",
            case.policy,
            case.seed
        );

        for _ in 0..12 {
            gs.cycle();
        }
        assert_eq!(gs.get_time(), case.final_time, "final time");
        assert_eq!(
            positions(&gs),
            case.final_positions,
            "policy {} seed {}: final positions",
            case.policy,
            case.seed
        );
    }
}
