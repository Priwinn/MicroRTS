//! Differential golden test for the reward functions.
//!
//! `tools/reference/RewardDump.java` replays a trace and evaluates every
//! reward function after catching up with the following trace entry. Rewards
//! are compared bit-for-bit, so any drift in distance arithmetic or action
//! interpretation is caught.

use microrts_core::reward::{
    AttackRewardFunction, CloserToEnemyBaseRewardFunction, CloserToEnemyUnitRewardFunction,
    ProduceBuildingRewardFunction, ProduceCombatUnitRewardFunction, ProduceWorkerRewardFunction,
    ResourceGatherRewardFunction, RewardFunctionInterface, WinLossRewardFunction,
};
use microrts_core::{GameState, PlayerAction, Trace, TraceEntry, UnitTypeTable};
use microrts_io::{load_map, load_trace_zip};
use std::collections::HashMap;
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

#[derive(Debug, Eq, PartialEq, Hash)]
struct RewardKey {
    evaluation: usize,
    maxplayer: i32,
    name: &'static str,
}

#[derive(Debug)]
struct Expectation {
    bits: u64,
    done: bool,
}

#[derive(Debug, Default)]
struct Case {
    trace: String,
    map: String,
    rewards: HashMap<RewardKey, Expectation>,
}

fn parse_fixture(text: &str) -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        match tag {
            "TRACE" => {
                let trace = parts.next().unwrap().to_string();
                assert_eq!(parts.next(), Some("MAP"));
                let map = parts.next().unwrap().to_string();
                cases.push(Case {
                    trace,
                    map,
                    rewards: HashMap::new(),
                });
            }
            "REWARD" => {
                let evaluation: usize = parts.next().unwrap().parse().unwrap();
                let _time: i32 = parts.next().unwrap().parse().unwrap();
                let maxplayer: i32 = parts.next().unwrap().parse().unwrap();
                let name = parts.next().unwrap();
                let name = match name {
                    "WINLOSS" => "WinLossRewardFunction",
                    "ATTACK" => "AttackRewardFunction",
                    "PRODUCE_BUILDING" => "ProduceBuildingRewardFunction",
                    "PRODUCE_COMBAT" => "ProduceCombatUnitRewardFunction",
                    "PRODUCE_WORKER" => "ProduceWorkerRewardFunction",
                    "RESOURCE_GATHER" => "ResourceGatherRewardFunction",
                    "CLOSER_BASE" => "CloserToEnemyBaseRewardFunction",
                    "CLOSER_UNIT" => "CloserToEnemyUnitRewardFunction",
                    other => panic!("unknown reward name {other}"),
                };
                let bits: i64 = parts.next().unwrap().parse().unwrap();
                let done = parts.next().unwrap() == "1";
                let case = cases.last_mut().expect("REWARD before TRACE");
                case.rewards.insert(
                    RewardKey {
                        evaluation,
                        maxplayer,
                        name,
                    },
                    Expectation {
                        bits: bits as u64,
                        done,
                    },
                );
            }
            "END" => {}
            other => panic!("unknown fixture tag {other}"),
        }
    }
    cases
}

fn check_reward(
    case: &Case,
    evaluation: usize,
    time: i32,
    maxplayer: i32,
    name: &'static str,
    reward: f64,
    done: bool,
) {
    let key = RewardKey {
        evaluation,
        maxplayer,
        name,
    };
    match case.rewards.get(&key) {
        Some(expected) => {
            assert_eq!(
                reward.to_bits(),
                expected.bits,
                "{} {}: {name} for player {maxplayer} at time {time} (reward {reward})",
                case.trace,
                case.map,
            );
            assert_eq!(
                done, expected.done,
                "{} {}: {name} done for player {maxplayer} at time {time}",
                case.trace, case.map
            );
        }
        None => {
            assert_eq!(
                reward, 0.0,
                "{} {}: {name} for player {maxplayer} at time {time} expected zero",
                case.trace, case.map
            );
            assert!(
                !done,
                "{} {}: {name} for player {maxplayer} at time {time} expected not done",
                case.trace, case.map
            );
        }
    }
}

fn evaluate(case: &Case, evaluation: usize, entry: &TraceEntry, after_gs: &GameState) {
    for maxplayer in 0..2 {
        let minplayer = 1 - maxplayer;

        let mut winloss = WinLossRewardFunction::default();
        winloss.compute_reward(maxplayer, minplayer, entry, after_gs);
        check_reward(
            case,
            evaluation,
            entry.time,
            maxplayer,
            "WinLossRewardFunction",
            winloss.get_reward(),
            winloss.is_done(),
        );

        let mut attack = AttackRewardFunction::default();
        attack.compute_reward(maxplayer, minplayer, entry, after_gs);
        check_reward(
            case,
            evaluation,
            entry.time,
            maxplayer,
            "AttackRewardFunction",
            attack.get_reward(),
            attack.is_done(),
        );

        let mut produce_building = ProduceBuildingRewardFunction::default();
        produce_building.compute_reward(maxplayer, minplayer, entry, after_gs);
        check_reward(
            case,
            evaluation,
            entry.time,
            maxplayer,
            "ProduceBuildingRewardFunction",
            produce_building.get_reward(),
            produce_building.is_done(),
        );

        let mut produce_combat = ProduceCombatUnitRewardFunction::default();
        produce_combat.compute_reward(maxplayer, minplayer, entry, after_gs);
        check_reward(
            case,
            evaluation,
            entry.time,
            maxplayer,
            "ProduceCombatUnitRewardFunction",
            produce_combat.get_reward(),
            produce_combat.is_done(),
        );

        let mut produce_worker = ProduceWorkerRewardFunction::default();
        produce_worker.compute_reward(maxplayer, minplayer, entry, after_gs);
        check_reward(
            case,
            evaluation,
            entry.time,
            maxplayer,
            "ProduceWorkerRewardFunction",
            produce_worker.get_reward(),
            produce_worker.is_done(),
        );

        let mut resource_gather = ResourceGatherRewardFunction::default();
        resource_gather.compute_reward(maxplayer, minplayer, entry, after_gs);
        check_reward(
            case,
            evaluation,
            entry.time,
            maxplayer,
            "ResourceGatherRewardFunction",
            resource_gather.get_reward(),
            resource_gather.is_done(),
        );

        let mut closer_base = CloserToEnemyBaseRewardFunction::default();
        closer_base.compute_reward(maxplayer, minplayer, entry, after_gs);
        check_reward(
            case,
            evaluation,
            entry.time,
            maxplayer,
            "CloserToEnemyBaseRewardFunction",
            closer_base.get_reward(),
            closer_base.is_done(),
        );

        let mut closer_unit = CloserToEnemyUnitRewardFunction::default();
        closer_unit.compute_reward(maxplayer, minplayer, entry, after_gs);
        check_reward(
            case,
            evaluation,
            entry.time,
            maxplayer,
            "CloserToEnemyUnitRewardFunction",
            closer_unit.get_reward(),
            closer_unit.is_done(),
        );
    }
}

#[test]
fn reward_functions_match_java_fixture() {
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rewards.txt");
    let text = std::fs::read_to_string(&fixture_path).unwrap();
    let cases = parse_fixture(text.trim_start_matches('\u{feff}'));
    assert_eq!(cases.len(), 4, "expected four reward fixture cases");
    let root = repository_root();

    for case in &cases {
        let trace: Trace = load_trace_zip(root.join(&case.trace))
            .unwrap_or_else(|error| panic!("{}: {error}", case.trace));
        let utt: UnitTypeTable = trace.get_unit_type_table().clone();
        let pgs = load_map(root.join(&case.map), &utt)
            .unwrap_or_else(|error| panic!("{}: {error}", case.map));
        let mut gs = GameState::new(pgs, utt);
        let mut game_over = false;
        let mut previous: Option<&TraceEntry> = None;
        let mut evaluation = 0usize;

        for entry in trace.get_entries() {
            while gs.get_time() < entry.time {
                if game_over {
                    break;
                }
                game_over = gs.cycle();
            }

            if let Some(previous) = previous {
                evaluate(case, evaluation, previous, &gs);
                evaluation += 1;
            }

            microrts_core::trace::sync_unit_ids(&mut gs, &entry.pgs);

            let mut pa0 = PlayerAction::new();
            let mut pa1 = PlayerAction::new();
            for trace_action in &entry.actions {
                let unit = entry.pgs.get_unit(trace_action.unit_id).unwrap_or_else(|| {
                    panic!(
                        "{}: action for unknown unit {}",
                        case.trace, trace_action.unit_id
                    )
                });
                match unit.player {
                    0 => pa0.add_unit_action(unit, trace_action.action.clone()),
                    1 => pa1.add_unit_action(unit, trace_action.action.clone()),
                    player => panic!("{}: action by neutral unit ({player})", case.trace),
                }
            }
            gs.issue_safe(&mut pa0);
            gs.issue_safe(&mut pa1);
            previous = Some(entry);
        }

        if let Some(previous) = previous {
            gs.cycle();
            evaluate(case, evaluation, previous, &gs);
        }
    }
}
