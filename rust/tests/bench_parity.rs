//! Verifies that the benchmark workloads are byte-for-byte equivalent games on
//! both sides of the migration, before comparing their speed.

use microrts_core::engine::PhysicalGameState;
use microrts_core::game::{Game, SeededAi};
use microrts_core::map::MapData;
use microrts_core::state_io::fingerprint;
use microrts_core::types::UnitTypeTable;
use std::fs;
use std::path::PathBuf;

struct BenchCase {
    map: String,
    version: i32,
    policy: i32,
    frames: i32,
    choice_seed: i64,
    damage_seed: i64,
    conflict_seed: i64,
    java_fingerprint: String,
    java_winner: i32,
}

fn load_cases() -> Vec<BenchCase> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../rust/golden/bench.txt");
    let text = fs::read_to_string(path).unwrap();
    text.lines()
        .filter(|line| line.starts_with("bench "))
        .map(|line| {
            let t: Vec<&str> = line.split_whitespace().collect();
            BenchCase {
                map: t[1].to_string(),
                version: t[2].parse().unwrap(),
                policy: t[3].parse().unwrap(),
                frames: t[4].parse().unwrap(),
                choice_seed: t[5].parse().unwrap(),
                damage_seed: t[6].parse().unwrap(),
                conflict_seed: t[7].parse().unwrap(),
                java_fingerprint: t[8].to_string(),
                java_winner: t[9].parse().unwrap(),
            }
        })
        .collect()
}

#[test]
fn benchmark_games_match_java() {
    let cases = load_cases();
    assert_eq!(cases.len(), 3);
    for case in cases {
        let utt = UnitTypeTable::with_version_and_policy(case.version, case.policy);
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join(&case.map);
        let map = MapData::load(&path).unwrap();
        let pgs = PhysicalGameState::from_map(&map, &utt);
        let gs = microrts_core::engine::GameState::with_seeds(
            pgs,
            utt,
            case.damage_seed,
            case.conflict_seed,
        );
        let mut game = Game::new(
            gs,
            case.frames,
            SeededAi::new(case.choice_seed),
            SeededAi::new(case.choice_seed + 1),
        );
        let winner = game.run();
        assert_eq!(game.gs.time, case.frames, "{}: stopped early", case.map);
        assert_eq!(winner, case.java_winner, "{}: winner mismatch", case.map);
        assert_eq!(
            fingerprint(&game.gs),
            case.java_fingerprint,
            "{}: benchmark game diverged from Java",
            case.map
        );
    }
}
