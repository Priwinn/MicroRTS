//! Cross-language equivalence tests: replay Java-generated actions in Rust and
//! compare the canonical fingerprint and winner after every cycle.

use microrts_core::actions::PlayerAction;
use microrts_core::engine::GameState;
use microrts_core::map::MapData;
use microrts_core::state_io::{fingerprint, GoldenFile, GoldenScenario};
use microrts_core::types::UnitTypeTable;
use std::path::PathBuf;

fn repo_path(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join(relative)
}

fn replay(scenario: &GoldenScenario) {
    let utt = UnitTypeTable::with_version_and_policy(
        scenario.utt_version,
        scenario.policy,
    );
    let map = MapData::load(&repo_path(&scenario.map))
        .unwrap_or_else(|e| panic!("{}: {e}", scenario.name));
    let pgs = microrts_core::engine::PhysicalGameState::from_map(&map, &utt);
    let mut gs = GameState::with_seeds(
        pgs,
        utt.clone(),
        scenario.damage_seed,
        scenario.conflict_seed,
    );

    for frame in &scenario.frames {
        // The Java generator issues player 0's action, then player 1's.
        for player in 0..2 {
            let mut pa = PlayerAction::new();
            for action in frame.actions.iter().filter(|a| a.player == player) {
                let slot = gs.pgs.unit_by_id(action.unit_id).unwrap_or_else(|| {
                    panic!("{}: unknown unit {} at frame {}", scenario.name, action.unit_id, frame.time)
                });
                pa.add(slot, action.unit_action(&utt));
            }
            gs.issue(&mut pa);
        }
        gs.cycle();

        assert_eq!(
            gs.time, frame.time,
            "{}: frame time mismatch", scenario.name
        );
        assert_eq!(
            gs.winner(), frame.winner,
            "{}: winner mismatch at frame {}", scenario.name, frame.time
        );
        let actual = fingerprint(&gs);
        assert_eq!(
            actual, frame.hash,
            "{}: state mismatch at frame {} (expected {}, got {})",
            scenario.name, frame.time, frame.hash, actual
        );
    }
}

#[test]
fn java_golden_frames_match_rust_replay() {
    let golden = GoldenFile::load(&repo_path("rust/golden/golden.txt"))
        .expect("golden file must be present");
    assert!(golden.scenarios.len() >= 4);
    for scenario in &golden.scenarios {
        replay(scenario);
        println!("{}: {} frames matched", scenario.name, scenario.frames.len());
    }
}

#[test]
fn golden_file_records_candidate_lists() {
    let golden = GoldenFile::load(&repo_path("rust/golden/golden.txt")).unwrap();
    for scenario in &golden.scenarios {
        assert!(
            !scenario.candidates.is_empty(),
            "{}: no candidate dumps", scenario.name
        );
        assert!(
            scenario.candidates.iter().all(|c| !c.actions.is_empty()),
            "{}: empty candidate dump", scenario.name
        );
    }
}
