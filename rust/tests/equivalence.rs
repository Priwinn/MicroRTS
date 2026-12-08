//! Cross-language equivalence tests.
//!
//! For every recorded frame the Rust engine enumerates the same player actions
//! in the same order as Java's `PlayerActionGenerator`, selects the same seeded
//! action, issues it, and compares the canonical state fingerprint and winner.
//! Candidate dumps from Java are compared verbatim, including their order.

use microrts_core::actions::PlayerAction;
use microrts_core::engine::{GameState, PhysicalGameState};
use microrts_core::generator::{action_tuple, PlayerActionGenerator};
use microrts_core::map::MapData;
use microrts_core::partial::PartiallyObservableGameState;
use microrts_core::trace::Trace;
use microrts_core::state_io::{fingerprint, GoldenAction, GoldenFile, GoldenScenario};
use microrts_core::types::{JavaRandom, UnitTypeTable};
use std::path::PathBuf;

fn repo_path(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join(relative)
}

type ActionTuple = (i64, i32, i32, i32, i32, String);

fn encoded_actions(gs: &GameState, pa: &PlayerAction) -> Vec<ActionTuple> {
    pa.entries
        .iter()
        .map(|e| action_tuple(gs, e.unit, &e.action))
        .collect()
}

fn golden_tuples<'a>(actions: impl IntoIterator<Item = &'a GoldenAction>) -> Vec<ActionTuple> {
    actions
        .into_iter()
        .map(|a| {
            (
                a.unit_id,
                a.type_,
                a.parameter,
                a.x,
                a.y,
                a.unit_type.clone().unwrap_or_else(|| "-".to_string()),
            )
        })
        .collect()
}

fn initial_state(scenario: &GoldenScenario) -> (GameState, UnitTypeTable) {
    let utt = UnitTypeTable::with_version_and_policy(scenario.utt_version, scenario.policy);
    let map = MapData::load(&repo_path(&scenario.map))
        .unwrap_or_else(|e| panic!("{}: {e}", scenario.name));
    let pgs = PhysicalGameState::from_map(&map, &utt);
    (
        GameState::with_seeds(pgs, utt.clone(), scenario.damage_seed, scenario.conflict_seed),
        utt,
    )
}

fn recorded_pa(gs: &GameState, frame: &microrts_core::state_io::GoldenFrame, player: i32, utt: &UnitTypeTable) -> PlayerAction {
    let mut pa = PlayerAction::new();
    for action in frame.actions.iter().filter(|a| a.player == player) {
        let slot = gs.pgs.unit_by_id(action.unit_id).unwrap_or_else(|| {
            panic!("unknown unit {} at frame {}", action.unit_id, frame.time)
        });
        pa.add(slot, action.unit_action(utt));
    }
    pa
}

fn replay(scenario: &GoldenScenario) {
    let utt = UnitTypeTable::with_version_and_policy(scenario.utt_version, scenario.policy);
    let map = MapData::load(&repo_path(&scenario.map))
        .unwrap_or_else(|e| panic!("{}: {e}", scenario.name));
    let pgs = PhysicalGameState::from_map(&map, &utt);
    let mut gs = GameState::with_seeds(
        pgs,
        utt.clone(),
        scenario.damage_seed,
        scenario.conflict_seed,
    );
    let mut choice = JavaRandom::new(scenario.choice_seed);

    for (frame_index, frame) in scenario.frames.iter().enumerate() {
        for player in 0..2 {
            let golden_actions: Vec<&GoldenAction> = frame
                .actions
                .iter()
                .filter(|a| a.player == player)
                .collect();
            if !gs.can_execute_any_action(player) {
                assert!(
                    golden_actions.is_empty(),
                    "{}: Java issued actions for an idle player at frame {}",
                    scenario.name,
                    frame.time
                );
                continue;
            }

            let mut generator = PlayerActionGenerator::new(&gs, player, 10)
                .unwrap_or_else(|e| panic!("{}: {e}", scenario.name));
            let all = generator.collect_all();
            assert!(
                !all.is_empty(),
                "{}: no generated actions at frame {}",
                scenario.name,
                frame.time
            );

            // Seeded choice must land on exactly the action Java recorded.
            let index = choice.next_int_bound(all.len() as i32) as usize;
            assert_eq!(
                encoded_actions(&gs, &all[index]),
                golden_tuples(golden_actions.iter().copied()),
                "{}: action choice mismatch at frame {} player {}",
                scenario.name,
                frame.time,
                player
            );

            // Full candidate-list comparison where Java dumped one.
            if let Some(dump) = scenario
                .candidates
                .iter()
                .find(|c| c.frame == frame_index as i32 && c.player == player)
            {
                assert_eq!(
                    all.len(),
                    dump.actions.len(),
                    "{}: candidate count mismatch at frame {} player {}",
                    scenario.name,
                    frame.time,
                    player
                );
                for (i, golden_candidate) in dump.actions.iter().enumerate() {
                    assert_eq!(
                        encoded_actions(&gs, &all[i]),
                        golden_tuples(golden_candidate.iter()),
                        "{}: candidate {} mismatch at frame {} player {}",
                        scenario.name,
                        i,
                        frame.time,
                        player
                    );
                }
            }
        }

        // Apply the recorded actions in Java's issue order (player 0, then 1).
        for player in 0..2 {
            let mut pa = recorded_pa(&gs, frame, player, &utt);
            gs.issue(&mut pa);
        }
        gs.cycle();

        assert_eq!(gs.time, frame.time, "{}: frame time mismatch", scenario.name);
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
fn java_golden_generation_and_execution_match_rust() {
    let golden = GoldenFile::load(&repo_path("rust/golden/golden.txt"))
        .expect("golden file must be present");
    assert!(golden.scenarios.len() >= 4);
    for scenario in &golden.scenarios {
        replay(scenario);
        println!("{}: {} frames matched", scenario.name, scenario.frames.len());
    }
}

#[test]
fn partial_observations_match_java() {
    let golden = GoldenFile::load(&repo_path("rust/golden/golden.txt")).unwrap();
    for scenario in &golden.scenarios {
        let (gs, _utt) = initial_state(scenario);
        let dumps: Vec<_> = scenario
            .partial_observations
            .iter()
            .filter(|po| po.frame == 0)
            .collect();
        assert_eq!(dumps.len(), 16, "{}: expected 8 planes for each player", scenario.name);
        for po in dumps {
            let view = PartiallyObservableGameState::new(&gs, po.player);
            let planes = view.vector_observation(po.player as usize);
            assert_eq!(po.width, planes[0].len() / po.height.max(1));
            assert_eq!(
                planes[po.feature], po.values,
                "{}: PO plane {} for player {} differs",
                scenario.name, po.feature, po.player
            );
        }
    }
}

#[test]
fn trace_replay_matches_golden_frames() {
    let golden = GoldenFile::load(&repo_path("rust/golden/golden.txt")).unwrap();
    let scenario = golden.scenario("bases8x8-v1");
    let (mut gs, utt) = initial_state(scenario);
    let mut trace = Trace::new(utt.clone());
    for frame in &scenario.frames {
        let mut actions = Vec::new();
        for action in &frame.actions {
            assert!(gs.pgs.unit_by_id(action.unit_id).is_some());
            actions.push((action.unit_id, action.unit_action(&utt)));
        }
        trace.add_entry(frame.time - 1, gs.pgs.clone(), actions);
        for player in 0..2 {
            let mut pa = recorded_pa(&gs, frame, player, &utt);
            gs.issue(&mut pa);
        }
        gs.cycle();
    }
    assert_eq!(trace.get_length(), scenario.frames.last().unwrap().time - 1);
    for frame in &scenario.frames {
        let replayed = trace
            .get_game_state_at_cycle(frame.time, scenario.damage_seed, scenario.conflict_seed)
            .unwrap();
        assert_eq!(
            fingerprint(&replayed),
            frame.hash,
            "{}: trace replay diverged at frame {}",
            scenario.name,
            frame.time
        );
    }
}

#[test]
fn issue_safe_matches_issue_for_legal_generated_actions() {
    let golden = GoldenFile::load(&repo_path("rust/golden/golden.txt")).unwrap();
    let scenario = golden.scenario("bases8x8-v1");
    let utt = UnitTypeTable::with_version_and_policy(scenario.utt_version, scenario.policy);
    let map = MapData::load(&repo_path(&scenario.map)).unwrap();
    let pgs = PhysicalGameState::from_map(&map, &utt);
    let base = GameState::with_seeds(pgs, utt.clone(), scenario.damage_seed, scenario.conflict_seed);
    let frame = &scenario.frames[0];

    let mut fast = base.clone();
    let mut safe = base;
    for player in 0..2 {
        let mut pa = recorded_pa(&fast, frame, player, &utt);
        fast.issue(&mut pa);
        let mut pa = recorded_pa(&safe, frame, player, &utt);
        safe.issue_safe(&mut pa);
    }
    fast.cycle();
    safe.cycle();
    assert!(fast.integrity_check() && safe.integrity_check());
    assert_eq!(fingerprint(&fast), fingerprint(&safe));
}

#[test]
fn candidate_dumps_cover_multiple_players_and_frames() {
    let golden = GoldenFile::load(&repo_path("rust/golden/golden.txt")).unwrap();
    for scenario in &golden.scenarios {
        assert!(
            !scenario.candidates.is_empty(),
            "{}: no candidate dumps", scenario.name
        );
        assert!(
            scenario.candidates.iter().any(|c| c.player == 0)
                && scenario.candidates.iter().any(|c| c.player == 1),
            "{}: candidate dumps cover only one player", scenario.name
        );
        assert!(
            scenario.candidates.iter().all(|c| !c.actions.is_empty()),
            "{}: empty candidate dump", scenario.name
        );
    }
}
