//! Deterministic benchmark: `cargo run --release --bin bench -- <map> <version>
//! <policy> <frames> <choiceSeed> <damageSeed> <conflictSeed> [profile]`.
//!
//! Prints the final state fingerprint so the Java benchmark can verify that
//! both runtimes simulated the identical game. Passing any 8th argument also
//! prints per-section timings (action generation / issue / cycle).

use microrts_core::engine::{GameState, PhysicalGameState};
use microrts_core::game::{Controller, SeededAi};
use microrts_core::map::MapData;
use microrts_core::state_io::fingerprint;
use microrts_core::types::UnitTypeTable;
use std::env;
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    assert!(
        args.len() >= 7,
        "usage: bench <map> <version> <policy> <frames> <choiceSeed> <damageSeed> <conflictSeed> [profile]"
    );
    let map_path = PathBuf::from(&args[0]);
    let version: i32 = args[1].parse().unwrap();
    let policy: i32 = args[2].parse().unwrap();
    let frames: i32 = args[3].parse().unwrap();
    let choice_seed: i64 = args[4].parse().unwrap();
    let damage_seed: i64 = args[5].parse().unwrap();
    let conflict_seed: i64 = args[6].parse().unwrap();
    let profile = args.len() >= 8;

    let utt = UnitTypeTable::with_version_and_policy(version, policy);
    let map = MapData::load(&map_path).expect("could not load map");
    let pgs = PhysicalGameState::from_map(&map, &utt);
    let mut gs = GameState::with_seeds(pgs, utt, damage_seed, conflict_seed);
    let mut controllers = [
        SeededAi::new(choice_seed),
        SeededAi::new(choice_seed + 1),
    ];

    let start = Instant::now();
    let mut generation = Duration::ZERO;
    let mut issue = Duration::ZERO;
    let mut cycling = Duration::ZERO;
    while !gs.gameover() && gs.time < frames {
        let tick = Instant::now();
        let mut action0 = controllers[0].get_action(0, &gs);
        let mut action1 = controllers[1].get_action(1, &gs);
        if profile {
            generation += tick.elapsed();
        }
        let tick = Instant::now();
        gs.issue_safe(&mut action0);
        gs.issue_safe(&mut action1);
        if profile {
            issue += tick.elapsed();
        }
        let tick = Instant::now();
        gs.cycle();
        if profile {
            cycling += tick.elapsed();
        }
    }
    let elapsed = start.elapsed();
    let simulated_frames = gs.time;
    println!("engine rust");
    println!("frames {simulated_frames}");
    println!("winner {}", gs.winner());
    println!("fingerprint {}", fingerprint(&gs));
    println!("wall_ms {:.3}", elapsed.as_secs_f64() * 1000.0);
    println!(
        "ns_per_frame {:.1}",
        elapsed.as_nanos() as f64 / simulated_frames.max(1) as f64
    );
    if profile {
        for (name, duration) in [
            ("generation", generation),
            ("issue", issue),
            ("cycle", cycling),
        ] {
            println!(
                "{}_ns_per_frame {:.1}",
                name,
                duration.as_nanos() as f64 / simulated_frames.max(1) as f64
            );
        }
        let construction = controllers[0].construction_ns + controllers[1].construction_ns;
        let enumeration = controllers[0].enumeration_ns + controllers[1].enumeration_ns;
        println!(
            "unit_actions_ns_per_frame {:.1}",
            construction as f64 / simulated_frames.max(1) as f64
        );
        println!(
            "enumeration_ns_per_frame {:.1}",
            enumeration as f64 / simulated_frames.max(1) as f64
        );
    }
}
