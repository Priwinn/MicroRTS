//! End-to-end tests for the headless CLI.
//!
//! The expected digests were cross-checked against the Java reference through
//! `tools/reference/MatchDump.java`.

use std::path::PathBuf;
use std::process::Command;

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

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_microrts"))
        .args(args)
        .current_dir(repository_root())
        .output()
        .expect("failed to run microrts")
}

#[test]
fn first_policy_matches_the_java_reference_digest() {
    let output = run(&[
        "run",
        "--map",
        "maps/8x8/basesWorkers8x8.xml",
        "--max-cycles",
        "2000",
        "--policy",
        "first",
        "--digest",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(
        stdout.trim(),
        "DIGEST cycles=2000 time=2000 gameover=false winner=-1 players=[0:0,1:0] \
         units=[4:Resource:-1:0:0:1:20,5:Resource:-1:7:7:1:19,6:Base:0:2:1:10:0,7:Base:1:5:6:10:0,\
         8:Worker:0:1:1:1:0,9:Worker:1:7:1:1:1,10:Barracks:0:1:0:4:0,11:Barracks:1:6:5:4:0]"
    );
}

#[test]
fn first_policy_reaches_the_same_game_over_as_java() {
    let output = run(&[
        "run",
        "--map",
        "maps/melee14x12Mixed18.xml",
        "--max-cycles",
        "2000",
        "--policy",
        "first",
        "--digest",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assertion_starts_with(
        stdout.trim(),
        "DIGEST cycles=365 time=365 gameover=true winner=1 players=[0:0,1:0]",
    );
}

fn assertion_starts_with(actual: &str, expected: &str) {
    assert!(
        actual.starts_with(expected),
        "expected prefix {expected:?}, got {actual:?}"
    );
}

#[test]
fn bench_reports_all_metrics() {
    let output = run(&[
        "bench",
        "--map",
        "maps/8x8/basesWorkers8x8.xml",
        "--cycles",
        "100",
        "--warmup",
        "10",
        "--policy",
        "passive",
        "--iterations",
        "10",
        "--max-actions",
        "100",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    for key in [
        "cycles_per_sec",
        "clone_ops_per_sec",
        "observation_ops_per_sec",
        "mask_ops_per_sec",
        "action_gen_ops_per_sec",
        "generator_size",
        "actions_generated",
    ] {
        assert!(stdout.contains(key), "missing {key} in {stdout}");
    }
}

#[test]
fn load_maps_counts_the_reference_corpus() {
    let output = run(&["load-maps", "maps"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.starts_with("loaded 140 maps"), "{stdout}");
}
