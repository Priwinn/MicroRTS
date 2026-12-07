//! Command line tools for the Rust microRTS core.
//!
//! The CLI is intentionally headless: it can load maps, verify recorded traces,
//! play scripted matches, and benchmark the raw simulation. It does not depend
//! on the Java AI zoo or the Swing GUI.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use microrts_core::{
    GameState, JavaRandom, PlayerAction, PlayerActionGenerator, Trace, UnitTypeTable,
};
use microrts_io::{collect_files, find_map_for_trace, load_map, load_trace_zip, replay_trace};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "microrts",
    version,
    about = "Headless microRTS core tooling: map loading, trace verification, matches and benchmarks"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum PolicyKind {
    /// Never issue any action; exercises the pure cycle path.
    Passive,
    /// Sample a legal joint action for every idle unit (reproducible in Rust;
    /// Java's RandomAI uses an unseeded RNG per decision).
    Random,
    /// Give every idle unit the first action in Java's legal-action order.
    /// Deterministic and directly comparable with the Java reference.
    Greedy,
    /// Take the first resource-consistent joint action from
    /// `PlayerActionGenerator`, in mixed-radix enumeration order. Deterministic
    /// and directly comparable with the Java reference.
    First,
}

#[derive(Subcommand)]
enum Command {
    /// Load every XML map under a directory and report basic statistics.
    LoadMaps {
        #[arg(default_value = "maps")]
        directory: PathBuf,
    },
    /// Replay zipped traces and compare simulated snapshots with the recordings.
    Verify {
        #[arg(long, default_value = "data/traces")]
        traces: PathBuf,
        #[arg(long, default_value = "maps")]
        maps: PathBuf,
        /// Only verify the first N traces (useful while debugging).
        #[arg(long)]
        limit: Option<usize>,
        /// Compare unit IDs exactly instead of applying the Java ID-sync heuristic.
        #[arg(long)]
        strict_ids: bool,
    },
    /// Play a headless match with scripted policies and report the outcome.
    Run {
        #[arg(long)]
        map: PathBuf,
        /// Unit type table version (1 = original, 2 = finetuned, 3 = non-deterministic).
        #[arg(long, default_value_t = 1)]
        utt_version: i32,
        /// Move conflict policy (1 = cancel both, 2 = cancel random, 3 = cancel alternating).
        #[arg(long, default_value_t = 1)]
        conflict: i32,
        #[arg(long, default_value_t = 5000)]
        max_cycles: i32,
        #[arg(long, value_enum, default_value_t = PolicyKind::Random)]
        policy: PolicyKind,
        /// Seed shared by both players' policy RNG (Java uses one static RNG).
        #[arg(long, default_value_t = 0)]
        seed: i64,
        /// Give each policy a partially observable view of the game state.
        #[arg(long)]
        partial: bool,
        /// Print the final state as a single machine-readable line.
        #[arg(long)]
        digest: bool,
    },
    /// Measure simulation, clone, observation, mask and action-generation speed.
    Bench {
        #[arg(long)]
        map: PathBuf,
        /// Cycles to simulate for the end-to-end number.
        #[arg(long, default_value_t = 5000)]
        cycles: i32,
        /// Extra cycles before timing starts.
        #[arg(long, default_value_t = 200)]
        warmup: i32,
        #[arg(long, value_enum, default_value_t = PolicyKind::Passive)]
        policy: PolicyKind,
        #[arg(long, default_value_t = 0)]
        seed: i64,
        /// Repetitions for clone/observation/mask micro-benchmarks.
        #[arg(long, default_value_t = 2000)]
        iterations: usize,
        /// Maximum number of actions enumerated by the generator benchmark.
        #[arg(long, default_value_t = 100_000)]
        max_actions: i64,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::LoadMaps { directory } => load_maps(&directory),
        Command::Verify {
            traces,
            maps,
            limit,
            strict_ids,
        } => verify(&traces, &maps, limit, strict_ids),
        Command::Run {
            map,
            utt_version,
            conflict,
            max_cycles,
            policy,
            seed,
            partial,
            digest,
        } => run(
            &map,
            utt_version,
            conflict,
            max_cycles,
            policy,
            seed,
            partial,
            digest,
        ),
        Command::Bench {
            map,
            cycles,
            warmup,
            policy,
            seed,
            iterations,
            max_actions,
        } => bench(&map, cycles, warmup, policy, seed, iterations, max_actions),
    }
}

fn load_maps(directory: &PathBuf) -> Result<()> {
    let files = collect_files(directory, "xml");
    let utt = UnitTypeTable::default();
    let mut units = 0usize;
    let mut resources = 0i32;
    for path in &files {
        let pgs = load_map(path, &utt)
            .with_context(|| format!("failed to load map {}", path.display()))?;
        units += pgs.unit_count();
        for player in pgs.get_players() {
            resources += player.resources;
        }
    }
    println!(
        "loaded {} maps ({} units, {} total player resources)",
        files.len(),
        units,
        resources
    );
    Ok(())
}

fn verify(
    traces_dir: &PathBuf,
    maps_dir: &PathBuf,
    limit: Option<usize>,
    strict_ids: bool,
) -> Result<()> {
    let mut traces = collect_files(traces_dir, "zip");
    traces.sort();
    if let Some(limit) = limit {
        traces.truncate(limit);
    }

    let mut failures = 0usize;
    for trace_path in &traces {
        match verify_trace(trace_path, maps_dir, strict_ids) {
            Ok((entries, cycles)) => {
                println!(
                    "ok   {} ({} entries, {} cycles)",
                    display_relative(trace_path),
                    entries,
                    cycles
                );
            }
            Err(error) => {
                failures += 1;
                eprintln!("FAIL {}: {error:#}", display_relative(trace_path));
            }
        }
    }

    println!(
        "verified {}/{} traces",
        traces.len() - failures,
        traces.len()
    );
    if failures > 0 {
        anyhow::bail!("{failures} trace(s) failed verification");
    }
    Ok(())
}

/// Apply the same replay procedure as `TestTracesIntegrity`, but also compare
/// every recorded snapshot against the simulated state.
fn verify_trace(
    trace_path: &PathBuf,
    maps_dir: &PathBuf,
    strict_ids: bool,
) -> Result<(usize, i32)> {
    let trace: Trace = load_trace_zip(trace_path)
        .with_context(|| format!("failed to parse trace {}", trace_path.display()))?;
    let map_path = find_map_for_trace(trace_path, maps_dir)
        .with_context(|| format!("failed to resolve map for {}", trace_path.display()))?;
    let pgs = load_map(&map_path, trace.get_unit_type_table())
        .with_context(|| format!("failed to load map {}", map_path.display()))?;
    let report = replay_trace(&trace, pgs, strict_ids)?;
    Ok((report.entries, report.last_time))
}

#[allow(clippy::too_many_arguments)]
fn run(
    map: &PathBuf,
    utt_version: i32,
    conflict: i32,
    max_cycles: i32,
    policy: PolicyKind,
    seed: i64,
    partial: bool,
    digest: bool,
) -> Result<()> {
    let utt = UnitTypeTable::new_with_conflict(utt_version, conflict);
    let pgs = load_map(map, &utt).with_context(|| format!("failed to load {}", map.display()))?;
    let mut gs = GameState::new(pgs, utt);
    let mut rng = JavaRandom::new(seed);
    let mut gameover = false;
    let mut cycles = 0i32;

    while !gameover && gs.get_time() < max_cycles {
        let partial_views = if partial {
            Some((
                GameState::new_partially_observable(&gs, 0),
                GameState::new_partially_observable(&gs, 1),
            ))
        } else {
            None
        };
        let (view0, view1) = match &partial_views {
            Some((view0, view1)) => (view0, view1),
            None => (&gs, &gs),
        };
        let mut pa0 = policy_action(policy, view0, 0, &mut rng);
        let mut pa1 = policy_action(policy, view1, 1, &mut rng);
        gs.issue_safe(&mut pa0);
        gs.issue_safe(&mut pa1);
        gameover = gs.cycle();
        cycles += 1;
    }

    if digest {
        println!("{}", state_digest(&gs, cycles, gameover));
    } else {
        println!(
            "map: {}\npolicy: {:?}\ncycles: {} ({} simulated time)\nwinner: {}\ngame over: {}",
            map.display(),
            policy,
            cycles,
            gs.get_time(),
            gs.winner(),
            gameover
        );
    }
    Ok(())
}

/// Java's `RandomAI`: sample a resource-consistent joint action for one player.
fn policy_action(
    policy: PolicyKind,
    view: &GameState,
    player: i32,
    rng: &mut JavaRandom,
) -> PlayerAction {
    match policy {
        PolicyKind::Passive => PlayerAction::new(),
        PolicyKind::Random => {
            if !view.can_execute_any_action(player) {
                return PlayerAction::new();
            }
            match PlayerActionGenerator::new(view, player) {
                Ok(mut generator) => generator.get_random(rng),
                Err(_) => PlayerAction::new(),
            }
        }
        PolicyKind::Greedy => {
            let mut action = PlayerAction::new();
            for unit in view.get_physical_game_state().get_units() {
                if unit.player != player || view.has_assignment(unit.id) {
                    continue;
                }
                if let Some(first) = unit.get_unit_actions(view).first() {
                    action.add_unit_action(unit, first.clone());
                }
            }
            action
        }
        PolicyKind::First => {
            if !view.can_execute_any_action(player) {
                return PlayerAction::new();
            }
            match PlayerActionGenerator::new(view, player) {
                Ok(mut generator) => generator
                    .get_next_action(0)
                    .unwrap_or_else(PlayerAction::new),
                Err(_) => PlayerAction::new(),
            }
        }
    }
}

fn state_digest(gs: &GameState, cycles: i32, gameover: bool) -> String {
    let pgs = gs.get_physical_game_state();
    let mut units = String::new();
    for unit in pgs.get_units() {
        if !units.is_empty() {
            units.push(',');
        }
        units.push_str(&format!(
            "{}:{}:{}:{}:{}:{}:{}",
            unit.id,
            unit.unit_type(gs.get_unit_type_table()).name,
            unit.player,
            unit.x,
            unit.y,
            unit.hitpoints,
            unit.resources
        ));
    }
    let mut players = String::new();
    for player in pgs.get_players() {
        if !players.is_empty() {
            players.push(',');
        }
        players.push_str(&format!("{}:{}", player.id, player.resources));
    }
    format!(
        "DIGEST cycles={cycles} time={} gameover={gameover} winner={} players=[{players}] units=[{units}]",
        gs.get_time(),
        gs.winner()
    )
}

#[allow(clippy::too_many_arguments)]
fn bench(
    map: &PathBuf,
    cycles: i32,
    warmup: i32,
    policy: PolicyKind,
    seed: i64,
    iterations: usize,
    max_actions: i64,
) -> Result<()> {
    let utt = UnitTypeTable::default();
    let pgs = load_map(map, &utt).with_context(|| format!("failed to load {}", map.display()))?;

    // End-to-end simulation.
    let mut gs = GameState::new(pgs.clone_including_terrain(), utt.clone());
    let mut rng = JavaRandom::new(seed);
    let mut gameover = false;
    for _ in 0..warmup {
        step(&mut gs, policy, &mut rng, &mut gameover);
    }
    let started = Instant::now();
    for _ in 0..cycles {
        step(&mut gs, policy, &mut rng, &mut gameover);
    }
    let elapsed = started.elapsed().as_secs_f64();
    let cycles_per_sec = if elapsed > 0.0 {
        cycles as f64 / elapsed
    } else {
        f64::INFINITY
    };

    // Clone.
    let started = Instant::now();
    for _ in 0..iterations {
        std::hint::black_box(std::hint::black_box(&gs).clone_state());
    }
    let clone_ops = iterations as f64 / started.elapsed().as_secs_f64();

    // Full observation, reusing the buffer like Java's cached array.
    let mut observation = microrts_core::ObservationBuffer::new();
    let started = Instant::now();
    for _ in 0..iterations {
        std::hint::black_box(&gs).fill_vector_observation(0, &mut observation);
        std::hint::black_box(observation.as_slice()[0]);
    }
    let observation_ops = iterations as f64 / started.elapsed().as_secs_f64();

    // Legal-action masks, counting every unit.
    let mask_len = mask_length(&utt);
    let unit_count = gs.get_physical_game_state().unit_count();
    let started = Instant::now();
    let mut masks = 0usize;
    for _ in 0..iterations {
        for unit in gs.get_physical_game_state().get_units() {
            if unit.player < 0 {
                continue;
            }
            let mut mask = vec![0i32; mask_len];
            microrts_core::UnitAction::get_valid_action_array(
                unit,
                &gs,
                &utt,
                &mut mask,
                utt.get_max_attack_range() * 2 + 1,
                0,
            );
            std::hint::black_box(&mask);
            masks += 1;
        }
    }
    let mask_ops = masks as f64 / started.elapsed().as_secs_f64();

    // Action generation on a fresh state (no assignments yet).
    let fresh = GameState::new(pgs, utt.clone());
    let mut generated = 0i64;
    let mut size = 0i64;
    let started = Instant::now();
    if let Ok(mut generator) = PlayerActionGenerator::new(&fresh, 0) {
        size = generator.get_size();
        while generated < max_actions {
            if generator.get_next_action(0).is_none() {
                break;
            }
            generated += 1;
        }
    }
    let gen_elapsed = started.elapsed().as_secs_f64();
    let action_gen_ops = if gen_elapsed > 0.0 {
        generated as f64 / gen_elapsed
    } else {
        f64::INFINITY
    };

    println!("map: {}", map.display());
    println!("units: {unit_count}");
    println!("cycles_per_sec: {cycles_per_sec:.1}");
    println!("clone_ops_per_sec: {clone_ops:.1}");
    println!("observation_ops_per_sec: {observation_ops:.1}");
    println!("mask_ops_per_sec: {mask_ops:.1}");
    println!("action_gen_ops_per_sec: {action_gen_ops:.1}");
    println!("generator_size: {size}");
    println!("actions_generated: {generated}");
    Ok(())
}

fn step(gs: &mut GameState, policy: PolicyKind, rng: &mut JavaRandom, gameover: &mut bool) {
    if *gameover {
        return;
    }
    let mut pa0 = policy_action(policy, gs, 0, rng);
    let mut pa1 = policy_action(policy, gs, 1, rng);
    gs.issue_safe(&mut pa0);
    gs.issue_safe(&mut pa1);
    *gameover = gs.cycle();
}

fn mask_length(utt: &UnitTypeTable) -> usize {
    let max_attack_range = (utt.get_max_attack_range() * 2 + 1) as usize;
    1 + 6 + 4 + 4 + 4 + 4 + utt.get_unit_types().len() + max_attack_range * max_attack_range
}

fn display_relative(path: &Path) -> String {
    path.strip_prefix(std::env::current_dir().unwrap_or_default())
        .unwrap_or(path)
        .display()
        .to_string()
}
