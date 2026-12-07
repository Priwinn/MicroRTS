//! Command line tools for the Rust microRTS core.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use microrts_core::{Trace, UnitTypeTable};
use microrts_io::{collect_files, find_map_for_trace, load_map, load_trace_zip, replay_trace};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "microrts",
    version,
    about = "Headless microRTS core tooling: map loading, trace verification and benchmarks"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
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

fn display_relative(path: &PathBuf) -> String {
    path.strip_prefix(std::env::current_dir().unwrap_or_default())
        .unwrap_or(path)
        .display()
        .to_string()
}
