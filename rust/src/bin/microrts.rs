use std::{env, error::Error, hint::black_box, time::Instant};

use microrts_core::{
    AStarPathFinder, GameState, PathFinder, PhysicalGameState, PlayerAction, UnitAction,
    UnitTypeTable,
};

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let Some(command) = args.next() else {
        print_usage();
        return Ok(());
    };

    match command.as_str() {
        "map-info" => {
            let map = args.next().ok_or("map-info requires a map path")?;
            let state = PhysicalGameState::load(map, &UnitTypeTable::new())?;
            println!(
                "{}x{} players={} units={} winner={}",
                state.width(),
                state.height(),
                state.players().len(),
                state.units().len(),
                state.winner()
            );
        }
        "simulate" => {
            let map = args.next().ok_or("simulate requires a map path")?;
            let frames = parse_frames(args.next(), "simulate")?;
            let mut state = load_game(&map)?;
            simulate_noops(&mut state, frames, true)?;
            println!(
                "time={} winner={} units={} resources={:?}",
                state.time(),
                state.winner(),
                state.units().len(),
                state
                    .physical_game_state()
                    .players()
                    .iter()
                    .map(|player| player.resources)
                    .collect::<Vec<_>>()
            );
        }
        "bench" => {
            let map = args.next().ok_or("bench requires a map path")?;
            let frames = parse_frames(args.next(), "bench")?;
            let warmup = args
                .next()
                .map(|value| value.parse::<i32>())
                .transpose()?
                .unwrap_or_else(|| frames.max(10_000) / 5);
            let repeats = parse_repeats(args.next())?;
            benchmark_simulation(&map, frames, warmup, repeats, false)?;
        }
        "bench-safe" => {
            let map = args.next().ok_or("bench-safe requires a map path")?;
            let frames = parse_frames(args.next(), "bench-safe")?;
            let warmup = args
                .next()
                .map(|value| value.parse::<i32>())
                .transpose()?
                .unwrap_or_else(|| frames.max(10_000) / 5);
            let repeats = parse_repeats(args.next())?;
            benchmark_simulation(&map, frames, warmup, repeats, true)?;
        }
        "bench-path" => {
            let map = args.next().ok_or("bench-path requires a map path")?;
            let queries = parse_frames(args.next(), "bench-path")?;
            let warmup = args
                .next()
                .map(|value| value.parse::<i32>())
                .transpose()?
                .unwrap_or_else(|| queries.max(10_000) / 5);
            let repeats = parse_repeats(args.next())?;
            benchmark_pathfinding(&map, queries, warmup, repeats)?;
        }
        "snapshot" => {
            let map = args.next().ok_or("snapshot requires a map path")?;
            let state = load_game(&map)?;
            println!("{}", state.to_json()?);
        }
        _ => {
            print_usage();
            return Err(format!("unknown command: {command}").into());
        }
    }
    Ok(())
}

fn load_game(map: &str) -> Result<GameState, Box<dyn Error>> {
    let unit_types = UnitTypeTable::new();
    Ok(GameState::new(
        PhysicalGameState::load(map, &unit_types)?,
        unit_types,
    ))
}

fn parse_frames(value: Option<String>, command: &str) -> Result<i32, Box<dyn Error>> {
    let frames = value
        .ok_or_else(|| format!("{command} requires a frame count"))?
        .parse::<i32>()?;
    if frames < 0 {
        return Err("frame count must be non-negative".into());
    }
    Ok(frames)
}

fn parse_repeats(value: Option<String>) -> Result<usize, Box<dyn Error>> {
    let repeats = value.map(|value| value.parse()).transpose()?.unwrap_or(5);
    if repeats == 0 {
        return Err("repeat count must be at least one".into());
    }
    Ok(repeats)
}

fn benchmark_simulation(
    map: &str,
    frames: i32,
    warmup_frames: i32,
    repeats: usize,
    validate: bool,
) -> Result<(), Box<dyn Error>> {
    if frames == 0 || warmup_frames < 0 {
        return Err("bench requires positive frames and non-negative warmup".into());
    }
    let initial_state = load_game(map)?;
    let units = initial_state.units().len();
    let mut warmup = initial_state.clone();
    simulate_noops(&mut warmup, warmup_frames, validate)?;

    let mut rates = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let mut state = initial_state.clone();
        let start = Instant::now();
        simulate_noops(&mut state, frames, validate)?;
        let elapsed = start.elapsed().as_secs_f64();
        rates.push(state.time() as f64 / elapsed);
    }
    rates.sort_by(f64::total_cmp);
    let median = median(&rates);
    println!(
        "workload=simulation{} frames={} warmup={} repeats={} units={} median_ticks_per_second={:.2} min={:.2} max={:.2} samples={:?}",
        if validate { "-safe" } else { "" },
        frames,
        warmup_frames,
        repeats,
        units,
        median,
        rates[0],
        rates[rates.len() - 1],
        rates
    );
    Ok(())
}

fn benchmark_pathfinding(
    map: &str,
    queries: i32,
    warmup_queries: i32,
    repeats: usize,
) -> Result<(), Box<dyn Error>> {
    if queries == 0 || warmup_queries < 0 {
        return Err("bench-path requires positive queries and non-negative warmup".into());
    }
    let state = load_game(map)?;
    let unit_id = state
        .units()
        .iter()
        .find(|unit| {
            unit.player >= 0
                && state
                    .unit_type_table()
                    .unit_type(unit.unit_type)
                    .is_some_and(|unit_type| unit_type.name == "Worker")
        })
        .or_else(|| state.units().iter().find(|unit| unit.player >= 0))
        .map(|unit| unit.id)
        .ok_or("bench-path map has no player-owned unit")?;
    let targets: Vec<_> = state
        .physical_game_state()
        .all_free()
        .into_iter()
        .enumerate()
        .filter_map(|(position, free)| free.then_some(position))
        .collect();
    if targets.is_empty() {
        return Err("bench-path map has no free target cells".into());
    }

    run_path_queries(&state, unit_id, &targets, warmup_queries as usize);
    let mut rates = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let mut finder = AStarPathFinder::default();
        let start = Instant::now();
        for index in 0..queries as usize {
            let target = targets[index.wrapping_mul(7919) % targets.len()];
            black_box(finder.find_path(unit_id, target, &state, None));
        }
        rates.push(queries as f64 / start.elapsed().as_secs_f64());
    }
    rates.sort_by(f64::total_cmp);
    println!(
        "workload=pathfinding queries={} warmup={} repeats={} targets={} median_queries_per_second={:.2} min={:.2} max={:.2} samples={:?}",
        queries,
        warmup_queries,
        repeats,
        targets.len(),
        median(&rates),
        rates[0],
        rates[rates.len() - 1],
        rates
    );
    Ok(())
}

fn run_path_queries(state: &GameState, unit_id: u64, targets: &[usize], queries: usize) {
    let mut finder = AStarPathFinder::default();
    for index in 0..queries {
        let target = targets[index.wrapping_mul(7919) % targets.len()];
        black_box(finder.find_path(unit_id, target, state, None));
    }
}

fn median(sorted: &[f64]) -> f64 {
    let middle = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    }
}

fn simulate_noops(state: &mut GameState, frames: i32, validate: bool) -> microrts_core::Result<()> {
    let player_ids: Vec<_> = state
        .physical_game_state()
        .players()
        .iter()
        .map(|player| player.id)
        .collect();
    for _ in 0..frames {
        for player in &player_ids {
            let mut action = PlayerAction::new();
            for unit in state.units() {
                if unit.player == *player && state.action_assignment(unit.id).is_none() {
                    action.add_unit_action(unit.id, UnitAction::None { duration: 1 });
                }
            }
            if action.is_empty() {
                continue;
            }
            if validate {
                state.issue_safe(&mut action)?;
            } else {
                state.issue(&action)?;
            }
        }
        if state.cycle()? {
            break;
        }
    }
    Ok(())
}

fn print_usage() {
    eprintln!(
        "Usage:\n  microrts map-info <map.xml>\n  microrts snapshot <map.xml>\n  microrts simulate <map.xml> <frames>\n  microrts bench <map.xml> <frames> [warmup] [repeats]\n  microrts bench-safe <map.xml> <frames> [warmup] [repeats]\n  microrts bench-path <map.xml> <queries> [warmup] [repeats]"
    );
}
