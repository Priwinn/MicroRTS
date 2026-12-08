use std::{env, error::Error, time::Instant};

use microrts_core::{GameState, PhysicalGameState, PlayerAction, UnitAction, UnitTypeTable};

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
            let mut state = load_game(&map)?;
            let start = Instant::now();
            simulate_noops(&mut state, frames, false)?;
            let elapsed = start.elapsed();
            let actual_frames = state.time().max(0) as f64;
            println!(
                "frames={} elapsed_ms={} ticks_per_second={:.2} units={} winner={}",
                state.time(),
                elapsed.as_secs_f64() * 1000.0,
                actual_frames / elapsed.as_secs_f64(),
                state.units().len(),
                state.winner()
            );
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

fn simulate_noops(state: &mut GameState, frames: i32, validate: bool) -> microrts_core::Result<()> {
    let player_ids: Vec<_> = state
        .physical_game_state()
        .players()
        .iter()
        .map(|player| player.id)
        .collect();
    for _ in 0..frames {
        if state.gameover() {
            break;
        }
        for player in &player_ids {
            let unit_ids: Vec<_> = state
                .units()
                .iter()
                .filter(|unit| unit.player == *player && state.action_assignment(unit.id).is_none())
                .map(|unit| unit.id)
                .collect();
            if unit_ids.is_empty() {
                continue;
            }
            let mut action = PlayerAction::new();
            for unit_id in unit_ids {
                action.add_unit_action(unit_id, UnitAction::None { duration: 1 });
            }
            if validate {
                state.issue_safe(&mut action)?;
            } else {
                state.issue(&action)?;
            }
        }
        state.cycle()?;
    }
    Ok(())
}

fn print_usage() {
    eprintln!(
        "Usage:\n  microrts map-info <map.xml>\n  microrts snapshot <map.xml>\n  microrts simulate <map.xml> <frames>\n  microrts bench <map.xml> <frames>"
    );
}
