use microrts::{Game, GameSettings, Trace};
use std::process::ExitCode;

fn usage() {
    eprintln!(
        "microRTS Rust core\n\
\n\
USAGE:\n\
  microrts --map <file> [options]\n\
  microrts --replay <trace.xml> [--state-json <out>] [--state-xml <out>]\n\
\n\
OPTIONS:\n\
  -m, --map <file>          Map XML file (required to run a match)\n\
  -u, --utt-version <1|2|3> Unit type table version (default 1)\n\
      --conflict-policy <1|2|3> Move conflict policy (default 1)\n\
  -c, --max-cycles <n>      Maximum game cycles (default 5000)\n\
      --seed <i64>          Seed for AI and engine randomness (default 0)\n\
      --partially-observable Give each AI a partial observation\n\
      --ai1 <name>          random | biased | passive (default random)\n\
      --ai2 <name>          random | biased | passive (default random)\n\
      --trace <file>        Record an XML trace\n\
      --state-json <file>   Write the final state as JSON\n\
      --state-xml <file>    Write the final state as XML\n\
      --replay <file>       Replay a Java/Rust XML trace and report the result\n\
  -h, --help                Show this message"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut settings = GameSettings::default();
    let mut trace_path: Option<String> = None;
    let mut replay: Option<String> = None;
    let mut state_json: Option<String> = None;
    let mut state_xml: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        let arg = args[i].as_str();
        let next = |i: &mut usize| -> String {
            *i += 1;
            args.get(*i).cloned().unwrap_or_else(|| {
                eprintln!("missing value for {arg}");
                std::process::exit(2);
            })
        };
        match arg {
            "-h" | "--help" => {
                usage();
                return ExitCode::SUCCESS;
            }
            "-m" | "--map" => settings.map = next(&mut i),
            "-u" | "--utt-version" => settings.utt_version = next(&mut i).parse().unwrap_or(1),
            "--conflict-policy" => {
                settings.conflict_policy = next(&mut i).parse().unwrap_or(1)
            }
            "-c" | "--max-cycles" => settings.max_cycles = next(&mut i).parse().unwrap_or(5000),
            "--seed" => settings.seed = next(&mut i).parse().unwrap_or(0),
            "--partially-observable" | "--partially_observable" => {
                settings.partially_observable = true
            }
            "--ai1" => settings.ai1 = next(&mut i),
            "--ai2" => settings.ai2 = next(&mut i),
            "--trace" => {
                trace_path = Some(next(&mut i));
                settings.record_trace = true;
            }
            "--replay" => replay = Some(next(&mut i)),
            "--state-json" => state_json = Some(next(&mut i)),
            "--state-xml" => state_xml = Some(next(&mut i)),
            other => {
                eprintln!("unknown argument: {other}");
                usage();
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    if let Some(path) = replay {
        let mut trace = match Trace::load(&path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("failed to load trace {path}: {e}");
                return ExitCode::FAILURE;
            }
        };
        let gs = match trace.final_game_state() {
            Ok(gs) => gs,
            Err(e) => {
                eprintln!("failed to replay trace {path}: {e}");
                return ExitCode::FAILURE;
            }
        };
        println!(
            "trace replay: time={} winner={} gameover={} units={}",
            gs.time,
            gs.winner(),
            gs.gameover(),
            gs.get_units().len()
        );
        if let Some(path) = state_json {
            if let Err(e) = std::fs::write(
                &path,
                gs.to_json(true, false),
            ) {
                eprintln!("failed to write {path}: {e}");
                return ExitCode::FAILURE;
            }
        }
        if let Some(path) = state_xml {
            if let Err(e) = std::fs::write(
                &path,
                gs.to_xml(true, false),
            ) {
                eprintln!("failed to write {path}: {e}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    if settings.map.is_empty() {
        usage();
        return ExitCode::from(2);
    }

    let mut game = match Game::new(settings) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("failed to create game: {e}");
            return ExitCode::FAILURE;
        }
    };
    let result = match game.run() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("game failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "result: winner={} time={} gameover={}",
        result.winner, result.time, result.gameover
    );

    if let Some(path) = trace_path {
        if let Some(trace) = &game.trace {
            if let Err(e) = trace.write_xml_file(&path) {
                eprintln!("failed to write trace {path}: {e}");
                return ExitCode::FAILURE;
            }
            println!("trace written to {path}");
        }
    }
    if let Some(path) = state_json {
        if let Err(e) = std::fs::write(&path, game.state().to_json(true, false)) {
            eprintln!("failed to write {path}: {e}");
            return ExitCode::FAILURE;
        }
    }
    if let Some(path) = state_xml {
        if let Err(e) = std::fs::write(&path, game.state().to_xml(true, false)) {
            eprintln!("failed to write {path}: {e}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}
