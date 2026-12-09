//! Steps/sec benchmark for the Rust Gym-RTS environment.
//!
//! Usage:
//! `cargo run --release -p microrts-gym --example gym_bench -- [map] [steps] [opponent]`

use std::time::Instant;

use microrts_gym::{EnvConfig, GymRtsEnv, OpponentConfig};

fn choose_action(env: &GymRtsEnv, action: &mut [i32]) {
    action.fill(0);
    let dim = env.action_dim();
    let dims = env.action_dims();
    let mask = env.action_mask();
    let move_offset = dims[0];
    let harvest_offset = move_offset + dims[1];
    let return_offset = harvest_offset + dims[2];
    let produce_dir_offset = return_offset + dims[3];
    let produce_type_offset = produce_dir_offset + dims[4];
    let attack_offset = produce_type_offset + dims[5];

    for (cell, source) in env.source_mask().iter().enumerate() {
        if *source != 1 {
            continue;
        }
        let base = cell * dim;
        // Cycle through non-NOOP action types so decode/validation is exercised.
        let wanted = (cell % 5 + 1) as i32;
        let action_type = if mask[base + wanted as usize] == 1 {
            wanted
        } else {
            (0..6)
                .find(|candidate| mask[base + *candidate] == 1)
                .unwrap_or(0) as i32
        };
        action[base] = action_type;
        match action_type {
            1..=3 => {
                let offset = match action_type {
                    1 => move_offset,
                    2 => harvest_offset,
                    _ => return_offset,
                };
                if let Some(direction) =
                    (0..4).find(|direction| mask[base + offset + direction] == 1)
                {
                    action[base + offset] = direction as i32;
                }
            }
            4 => {
                if let Some(direction) =
                    (0..4).find(|direction| mask[base + produce_dir_offset + direction] == 1)
                {
                    action[base + produce_dir_offset] = direction as i32;
                }
                if let Some(type_id) =
                    (0..dims[5]).find(|type_id| mask[base + produce_type_offset + type_id] == 1)
                {
                    action[base + produce_type_offset] = type_id as i32;
                }
            }
            5 => {
                if let Some(target) =
                    (0..dims[6]).find(|index| mask[base + attack_offset + index] == 1)
                {
                    action[base + attack_offset] = target as i32;
                }
            }
            _ => {}
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let map = args
        .first()
        .cloned()
        .unwrap_or_else(|| "maps/16x16/basesWorkers16x16.xml".to_string());
    let steps: usize = args
        .get(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(10_000);
    let opponent = match args.get(2).map(String::as_str) {
        Some("worker-rush") | Some("rush") => {
            OpponentConfig::Scripted("ai.abstraction.WorkerRush".to_string())
        }
        _ => OpponentConfig::Passive,
    };

    let config = EnvConfig {
        map_path: map,
        max_steps: 1_000_000,
        opponent,
        ..EnvConfig::default()
    };
    let mut env = GymRtsEnv::new(config).expect("env");
    let mut action = vec![0; env.height() * env.width() * env.action_dim()];

    // Warmup.
    env.reset();
    for _ in 0..100 {
        choose_action(&env, &mut action);
        if env.step_grid(&action).expect("step").is_done() {
            env.reset();
        }
    }

    let start = Instant::now();
    let mut completed = 0usize;
    let mut resets = 0usize;
    while completed < steps {
        choose_action(&env, &mut action);
        let result = env.step_grid(&action).expect("step");
        completed += 1;
        if result.is_done() {
            env.reset();
            resets += 1;
        }
    }
    let elapsed = start.elapsed();
    let per_second = completed as f64 / elapsed.as_secs_f64();
    let micros = elapsed.as_secs_f64() * 1_000_000.0 / completed as f64;
    println!(
        "map={} steps={} resets={} elapsed={:.3}s steps_per_sec={:.0} avg_step_us={:.2}",
        env_width_height(&env),
        completed,
        resets,
        elapsed.as_secs_f64(),
        per_second,
        micros
    );
}

fn env_width_height(env: &GymRtsEnv) -> String {
    format!("{}x{}", env.width(), env.height())
}
