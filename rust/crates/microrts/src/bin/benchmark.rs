use microrts::action::PlayerAction;
use microrts::observation::PartiallyObservableGameState;
use microrts::rng;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};
use std::hint::black_box;
use std::time::Instant;

fn mix(mut h: u64) -> u64 {
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58476D1CE4E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D049BB133111EB);
    h ^= h >> 31;
    h
}

fn choose_index(seed: i64, time: i32, player: i32, unit_id: u64, n: usize) -> usize {
    let h = (seed as u64)
        ^ ((time as i64 as u64).wrapping_mul(0x9E3779B97F4A7C15))
        ^ ((player as i64 as u64).wrapping_mul(0xBF58476D1CE4E5B9))
        ^ unit_id.wrapping_mul(0x94D049BB133111EB);
    (mix(h) % n as u64) as usize
}

fn load(map: &str) -> (GameState, UnitTypeTable) {
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(map, &utt).unwrap();
    (GameState::new(pgs, utt.clone()), utt)
}

fn advance(gs: &mut GameState, cycles: i32, seed: i64) -> i32 {
    let mut done = 0;
    while done < cycles && !gs.gameover() {
        for player in 0..2 {
            let mut pa = PlayerAction::new();
            for u in gs.get_units() {
                if u.player == player && gs.get_action_assignment(u).is_none() {
                    let actions = gs.get_unit_actions(u);
                    let idx = choose_index(seed, gs.get_time(), player, u.id, actions.len());
                    pa.add_unit_action(u.clone(), actions[idx].clone());
                }
            }
            gs.issue_safe(&mut pa).unwrap();
        }
        gs.cycle().unwrap();
        done += 1;
    }
    done
}

fn prepare(map: &str, cycles: i32, seed: i64) -> GameState {
    rng::reset_next_unit_id(0);
    rng::set_all_seeds(seed);
    let (mut gs, _) = load(map);
    advance(&mut gs, cycles, seed);
    gs
}

fn measure<F: FnMut()>(mut f: F, iterations: u64) -> f64 {
    // Warmup, then best of three to reduce noise.
    for _ in 0..(iterations / 10).max(1) {
        f();
    }
    let mut best = f64::MAX;
    for _ in 0..3 {
        let start = Instant::now();
        for _ in 0..iterations {
            f();
        }
        let secs = start.elapsed().as_secs_f64();
        if secs < best {
            best = secs;
        }
    }
    best / iterations as f64
}

fn report(name: &str, seconds_per_op: f64) {
    println!(
        "RESULT {} {:.12} {:.3}",
        name,
        seconds_per_op,
        1.0 / seconds_per_op
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    let run = |name: &str| mode == "all" || mode == name;

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let map32 = root.join("maps/BWDistantResources32x32.xml");
    let map8 = root.join("maps/8x8/basesWorkers8x8.xml");
    let map64 = root.join("maps/GardenOfWar64x64.xml");
    let map32 = map32.to_str().unwrap();
    let map8 = map8.to_str().unwrap();
    let map64 = map64.to_str().unwrap();

    if run("map_load") {
        let utt = UnitTypeTable::new(1, 1);
        let secs = measure(
            || {
                black_box(PhysicalGameState::load(map32, &utt).unwrap());
            },
            300,
        );
        report("map_load_32x32", secs);
    }

    let mid = prepare(map32, 300, 12345);

    if run("clone") {
        let secs = measure(
            || {
                black_box(mid.clone());
            },
            50000,
        );
        report("clone", secs);
    }

    if run("unit_actions") {
        let secs = measure(
            || {
                for u in mid.get_units() {
                    if u.player >= 0 {
                        black_box(mid.get_unit_actions(u));
                    }
                }
            },
            20000,
        );
        report("unit_actions", secs);
    }

    if run("observation") {
        let secs = measure(
            || {
                let a = mid.get_vector_observation_ref(0);
                black_box(&*a);
                let b = mid.get_vector_observation_ref(1);
                black_box(&*b);
            },
            5000,
        );
        report("observation_full", secs);
        let po = PartiallyObservableGameState::new(&mid, 0);
        let secs = measure(
            || {
                let a = po.get_vector_observation_ref(0);
                black_box(&*a);
                let b = po.get_vector_observation_ref(1);
                black_box(&*b);
            },
            2000,
        );
        report("observation_partial", secs);
    }

    if run("step") {
        rng::reset_next_unit_id(0);
        rng::set_all_seeds(12345);
        let (mut gs, _) = load(map32);
        let start = Instant::now();
        let done = advance(&mut gs, 20000, 12345);
        let secs = start.elapsed().as_secs_f64() / done as f64;
        report("step", secs);
    }

    if run("match") {
        for (label, map, max_cycles) in [
            ("match_8x8", map8, 2000),
            ("match_32x32", map32, 3000),
            ("match_64x64", map64, 3000),
        ] {
            let games: u64 = if map == map64 { 3 } else { 5 };
            let mut total_cycles = 0i64;
            let start = Instant::now();
            for g in 0..games {
                rng::reset_next_unit_id(0);
                rng::set_all_seeds(12345 + g as i64);
                let (mut gs, _) = load(map);
                total_cycles += advance(&mut gs, max_cycles, 12345).max(1) as i64;
            }
            let secs = start.elapsed().as_secs_f64();
            report(label, secs / total_cycles as f64);
        }
    }
}
