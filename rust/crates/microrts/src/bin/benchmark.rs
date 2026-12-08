use microrts::action::{
    PlayerAction, UnitAction, DIRECTION_OFFSET_X, DIRECTION_OFFSET_Y, TYPE_MOVE, TYPE_PRODUCE,
};
use microrts::observation::PartiallyObservableGameState;
use microrts::pathfinding::{AStarPathFinder, PathFinder};
use microrts::rng;
use microrts::units::{Unit, UnitTypeTable};
use microrts::{GameState, PhysicalGameState};
use std::collections::HashSet;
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

fn target(unit: &Unit, action: &UnitAction, width: i32, height: i32) -> Option<usize> {
    if action.action_type != TYPE_MOVE && action.action_type != TYPE_PRODUCE {
        return None;
    }
    let direction = action.parameter;
    if !(0..4).contains(&direction) {
        return None;
    }
    let x = unit.x + DIRECTION_OFFSET_X[direction as usize];
    let y = unit.y + DIRECTION_OFFSET_Y[direction as usize];
    if x < 0 || y < 0 || x >= width || y >= height {
        return None;
    }
    Some((x + y * width) as usize)
}

/// Conflict-free preparation used for the microbenchmark state. Excluding
/// production keeps Java's reference output clean and does not affect the
/// measured operation (clone, action enumeration, observations).
fn advance_quiet(gs: &mut GameState, cycles: i32, seed: i64) {
    let width = gs.pgs().width();
    let height = gs.pgs().height();
    let mut done = 0;
    while done < cycles && !gs.gameover() {
        let mut targets = HashSet::new();
        for assignment in &gs.unit_actions {
            if let Some(unit) = gs.pgs().get_unit_by_slot(assignment.slot) {
                if let Some(cell) = target(unit, &assignment.action, width, height) {
                    targets.insert(cell);
                }
            }
        }
        for player in 0..2 {
            let mut pa = PlayerAction::new();
            for unit in gs.get_units() {
                if unit.player != player || gs.get_action_assignment(unit).is_some() {
                    continue;
                }
                let actions = gs.get_unit_actions(unit);
                let mut candidates = Vec::with_capacity(actions.len());
                for candidate in actions {
                    if candidate.action_type == TYPE_PRODUCE {
                        continue;
                    }
                    if candidate.action_type == TYPE_MOVE
                        && target(unit, &candidate, width, height)
                            .is_some_and(|cell| targets.contains(&cell))
                    {
                        continue;
                    }
                    candidates.push(candidate);
                }
                let index = choose_index(seed, gs.get_time(), player, unit.id, candidates.len());
                let chosen = candidates[index].clone();
                if let Some(cell) = target(unit, &chosen, width, height) {
                    targets.insert(cell);
                }
                pa.add_unit_action(unit.clone(), chosen);
            }
            gs.issue_safe(&mut pa).unwrap();
        }
        gs.cycle().unwrap();
        done += 1;
    }
}

fn prepare(map: &str, cycles: i32, seed: i64) -> GameState {
    rng::reset_next_unit_id(0);
    rng::set_all_seeds(seed);
    let (mut gs, _) = load(map);
    advance_quiet(&mut gs, cycles, seed);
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

#[allow(clippy::needless_range_loop)]
fn bench_pathfinding(label: &str, map: &str, queries: u64, warmup: u64) {
    let (state, _) = load(map);
    let unit = state
        .get_units()
        .iter()
        .find(|u| {
            u.player >= 0
                && state
                    .utt()
                    .get_unit_type(u.type_id)
                    .is_some_and(|t| t.name == "Worker")
        })
        .or_else(|| state.get_units().iter().find(|u| u.player >= 0))
        .expect("map has no player-owned unit")
        .clone();
    let width = state.pgs().width() as usize;
    let height = state.pgs().height() as usize;
    let free = state.get_all_free();
    let mut targets = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if free[x][y] {
                targets.push(x + y * width);
            }
        }
    }
    assert!(!targets.is_empty(), "map has no free path targets");

    let mut finder = AStarPathFinder::default();
    for index in 0..warmup as usize {
        let target = targets[index.wrapping_mul(7919) % targets.len()];
        black_box(finder.find_path(&unit, target, &state, None));
    }
    let mut best = f64::MAX;
    for _ in 0..3 {
        let start = Instant::now();
        for index in 0..queries as usize {
            let target = targets[index.wrapping_mul(7919) % targets.len()];
            black_box(finder.find_path(&unit, target, &state, None));
        }
        best = best.min(start.elapsed().as_secs_f64() / queries as f64);
    }
    report(label, best);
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

    if run("observation_flat") {
        let secs = measure(
            || {
                black_box(mid.get_vector_observation_flat(0));
                black_box(mid.get_vector_observation_flat(1));
            },
            5000,
        );
        report("observation_flat_full", secs);
        let po = PartiallyObservableGameState::new(&mid, 0);
        let secs = measure(
            || {
                black_box(po.get_vector_observation_flat(0));
                black_box(po.get_vector_observation_flat(1));
            },
            2000,
        );
        report("observation_flat_partial", secs);
    }

    if run("pathfinding") {
        bench_pathfinding("pathfinding_8x8", map8, 20_000, 5_000);
        bench_pathfinding("pathfinding_32x32", map32, 20_000, 5_000);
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
