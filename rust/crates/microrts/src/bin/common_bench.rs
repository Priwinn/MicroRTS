use std::collections::HashSet;
use std::env;
use std::hint::black_box;
use std::time::Instant;

use microrts::action::{PlayerAction, UnitAction, TYPE_MOVE, TYPE_PRODUCE};
use microrts::observation::PartiallyObservableGameState;
use microrts::rng;
use microrts::units::{Unit, UnitTypeTable};
use microrts::{GameState, PhysicalGameState};

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

struct Hasher(u64);

impl Hasher {
    fn new() -> Self {
        Self(FNV_OFFSET)
    }
    fn feed(&mut self, value: u64) {
        for i in 0..8 {
            self.0 ^= (value >> (8 * i)) & 0xff;
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }
    fn feed_str(&mut self, value: &str) {
        self.feed(value.len() as u64);
        for byte in value.bytes() {
            self.0 ^= byte as u64;
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }
}

fn mix(mut h: u64) -> u64 {
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d049bb133111eb);
    h ^= h >> 31;
    h
}

fn choose_index(seed: i64, time: i32, player: i32, unit_id: u64, n: usize) -> usize {
    let h = (seed as u64)
        ^ ((time as i64 as u64).wrapping_mul(0x9e3779b97f4a7c15))
        ^ ((player as i64 as u64).wrapping_mul(0xbf58476d1ce4e5b9))
        ^ unit_id.wrapping_mul(0x94d049bb133111eb);
    (mix(h) % n as u64) as usize
}

fn load(map: &str) -> (GameState, UnitTypeTable) {
    rng::reset_next_unit_id(0);
    rng::set_all_seeds(12_345);
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(map, &utt).unwrap();
    let state = GameState::new(pgs, utt.clone());
    (state, utt)
}

fn action_digest(hash: &mut Hasher, action: &UnitAction, utt: &UnitTypeTable) {
    hash.feed(action.action_type as i64 as u64);
    hash.feed(action.parameter as i64 as u64);
    hash.feed(action.x as i64 as u64);
    hash.feed(action.y as i64 as u64);
    hash.feed_str(
        &action
            .unit_type
            .and_then(|id| utt.get_unit_type(id))
            .map(|t| t.name.clone())
            .unwrap_or_default(),
    );
}

fn digest(state: &GameState, utt: &UnitTypeTable, with_assignments: bool) -> u64 {
    let mut hash = Hasher::new();
    hash.feed(state.get_time() as i64 as u64);
    hash.feed(state.winner() as i64 as u64);
    hash.feed(state.pgs.players.len() as u64);
    for player in &state.pgs.players {
        hash.feed(player.id as i64 as u64);
        hash.feed(player.resources as i64 as u64);
    }
    hash.feed(state.get_units().len() as u64);
    for unit in state.get_units() {
        hash.feed(unit.id);
        hash.feed(unit.player as i64 as u64);
        hash.feed_str(
            &utt.get_unit_type(unit.type_id)
                .map(|t| t.name.clone())
                .unwrap_or_default(),
        );
        hash.feed(unit.x as i64 as u64);
        hash.feed(unit.y as i64 as u64);
        hash.feed(unit.hitpoints as i64 as u64);
        hash.feed(unit.resources as i64 as u64);
        if !with_assignments {
            continue;
        }
        match state.get_action_assignment(unit) {
            Some(assignment) => {
                hash.feed(1);
                hash.feed(assignment.time as i64 as u64);
                action_digest(&mut hash, &assignment.action, utt);
            }
            None => hash.feed(0),
        }
    }
    hash.0
}

fn dump_state(state: &GameState, utt: &UnitTypeTable) {
    if std::env::var_os("DUMP").is_none() {
        return;
    }
    println!("STATE time={} winner={}", state.get_time(), state.winner());
    for player in &state.pgs.players {
        println!("PLAYER id={} res={}", player.id, player.resources);
    }
    for unit in state.get_units() {
        println!(
            "UNIT id={} player={} type={} x={} y={} hp={} res={}",
            unit.id,
            unit.player,
            utt.get_unit_type(unit.type_id)
                .map(|t| t.name.as_str())
                .unwrap_or(""),
            unit.x,
            unit.y,
            unit.hitpoints,
            unit.resources
        );
        if let Some(assignment) = state.get_action_assignment(unit) {
            let a = &assignment.action;
            let name = a
                .unit_type
                .and_then(|id| utt.get_unit_type(id))
                .map(|t| t.name.as_str())
                .unwrap_or("");
            println!(
                "ASG id={} type={} param={} x={} y={} ut={} time={}",
                unit.id, a.action_type, a.parameter, a.x, a.y, name, assignment.time
            );
        }
    }
}

fn action_target(unit: &Unit, action: &UnitAction, width: i32, height: i32) -> Option<usize> {
    if action.action_type != TYPE_MOVE && action.action_type != TYPE_PRODUCE {
        return None;
    }
    let dir = action.parameter;
    if !(0..4).contains(&dir) {
        return None;
    }
    let nx = unit.x + microrts::action::DIRECTION_OFFSET_X[dir as usize];
    let ny = unit.y + microrts::action::DIRECTION_OFFSET_Y[dir as usize];
    if nx < 0 || ny < 0 || nx >= width || ny >= height {
        return None;
    }
    Some(nx as usize + ny as usize * width as usize)
}

fn advance(state: &mut GameState, cycles: i32, seed: i64, noop: bool) -> i32 {
    let mut done = 0;
    let width = state.pgs.width();
    let height = state.pgs.height();
    while done < cycles && !state.gameover() {
        let mut targets = HashSet::new();
        if !noop {
            for unit in state.get_units() {
                if let Some(assignment) = state.get_action_assignment(unit) {
                    if let Some(target) = action_target(unit, &assignment.action, width, height) {
                        targets.insert(target);
                    }
                }
            }
        }
        for player in 0..2 {
            let mut action = PlayerAction::new();
            for unit in state.get_units() {
                if unit.player == player && state.get_action_assignment(unit).is_none() {
                    if noop {
                        action.add_unit_action(unit.clone(), UnitAction::none(1));
                    } else {
                        let actions = state.get_unit_actions(unit);
                        let mut candidates = Vec::with_capacity(actions.len());
                        for candidate in actions {
                            if candidate.action_type == TYPE_PRODUCE {
                                continue;
                            }
                            if candidate.action_type == TYPE_MOVE
                                && action_target(unit, &candidate, width, height)
                                    .is_some_and(|target| targets.contains(&target))
                            {
                                continue;
                            }
                            candidates.push(candidate);
                        }
                        let idx =
                            choose_index(seed, state.get_time(), player, unit.id, candidates.len());
                        let chosen = candidates[idx].clone();
                        if let Some(target) = action_target(unit, &chosen, width, height) {
                            targets.insert(target);
                        }
                        action.add_unit_action(unit.clone(), chosen);
                    }
                }
            }
            state.issue_safe(&mut action).unwrap();
        }
        state.cycle().unwrap();
        done += 1;
    }
    done
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    }
}

fn measure<F: FnMut()>(mut operation: F, iterations: u64) -> f64 {
    for _ in 0..(iterations / 10).max(1) {
        operation();
    }
    let mut best = f64::MAX;
    for _ in 0..3 {
        let start = Instant::now();
        for _ in 0..iterations {
            operation();
        }
        best = best.min(start.elapsed().as_secs_f64() / iterations as f64);
    }
    best * 1e9
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("step");
    let map = args.get(1).map(String::as_str).unwrap_or("");
    let frames: i32 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(10_000);
    let warmup: i32 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(2_000);
    let repeats: usize = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(5);
    let seed: i64 = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(12_345);

    if mode == "step" || mode == "noop" {
        let (initial, utt) = load(map);
        let mut warm = initial.clone();
        advance(&mut warm, warmup, seed, mode == "noop");
        let mut ns = Vec::with_capacity(repeats);
        let mut last_digest = 0;
        let mut last_state_digest = 0;
        for _ in 0..repeats {
            let mut state = initial.clone();
            let start = Instant::now();
            let done = advance(&mut state, frames, seed, mode == "noop");
            ns.push(start.elapsed().as_secs_f64() * 1e9 / done.max(1) as f64);
            last_digest = digest(&state, &utt, true);
            last_state_digest = digest(&state, &utt, false);
            dump_state(&state, &utt);
        }
        let median = median(&mut ns);
        let min = ns.iter().copied().fold(f64::MAX, f64::min);
        let max = ns.iter().copied().fold(f64::MIN, f64::max);
        println!(
            "RESULT {} {} median_ns_per_frame={:.3} min={:.3} max={:.3} digest={} state_digest={} units={} samples={:?}",
            mode,
            map,
            median,
            min,
            max,
            last_digest,
            last_state_digest,
            initial.get_units().len(),
            ns
        );
        return;
    }

    let (initial, utt) = load(map);
    let mut mid = initial.clone();
    advance(&mut mid, 300, seed, false);
    let mut sink = 0u64;

    match mode {
        "map_load" => {
            let ns = measure(
                || {
                    rng::reset_next_unit_id(0);
                    black_box(PhysicalGameState::load(map, &utt).unwrap().units.len());
                },
                2_000,
            );
            println!("RESULT {} {} {:.3} sink={}", mode, map, ns, sink);
        }
        "clone" => {
            let ns = measure(
                || {
                    sink += black_box(mid.clone()).get_time() as u64;
                },
                100_000,
            );
            println!("RESULT {} {} {:.3} sink={}", mode, map, ns, sink);
        }
        "unit_actions" => {
            let ns = measure(
                || {
                    let mut count = 0u64;
                    for unit in mid.get_units() {
                        if unit.player >= 0 {
                            count += mid.get_unit_actions(unit).len() as u64;
                        }
                    }
                    sink += count;
                },
                50_000,
            );
            println!("RESULT {} {} {:.3} sink={}", mode, map, ns, sink);
        }
        "observation_full" => {
            let ns = measure(
                || {
                    let a = mid.get_vector_observation_ref(0);
                    sink += a[0][0][0] as u64;
                    let b = mid.get_vector_observation_ref(1);
                    sink += b[0][0][0] as u64;
                },
                20_000,
            );
            println!("RESULT {} {} {:.3} sink={}", mode, map, ns, sink);
        }
        "observation_partial" => {
            let po = PartiallyObservableGameState::new(&mid, 0);
            let ns = measure(
                || {
                    let obs = po.get_vector_observation_ref(0);
                    sink += obs[0][0][0] as u64;
                },
                10_000,
            );
            println!("RESULT {} {} {:.3} sink={}", mode, map, ns, sink);
        }
        other => panic!("unknown mode: {other}"),
    }
}
