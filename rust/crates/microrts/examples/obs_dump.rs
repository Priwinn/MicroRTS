use microrts::action::PlayerAction;
use microrts::observation::{Observation, PartiallyObservableGameState};
use microrts::rng;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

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

fn print_obs(label: &str, obs: &Observation) {
    println!("{label}");
    for (f, layer) in obs.iter().enumerate() {
        let mut line = format!("LAYER {f}");
        for row in layer {
            for v in row {
                line.push(' ');
                line.push_str(&v.to_string());
            }
        }
        println!("{line}");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let map = &args[1];
    let version: i32 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(1);
    let crs: i32 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(1);
    let seed: i64 = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(12345);
    let cycles: i32 = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(50);

    rng::reset_next_unit_id(0);
    rng::set_all_seeds(seed);

    let utt = UnitTypeTable::new(version, crs);
    let pgs = PhysicalGameState::load(map, &utt).unwrap();
    let mut gs = GameState::new(pgs, utt);
    let mut gameover = false;
    while !gameover && gs.get_time() < cycles {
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
        gameover = gs.cycle().unwrap();
    }
    println!("TIME {} WINNER {}", gs.get_time(), gs.winner());
    print_obs("FULL 0", &gs.get_vector_observation(0));
    print_obs("FULL 1", &gs.get_vector_observation(1));
    for p in 0..2 {
        let po = PartiallyObservableGameState::new(&gs, p);
        print_obs(&format!("PO {p}"), &po.get_vector_observation(p as usize));
    }
}
