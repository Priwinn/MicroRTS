use microrts::action::PlayerAction;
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

fn dump(gs: &GameState, cycle: i32) {
    let p0 = gs.get_player(0).map(|p| p.resources).unwrap_or(0);
    let p1 = gs.get_player(1).map(|p| p.resources).unwrap_or(0);
    println!(
        "STATE {} time {} res {},{} winner {} over {}",
        cycle,
        gs.get_time(),
        p0,
        p1,
        gs.winner(),
        gs.gameover()
    );
    for u in gs.get_units() {
        println!(
            "U {} {} {} {} {} {} {}",
            u.id,
            u.player,
            gs.utt().unit_types[u.type_id].name,
            u.x,
            u.y,
            u.resources,
            u.hitpoints
        );
    }
    for a in &gs.unit_actions {
        let unit_id = gs
            .pgs()
            .get_unit_by_slot(a.slot)
            .map(|u| u.id)
            .unwrap_or(u64::MAX);
        let unit_type = a
            .action
            .unit_type
            .map(|id| gs.utt().unit_types[id].name.as_str())
            .unwrap_or("-");
        println!(
            "A {} {} {} {} {} {} {}",
            unit_id,
            a.time,
            a.action.action_type,
            a.action.parameter,
            a.action.x,
            a.action.y,
            unit_type
        );
    }
    println!("END");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let map = &args[1];
    let version: i32 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(1);
    let crs: i32 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(1);
    let seed: i64 = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(12345);
    let max_cycles: i32 = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(1000);
    let interval: i32 = args.get(6).map(|s| s.parse().unwrap()).unwrap_or(50);

    rng::reset_next_unit_id(0);
    rng::set_all_seeds(seed);

    let utt = UnitTypeTable::new(version, crs);
    let pgs = PhysicalGameState::load(map, &utt).unwrap();
    let mut gs = GameState::new(pgs, utt);
    dump(&gs, 0);

    let mut gameover = false;
    while !gameover && gs.get_time() < max_cycles {
        for player in 0..2 {
            let mut pa = PlayerAction::new();
            for u in gs.get_units() {
                if u.player == player && gs.get_action_assignment(u).is_none() {
                    let actions = gs.get_unit_actions(u);
                    let idx =
                        choose_index(seed, gs.get_time(), player, u.id, actions.len());
                    pa.add_unit_action(u.clone(), actions[idx].clone());
                }
            }
            gs.issue_safe(&mut pa).unwrap();
        }
        gameover = gs.cycle().unwrap();
        if gameover || gs.get_time() % interval == 0 || gs.get_time() >= max_cycles {
            dump(&gs, gs.get_time());
        }
    }
    println!("FINAL {} {}", gs.get_time(), gs.winner());
}
