use microrts::action::PlayerActionGenerator;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

/// Development tool used by the differential scripts.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let map = &args[1];
    let version: i32 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(1);
    let player: i32 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(0);
    let limit: usize = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(1000);
    let utt = UnitTypeTable::new(version, 1);
    let pgs = PhysicalGameState::load(map, &utt).unwrap();
    let gs = GameState::new(pgs, utt.clone());
    let mut pag = PlayerActionGenerator::new(&gs, player, 10).unwrap();
    println!("SIZE {}", pag.get_size());
    let mut n = 0;
    while let Some(pa) = pag.get_next_action(None) {
        if n >= limit {
            break;
        }
        println!(
            "ACTION {} {} res {},{} pos {:?}",
            n,
            pa.actions.len(),
            pa.r.resources_used[0],
            pa.r.resources_used[1],
            pa.r.positions_used
        );
        for (u, a) in &pa.actions {
            let ut_name = a
                .unit_type
                .map(|id| utt.unit_types[id].name.as_str())
                .unwrap_or("-");
            println!(
                "  {} {} {} {} {} {}",
                u.id, a.action_type, a.parameter, a.x, a.y, ut_name
            );
        }
        n += 1;
    }
    println!("GENERATED {}", pag.get_generated());
}
