use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

/// Development tool used by `scripts/action_diff.ps1`.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let map = &args[1];
    let version: i32 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(1);
    let crs: i32 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(1);
    let utt = UnitTypeTable::new(version, crs);
    let pgs = PhysicalGameState::load(map, &utt).unwrap();
    let gs = GameState::new(pgs, utt.clone());
    for u in gs.get_units() {
        if u.player < 0 {
            continue;
        }
        let actions = gs.get_unit_actions(u);
        println!(
            "UNIT {} {} {} {} {} {}",
            u.id,
            utt.unit_types[u.type_id].name,
            u.player,
            u.x,
            u.y,
            u.resources
        );
        for a in actions {
            let ut_name = a
                .unit_type
                .map(|id| utt.unit_types[id].name.as_str())
                .unwrap_or("-");
            println!(
                "  {} {} {} {} {} // {}",
                a.action_type, a.parameter, a.x, a.y, ut_name, a
            );
        }
    }
}
