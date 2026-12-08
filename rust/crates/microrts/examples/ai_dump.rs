//! Rust side of the AI equivalence harness. Mirrors `rust/tools/java/AiDump.java`.

use microrts::ai::make_ai_with_utt;
use microrts::observation::PartiallyObservableGameState;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};
use microrts::rng;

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

fn action_hash(action: &microrts::PlayerAction, utt: &UnitTypeTable) -> u64 {
    let mut hash = Hasher::new();
    for (unit, unit_action) in &action.actions {
        hash.feed(unit.id);
        hash.feed(unit_action.action_type as i64 as u64);
        hash.feed(unit_action.parameter as i64 as u64);
        hash.feed(unit_action.x as i64 as u64);
        hash.feed(unit_action.y as i64 as u64);
        hash.feed_str(
            &unit_action
                .unit_type
                .and_then(|id| utt.get_unit_type(id))
                .map(|t| t.name.clone())
                .unwrap_or_default(),
        );
    }
    hash.0
}

fn state_hash(gs: &GameState) -> u64 {
    let mut hash = Hasher::new();
    hash.feed(gs.get_time() as i64 as u64);
    hash.feed(gs.winner() as i64 as u64);
    hash.feed(gs.get_player(0).map(|p| p.resources).unwrap_or(0) as i64 as u64);
    hash.feed(gs.get_player(1).map(|p| p.resources).unwrap_or(0) as i64 as u64);
    hash.feed(gs.get_units().len() as u64);
    for unit in gs.get_units() {
        hash.feed(unit.id);
        hash.feed(unit.player as i64 as u64);
        hash.feed_str(
            &gs.utt()
                .get_unit_type(unit.type_id)
                .map(|t| t.name.clone())
                .unwrap_or_default(),
        );
        hash.feed(unit.x as i64 as u64);
        hash.feed(unit.y as i64 as u64);
        hash.feed(unit.hitpoints as i64 as u64);
        hash.feed(unit.resources as i64 as u64);
    }
    hash.feed(gs.unit_actions.len() as u64);
    for assignment in &gs.unit_actions {
        let id = gs
            .pgs()
            .get_unit_by_slot(assignment.slot)
            .map(|unit| unit.id)
            .unwrap_or(u64::MAX);
        hash.feed(id);
        hash.feed(assignment.time as i64 as u64);
        hash.feed(assignment.action.action_type as i64 as u64);
        hash.feed(assignment.action.parameter as i64 as u64);
        hash.feed(assignment.action.x as i64 as u64);
        hash.feed(assignment.action.y as i64 as u64);
        hash.feed_str(
            &assignment
                .action
                .unit_type
                .and_then(|id| gs.utt().get_unit_type(id))
                .map(|t| t.name.clone())
                .unwrap_or_default(),
        );
    }
    hash.0
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 9 {
        eprintln!("usage: ai_dump <map> <utt> <policy> <seed> <cycles> <actionInterval> <stateInterval> <ai1> <ai2> [partial]");
        std::process::exit(2);
    }
    let map = &args[0];
    let version: i32 = args[1].parse().unwrap_or(1);
    let policy: i32 = args[2].parse().unwrap_or(1);
    let seed: i64 = args[3].parse().unwrap_or(0);
    let cycles: i32 = args[4].parse().unwrap_or(100);
    let action_interval: i32 = args[5].parse().unwrap_or(1).max(1);
    let state_interval: i32 = args[6].parse().unwrap_or(50).max(1);
    let ai1_name = &args[7];
    let ai2_name = &args[8];
    let partial = args.get(9).is_some_and(|value| value.parse().unwrap_or(false));

    rng::reset_next_unit_id(0);
    rng::set_all_seeds(seed);
    let utt = UnitTypeTable::new(version, policy);
    let pgs = PhysicalGameState::load(map, &utt).unwrap_or_else(|error| {
        eprintln!("failed to load map: {error}");
        std::process::exit(3);
    });
    let mut gs = GameState::new(pgs, utt.clone());
    let mut ai1 = make_ai_with_utt(ai1_name, seed, &utt).unwrap_or_else(|error| {
        println!("ERROR ai-construction {error}");
        std::process::exit(4);
    });
    let mut ai2 = make_ai_with_utt(ai2_name, seed + 1000, &utt).unwrap_or_else(|error| {
        println!("ERROR ai-construction {error}");
        std::process::exit(4);
    });
    ai1.reset_with_utt(&utt);
    ai2.reset_with_utt(&utt);

    println!(
        "STATE {} {} {} {} {}",
        gs.get_time(),
        state_hash(&gs),
        gs.get_player(0).map(|p| p.resources).unwrap_or(0),
        gs.get_player(1).map(|p| p.resources).unwrap_or(0),
        gs.winner()
    );
    let mut gameover = false;
    let mut total_actions = 0usize;
    while !gameover && gs.get_time() < cycles {
        for player in 0..2 {
            let action = if partial {
                let view = PartiallyObservableGameState::new(&gs, player);
                if player == 0 {
                    ai1.get_action(player, &view)
                } else {
                    ai2.get_action(player, &view)
                }
            } else if player == 0 {
                ai1.get_action(player, &gs)
            } else {
                ai2.get_action(player, &gs)
            };
            let mut action = match action {
                Ok(action) => action,
                Err(error) => {
                    println!("ERROR ai-action {} {} {}", gs.get_time(), player, error);
                    std::process::exit(5);
                }
            };
            if gs.get_time() % action_interval == 0 {
                println!(
                    "ACT {} {} {}",
                    gs.get_time(),
                    player,
                    action_hash(&action, &utt)
                );
            }
            if std::env::var_os("AI_DEBUG").is_some() {
                for (unit, unit_action) in &action.actions {
                    println!(
                        "DEBUG {} {} {} {} {} {} {} {}",
                        gs.get_time(),
                        player,
                        unit.id,
                        unit_action.action_type,
                        unit_action.parameter,
                        unit_action.x,
                        unit_action.y,
                        unit_action
                            .unit_type
                            .and_then(|id| utt.get_unit_type(id))
                            .map(|t| t.name.as_str())
                            .unwrap_or("-")
                    );
                }
            }
            total_actions += action.actions.len();
            if let Err(error) = gs.issue_safe(&mut action) {
                println!("ERROR issue {} {} {}", gs.get_time(), player, error);
                std::process::exit(6);
            }
        }
        gameover = gs.cycle().unwrap_or_else(|error| {
            println!("ERROR cycle {} {}", gs.get_time(), error);
            std::process::exit(7);
        });
        if gameover || gs.get_time() % state_interval == 0 || gs.get_time() >= cycles {
            println!(
                "STATE {} {} {} {} {}",
                gs.get_time(),
                state_hash(&gs),
                gs.get_player(0).map(|p| p.resources).unwrap_or(0),
                gs.get_player(1).map(|p| p.resources).unwrap_or(0),
                gs.winner()
            );
        }
    }
    println!("FINAL {} {} {}", gs.get_time(), gs.winner(), total_actions);
}
