//! Tests for the `mayariBot.mayari` port.
//!
//! The golden streams were produced by the authoritative Java jar:
//!
//! ```text
//! java -cp "rust/target/java-classes;lib/*;lib/bots/mayariBot.jar" AiDump \
//!   <map> 1 1 <seed> <cycles> <actionInterval> <stateInterval> \
//!   mayariBot.mayari <opponent>
//! ```
//!
//! Both golden maps avoid `tryMoveAway`/`moveInDirection`, the only two Java
//! methods whose direction choice comes from an unseeded `Collections.shuffle`
//! (see the module docs). They cover the worker economy, barracks construction,
//! heavy production, combat, and unit-ID allocation (including the throw-away
//! units that `fullResourceUse` creates in Java).

use std::path::Path;
use std::sync::Mutex;

use microrts::ai::bots::Mayari;
use microrts::ai::{make_ai, make_ai_with_utt, AI};
use microrts::rng;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

/// Tests that touch the process-global unit-ID/slot counters must not overlap.
static GLOBAL_STATE: Mutex<()> = Mutex::new(());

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

fn repo(path: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(path)
        .to_string_lossy()
        .to_string()
}

fn utt() -> UnitTypeTable {
    UnitTypeTable::new(1, 1)
}

fn load_state(map: &str) -> GameState {
    let utt = utt();
    let pgs = PhysicalGameState::load(&repo(map), &utt).unwrap();
    GameState::new(pgs, utt)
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

/// Mirrors `examples/ai_dump.rs` / `rust/tools/java/AiDump.java`.
fn run_dump(
    map: &str,
    seed: i64,
    cycles: i32,
    action_interval: i32,
    state_interval: i32,
    ai1_name: &str,
    ai2_name: &str,
) -> Vec<String> {
    rng::reset_next_unit_id(0);
    rng::set_all_seeds(seed);
    let utt = utt();
    let pgs = PhysicalGameState::load(&repo(map), &utt).unwrap();
    let mut gs = GameState::new(pgs, utt.clone());
    let mut ai1 = make_ai_with_utt(ai1_name, seed, &utt).unwrap();
    let mut ai2 = make_ai_with_utt(ai2_name, seed + 1000, &utt).unwrap();

    let mut out = Vec::new();
    out.push(format!(
        "STATE {} {} {} {} {}",
        gs.get_time(),
        state_hash(&gs),
        gs.get_player(0).map(|p| p.resources).unwrap_or(0),
        gs.get_player(1).map(|p| p.resources).unwrap_or(0),
        gs.winner()
    ));
    let mut gameover = false;
    let mut total_actions = 0usize;
    while !gameover && gs.get_time() < cycles {
        for player in 0..2 {
            let mut action = if player == 0 {
                ai1.get_action(player, &gs).unwrap()
            } else {
                ai2.get_action(player, &gs).unwrap()
            };
            if gs.get_time() % action_interval == 0 {
                out.push(format!(
                    "ACT {} {} {}",
                    gs.get_time(),
                    player,
                    action_hash(&action, &utt)
                ));
            }
            total_actions += action.actions.len();
            gs.issue_safe(&mut action).unwrap();
        }
        gameover = gs.cycle().unwrap();
        if gameover || gs.get_time() % state_interval == 0 || gs.get_time() >= cycles {
            out.push(format!(
                "STATE {} {} {} {} {}",
                gs.get_time(),
                state_hash(&gs),
                gs.get_player(0).map(|p| p.resources).unwrap_or(0),
                gs.get_player(1).map(|p| p.resources).unwrap_or(0),
                gs.winner()
            ));
        }
    }
    out.push(format!(
        "FINAL {} {} {}",
        gs.get_time(),
        gs.winner(),
        total_actions
    ));
    out
}

fn assert_golden(name: &str, expected: &str, actual: &[String]) {
    let expected: Vec<&str> = expected.lines().collect();
    let max = expected.len().max(actual.len());
    for i in 0..max {
        let e = expected.get(i).copied();
        let a = actual.get(i).map(|s| s.as_str());
        if e != a {
            let start = i.saturating_sub(6);
            let mut context = String::new();
            for j in start..(i + 6).min(max) {
                context.push_str(&format!(
                    "  line {j}:\n    java: {:?}\n    rust: {:?}\n",
                    expected.get(j),
                    actual.get(j)
                ));
            }
            panic!("golden mismatch for {name} at line {i}\n expected {e:?}\n actual   {a:?}\n{context}");
        }
    }
}

const GOLDEN_8X8: &str = "\
STATE 0 1983625625834097430 5 5 -1
ACT 0 0 14231438058977830689
ACT 0 1 973815028917773675
ACT 25 0 14695981039346656037
ACT 25 1 14695981039346656037
STATE 50 11634414638172747437 5 5 -1
ACT 50 0 9060920298991227405
ACT 50 1 973815028917773675
ACT 75 0 14695981039346656037
ACT 75 1 14695981039346656037
STATE 100 17066531393720987547 6 5 -1
ACT 100 0 9198785784513620941
ACT 100 1 973815028917773675
ACT 125 0 14695981039346656037
ACT 125 1 14695981039346656037
STATE 150 5958673348003743771 6 5 -1
ACT 150 0 15272945871929776720
ACT 150 1 973815028917773675
ACT 175 0 877437525936556776
ACT 175 1 14695981039346656037
STATE 200 14695350579385143785 6 5 -1
ACT 200 0 542586474230404207
ACT 200 1 973815028917773675
STATE 225 1223418809010474411 6 5 0
FINAL 225 0 101
";

const GOLDEN_16X16: &str = "\
STATE 0 16869543032352401753 5 5 -1
ACT 0 0 14728081346120357102
ACT 0 1 12614178318206190311
STATE 100 5800136085113596606 7 5 -1
ACT 100 0 8788292976722095496
ACT 100 1 12614178318206190311
STATE 200 4032747018425080974 9 5 -1
ACT 200 0 8788292976722095496
ACT 200 1 12614178318206190311
STATE 300 9047033237790741419 6 5 -1
ACT 300 0 4496388181227800220
ACT 300 1 12614178318206190311
STATE 400 17545808671655863103 10 5 -1
ACT 400 0 4496388181227800220
ACT 400 1 12614178318206190311
STATE 500 7680168949446216806 12 5 -1
ACT 500 0 4496388181227800220
ACT 500 1 12614178318206190311
STATE 600 5239559991902611407 14 5 -1
ACT 600 0 4496388181227800220
ACT 600 1 12614178318206190311
STATE 694 17897046115102595695 15 5 0
FINAL 694 0 923
";

const GOLDEN_16X16_VS_LIGHT: &str = "\
STATE 0 16869543032352401753 5 5 -1
ACT 0 0 14728081346120357102
ACT 0 1 14339747707159298902
ACT 50 0 14709696099670337690
ACT 50 1 17928520093342993466
STATE 100 652037510408029667 7 5 -1
ACT 100 0 6704189372459372430
ACT 100 1 17928520093342993466
ACT 150 0 6704189372459372430
ACT 150 1 17928520093342993466
STATE 200 11816661575739956836 9 0 -1
ACT 200 0 6704189372459372430
ACT 200 1 13190559033700622831
ACT 250 0 6704189372459372430
ACT 250 1 13190559033700622831
STATE 300 6480372475201336411 6 2 -1
ACT 300 0 14709696099670337690
ACT 300 1 17101968639941891054
ACT 350 0 14709696099670337690
ACT 350 1 17101968639941891054
STATE 400 9611603901773751319 10 2 -1
FINAL 400 -1 471
";

#[test]
fn constructs_clones_and_registers() {
    let utt = utt();
    let ai = Mayari::new(utt.clone());
    assert_eq!(ai.name(), "mayari");
    assert!(ai.get_parameters().is_empty());
    assert_eq!(ai.clone_box().name(), "mayari");

    for name in ["mayari", "mayariBot.mayari"] {
        let ai = make_ai(name, 7).unwrap();
        assert_eq!(ai.name(), "mayari");
    }
    let built = make_ai_with_utt("mayariBot.mayari", 7, &utt).unwrap();
    assert_eq!(built.name(), "mayari");
}

#[test]
fn first_actions_match_java_and_are_deterministic() {
    let _guard = GLOBAL_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let utt = utt();
    let worker_type = utt.index_of_name("Worker").unwrap();

    let mut first = None;
    for _ in 0..2 {
        rng::reset_next_unit_id(0);
        rng::set_all_seeds(12345);
        let gs = load_state("maps/8x8/basesWorkers8x8.xml");
        assert_eq!(rng::current_next_unit_id(), 10);
        let mut ai = Mayari::new(utt.clone());
        let action = ai.get_action(0, &gs).unwrap();

        let base = gs
            .get_units()
            .iter()
            .find(|u| u.player == 0 && utt.unit_types[u.type_id].name == "Base")
            .unwrap();
        let base_action = action.get_action(base).expect("base should be assigned");
        assert_eq!(base_action.action_type, 4, "produce");
        assert_eq!(base_action.parameter, 0, "up");
        assert_eq!(base_action.unit_type, Some(worker_type));

        let worker = gs
            .get_units()
            .iter()
            .find(|u| u.player == 0 && u.type_id == worker_type)
            .unwrap();
        let worker_action = action
            .get_action(worker)
            .expect("worker should be assigned");
        assert_eq!(worker_action.action_type, 1, "move");
        assert_eq!(worker_action.parameter, 3, "left");

        // `fullResourceUse` creates one throw-away Java Unit for the base's
        // reserved cell, so Java's Unit.next_ID is 11 after this action.
        assert_eq!(rng::current_next_unit_id(), 11);

        let signature: Vec<(u64, i32, i32, i32, i32, Option<usize>)> = action
            .actions
            .iter()
            .map(|(unit, ua)| {
                (
                    unit.id,
                    ua.action_type,
                    ua.parameter,
                    ua.x,
                    ua.y,
                    ua.unit_type,
                )
            })
            .collect();
        if let Some(previous) = &first {
            assert_eq!(previous, &signature, "two fresh AIs should agree");
        } else {
            first = Some(signature);
        }
    }
}

#[test]
fn all_actions_are_legal_over_a_game() {
    let _guard = GLOBAL_STATE.lock().unwrap_or_else(|e| e.into_inner());
    rng::reset_next_unit_id(0);
    rng::set_all_seeds(12345);
    let utt = utt();
    let pgs = PhysicalGameState::load(&repo("maps/8x8/basesWorkers8x8.xml"), &utt).unwrap();
    let mut gs = GameState::new(pgs, utt.clone());
    let mut mayari = Mayari::new(utt.clone());
    let mut passive = microrts::ai::PassiveAI;

    let mut gameover = false;
    while !gameover && gs.get_time() < 120 {
        for player in 0..2 {
            let mut action = if player == 0 {
                mayari.get_action(player, &gs).unwrap()
            } else {
                passive.get_action(player, &gs).unwrap()
            };

            let mut seen = std::collections::HashSet::new();
            for (unit, ua) in &action.actions {
                assert_eq!(unit.player, player);
                assert!(
                    seen.insert(unit.slot),
                    "duplicate action for unit {}",
                    unit.id
                );
                assert!(
                    gs.is_unit_action_allowed(unit, ua),
                    "illegal action {:?} for unit {} at t={}",
                    ua,
                    unit.id,
                    gs.get_time()
                );
            }

            gs.issue_safe(&mut action).unwrap();
        }
        gameover = gs.cycle().unwrap();
    }
}

#[test]
fn java_golden_8x8_passive() {
    let _guard = GLOBAL_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let actual = run_dump(
        "maps/8x8/basesWorkers8x8.xml",
        12345,
        250,
        25,
        50,
        "mayari",
        "ai.PassiveAI",
    );
    assert_golden("8x8 vs PassiveAI", GOLDEN_8X8, &actual);
}

#[test]
fn java_golden_16x16_passive() {
    let _guard = GLOBAL_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let actual = run_dump(
        "maps/16x16/basesWorkers16x16.xml",
        12345,
        700,
        100,
        100,
        "mayariBot.mayari",
        "ai.PassiveAI",
    );
    assert_golden("16x16 vs PassiveAI", GOLDEN_16X16, &actual);
}

#[test]
fn java_golden_16x16_vs_light_rush() {
    let _guard = GLOBAL_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let actual = run_dump(
        "maps/16x16/basesWorkers16x16.xml",
        1,
        400,
        50,
        100,
        "mayari",
        "ai.abstraction.LightRush",
    );
    assert_golden("16x16 vs LightRush", GOLDEN_16X16_VS_LIGHT, &actual);
}

#[test]
fn gameplay_is_deterministic_including_shuffle_paths() {
    let _guard = GLOBAL_STATE.lock().unwrap_or_else(|e| e.into_inner());
    // melee8x8Mixed6 starts with ranged units and reaches `moveInDirection`
    // immediately, exercising the deterministic shuffle fallback.
    let first = run_dump(
        "maps/8x8/melee8x8Mixed6.xml",
        987654,
        120,
        10,
        50,
        "mayari",
        "ai.PassiveAI",
    );
    let second = run_dump(
        "maps/8x8/melee8x8Mixed6.xml",
        987654,
        120,
        10,
        50,
        "mayari",
        "ai.PassiveAI",
    );
    assert_eq!(first, second);
}
