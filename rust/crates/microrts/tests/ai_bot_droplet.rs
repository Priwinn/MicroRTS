use std::cell::Cell;
use std::collections::HashSet;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use microrts::action::{
    ResourceUsage, UnitAction, DIRECTION_UP, TYPE_HARVEST, TYPE_MOVE, TYPE_NONE, TYPE_PRODUCE,
};
use microrts::ai::abstraction::{RangedRush, WorkerRushPlusPlus};
use microrts::ai::bots::droplet::abstraction::{GnsAbstractAction, GnsAbstractionLayer};
use microrts::ai::bots::droplet::{Droplet, EconomyLightRush, GuidedGreedyNaiveMCTS};
use microrts::ai::core::AIWithComputationBudget;
use microrts::ai::evaluation::SimpleSqrtEvaluationFunction;
use microrts::ai::{make_ai, PassiveAI, RandomBiasedAI, AI};
use microrts::pathfinding::{AStarPathFinder, PathFinder};
use microrts::rng::JavaRandom;
use microrts::units::{Player, Unit, UnitTypeTable};
use microrts::{Game, GameSettings, GameState, PhysicalGameState, PlayerAction};

fn map_path(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps")
        .join(name)
        .to_string_lossy()
        .to_string()
}

fn utt() -> UnitTypeTable {
    UnitTypeTable::new(1, 1)
}

fn state(name: &str) -> GameState {
    let utt = utt();
    let pgs = PhysicalGameState::load(&map_path(name), &utt).unwrap();
    GameState::new(pgs, utt)
}

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

fn feed(hash: &mut u64, value: u64) {
    for i in 0..8 {
        *hash ^= (value >> (8 * i)) & 0xff;
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn feed_str(hash: &mut u64, value: &str) {
    feed(hash, value.len() as u64);
    for byte in value.bytes() {
        *hash ^= byte as u64;
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn action_hash(action: &PlayerAction, utt: &UnitTypeTable) -> u64 {
    let mut hash = FNV_OFFSET;
    for (unit, unit_action) in &action.actions {
        feed(&mut hash, unit.id);
        feed(&mut hash, unit_action.action_type as i64 as u64);
        feed(&mut hash, unit_action.parameter as i64 as u64);
        feed(&mut hash, unit_action.x as i64 as u64);
        feed(&mut hash, unit_action.y as i64 as u64);
        feed_str(
            &mut hash,
            &unit_action
                .unit_type
                .and_then(|id| utt.get_unit_type(id))
                .map(|unit_type| unit_type.name.clone())
                .unwrap_or_default(),
        );
    }
    hash
}

fn assert_legal(gs: &GameState, player: i32, action: &PlayerAction) {
    assert!(!action.is_empty(), "expected a non-empty action");
    let mut seen = HashSet::new();
    for (unit, _) in &action.actions {
        assert_eq!(unit.player, player);
        assert!(seen.insert(unit.slot), "duplicate unit in player action");
    }
    let mut trial = gs.clone();
    let mut copy = action.clone();
    trial
        .issue_safe(&mut copy)
        .expect("search returned an illegal player action");
}

fn guides(seed: i64) -> Vec<Box<dyn AI>> {
    let utt = utt();
    vec![
        Box::new(EconomyLightRush::new(utt.clone(), seed + 1)),
        Box::new(WorkerRushPlusPlus::new(utt.clone())),
        Box::new(RangedRush::new(utt)),
    ]
}

fn guided(seed: i64, iterations: i32) -> GuidedGreedyNaiveMCTS {
    GuidedGreedyNaiveMCTS::with_short_parameters(
        -1,
        iterations,
        12,
        6,
        0.3,
        0.0,
        0.4,
        0.75,
        Box::new(RandomBiasedAI::new(seed)),
        Arc::new(SimpleSqrtEvaluationFunction::number3()),
        guides(seed),
        true,
        seed,
    )
}

#[test]
fn droplet_is_registered_by_class_and_short_name() {
    for name in ["Droplet", "GNS.Droplet"] {
        let ai = make_ai(name, 5).unwrap();
        assert_eq!(ai.name(), "Droplet");
    }

    let mut bot = Droplet::new(utt());
    assert_eq!(bot.time_budget(), 100);
    assert_eq!(bot.iterations_budget(), -1);
    bot.set_time_budget(37);
    bot.set_iterations_budget(9);
    assert_eq!(bot.time_budget(), 37);
    assert_eq!(bot.iterations_budget(), 9);
}

#[test]
fn droplet_first_action_matches_the_java_reference_stream() {
    let gs = state("8x8/basesWorkers8x8.xml");
    // These FNV hashes are the cycle-0 ACT lines printed by AiDump with
    // GNS.Droplet on maps/8x8/basesWorkers8x8.xml. The first guided expansion
    // is deterministic (WorkerRushPlusPlus), so it is a useful parity check
    // even though later iterations use unseeded Java randomness.
    let mut player0 = Droplet::with_search_budget(utt(), -1, 1, 0);
    let action0 = player0.get_action(0, &gs).unwrap();
    assert_eq!(action_hash(&action0, &utt()), 14231438058977830689);

    let mut player1 = Droplet::with_search_budget(utt(), -1, 1, 0);
    let action1 = player1.get_action(1, &gs).unwrap();
    assert_eq!(action_hash(&action1, &utt()), 3768126628744136662);
}

#[test]
fn droplet_clone_restores_java_default_budget() {
    let mut bot = Droplet::with_budget(utt(), 37, 9, 42);
    bot.set_time_budget(5);
    let clone = bot.clone_budgeted();
    assert_eq!(clone.time_budget(), 100);
    assert_eq!(clone.iterations_budget(), -1);
    assert_eq!(bot.clone_box().name(), "Droplet");
}

#[test]
fn guided_search_respects_iteration_budget_and_returns_legal_actions() {
    let gs = state("8x8/basesWorkers8x8.xml");
    let mut bot = guided(11, 4);
    let action = bot.get_action(0, &gs).unwrap();
    assert_legal(&gs, 0, &action);
    assert_eq!(bot.total_runs, 4);
    assert_eq!(bot.total_cycles_executed, 1);
    assert_eq!(bot.tree.as_ref().unwrap()[0].base.visit_count, 4);

    let nodes = bot.tree.as_ref().unwrap();
    for (index, node) in nodes.iter().enumerate() {
        if index == 0 {
            assert_eq!(node.base.parent, None);
            assert_eq!(node.base.depth, 0);
        } else {
            let parent = node.base.parent.unwrap();
            assert_eq!(nodes[parent].base.depth + 1, node.base.depth);
        }
        if let (Some(children), Some(actions)) = (&node.base.children, &node.base.actions) {
            assert_eq!(children.len(), actions.len());
            assert_eq!(node.children_map.len(), children.len());
        }
    }
    assert_eq!(bot.clone_budgeted().iterations_budget(), 4);
}

struct CountingGuide {
    called: Rc<Cell<usize>>,
    marker: usize,
    marker_out: Rc<Cell<usize>>,
}

impl AI for CountingGuide {
    fn reset(&mut self) {}
    fn get_action(&mut self, player: i32, gs: &GameState) -> microrts::Result<PlayerAction> {
        self.called.set(self.called.get() + 1);
        self.marker_out.set(self.marker);
        let mut action = PlayerAction::new();
        action.fill_with_nones(gs, player, 10);
        Ok(action)
    }
    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(CountingGuide {
            called: Rc::clone(&self.called),
            marker: self.marker,
            marker_out: Rc::clone(&self.marker_out),
        })
    }
    fn name(&self) -> &'static str {
        "CountingGuide"
    }
}

#[test]
fn guided_expansion_uses_the_script_and_resets_it_each_time() {
    let gs = state("8x8/basesWorkers8x8.xml");
    let called = Rc::new(Cell::new(0));
    let marker_out = Rc::new(Cell::new(usize::MAX));
    let scripts: Vec<Box<dyn AI>> = (0..3)
        .map(|marker| {
            Box::new(CountingGuide {
                called: Rc::clone(&called),
                marker,
                marker_out: Rc::clone(&marker_out),
            }) as Box<dyn AI>
        })
        .collect();
    let mut bot = GuidedGreedyNaiveMCTS::with_short_parameters(
        -1,
        1,
        5,
        3,
        0.3,
        0.0,
        0.4,
        1.0,
        Box::new(RandomBiasedAI::new(3)),
        Arc::new(SimpleSqrtEvaluationFunction::number3()),
        scripts,
        true,
        3,
    );
    let action = bot.get_action(0, &gs).unwrap();
    assert_legal(&gs, 0, &action);
    assert_eq!(called.get(), 1);
    let root = &bot.tree.as_ref().unwrap()[0];
    let child_action = &root.base.actions.as_ref().unwrap()[0];
    assert!(child_action
        .actions
        .iter()
        .all(|(_, unit_action)| unit_action.action_type == TYPE_NONE));
}

fn marker_scripts(marker_out: Rc<Cell<usize>>) -> Vec<Box<dyn AI>> {
    (0..3)
        .map(|marker| {
            Box::new(CountingGuide {
                called: Rc::new(Cell::new(0)),
                marker,
                marker_out: Rc::clone(&marker_out),
            }) as Box<dyn AI>
        })
        .collect()
}

#[test]
fn guide_index_follows_the_java_map_size_rules() {
    let cases = [
        ("8x8/basesWorkers8x8.xml", 1),
        ("NoWhereToRun9x8.xml", 2),
        ("16x16/basesWorkers16x16.xml", 1),
    ];
    for (map, expected) in cases {
        let gs = state(map);
        let marker = Rc::new(Cell::new(usize::MAX));
        let mut bot = GuidedGreedyNaiveMCTS::with_short_parameters(
            -1,
            1,
            5,
            3,
            0.3,
            0.0,
            0.4,
            1.0,
            Box::new(RandomBiasedAI::new(3)),
            Arc::new(SimpleSqrtEvaluationFunction::number3()),
            marker_scripts(Rc::clone(&marker)),
            true,
            3,
        );
        let action = bot.get_action(0, &gs).unwrap();
        assert_legal(&gs, 0, &action);
        assert_eq!(marker.get(), expected, "wrong guide for {map}");
    }
}

#[test]
fn economy_guide_is_selected_once_a_barracks_exists() {
    let utt = utt();
    let mut pgs = PhysicalGameState::new(16, 16);
    pgs.add_player(Player::new(0, 20)).unwrap();
    pgs.add_player(Player::new(1, 5)).unwrap();
    let type_id = |name: &str| utt.index_of_name(name).unwrap();
    let add = |pgs: &mut PhysicalGameState, player: i32, name: &str, x: i32, y: i32| {
        let id = type_id(name);
        pgs.add_unit(Unit::new(player, id, utt.unit_types[id].hp, x, y, 0))
            .unwrap();
    };
    add(&mut pgs, 0, "Base", 1, 1);
    add(&mut pgs, 0, "Barracks", 1, 3);
    add(&mut pgs, 0, "Worker", 3, 3);
    add(&mut pgs, 1, "Base", 14, 14);
    let gs = GameState::new(pgs, utt);

    let mut bot = GuidedGreedyNaiveMCTS::with_short_parameters(
        -1,
        1,
        5,
        3,
        0.3,
        0.0,
        0.4,
        1.0,
        Box::new(RandomBiasedAI::new(3)),
        Arc::new(SimpleSqrtEvaluationFunction::number3()),
        guides(5),
        true,
        3,
    );
    let action = bot.get_action(0, &gs).unwrap();
    assert_legal(&gs, 0, &action);
    assert!(action
        .actions
        .iter()
        .any(|(_, unit_action)| unit_action.action_type == TYPE_PRODUCE));
}

#[test]
fn economy_light_rush_trains_from_the_base_on_a_small_map() {
    let gs = state("8x8/basesWorkers8x8.xml");
    let mut script = EconomyLightRush::new(utt(), 7);
    let action = script.get_action(0, &gs).unwrap();
    assert_legal(&gs, 0, &action);
    assert!(
        action.actions.iter().any(|(_, unit_action)| {
            unit_action.action_type == TYPE_PRODUCE
                && unit_action
                    .unit_type
                    .and_then(|id| gs.utt().get_unit_type(id))
                    .is_some_and(|unit_type| unit_type.name == "Worker")
        }),
        "EconomyLightRush should train a Worker: {action}"
    );
}

#[test]
fn gns_building_scan_order_starts_on_the_positive_side() {
    let pgs = PhysicalGameState::new(5, 5);
    let layer = GnsAbstractionLayer::new(AStarPathFinder::default(), 0);
    // GNS scans dx = 0..l before dx = -l..0. For a 5x5 empty map centered at
    // (2,2), the first candidate at l=1 is (2,1), i.e. position 7.
    assert_eq!(layer.find_building_position(&[], 2, 2, &pgs), 7);
}

#[test]
fn gns_failed_building_position_still_creates_the_minus_one_build() {
    let utt = utt();
    let mut pgs = PhysicalGameState::new(2, 2);
    pgs.add_player(Player::new(0, 100)).unwrap();
    let worker_type = utt.index_of_name("Worker").unwrap();
    let mut workers = Vec::new();
    for y in 0..2 {
        for x in 0..2 {
            let worker = Unit::new(0, worker_type, utt.unit_types[worker_type].hp, x, y, 0);
            pgs.add_unit(worker.clone()).unwrap();
            workers.push(worker);
        }
    }
    let mut layer = GnsAbstractionLayer::new(AStarPathFinder::default(), 0);
    let mut reserved = Vec::new();
    assert!(layer.build_if_not_already_building(
        &workers[0],
        utt.index_of_name("Barracks").unwrap(),
        0,
        0,
        &mut reserved,
        &pgs,
    ));
    let action = layer.get_abstract_action(workers[0].slot).unwrap();
    assert!(matches!(
        action,
        GnsAbstractAction::Build { x: -1, y: 0, .. }
    ));
    assert_eq!(reserved, vec![usize::MAX]);
}

#[test]
fn gns_harvest_ignores_base_death_and_keeps_the_stale_pointer() {
    let utt = utt();
    let pgs = PhysicalGameState::load(&map_path("8x8/basesWorkers8x8.xml"), &utt).unwrap();
    let worker = pgs
        .units
        .iter()
        .find(|u| u.player == 0 && u.type_id == utt.index_of_name("Worker").unwrap())
        .unwrap()
        .clone();
    let base = pgs
        .units
        .iter()
        .find(|u| u.player == 0 && u.type_id == utt.index_of_name("Base").unwrap())
        .unwrap()
        .clone();
    let resource = pgs
        .units
        .iter()
        .find(|u| u.type_id == utt.index_of_name("Resource").unwrap())
        .unwrap()
        .clone();

    let mut layer = GnsAbstractionLayer::new(AStarPathFinder::default(), 0);
    layer.harvest(&worker, &resource, &base);
    let action = layer.get_abstract_action(worker.slot).unwrap().clone();
    assert!(matches!(&action, GnsAbstractAction::Harvest { .. }));

    let mut pgs_without_base = pgs.clone();
    pgs_without_base.remove_unit(base.slot);
    let gs = GameState::new(pgs_without_base, utt);
    // The target resource still exists, so GNS considers the action ongoing
    // even though the return base is gone.
    assert!(!action.completed(&gs));
}

struct BlockedPathFinder;

impl PathFinder for BlockedPathFinder {
    fn find_path_to_position_in_range(
        &mut self,
        _unit: &Unit,
        _target_position: usize,
        _range: i32,
        _game_state: &GameState,
        _resource_usage: Option<&ResourceUsage>,
    ) -> Option<UnitAction> {
        Some(UnitAction::with_parameter(TYPE_MOVE, DIRECTION_UP))
    }
}

#[test]
fn gns_harvest_m_eq_four_aborts_before_the_adjacency_check() {
    let utt = utt();
    let mut pgs = PhysicalGameState::new(3, 3);
    pgs.add_player(Player::new(0, 0)).unwrap();
    let worker_type = utt.index_of_name("Worker").unwrap();
    let resource_type = utt.index_of_name("Resource").unwrap();
    let worker = Unit::new(0, worker_type, utt.unit_types[worker_type].hp, 0, 0, 0);
    let target = Unit::new(
        -1,
        resource_type,
        utt.unit_types[resource_type].hp,
        1,
        0,
        10,
    );
    pgs.add_unit(worker.clone()).unwrap();
    pgs.add_unit(target.clone()).unwrap();
    let gs = GameState::new(pgs, utt);

    // `Random.nextInt(5) == 4` makes GNS.Harvest return null immediately,
    // even though the resource is adjacent and could be harvested.
    let mut seed = 0i64;
    loop {
        let mut rng = JavaRandom::new(seed);
        if rng.next_int(5) == 4 {
            break;
        }
        seed += 1;
    }
    let mut layer = GnsAbstractionLayer::from_boxed(Box::new(BlockedPathFinder), seed);
    layer.harvest(&worker, &target, &target);
    let action = layer.translate_actions(0, &gs);
    let worker_action = action
        .actions
        .iter()
        .find(|(unit, _)| unit.slot == worker.slot)
        .map(|(_, unit_action)| unit_action)
        .unwrap();
    assert_eq!(worker_action.action_type, TYPE_NONE);
    assert_ne!(worker_action.action_type, TYPE_HARVEST);
}

#[test]
fn seeded_guided_runs_are_reproducible() {
    let gs = state("8x8/basesWorkers8x8.xml");
    let run = || {
        let mut bot = guided(77, 8);
        let action = bot.get_action(0, &gs).unwrap();
        (
            action
                .actions
                .iter()
                .map(|(unit, unit_action)| {
                    (
                        unit.id,
                        unit_action.action_type,
                        unit_action.parameter,
                        unit_action.x,
                        unit_action.y,
                        unit_action.unit_type,
                    )
                })
                .collect::<Vec<_>>(),
            bot.total_runs,
            bot.tree.as_ref().unwrap()[0].base.visit_count,
        )
    };
    let first = run();
    let second = run();
    assert_eq!(first, second);
}

#[test]
fn droplet_smoke_game_against_passive() {
    let settings = GameSettings {
        map: map_path("8x8/basesWorkers8x8.xml"),
        max_cycles: 24,
        ..Default::default()
    };
    let mut game = Game::with_ais(
        settings,
        Box::new(Droplet::with_search_budget(utt(), 8, 2, 9)),
        Box::new(PassiveAI),
    )
    .unwrap();
    let result = game.run().unwrap();
    assert_eq!(result.time, 24);
    assert!(game
        .state()
        .unit_actions
        .iter()
        .any(|assignment| assignment.action.action_type == TYPE_PRODUCE));
}

#[test]
fn droplet_mirror_smoke_game_is_legal_and_completes() {
    let settings = GameSettings {
        map: map_path("8x8/basesWorkers8x8.xml"),
        max_cycles: 16,
        ..Default::default()
    };
    let mut game = Game::with_ais(
        settings,
        Box::new(Droplet::with_search_budget(utt(), 8, 2, 21)),
        Box::new(Droplet::with_search_budget(utt(), 8, 2, 22)),
    )
    .unwrap();
    let result = game.run().unwrap();
    assert_eq!(result.time, 16);
}
