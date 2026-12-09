//! Focused corrections and smoke games for `DropletFixed` and
//! `GuidedRojoA3NFixed` / `GuidedA3NWFixed`.
//!
//! The faithful bot tests remain in `ai_bot_droplet.rs` and
//! `ai_bot_grojoa3n.rs`.

use std::cell::Cell;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use microrts::action::{
    ResourceUsage, UnitAction, DIRECTION_UP, TYPE_HARVEST, TYPE_MOVE, TYPE_PRODUCE,
};
use microrts::ai::bots::droplet::abstraction::GnsAbstractionLayer;
use microrts::ai::bots::droplet::{
    guide_index, DropletFixed, DropletFixes, EconomyLightRush, GuidedGreedyNaiveMCTS,
};
use microrts::ai::bots::grojoa3n::scripts::ChromosomeAI;
use microrts::ai::bots::grojoa3n::{GrojoFixes, GuidedA3NW, GuidedA3NWFixed, GuidedRojoA3NFixed};
use microrts::ai::evaluation::SimpleSqrtEvaluationFunction;
use microrts::ai::{make_ai_with_utt, PassiveAI, RandomBiasedAI, AI};
use microrts::pathfinding::{AStarPathFinder, PathFinder};
use microrts::rng::JavaRandom;
use microrts::units::{Player, Unit, UnitTypeTable};
use microrts::{Game, GameSettings, GameState, PhysicalGameState, PlayerAction};

fn repo_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn map_path(name: &str) -> String {
    repo_root()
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

fn add_unit(
    pgs: &mut PhysicalGameState,
    utt: &UnitTypeTable,
    player: i32,
    name: &str,
    x: i32,
    y: i32,
) {
    let type_id = utt.index_of_name(name).unwrap();
    let unit = Unit::new(player, type_id, utt.unit_types[type_id].hp, x, y, 0);
    pgs.add_unit(unit).unwrap();
}

fn has_produce(action: &PlayerAction, utt: &UnitTypeTable, name: &str) -> bool {
    action.actions.iter().any(|(_, unit_action)| {
        unit_action.action_type == TYPE_PRODUCE
            && unit_action
                .unit_type
                .and_then(|id| utt.get_unit_type(id))
                .is_some_and(|unit_type| unit_type.name == name)
    })
}

fn count_action_type(action: &PlayerAction, action_type: i32) -> usize {
    action
        .actions
        .iter()
        .filter(|(_, unit_action)| unit_action.action_type == action_type)
        .count()
}

// ---------------------------------------------------------------------------
// Droplet / GNS
// ---------------------------------------------------------------------------

#[test]
fn fixed_gns_building_scan_uses_stock_negative_first_order() {
    let pgs = PhysicalGameState::new(5, 5);
    let faithful = GnsAbstractionLayer::new(AStarPathFinder::default(), 0);
    let fixed = GnsAbstractionLayer::with_fixes(AStarPathFinder::default(), 0, DropletFixes::ALL);
    // l=1, up row, x offsets: faithful 0, +1, -1 -> (2,1); fixed -1..=1 ->
    // (1,1).
    assert_eq!(faithful.find_building_position(&[], 2, 2, &pgs), 7);
    assert_eq!(fixed.find_building_position(&[], 2, 2, &pgs), 6);
}

#[test]
fn fixed_gns_failed_build_does_not_store_minus_one() {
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
    let mut layer =
        GnsAbstractionLayer::with_fixes(AStarPathFinder::default(), 0, DropletFixes::ALL);
    let mut reserved = Vec::new();
    assert!(!layer.build_if_not_already_building(
        &workers[0],
        utt.index_of_name("Barracks").unwrap(),
        0,
        0,
        &mut reserved,
        &pgs,
    ));
    assert!(layer.get_abstract_action(workers[0].slot).is_none());
    assert!(reserved.is_empty());
}

#[test]
fn fixed_harvest_completes_when_return_base_dies() {
    let utt = utt();
    let mut pgs = PhysicalGameState::new(3, 3);
    pgs.add_player(Player::new(0, 0)).unwrap();
    add_unit(&mut pgs, &utt, 0, "Base", 2, 2);
    let worker_type = utt.index_of_name("Worker").unwrap();
    let resource_type = utt.index_of_name("Resource").unwrap();
    let worker = Unit::new(0, worker_type, utt.unit_types[worker_type].hp, 0, 0, 1);
    let resource = Unit::new(
        -1,
        resource_type,
        utt.unit_types[resource_type].hp,
        1,
        0,
        10,
    );
    pgs.add_unit(worker.clone()).unwrap();
    pgs.add_unit(resource.clone()).unwrap();
    let base = pgs
        .units
        .iter()
        .find(|unit| unit.type_id == utt.index_of_name("Base").unwrap())
        .unwrap()
        .clone();

    let mut layer = GnsAbstractionLayer::new(AStarPathFinder::default(), 0);
    layer.harvest(&worker, &resource, &base);
    let action = layer.get_abstract_action(worker.slot).unwrap().clone();

    let mut without_base = pgs;
    without_base.remove_unit(base.slot);
    let gs = GameState::new(without_base, utt);
    assert!(!action.completed(&gs));
    assert!(action.completed_with_fixes(&gs, DropletFixes::ALL));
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
fn fixed_harvest_m_eq_four_still_checks_adjacency() {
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

    let mut seed = 0i64;
    loop {
        let mut rng = JavaRandom::new(seed);
        if rng.next_int(5) == 4 {
            break;
        }
        seed += 1;
    }
    let mut layer = GnsAbstractionLayer::from_boxed_with_fixes(
        Box::new(BlockedPathFinder),
        seed,
        DropletFixes::ALL,
    );
    layer.harvest(&worker, &target, &target);
    let action = layer.translate_actions(0, &gs);
    let worker_action = action
        .actions
        .iter()
        .find(|(unit, _)| unit.slot == worker.slot)
        .map(|(_, unit_action)| unit_action)
        .unwrap();
    assert_eq!(worker_action.action_type, TYPE_HARVEST);
}

#[test]
fn fixed_economy_small_map_limit_checks_width_and_height() {
    let utt = utt();
    let mut pgs = PhysicalGameState::new(20, 16);
    pgs.add_player(Player::new(0, 0)).unwrap();
    pgs.add_player(Player::new(1, 0)).unwrap();
    add_unit(&mut pgs, &utt, 0, "Base", 5, 5);
    add_unit(&mut pgs, &utt, -1, "Resource", 10, 8);
    for (x, y) in [(10, 7), (11, 8), (10, 9), (9, 8)] {
        add_unit(&mut pgs, &utt, 0, "Worker", x, y);
    }
    let gs = GameState::new(pgs, utt.clone());

    let mut faithful = EconomyLightRush::new(utt.clone(), 3);
    let faithful_action = faithful.get_action(0, &gs).unwrap();
    let mut fixed = EconomyLightRush::with_fixes(utt, 3, DropletFixes::ALL);
    let fixed_action = fixed.get_action(0, &gs).unwrap();

    // height <= 16 makes the faithful guide drop one of the four workers;
    // the fixed guide checks both axes and harvests with all four.
    assert_eq!(count_action_type(&faithful_action, TYPE_HARVEST), 3);
    assert_eq!(count_action_type(&fixed_action, TYPE_HARVEST), 4);
}

#[test]
fn fixed_guide_index_uses_the_acting_player() {
    let utt = utt();
    let mut pgs = PhysicalGameState::new(16, 16);
    pgs.add_player(Player::new(0, 50)).unwrap();
    pgs.add_player(Player::new(1, 50)).unwrap();
    add_unit(&mut pgs, &utt, 0, "Base", 1, 1);
    add_unit(&mut pgs, &utt, 0, "Barracks", 1, 3);
    add_unit(&mut pgs, &utt, 1, "Base", 14, 14);
    let gs = GameState::new(pgs, utt);

    // In a min node the acting player is 1. Faithful GNS scans player 0's
    // Barracks and picks EconomyLightRush (0); the fix scans player 1.
    assert_eq!(guide_index(&gs, 0, 1, DropletFixes::NONE), 0);
    assert_eq!(guide_index(&gs, 0, 1, DropletFixes::ALL), 1);
}

struct CountingGuide {
    marker: usize,
    marker_out: Rc<Cell<usize>>,
    reset_count: Rc<Cell<usize>>,
}

impl AI for CountingGuide {
    fn reset(&mut self) {
        self.reset_count.set(self.reset_count.get() + 1);
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> microrts::Result<PlayerAction> {
        self.marker_out.set(self.marker);
        let mut action = PlayerAction::new();
        action.fill_with_nones(gs, player, 10);
        Ok(action)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(CountingGuide {
            marker: self.marker,
            marker_out: Rc::clone(&self.marker_out),
            reset_count: Rc::clone(&self.reset_count),
        })
    }

    fn name(&self) -> &'static str {
        "CountingGuide"
    }
}

fn marker_search(fixes: DropletFixes, seed: i64) -> (GuidedGreedyNaiveMCTS, [Rc<Cell<usize>>; 3]) {
    let marker_out = Rc::new(Cell::new(usize::MAX));
    let resets: [Rc<Cell<usize>>; 3] = [
        Rc::new(Cell::new(0)),
        Rc::new(Cell::new(0)),
        Rc::new(Cell::new(0)),
    ];
    let scripts: Vec<Box<dyn AI>> = resets
        .iter()
        .enumerate()
        .map(|(marker, reset_count)| {
            Box::new(CountingGuide {
                marker,
                marker_out: Rc::clone(&marker_out),
                reset_count: Rc::clone(reset_count),
            }) as Box<dyn AI>
        })
        .collect();
    let mut search = GuidedGreedyNaiveMCTS::with_short_parameters(
        -1,
        2,
        5,
        3,
        0.3,
        0.0,
        0.0,
        0.0,
        Box::new(RandomBiasedAI::new(seed)),
        Arc::new(SimpleSqrtEvaluationFunction::number3()),
        scripts,
        true,
        seed,
    );
    search.fixes = fixes;
    // `resets` is moved out through the guides' shared cells.
    (search, resets)
}

#[test]
fn fixed_guide_state_is_reset_once_per_decision() {
    let gs = state("8x8/basesWorkers8x8.xml");
    let (mut faithful, faithful_resets) = marker_search(DropletFixes::NONE, 5);
    let _ = faithful.get_action(0, &gs).unwrap();
    let (mut fixed, fixed_resets) = marker_search(DropletFixes::ALL, 5);
    let _ = fixed.get_action(0, &gs).unwrap();

    // Index 1 is the 8x8 guide. Faithful resets it before each of the two
    // guided proposals; fixed resets it once when the decision starts.
    assert_eq!(faithful_resets[1].get(), 2);
    assert_eq!(fixed_resets[1].get(), 1);
}

#[test]
fn fixed_droplet_reset_drops_the_old_search() {
    let gs = state("8x8/basesWorkers8x8.xml");
    let mut bot = DropletFixed::with_search_budget(utt(), -1, 1, 7);
    let _ = bot.get_action(0, &gs).unwrap();
    assert_eq!(bot.search().unwrap().total_runs, 1);
    bot.reset();
    assert!(bot.search().is_none());
}

#[test]
fn fixed_search_clone_preserves_a_custom_global_strategy() {
    let (mut search, _) = marker_search(DropletFixes::ALL, 11);
    search.global_strategy = microrts::ai::bots::droplet::GuidedGreedyNaiveMCTSNode::UCB1;
    let cloned = search.clone_search();
    assert_eq!(
        cloned.global_strategy,
        microrts::ai::bots::droplet::GuidedGreedyNaiveMCTSNode::UCB1
    );
    assert_eq!(cloned.fixes, DropletFixes::ALL);
}

// ---------------------------------------------------------------------------
// GRojoA3N scripts
// ---------------------------------------------------------------------------

fn build_state() -> (UnitTypeTable, GameState) {
    let utt = utt();
    let mut pgs = PhysicalGameState::new(8, 8);
    pgs.add_player(Player::new(0, 100)).unwrap();
    pgs.add_player(Player::new(1, 0)).unwrap();
    add_unit(&mut pgs, &utt, 0, "Base", 1, 1);
    add_unit(&mut pgs, &utt, 0, "Worker", 4, 4);
    add_unit(&mut pgs, &utt, 1, "Base", 7, 7);
    (utt.clone(), GameState::new(pgs, utt))
}

#[test]
fn fixed_build_counts_the_produced_type_not_the_source_type() {
    let (utt, gs) = build_state();
    // The fixture already has one Worker, so train quantity 2 queues a second
    // Worker produce from the Base. Faithful then counts that produce's source
    // Base as a built Base and skips the Base build; fixed counts the produced
    // Worker and proceeds.
    let grammar = "train(Worker,2,Up) build(Base,2,Up)";
    let mut faithful = ChromosomeAI::from_grammar(&utt, grammar).unwrap();
    let faithful_action = faithful.get_action(0, &gs).unwrap();
    let mut fixed = ChromosomeAI::from_grammar_with_fixes(&utt, grammar, GrojoFixes::ALL).unwrap();
    let fixed_action = fixed.get_action(0, &gs).unwrap();
    assert!(!has_produce(&faithful_action, &utt, "Base"));
    assert!(has_produce(&fixed_action, &utt, "Base"));
}

#[test]
fn fixed_build_charges_the_target_structure_cost() {
    let utt = utt();
    let mut pgs = PhysicalGameState::new(8, 8);
    pgs.add_player(Player::new(0, 7)).unwrap();
    pgs.add_player(Player::new(1, 0)).unwrap();
    add_unit(&mut pgs, &utt, 0, "Base", 1, 1);
    add_unit(&mut pgs, &utt, 0, "Worker", 4, 4);
    add_unit(&mut pgs, &utt, 1, "Base", 7, 7);
    let gs = GameState::new(pgs, utt.clone());
    let grammar = "build(Base,2,Up)";

    let mut faithful = ChromosomeAI::from_grammar(&utt, grammar).unwrap();
    let faithful_action = faithful.get_action(0, &gs).unwrap();
    let mut fixed = ChromosomeAI::from_grammar_with_fixes(&utt, grammar, GrojoFixes::ALL).unwrap();
    let fixed_action = fixed.get_action(0, &gs).unwrap();

    // Barracks costs 5, Base costs 10. With 7 resources faithful allows the
    // Base (using the Barracks price); fixed rejects it.
    assert!(has_produce(&faithful_action, &utt, "Base"));
    assert!(!has_produce(&fixed_action, &utt, "Base"));
}

#[test]
fn fixed_health_behaviour_uses_current_hit_points() {
    let utt = utt();
    let mut pgs = PhysicalGameState::new(6, 6);
    pgs.add_player(Player::new(0, 0)).unwrap();
    pgs.add_player(Player::new(1, 0)).unwrap();
    add_unit(&mut pgs, &utt, 0, "Light", 2, 2);
    add_unit(&mut pgs, &utt, 1, "Heavy", 2, 1);
    add_unit(&mut pgs, &utt, 1, "Worker", 1, 2);
    let heavy_id = utt.index_of_name("Heavy").unwrap();
    for unit in &mut pgs.units {
        if unit.player == 1 && unit.type_id == heavy_id {
            unit.hitpoints = 1;
        }
    }
    let gs = GameState::new(pgs, utt.clone());
    let grammar = "attack(Light,lessHealthy)";

    let mut faithful = ChromosomeAI::from_grammar(&utt, grammar).unwrap();
    let faithful_action = faithful.get_action(0, &gs).unwrap();
    let mut fixed = ChromosomeAI::from_grammar_with_fixes(&utt, grammar, GrojoFixes::ALL).unwrap();
    let fixed_action = fixed.get_action(0, &gs).unwrap();

    let light_id = utt.index_of_name("Light").unwrap();
    let target_of = |action: &PlayerAction| {
        action
            .actions
            .iter()
            .find(|(unit, _)| unit.type_id == light_id)
            .map(|(_, unit_action)| (unit_action.x, unit_action.y))
            .unwrap()
    };
    // Faithful uses maximum HP and picks the Worker (max 1 vs Heavy max 4).
    assert_eq!(target_of(&faithful_action), (1, 2));
    // Fixed uses current HP and keeps the damaged Heavy (first at 1 HP).
    assert_eq!(target_of(&fixed_action), (2, 1));
}

// ---------------------------------------------------------------------------
// GRojoA3N controller
// ---------------------------------------------------------------------------

#[test]
fn fixed_a3n_reset_clone_and_parameters_are_usable() {
    let utt = utt();
    let mut fixed = GuidedA3NWFixed::with_utt_seed(&utt, 13);
    assert_eq!(fixed.fixes(), GrojoFixes::ALL);
    assert_eq!(fixed.inner().behavior, "ManagerClosestEnemy");
    fixed.inner_mut().reset();
    assert_eq!(fixed.inner().fixes(), GrojoFixes::ALL);
    assert_eq!(fixed.inner().behavior, "ManagerClosestEnemy");
    assert_eq!(fixed.inner().scripts.borrow().len(), 1);

    let cloned = fixed.clone_fixed();
    assert_eq!(cloned.inner().fixes(), GrojoFixes::ALL);
    assert_eq!(cloned.inner().name, "GA3N-Rojo");
    assert_eq!(cloned.inner().scripts.borrow().len(), 1);
}

#[test]
fn fixed_rojo_wrapper_resets_search_and_reports_real_lookahead() {
    let utt = utt();
    let gs = state("8x8/basesWorkers8x8.xml");
    let mut bot = GuidedRojoA3NFixed::with_seed(&utt, 3);
    bot.set_time_budget(-1);
    bot.set_iterations_budget(2);
    bot.set_playout_lookahead(20);
    let _ = bot.get_action(0, &gs).unwrap();
    assert!(bot.base_ai().unwrap().total_runs > 0);
    assert!(bot.base_ai().unwrap().get_tree().is_some());

    bot.reset();
    assert!(bot.base_ai().unwrap().get_tree().is_none());
    assert_eq!(bot.base_ai().unwrap().total_runs, 0);

    let params = bot.get_parameters();
    let lookahead = params
        .iter()
        .find(|parameter| parameter.name == "PlayoutLookahead")
        .unwrap();
    assert_eq!(
        lookahead.default_value,
        microrts::ai::ParameterValue::Int(20)
    );
}

#[test]
fn fixed_search_interruption_starts_a_tree_on_the_new_state() {
    let utt = utt();
    let mut pgs = PhysicalGameState::load(&map_path("8x8/basesWorkers8x8A.xml"), &utt).unwrap();
    // Leave only the two Bases, so the first actions occupy them for the full
    // produce time and the bot sees idle frames.
    let worker_type = utt.index_of_name("Worker").unwrap();
    pgs.units.retain(|unit| unit.type_id != worker_type);
    let mut gs = GameState::new(pgs, utt.clone());

    // Keep player 1's Base busy for the same produce time, so the idle-frame
    // simulation has a real future decision instead of returning immediately.
    let p1_base = gs
        .pgs()
        .units
        .iter()
        .find(|unit| unit.player == 1 && unit.type_id == utt.index_of_name("Base").unwrap())
        .unwrap()
        .clone();
    let mut p1_action = PlayerAction::new();
    for direction in 0..4 {
        let candidate = UnitAction::with_unit_type(TYPE_PRODUCE, direction, worker_type);
        if gs.is_unit_action_allowed(&p1_base, &candidate) {
            p1_action.add_unit_action(p1_base.clone(), candidate);
            break;
        }
    }
    assert!(!p1_action.is_empty());
    gs.issue_safe(&mut p1_action).unwrap();

    let make_bot = |fixes| {
        let mut bot = GuidedA3NW::with_utt_seed_and_fixes(&utt, 5, fixes);
        bot.time_budget_ms = -1;
        bot.iterations = 1;
        bot.max_simulation_time = 0;
        bot.max_tree_depth = 1;
        bot
    };
    let mut fixed = make_bot(GrojoFixes::ALL);
    let mut faithful = make_bot(GrojoFixes::NONE);
    let mut action = fixed.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    gs.issue_safe(&mut action).unwrap();
    let mut action = faithful.get_action(0, &gs).unwrap();
    gs.issue_safe(&mut action).unwrap();

    // The Worker produce completes at the Worker's produce time in this
    // fixture, not the Base's produce time.
    let next_decision = gs.get_next_change_time();
    assert!(next_decision > gs.get_time());

    gs.cycle().unwrap();
    assert!(fixed.get_action(0, &gs).unwrap().is_empty());
    assert!(faithful.get_action(0, &gs).unwrap().is_empty());
    assert_eq!(
        fixed.get_game_state_to_start_from().unwrap().get_time(),
        next_decision
    );
    assert_eq!(
        faithful.get_game_state_to_start_from().unwrap().get_time(),
        next_decision
    );

    // Skip several actual game frames. The tree root is now stale for both
    // controllers; only the fixed one starts a new tree when the game resumes.
    let resume_time = next_decision + 10;
    while gs.get_time() < resume_time {
        gs.cycle().unwrap();
    }
    let _ = fixed.get_action(0, &gs).unwrap();
    let _ = faithful.get_action(0, &gs).unwrap();
    assert_eq!(
        fixed.get_game_state_to_start_from().unwrap().get_time(),
        resume_time
    );
    assert_eq!(
        faithful.get_game_state_to_start_from().unwrap().get_time(),
        next_decision
    );
}

// ---------------------------------------------------------------------------
// Registry and smoke games
// ---------------------------------------------------------------------------

#[test]
fn fixed_variants_are_registered_by_short_and_scoped_names() {
    let utt = utt();
    for (name, expected) in [
        ("DropletFixed", "DropletFixed"),
        ("ai.fixed.droplet.DropletFixed", "DropletFixed"),
        ("GuidedRojoA3NFixed", "GuidedRojoA3NFixed"),
        ("ai.fixed.grojoa3n.GuidedRojoA3NFixed", "GuidedRojoA3NFixed"),
        ("GuidedA3NWFixed", "GuidedA3NWFixed"),
        ("ai.fixed.grojoa3n.GuidedA3NWFixed", "GuidedA3NWFixed"),
        ("RojoFixed", "RojoFixed"),
        ("ai.fixed.grojoa3n.RojoFixed", "RojoFixed"),
    ] {
        let ai = make_ai_with_utt(name, 7, &utt).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(ai.name(), expected, "registry name {name}");
        assert_eq!(ai.clone_box().name(), expected, "clone {name}");
    }
}

#[test]
fn droplet_fixed_plays_a_legal_8x8_smoke_game() {
    let settings = GameSettings {
        map: map_path("8x8/basesWorkers8x8.xml"),
        max_cycles: 24,
        ..Default::default()
    };
    let mut game = Game::with_ais(
        settings,
        Box::new(DropletFixed::with_search_budget(utt(), 8, 2, 9)),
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
fn guided_rojo_fixed_plays_a_legal_8x8_smoke_game() {
    let settings = GameSettings {
        map: map_path("8x8/basesWorkers8x8A.xml"),
        max_cycles: 40,
        ..Default::default()
    };
    let utt = utt();
    let mut bot = GuidedRojoA3NFixed::with_seed(&utt, 9);
    bot.set_time_budget(-1);
    bot.set_iterations_budget(2);
    bot.set_playout_lookahead(5);
    bot.set_max_tree_depth(2);
    let mut game = Game::with_ais(settings, Box::new(bot), Box::new(PassiveAI)).unwrap();
    let result = game.run().unwrap();
    assert_eq!(result.time, 40);
}
