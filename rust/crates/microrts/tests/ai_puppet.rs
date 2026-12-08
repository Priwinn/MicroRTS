use std::path::Path;
use std::sync::Arc;

use microrts::action::{DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_RIGHT, TYPE_MOVE, TYPE_PRODUCE};
use microrts::ai::abstraction::WorkerRush;
use microrts::ai::evaluation::SimpleSqrtEvaluationFunction;
use microrts::ai::puppet::{
    BasicConfigurableScript, ConfigurableScript, PuppetNoPlan, PuppetSearchAB, PuppetSearchMCTS,
    SingleChoiceConfigurableScript,
};
use microrts::ai::{AIWithComputationBudget, PassiveAI, RandomBiasedAI, AI};
use microrts::rng;
use microrts::units::{Player, Unit, UnitTypeTable};
use microrts::{GameState, PhysicalGameState, PlayerAction};

fn utt() -> UnitTypeTable {
    UnitTypeTable::new(1, 1)
}

fn state() -> GameState {
    let utt = utt();
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    GameState::new(pgs, utt)
}

/// A 16x16 state with a barracks, one resource next to the base (owned) and one
/// resource far from every base (free). This makes the EXPAND choice point
/// applicable with both options, unlike the 8x8 map where both resources are
/// close to a base.
fn choice_state() -> (GameState, UnitTypeTable) {
    let utt = utt();
    let mut pgs = PhysicalGameState::new(16, 16);
    pgs.add_player(Player::new(0, 20)).unwrap();
    pgs.add_player(Player::new(1, 5)).unwrap();

    let base = utt.index_of_name("Base").unwrap();
    let barracks = utt.index_of_name("Barracks").unwrap();
    let worker = utt.index_of_name("Worker").unwrap();
    let resource = utt.index_of_name("Resource").unwrap();
    let hp = |id: usize| utt.unit_types[id].hp;

    pgs.add_unit(Unit::new(0, base, hp(base), 1, 1, 0)).unwrap();
    pgs.add_unit(Unit::new(0, barracks, hp(barracks), 1, 3, 0))
        .unwrap();
    // Keep the worker next to the far resource so EXPAND starts the base in a
    // single decision (no walking frame required).
    pgs.add_unit(Unit::new(0, worker, hp(worker), 13, 14, 0))
        .unwrap();
    pgs.add_unit(Unit::new(-1, resource, hp(resource), 2, 1, 20))
        .unwrap();
    pgs.add_unit(Unit::new(-1, resource, hp(resource), 14, 14, 20))
        .unwrap();

    (GameState::new(pgs, utt.clone()), utt)
}

/// An AI that truly returns an empty action, unlike this crate's `PassiveAI`
/// (which fills NONE actions; Java's PassiveAI returns an empty action).
struct EmptyAI;

impl AI for EmptyAI {
    fn reset(&mut self) {}
    fn get_action(&mut self, _player: i32, _gs: &GameState) -> microrts::Result<PlayerAction> {
        Ok(PlayerAction::new())
    }
    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(EmptyAI)
    }
    fn name(&self) -> &'static str {
        "EmptyAI"
    }
}

fn has_produce(pa: &PlayerAction, type_id: usize) -> bool {
    pa.actions
        .iter()
        .any(|(_, action)| action.action_type == TYPE_PRODUCE && action.unit_type == Some(type_id))
}

#[test]
fn basic_script_choice_points_and_enumerator_order() {
    let utt = utt();
    let gs = state();
    let worker = utt.index_of_name("Worker").unwrap();
    let light = utt.index_of_name("Light").unwrap();
    let ranged = utt.index_of_name("Ranged").unwrap();
    let heavy = utt.index_of_name("Heavy").unwrap();

    let script = BasicConfigurableScript::new(&utt);
    let all = script.get_all_choice_points();
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].id, 0);
    assert_eq!(
        all[0].options,
        vec![light as i32, worker as i32, ranged as i32, heavy as i32]
    );
    assert_eq!(all[1].id, 1);
    assert_eq!(all[1].options, vec![0, 1]);

    // No barracks yet: Worker is offered first, while the *default* remains
    // Light (Java's initializeChoices order).
    assert_eq!(script.choices(), &[light as i32, 0]);
    let applicable = script.get_applicable_choice_points(0, &gs);
    assert_eq!(
        applicable[0].options,
        vec![worker as i32, light as i32, ranged as i32, heavy as i32]
    );
    // Both 8x8 resources are close to a base, so expansion is forced to 0.
    assert_eq!(applicable[1].options, vec![0]);

    let combinations = script.get_choice_combinations(0, &gs);
    assert_eq!(
        combinations,
        vec![
            vec![(0, worker as i32), (1, 0)],
            vec![(0, light as i32), (1, 0)],
            vec![(0, ranged as i32), (1, 0)],
            vec![(0, heavy as i32), (1, 0)],
        ]
    );

    let (gs16, utt16) = choice_state();
    let light16 = utt16.index_of_name("Light").unwrap();
    let ranged16 = utt16.index_of_name("Ranged").unwrap();
    let heavy16 = utt16.index_of_name("Heavy").unwrap();
    let script16 = BasicConfigurableScript::new(&utt16);
    let applicable = script16.get_applicable_choice_points(0, &gs16);
    assert_eq!(
        applicable[0].options,
        vec![light16 as i32, ranged16 as i32, heavy16 as i32]
    );
    assert_eq!(applicable[1].options, vec![0, 1]);

    // With two choice points of 3 and 2 options, the second point varies
    // fastest, and each combination lists its pairs in point order.
    let combinations = script16.get_choice_combinations(0, &gs16);
    assert_eq!(
        combinations,
        vec![
            vec![(0, light16 as i32), (1, 0)],
            vec![(0, light16 as i32), (1, 1)],
            vec![(0, ranged16 as i32), (1, 0)],
            vec![(0, ranged16 as i32), (1, 1)],
            vec![(0, heavy16 as i32), (1, 0)],
            vec![(0, heavy16 as i32), (1, 1)],
        ]
    );
}

#[test]
fn basic_script_actions_follow_choices() {
    let utt = utt();
    let gs = state();
    let worker = utt.index_of_name("Worker").unwrap();
    let light = utt.index_of_name("Light").unwrap();

    let mut script = BasicConfigurableScript::new(&utt);

    // Default UNITTYPE is Light: the base does not train workers, but the sole
    // worker tries to build the barracks (since Light is not a harvester).
    let pa = script.get_action(0, &gs).unwrap();
    assert!(!has_produce(&pa, worker));

    script.set_choices(&[(0, worker as i32), (1, 0)]);
    let pa = script.get_action(0, &gs).unwrap();
    assert!(has_produce(&pa, worker));

    // clone() copies choices but is independent afterwards.
    let mut clone = script.clone_script();
    assert_eq!(clone.choices(), &[worker as i32, 0]);
    clone.set_choices(&[(0, light as i32)]);
    assert_eq!(clone.choices(), &[light as i32, 0]);
    assert_eq!(script.choices(), &[worker as i32, 0]);

    let (gs16, utt16) = choice_state();
    let base16 = utt16.index_of_name("Base").unwrap();
    let light16 = utt16.index_of_name("Light").unwrap();
    let mut script16 = BasicConfigurableScript::new(&utt16);

    // Barracks + default Light -> train a Light from the barracks.
    let pa = script16.get_action(0, &gs16).unwrap();
    assert!(has_produce(&pa, light16));

    // EXPAND=1 -> a worker starts a new base near the free resource, while the
    // barracks keeps training Light.
    script16.set_choices(&[(0, light16 as i32), (1, 1)]);
    let pa = script16.get_action(0, &gs16).unwrap();
    assert!(has_produce(&pa, base16));
    assert!(has_produce(&pa, light16));
}

#[test]
fn single_choice_script_delegates_and_clones() {
    let utt = utt();
    let gs = state();
    let mut script = SingleChoiceConfigurableScript::new(vec![
        Box::new(EmptyAI),
        Box::new(WorkerRush::new(utt.clone())),
    ]);

    let all = script.get_all_choice_points();
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].options, vec![0, 1]);
    assert_eq!(
        script.get_choice_combinations(0, &gs),
        vec![vec![(0, 0)], vec![(0, 1)]]
    );

    assert_eq!(script.choices(), &[0], "default choices");
    assert!(script.get_action(0, &gs).unwrap().is_empty());
    script.set_choices(&[(0, 1)]);
    assert!(!script.get_action(0, &gs).unwrap().is_empty());

    let mut clone = script.clone_script();
    assert_eq!(clone.choices(), &[1]);
    clone.set_choices(&[(0, 0)]);
    assert!(clone.get_action(0, &gs).unwrap().is_empty());
    assert!(!script.get_action(0, &gs).unwrap().is_empty());
}

#[test]
fn puppet_no_plan_is_an_abcd_controller() {
    let utt = utt();
    let gs = state();
    let mut no_plan = PuppetNoPlan::new(&utt);
    assert_eq!(no_plan.name(), "PuppetNoPlan");
    assert_eq!(no_plan.time_budget(), 100);
    assert_eq!(no_plan.iterations_budget(), -1);

    // Keep the test fast: one 50-leaf ABCD frame instead of a 100 ms search.
    no_plan.set_time_budget(-1);
    no_plan.set_iterations_budget(50);
    let pa = no_plan.get_action(0, &gs).unwrap();
    assert!(!pa.is_empty());

    let stats = no_plan.statistics_string().unwrap();
    assert!(stats.contains("Average Number of Leaves"));

    let clone = no_plan.clone_box();
    assert_eq!(clone.name(), "PuppetNoPlan");
}

#[test]
fn puppet_search_ab_exercises_plan_and_no_plan_paths() {
    let utt = utt();
    let gs = state();

    // PLAN mode: a 16-leaf plan budget exactly covers the first ABCD depth on
    // the 8x8 map (4 UNITTYPE moves per player, EXPAND forced to 0).
    let script = BasicConfigurableScript::new(&utt);
    let mut plan_search = PuppetSearchAB::with_budgets(
        -1,
        1000,
        -1,
        16,
        5,
        Box::new(script),
        Arc::new(SimpleSqrtEvaluationFunction::number3()),
    );
    assert_eq!(plan_search.time_budget(), -1);
    assert_eq!(plan_search.get_plan_time_budget(), -1);
    assert_eq!(plan_search.get_plan_iterations_budget(), 16);
    assert_eq!(plan_search.get_step_playout_time(), 5);
    let pa = plan_search.get_action(0, &gs).unwrap();
    assert!(!pa.is_empty());
    assert!(plan_search
        .statistics_string()
        .unwrap()
        .contains("Average Number of Leaves"));
    assert_eq!(plan_search.clone_box().name(), "PuppetSearchAB");

    // No-plan mode: use the InterruptibleAI-style three-step API and ask for the
    // best action found so far.
    let script = BasicConfigurableScript::new(&utt);
    // 200 leaves complete the depth-2 tree and partially explore depth 4,
    // exercising the transposition/cache tables.
    let mut no_plan_search = PuppetSearchAB::with_budgets(
        -1,
        200,
        -1,
        -1,
        5,
        Box::new(script),
        Arc::new(SimpleSqrtEvaluationFunction::number3()),
    );
    no_plan_search.start_new_computation(1, gs.clone());
    no_plan_search
        .compute_during_one_game_frame()
        .expect("ABCD frame");
    let pa = no_plan_search.get_best_action_so_far().unwrap();
    assert!(!pa.is_empty());

    let mut clone = no_plan_search.clone_box();
    assert_eq!(clone.name(), "PuppetSearchAB");
    assert!(!clone.get_action(1, &gs).unwrap().is_empty());
}

/// Regression for the multi-worker plan/cache/identity gap at cycle 50.
///
/// Java chooses `[UNITTYPE=Worker, EXPAND=0]`, then emits base, worker, worker
/// in that order. Before the fix, Rust chose Light (a stale 31-bit cache hit)
/// and, once the plan was right, emitted worker, base, worker (Java keys the
/// abstract-action map by `Unit` identity, so a cloned state's stale key is
/// removed and the re-inserted action moves after actions added earlier).
#[test]
fn puppet_no_plan_matches_java_two_worker_cycle_50() {
    rng::reset_next_unit_id(0);
    rng::set_all_seeds(12345);
    let utt = utt();
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    let mut gs = GameState::new(pgs, utt.clone());

    let mut puppet = PuppetNoPlan::new(&utt);
    puppet.set_time_budget(-1);
    puppet.set_iterations_budget(5000);
    let mut passive = PassiveAI;
    puppet.reset();
    passive.reset();

    let worker = utt.index_of_name("Worker").unwrap();
    let mut cycle_50_action: Option<PlayerAction> = None;
    let mut gameover = false;
    while !gameover && gs.get_time() < 51 {
        for player in 0..2 {
            let mut action = if player == 0 {
                // Search simulations allocate units; isolate the real ID stream
                // exactly like the Java/Rust equivalence harness.
                let saved = rng::current_next_unit_id();
                let action = puppet.get_action(player, &gs).unwrap();
                rng::reset_next_unit_id(saved);
                action
            } else {
                passive.get_action(player, &gs).unwrap()
            };
            if gs.get_time() == 50 && player == 0 {
                assert_eq!(
                    puppet.plan_choices(),
                    vec![(0, worker as i32), (1, 0)],
                    "cycle-50 plan must choose Worker, not the stale-cache Light plan"
                );
                cycle_50_action = Some(action.clone());
            }
            gs.issue_safe(&mut action).unwrap();
        }
        gameover = gs.cycle().unwrap();
    }

    let action = cycle_50_action.expect("cycle-50 action");
    let summary: Vec<(i32, i32, i32, i32, Option<usize>)> = action
        .actions
        .iter()
        .map(|(unit, unit_action)| {
            (
                unit.x,
                unit.y,
                unit_action.action_type,
                unit_action.parameter,
                unit_action.unit_type,
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            (2, 1, TYPE_PRODUCE, DIRECTION_RIGHT, Some(worker)),
            (1, 1, TYPE_MOVE, DIRECTION_DOWN, None),
            (2, 0, TYPE_MOVE, DIRECTION_LEFT, None),
        ],
        "Java emits base 6, worker 8, worker 10 in that order"
    );

    // Assignment order at cycle 51 follows issue order and is part of Java's
    // state hash.
    let player_zero_assignments: Vec<(i32, i32)> = gs
        .unit_actions
        .iter()
        .filter_map(|assignment| gs.pgs().get_unit_by_slot(assignment.slot))
        .filter(|unit| unit.player == 0)
        .map(|unit| (unit.x, unit.y))
        .collect();
    assert_eq!(
        player_zero_assignments,
        vec![(2, 1), (1, 1), (2, 0)],
        "assignment order must match Java"
    );
}

#[test]
fn puppet_search_mcts_runs_playouts_and_issues_plans() {
    let utt = utt();
    let gs = state();

    // Constructor kept for the crate registry: per-frame playout budget.
    let mut mcts = PuppetSearchMCTS::new(3);
    assert_eq!(mcts.name(), "PuppetSearchMCTS");
    assert_eq!(mcts.iterations_budget(), 3);
    assert!(!mcts.get_action(0, &gs).unwrap().is_empty());
    assert_eq!(mcts.clone_box().name(), "PuppetSearchMCTS");

    // PLAN mode: five playouts finish the search and the plan is issued.
    let script = BasicConfigurableScript::new(&utt);
    let mut planned = PuppetSearchMCTS::with_parameters(
        -1,
        1000,
        -1,
        100,
        2,
        2,
        Box::new(RandomBiasedAI::new(1)),
        Box::new(script),
        Arc::new(SimpleSqrtEvaluationFunction::number3()),
    );
    assert_eq!(planned.get_plan_iterations_budget(), 100);
    assert_eq!(planned.get_eval_playout_time(), 2);
    let pa = planned.get_action(0, &gs).unwrap();
    assert!(!pa.is_empty());
    assert!(planned
        .statistics_string()
        .unwrap()
        .contains("Average Number of Leaves"));
}
