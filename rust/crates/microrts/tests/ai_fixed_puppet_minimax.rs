use std::path::Path;
use std::sync::Arc;

use microrts::action::UnitAction;
use microrts::ai::abstraction::WorkerRush;
use microrts::ai::evaluation::SimpleSqrtEvaluationFunction;
use microrts::ai::minimax::{
    ABCDFixed, IDABCDFixed, IDRTMinimaxRandomized, IDRTMinimaxRandomizedFixed,
};
use microrts::ai::puppet::{
    choice_combinations, choice_combinations_by_id, BasicConfigurableScript, Choice,
    ChoiceCombination, ConfigurableScript, FixedChoicePointScript, Options, PuppetNoPlanFixed,
    PuppetSearchAB, PuppetSearchABFixed, PuppetSearchMCTS, PuppetSearchMCTSFixed,
};
use microrts::ai::{
    make_ai_with_utt, AIWithComputationBudget, InterruptibleAI, PassiveAI, RandomBiasedAI, AI,
};
use microrts::units::UnitTypeTable;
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

fn eval() -> Arc<dyn microrts::ai::evaluation::EvaluationFunction> {
    Arc::new(SimpleSqrtEvaluationFunction::number3())
}

/// Script whose applicable choice points are deliberately not in ordinal
/// order. Position-based pairs (the faithful behavior) therefore index the
/// wrong choice point when `set_choices` applies them.
struct ReverseChoiceScript {
    choices: Vec<i32>,
}

impl ReverseChoiceScript {
    fn new() -> Self {
        Self {
            choices: vec![0, 0],
        }
    }
}

impl ConfigurableScript for ReverseChoiceScript {
    fn reset(&mut self) {
        self.initialize_choices();
        self.set_default_choices();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> microrts::Result<PlayerAction> {
        // The AB search's second-side expansion simulates with this script.
        // An empty PlayerAction issues nothing, so game time would never
        // advance and the simulation would loop forever. Issue a legal wait
        // for every own unit instead; the choice-point assertions are
        // unaffected because get_action ignores the selected option values.
        let mut pa = PlayerAction::new();
        for unit in gs.get_units().iter().filter(|unit| unit.player == player) {
            pa.actions.push((unit.clone(), UnitAction::none(1)));
        }
        Ok(pa)
    }

    fn set_choices(&mut self, choices: &[Choice]) {
        for (point, value) in choices {
            self.choices[*point] = *value;
        }
    }

    fn set_default_choices(&mut self) {
        let points = self.get_all_choice_points();
        for point in &points {
            if let Some(value) = point.options.first() {
                self.choices[point.id] = *value;
            }
        }
    }

    fn choices(&self) -> &[i32] {
        &self.choices
    }

    fn get_choice_combinations(&self, player: i32, gs: &GameState) -> Vec<ChoiceCombination> {
        choice_combinations(&self.get_applicable_choice_points(player, gs))
    }

    fn get_applicable_choice_points(&self, _player: i32, _gs: &GameState) -> Vec<Options> {
        vec![Options::new(1, vec![7, 8]), Options::new(0, vec![4, 5])]
    }

    fn get_all_choice_points(&self) -> Vec<Options> {
        vec![Options::new(0, vec![4, 5]), Options::new(1, vec![7, 8])]
    }

    fn initialize_choices(&mut self) {
        self.choices = vec![0, 0];
    }

    fn clone_script(&self) -> Box<dyn ConfigurableScript> {
        Box::new(Self {
            choices: self.choices.clone(),
        })
    }

    fn name(&self) -> &'static str {
        "ReverseChoiceScript"
    }

    fn choice_point_names(&self) -> Vec<&'static str> {
        vec!["FIRST", "SECOND"]
    }
}

#[test]
fn choice_combinations_use_collection_positions_or_enum_ordinals() {
    let utt = utt();
    let gs = state();
    let points = vec![Options::new(5, vec![10, 20]), Options::new(2, vec![7])];
    assert_eq!(
        choice_combinations(&points),
        vec![vec![(0, 10), (1, 7)], vec![(0, 20), (1, 7)]]
    );
    assert_eq!(
        choice_combinations_by_id(&points),
        vec![vec![(5, 10), (2, 7)], vec![(5, 20), (2, 7)]]
    );

    let faithful = ReverseChoiceScript::new();
    let combinations = faithful.get_choice_combinations(0, &gs);
    assert_eq!(
        combinations,
        vec![
            vec![(0, 7), (1, 4)],
            vec![(0, 7), (1, 5)],
            vec![(0, 8), (1, 4)],
            vec![(0, 8), (1, 5)],
        ]
    );

    let mut faithful = faithful;
    faithful.set_choices(&combinations[0]);
    assert_eq!(
        faithful.choices(),
        &[7, 4],
        "faithful position pairs select the wrong ordinal"
    );

    let mut fixed = FixedChoicePointScript::new(Box::new(ReverseChoiceScript::new()));
    let combinations = fixed.get_choice_combinations(0, &gs);
    assert_eq!(
        combinations,
        vec![
            vec![(1, 7), (0, 4)],
            vec![(1, 7), (0, 5)],
            vec![(1, 8), (0, 4)],
            vec![(1, 8), (0, 5)],
        ]
    );
    fixed.set_choices(&combinations[0]);
    assert_eq!(fixed.choices(), &[4, 7]);

    // The wrapper is also a working script for the common Basic script.
    let mut basic = FixedChoicePointScript::new(Box::new(BasicConfigurableScript::new(&utt)));
    let combinations = basic.get_choice_combinations(0, &gs);
    assert!(combinations
        .iter()
        .all(|combination| { combination.iter().all(|(point, _)| *point < 2) }));
    basic.set_choices(&combinations[0]);
}

#[test]
fn puppet_fixed_search_wraps_custom_choice_points() {
    let gs = state();
    let mut search = PuppetSearchABFixed::with_budgets(
        -1,
        40,
        -1,
        -1,
        1,
        Box::new(ReverseChoiceScript::new()),
        eval(),
    );
    search.reset();
    InterruptibleAI::start_new_computation(&mut search, 0, gs.clone()).unwrap();
    search.compute_during_one_game_frame().unwrap();
    let plan = search.plan_choices();
    assert!(!plan.is_empty());
    for (point, value) in plan {
        match point {
            0 => assert!(value == 4 || value == 5, "point 0 option {value}"),
            1 => assert!(value == 7 || value == 8, "point 1 option {value}"),
            other => panic!("unexpected choice point {other}"),
        }
    }
}

#[test]
fn puppet_fixed_statistics_do_not_divide_by_zero() {
    let utt = utt();
    let gs = state();

    let mut fixed = PuppetSearchABFixed::with_budgets(
        -1,
        20,
        -1,
        -1,
        2,
        Box::new(BasicConfigurableScript::new(&utt)),
        eval(),
    );
    fixed.reset();
    let stats = fixed.statistics_string().unwrap();
    assert!(stats.contains("Average Number of Leaves: 0"));
    InterruptibleAI::start_new_computation(&mut fixed, 0, gs.clone()).unwrap();
    fixed.compute_during_one_game_frame().unwrap();
    let stats = fixed.statistics_string().unwrap();
    assert!(!stats.contains("-, "));

    let mut faithful = PuppetSearchAB::with_budgets(
        -1,
        20,
        -1,
        -1,
        2,
        Box::new(BasicConfigurableScript::new(&utt)),
        eval(),
    );
    faithful.reset();
    InterruptibleAI::start_new_computation(&mut faithful, 0, gs.clone()).unwrap();
    faithful.compute_during_one_game_frame().unwrap();
    assert!(
        faithful
            .statistics_string()
            .unwrap()
            .contains("Average Number of Leaves: -"),
        "faithful Java statistics still print '-' after the first search"
    );
}

#[test]
fn puppet_fixed_clone_can_continue_the_search() {
    let utt = utt();
    let gs = state();

    let mut fixed = PuppetSearchABFixed::with_budgets(
        -1,
        40,
        -1,
        -1,
        2,
        Box::new(BasicConfigurableScript::new(&utt)),
        eval(),
    );
    fixed.reset();
    InterruptibleAI::start_new_computation(&mut fixed, 0, gs.clone()).unwrap();
    fixed.compute_during_one_game_frame().unwrap();
    let mut clone = fixed.clone_fixed();
    assert_eq!(clone.plan_choices(), fixed.plan_choices());
    assert_eq!(clone.statistics_string(), fixed.statistics_string());
    assert!(InterruptibleAI::get_best_action_so_far(&mut clone).is_ok());

    let mut faithful = PuppetSearchAB::with_budgets(
        -1,
        40,
        -1,
        -1,
        2,
        Box::new(BasicConfigurableScript::new(&utt)),
        eval(),
    );
    faithful.reset();
    InterruptibleAI::start_new_computation(&mut faithful, 0, gs.clone()).unwrap();
    faithful.compute_during_one_game_frame().unwrap();
    let mut faithful_clone = faithful.clone_interruptible();
    assert!(
        faithful_clone.get_best_action_so_far().is_err(),
        "faithful clone loses its search head"
    );
}

#[test]
fn puppet_mcts_fixed_clone_keeps_the_tree() {
    let utt = utt();
    let gs = state();

    let mut fixed = PuppetSearchMCTSFixed::with_parameters(
        -1,
        3,
        -1,
        -1,
        2,
        2,
        Box::new(RandomBiasedAI::new(1)),
        Box::new(BasicConfigurableScript::new(&utt)),
        eval(),
    );
    fixed.reset();
    InterruptibleAI::start_new_computation(&mut fixed, 0, gs.clone()).unwrap();
    fixed.compute_during_one_game_frame().unwrap();
    let mut clone = fixed.clone_fixed();
    assert!(InterruptibleAI::get_best_action_so_far(&mut clone).is_ok());

    let mut faithful = PuppetSearchMCTS::with_parameters(
        -1,
        3,
        -1,
        -1,
        2,
        2,
        Box::new(RandomBiasedAI::new(1)),
        Box::new(BasicConfigurableScript::new(&utt)),
        eval(),
    );
    faithful.reset();
    InterruptibleAI::start_new_computation(&mut faithful, 0, gs.clone()).unwrap();
    faithful.compute_during_one_game_frame().unwrap();
    let mut faithful_clone = faithful.clone_interruptible();
    assert!(faithful_clone.get_best_action_so_far().is_err());
}

#[test]
fn idrtminimax_randomized_fixed_actually_runs_randomized_search() {
    let gs = state();

    let mut faithful = IDRTMinimaxRandomized::with_time_budget_and_repeats(20, 1);
    assert!(!faithful.get_action(0, &gs).unwrap().is_empty());
    assert_eq!(faithful.base.randomized_search_runs(), 0);

    let mut fixed = IDRTMinimaxRandomizedFixed::with_time_budget_and_repeats(1, 1);
    let action = fixed.get_action_fixed_horizon(0, &gs, 2).unwrap();
    assert!(!action.is_empty());
    assert!(
        action.actions.iter().all(|(unit, _)| unit.player == 0),
        "the randomized root must return its own actions, not ones from the child"
    );
    assert!(fixed.base.randomized_search_runs() >= 1);
    assert_eq!(fixed.base.randomized_search_runs(), 1);
}

fn play_smoke(mut ai: Box<dyn AI>) {
    let mut gs = state();
    let mut passive = PassiveAI;
    ai.reset();
    for _ in 0..4 {
        if gs.gameover() {
            break;
        }
        for player in 0..2 {
            let mut action = if player == 0 {
                ai.get_action(0, &gs).unwrap()
            } else {
                passive.get_action(1, &gs).unwrap()
            };
            gs.issue_safe(&mut action).unwrap();
        }
        if gs.cycle().unwrap() {
            break;
        }
    }
}

#[test]
fn fixed_controllers_play_legal_8x8_smoke_games() {
    let utt = utt();

    let mut no_plan = PuppetNoPlanFixed::new(&utt);
    no_plan.set_time_budget(-1);
    no_plan.set_iterations_budget(20);
    play_smoke(Box::new(no_plan));

    let ab = PuppetSearchABFixed::with_budgets(
        -1,
        20,
        -1,
        -1,
        2,
        Box::new(BasicConfigurableScript::new(&utt)),
        eval(),
    );
    assert_eq!(ab.time_budget(), -1);
    play_smoke(Box::new(ab));

    play_smoke(Box::new(PuppetSearchMCTSFixed::with_utt(&utt, 2)));
    play_smoke(Box::new(ABCDFixed::with_limits(&utt, 1, 2)));
    play_smoke(Box::new(IDABCDFixed::with_playout(
        5,
        20,
        Box::new(WorkerRush::new(utt.clone())),
        2,
        eval(),
        false,
    )));
    play_smoke(Box::new(
        IDRTMinimaxRandomizedFixed::with_time_budget_and_repeats(1, 1),
    ));
}

#[test]
fn fixed_registry_names_are_available() {
    let utt = utt();
    let names = [
        ("PuppetNoPlanFixed", "ai.fixed.puppet.PuppetNoPlanFixed"),
        ("PuppetSearchABFixed", "ai.fixed.puppet.PuppetSearchABFixed"),
        (
            "PuppetSearchMCTSFixed",
            "ai.fixed.puppet.PuppetSearchMCTSFixed",
        ),
        ("ABCDFixed", "ai.fixed.minimax.ABCDFixed"),
        ("IDABCDFixed", "ai.fixed.minimax.IDABCDFixed"),
        (
            "IDRTMinimaxRandomizedFixed",
            "ai.fixed.minimax.IDRTMinimaxRandomizedFixed",
        ),
    ];
    for (short, scoped) in names {
        assert_eq!(make_ai_with_utt(short, 0, &utt).unwrap().name(), short);
        assert_eq!(make_ai_with_utt(scoped, 0, &utt).unwrap().name(), short);
    }
}
