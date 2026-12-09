use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use microrts::ai::mcts::believestatemcts::AIWithBelieveState;
use microrts::ai::mcts::mlps::node::complete_partial_action;
use microrts::ai::mcts::{
    BS1_NaiveMCTS, BS1_NaiveMCTSFixed, BS2_NaiveMCTS, BS2_NaiveMCTSFixed, BS3_NaiveMCTS,
    BS3_NaiveMCTSFixed, MLPSMCTSFixed, MLPSNode, MctsFixes, NaiveMCTSNode, UCTFixed,
    UCTUnitActionsFixed, UCTUnitActionsNode, UCTNode, MCTSNode, UCT,
};
use microrts::ai::evaluation::EvaluationFunction;
use microrts::ai::{make_ai_with_utt, AI};
use microrts::observation::PartiallyObservableGameState;
use microrts::units::{Unit, UnitTypeTable};
use microrts::{GameState, PhysicalGameState, PlayerAction};

const MAP: &str = "maps/8x8/basesWorkers8x8.xml";

fn map_path() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(MAP)
        .to_string_lossy()
        .into_owned()
}

fn state() -> GameState {
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(&map_path(), &utt).unwrap();
    GameState::new(pgs, utt)
}

fn approx(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} != {b}");
}

#[derive(Clone)]
struct ConstantEval {
    value: f32,
    bound: f32,
}

impl EvaluationFunction for ConstantEval {
    fn evaluate(&self, _maxplayer: i32, _minplayer: i32, _gs: &GameState) -> f32 {
        self.value
    }
    fn upper_bound(&self, _gs: &GameState) -> f32 {
        self.bound
    }
    fn name(&self) -> &'static str {
        "ConstantEval"
    }
}

fn constant_eval(value: f32) -> Arc<dyn EvaluationFunction> {
    Arc::new(ConstantEval { value, bound: 1.0 })
}

fn policy(seed: i64) -> Box<dyn AI> {
    Box::new(microrts::ai::RandomBiasedAI::new(seed))
}

fn action_is_legal(gs: &GameState, player: i32, action: &PlayerAction) {
    assert!(!action.is_empty(), "expected a non-empty action");
    let mut seen: HashSet<u64> = HashSet::new();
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

#[test]
fn uct_fixed_runs_exactly_the_iteration_budget() {
    let gs = state();
    let mut fixed = UCTFixed::with_parameters(
        -1,
        5,
        8,
        10,
        policy(3),
        constant_eval(0.25),
        3,
    );
    let action = fixed.get_action(0, &gs).unwrap();
    action_is_legal(&gs, 0, &action);
    assert_eq!(fixed.total_runs, 5);
    assert_eq!(fixed.tree.as_ref().unwrap()[0].base.visit_count, 5);

    // A zero iteration budget still performs one playout instead of looping
    // forever (the faithful UCT treats zero as unlimited).
    let mut zero = UCTFixed::with_parameters(-1, 0, 4, 10, policy(4), constant_eval(0.25), 4);
    let action = zero.get_action(0, &gs).unwrap();
    action_is_legal(&gs, 0, &action);
    assert_eq!(zero.total_runs, 1);
}

#[test]
fn uct_unit_actions_fixed_uses_standard_exploration() {
    let gs = state();
    let mut root = UCTUnitActionsNode::new_with_fixes(
        0,
        1,
        gs.clone(),
        None,
        0,
        1.0,
        MctsFixes::ALL,
    );
    let mut child = UCTUnitActionsNode::new_with_fixes(
        0,
        1,
        gs.clone(),
        Some(0),
        1,
        1.0,
        MctsFixes::ALL,
    );
    child.base.accum_evaluation = 0.2;
    child.base.visit_count = 4;
    root.base.visit_count = 8;

    let exploitation = 0.05 * ((1.0 + 0.05) / 2.0);
    let corrected = exploitation + (8.0f64.ln() / 4.0).sqrt();
    let java = exploitation + (8.0f64 / 4.0).ln().sqrt();
    approx(root.child_value_fixed(&child, 0), corrected);
    approx(root.child_value(&child, 0), java);
    assert!((corrected - java).abs() > 1e-6);
}

#[test]
fn mcts_node_zero_visit_average_is_nan_but_fixed_helper_is_zero() {
    let gs = state();
    let mut node = MCTSNode::new(gs, 0, None, 0);
    assert!(node.average_evaluation().is_nan());
    assert_eq!(node.average_evaluation_or_zero(), 0.0);
    node.accum_evaluation = 2.0;
    node.visit_count = 4;
    approx(node.average_evaluation(), 0.5);
    approx(node.average_evaluation_or_zero(), 0.5);
}

#[test]
fn uct_fixed_selection_never_propagates_nan() {
    let gs = state();
    let mut root = UCTNode::new(0, 1, gs.clone(), None, 0, 1.0).unwrap();
    let child = UCTNode::new(0, 1, gs.clone(), Some(0), 1, 1.0).unwrap();
    root.base.visit_count = 8;
    assert!(root.child_value(&child, 8, 0).is_nan());
    assert!(root.child_value_fixed(&child, 8, 0).is_infinite());
}

#[test]
fn bs1_fixed_reset_clears_tree_and_beliefs() {
    let gs = state();
    let po = PartiallyObservableGameState::new(&gs, 0);
    let mut ai = BS1_NaiveMCTSFixed::new(1);
    ai.set_initial_believe_state(0, &gs, &po);
    ai.pre_game_analysis(&gs, 0).unwrap();
    assert!(!ai.get_believe_units().is_empty());
    let initial_belief_count = ai.get_believe_units().len();
    ai.set_initial_believe_state(0, &gs, &po);
    assert_eq!(ai.get_believe_units().len(), initial_belief_count);

    ai.inner.total_runs = 7;
    ai.inner.tree = Some(vec![
        NaiveMCTSNode::new(0, 1, gs.clone(), None, 0, 1.0, 0, true).unwrap(),
    ]);
    ai.reset();
    assert!(ai.initial_game_state.is_none());
    assert!(ai.last_known_position.is_empty());
    assert!(ai.inner.tree.is_none());
    assert_eq!(ai.inner.total_runs, 0);
}

#[test]
fn bs1_fixed_tie_breaks_return_a_best_action_index() {
    let gs = state();
    let mut ai = BS1_NaiveMCTSFixed::new(1);
    let mut root = NaiveMCTSNode::new(0, 1, gs.clone(), None, 0, 1.0, 0, true).unwrap();
    root.base.children = Some(vec![1, 2, 3]);
    root.base.actions = Some(vec![
        PlayerAction::new(),
        PlayerAction::new(),
        PlayerAction::new(),
    ]);
    let mut child0 = NaiveMCTSNode::new(0, 1, gs.clone(), Some(0), 1, 1.0, 1, true).unwrap();
    child0.base.visit_count = 0;
    let mut child1 = NaiveMCTSNode::new(0, 1, gs.clone(), Some(0), 1, 1.0, 2, true).unwrap();
    child1.base.visit_count = 5;
    let mut child2 = NaiveMCTSNode::new(0, 1, gs.clone(), Some(0), 1, 1.0, 3, true).unwrap();
    child2.base.visit_count = 5;
    ai.inner.tree = Some(vec![root, child0, child1, child2]);

    for _ in 0..32 {
        let index = ai.get_most_visited_action_idx();
        assert!(
            (1..=2).contains(&index),
            "fixed BS1 returned index {index}, expected a best-tie index"
        );
    }

    // The faithful implementation never collects the tie, so it returns the
    // first strict maximum (index 1).
    let mut faithful = BS1_NaiveMCTS::new(1);
    let mut root = NaiveMCTSNode::new(0, 1, gs.clone(), None, 0, 1.0, 0, true).unwrap();
    root.base.children = Some(vec![1, 2, 3]);
    root.base.actions = Some(vec![
        PlayerAction::new(),
        PlayerAction::new(),
        PlayerAction::new(),
    ]);
    let mut child0 = NaiveMCTSNode::new(0, 1, gs.clone(), Some(0), 1, 1.0, 1, true).unwrap();
    child0.base.visit_count = 0;
    let mut child1 = NaiveMCTSNode::new(0, 1, gs.clone(), Some(0), 1, 1.0, 2, true).unwrap();
    child1.base.visit_count = 5;
    let mut child2 = NaiveMCTSNode::new(0, 1, gs.clone(), Some(0), 1, 1.0, 3, true).unwrap();
    child2.base.visit_count = 5;
    faithful.inner.tree = Some(vec![root, child0, child1, child2]);
    assert_eq!(faithful.get_most_visited_action_idx(), 1);
}

#[test]
fn bs2_fixed_reset_and_missing_baseline_are_safe() {
    let gs = state();
    let po = PartiallyObservableGameState::new(&gs, 0);
    let mut ai = BS2_NaiveMCTSFixed::new(1);
    ai.set_initial_believe_state(0, &gs, &po);
    assert!(!ai.last_known_position.is_empty());
    assert!(ai.last_observed_game.is_some());
    ai.inner.total_runs = 3;
    ai.reset();
    assert!(ai.initial_game_state.is_none());
    assert!(ai.last_known_position.is_empty());
    assert!(ai.last_observed_game.is_none());
    assert_eq!(ai.inner.total_runs, 0);

    let mut fresh = BS2_NaiveMCTSFixed::new(1);
    assert!(fresh.last_observed_game.is_none());
    fresh.update_believe_state(0, &po.state).unwrap();
    assert!(fresh.last_observed_game.is_some());
}

#[test]
fn bs3_fixed_reset_clears_inference_and_belief_state() {
    let gs = state();
    let po = PartiallyObservableGameState::new(&gs, 0);
    let mut ai = BS3_NaiveMCTSFixed::new(1);
    ai.set_initial_believe_state(0, &gs, &po);
    ai.infered_units.push(
        gs.get_units()
            .iter()
            .find(|unit| unit.player == 1)
            .unwrap()
            .clone(),
    );
    ai.type_seen = vec![true; gs.utt().unit_types.len()];
    ai.inner.total_runs = 4;
    ai.reset();
    assert!(ai.initial_game_state.is_none());
    assert!(ai.last_known_position.is_empty());
    assert!(ai.infered_units.is_empty());
    assert!(ai.last_observed_game.is_none());
    assert!(ai.type_seen.is_empty());
    assert_eq!(ai.inner.total_runs, 0);
}

#[test]
fn bs3_fixed_tie_breaks_return_a_best_action_index() {
    let gs = state();
    let mut ai = BS3_NaiveMCTSFixed::new(1);
    let mut root = NaiveMCTSNode::new(0, 1, gs.clone(), None, 0, 1.0, 0, true).unwrap();
    root.base.children = Some(vec![1, 2, 3]);
    root.base.actions = Some(vec![
        PlayerAction::new(),
        PlayerAction::new(),
        PlayerAction::new(),
    ]);
    let mut child0 = NaiveMCTSNode::new(0, 1, gs.clone(), Some(0), 1, 1.0, 1, true).unwrap();
    child0.base.visit_count = 0;
    let mut child1 = NaiveMCTSNode::new(0, 1, gs.clone(), Some(0), 1, 1.0, 2, true).unwrap();
    child1.base.visit_count = 5;
    let mut child2 = NaiveMCTSNode::new(0, 1, gs.clone(), Some(0), 1, 1.0, 3, true).unwrap();
    child2.base.visit_count = 5;
    ai.inner.tree = Some(vec![root, child0, child1, child2]);

    for _ in 0..32 {
        let index = ai.get_most_visited_action_idx();
        assert!(
            (1..=2).contains(&index),
            "fixed BS3 returned index {index}, expected a best-tie index"
        );
    }
}

#[test]
fn bs3_fixed_drops_unplaceable_inferred_units() {
    let gs = state();
    let po = PartiallyObservableGameState::new(&gs, 0);
    let enemy = gs
        .get_units()
        .iter()
        .find(|unit| unit.player == 1)
        .unwrap()
        .clone();
    let enemy_type = gs.utt().unit_types[enemy.type_id].clone();

    // Occupy every free fog cell so no relocation target exists.
    let mut fog_units = Vec::new();
    for y in 0..po.state.pgs().height() {
        for x in 0..po.state.pgs().width() {
            if !po.observable(x, y) && po.state.free(x, y) {
                fog_units.push(Unit::new(
                    1,
                    enemy.type_id,
                    enemy_type.hp,
                    x,
                    y,
                    0,
                ));
            }
        }
    }
    assert!(!fog_units.is_empty());

    // Pick a free visible cell for the inferred unit.
    let mut visible = None;
    for y in 0..po.state.pgs().height() {
        for x in 0..po.state.pgs().width() {
            if po.observable(x, y) && po.state.free(x, y) {
                visible = Some((x, y));
                break;
            }
        }
        if visible.is_some() {
            break;
        }
    }
    let (vx, vy) = visible.expect("visible free cell");
    let inferred = Unit::new(1, enemy.type_id, enemy_type.hp, vx, vy, 0);

    let mut fixed = BS3_NaiveMCTSFixed::new(1);
    fixed.last_known_position = fog_units.clone();
    fixed.infered_units = vec![inferred.clone()];
    fixed.last_observed_game = Some(po.state.clone());
    let sampled = fixed.sample_world(0, &po.state).unwrap();
    assert!(fixed.infered_units.is_empty());
    assert!(sampled.pgs().get_unit_at(vx, vy).is_none());

    // Faithful Java sets `validPosition = true` and ignores the failed
    // relocation, so it keeps the inferred unit on the visible cell.
    let mut faithful = BS3_NaiveMCTS::new(1);
    faithful.last_known_position = fog_units;
    faithful.infered_units = vec![inferred];
    faithful.last_observed_game = Some(po.state.clone());
    faithful.sample_world(0, &po.state).unwrap();
    assert_eq!(faithful.infered_units.len(), 1);
}

#[test]
fn bs1_fixed_drops_duplicate_belief_positions_instead_of_failing() {
    let gs = state();
    let po = PartiallyObservableGameState::new(&gs, 0);
    let enemy = gs
        .get_units()
        .iter()
        .find(|unit| unit.player == 1)
        .unwrap()
        .clone();
    let mut cell = None;
    for y in 0..po.state.pgs().height() {
        for x in 0..po.state.pgs().width() {
            if !po.observable(x, y) && po.state.free(x, y) {
                cell = Some((x, y));
                break;
            }
        }
        if cell.is_some() {
            break;
        }
    }
    let (x, y) = cell.unwrap();
    let mut first = enemy.clone();
    first.x = x;
    first.y = y;
    let mut second = enemy;
    second.x = x;
    second.y = y;

    let mut fixed = BS1_NaiveMCTSFixed::new(1);
    fixed.last_known_position = vec![first.clone(), second.clone()];
    let sampled = fixed.sample_world(0, &po.state);
    assert!(sampled.is_ok());
    assert_eq!(fixed.last_known_position.len(), 1);

    let mut faithful = BS1_NaiveMCTS::new(1);
    faithful.last_known_position = vec![first, second];
    assert!(faithful.sample_world(0, &po.state).is_err());
}

#[test]
fn mlps_fixed_completes_a_partial_sample() {
    let gs = state();
    let node = MLPSNode::new(0, 1, gs.clone(), None, 0, 1.0, 0).unwrap();
    let table_len = node.unit_action_table.as_ref().unwrap().len();
    let mut pa = PlayerAction::new();
    pa.set_resource_usage(node.base_resource_usage.clone());
    let mut links = Vec::new();
    let mut action_code = 0i64;
    assert!(complete_partial_action(
        &node,
        &mut pa,
        &mut links,
        &mut action_code,
        0.05
    ));
    assert_eq!(links.len(), table_len);
    assert_eq!(pa.actions.len(), table_len);
    let units: HashSet<u64> = pa.actions.iter().map(|(unit, _)| unit.slot).collect();
    assert_eq!(units.len(), table_len);
    let mut trial = gs.clone();
    let mut copy = pa.clone();
    trial.issue_safe(&mut copy).unwrap();
}

#[test]
fn mlps_fixed_highest_evaluation_ignores_nan_children() {
    let gs = state();
    let mut ai = MLPSMCTSFixed::new(1);
    let mut root = MLPSNode::new(0, 1, gs.clone(), None, 0, 1.0, 0).unwrap();
    root.base.children = Some(vec![1, 2]);
    root.base.actions = Some(vec![PlayerAction::new(), PlayerAction::new()]);
    let child0 = MLPSNode::new(0, 1, gs.clone(), Some(0), 1, 1.0, 1).unwrap();
    let mut child1 = MLPSNode::new(0, 1, gs.clone(), Some(0), 1, 1.0, 2).unwrap();
    child1.base.accum_evaluation = 2.0;
    child1.base.visit_count = 4;
    ai.inner.tree = Some(vec![root, child0, child1]);
    assert_eq!(ai.get_highest_evaluation_action_idx(), 1);
}

#[test]
fn fixed_registry_names_are_available() {
    let utt = UnitTypeTable::new(1, 1);
    let names = [
        ("UCTFixed", "ai.fixed.mcts.UCTFixed"),
        ("UCTUnitActionsFixed", "ai.fixed.mcts.UCTUnitActionsFixed"),
        ("BS1_NaiveMCTSFixed", "ai.fixed.mcts.BS1_NaiveMCTSFixed"),
        ("BS2_NaiveMCTSFixed", "ai.fixed.mcts.BS2_NaiveMCTSFixed"),
        ("BS3_NaiveMCTSFixed", "ai.fixed.mcts.BS3_NaiveMCTSFixed"),
        ("MLPSMCTSFixed", "ai.fixed.mcts.MLPSMCTSFixed"),
    ];
    for (short, scoped) in names {
        assert_eq!(make_ai_with_utt(short, 0, &utt).unwrap().name(), short);
        assert_eq!(make_ai_with_utt(scoped, 0, &utt).unwrap().name(), short);
    }
    assert!(make_ai_with_utt("ai.fixed.mcts.NotAnAI", 0, &utt).is_err());
}

#[test]
fn fixed_variants_play_legal_8x8_smoke_games() {
    use microrts::game::{Game, GameSettings};

    let full_observability: Vec<Box<dyn AI>> = vec![
        Box::new(UCTFixed::with_parameters(
            -1,
            1,
            2,
            4,
            policy(41),
            constant_eval(0.25),
            41,
        )),
        Box::new(UCTUnitActionsFixed::with_parameters(
            -1,
            1,
            2,
            4,
            policy(42),
            constant_eval(0.25),
            42,
        )),
        Box::new(MLPSMCTSFixed::with_parameters(
            -1,
            1,
            2,
            4,
            0.05,
            policy(43),
            constant_eval(0.25),
            43,
        )),
    ];
    for ai in full_observability {
        let settings = GameSettings {
            map: map_path(),
            max_cycles: 12,
            ..GameSettings::default()
        };
        let mut game =
            Game::with_ais(settings, ai, Box::new(microrts::ai::PassiveAI)).unwrap();
        let result = game.run().unwrap();
        assert!(result.gameover || result.time <= 12);
        assert!((-1..=1).contains(&result.winner));
    }

    let belief_ais: Vec<Box<dyn AI>> = vec![
        Box::new(BS1_NaiveMCTSFixed::with_parameters_no_discount(
            -1,
            1,
            2,
            4,
            0.3,
            0.0,
            0.4,
            policy(44),
            constant_eval(0.25),
            true,
            44,
        )),
        Box::new(BS2_NaiveMCTSFixed::with_parameters_no_discount(
            -1,
            1,
            2,
            4,
            0.3,
            0.0,
            0.4,
            policy(45),
            constant_eval(0.25),
            true,
            45,
        )),
        Box::new(BS3_NaiveMCTSFixed::with_parameters_no_discount(
            -1,
            1,
            2,
            4,
            0.3,
            0.0,
            0.4,
            policy(46),
            constant_eval(0.25),
            true,
            46,
        )),
    ];
    for ai in belief_ais {
        let settings = GameSettings {
            map: map_path(),
            max_cycles: 8,
            partially_observable: true,
            ..GameSettings::default()
        };
        let mut game =
            Game::with_ais(settings, ai, Box::new(microrts::ai::PassiveAI)).unwrap();
        let result = game.run().unwrap();
        assert!(result.gameover || result.time <= 8);
        assert!((-1..=1).contains(&result.winner));
    }
}

#[test]
fn faithful_uct_still_allows_budget_plus_one() {
    let gs = state();
    let mut ai = UCT::with_parameters(-1, 5, 8, 10, policy(3), constant_eval(0.25), 3);
    let action = ai.get_action(0, &gs).unwrap();
    action_is_legal(&gs, 0, &action);
    assert_eq!(ai.total_runs, 6);
    assert_eq!(ai.iterations, 5);
}
