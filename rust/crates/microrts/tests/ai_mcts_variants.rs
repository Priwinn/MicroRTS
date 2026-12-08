use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use microrts::ai::core::AIWithComputationBudget;
use microrts::ai::evaluation::EvaluationFunction;
use microrts::ai::mcts::believestatemcts::AIWithBelieveState;
use microrts::ai::mcts::naivemcts::node::{propagate_evaluation, select_leaf, LeafSelection};
use microrts::ai::mcts::naivemcts::NaiveMCTSNode;
use microrts::ai::mcts::uct::unit_actions::get_most_visited;
use microrts::ai::mcts::{
    BS1_NaiveMCTS, BS2_NaiveMCTS, BS3_NaiveMCTS, DownsamplingUCT, InformedNaiveMCTS, NaiveMCTS,
    TwoPhaseNaiveMCTS, TwoPhaseNaiveMCTSPerNode, UCTFirstPlayUrgency, UCTNode,
    UCTNodeFirstPlayUrgency, UCTUnitActions, UCTUnitActionsNode, MLPSMCTS, UCT,
};
use microrts::ai::stochastic::{UnitActionProbabilityDistribution, UnitActionUniformDistribution};
use microrts::ai::{make_ai_with_utt, AI};
use microrts::observation::PartiallyObservableGameState;
use microrts::rng::JavaRandom;
use microrts::units::{Unit, UnitTypeTable};
use microrts::{GameState, PhysicalGameState, PlayerAction, UnitAction};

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
fn uct_iteration_budget_allows_budget_plus_one_playouts() {
    let gs = state();
    let mut ai = UCT::with_parameters(-1, 5, 8, 10, policy(3), constant_eval(0.25), 3);
    let action = ai.get_action(0, &gs).unwrap();
    action_is_legal(&gs, 0, &action);
    assert_eq!(ai.total_runs, 6);
    let nodes = ai.tree.as_ref().unwrap();
    assert_eq!(nodes[0].base.visit_count, 6);
    let children = nodes[0].base.children.as_ref().unwrap();
    let actions = nodes[0].base.actions.as_ref().unwrap();
    assert_eq!(children.len(), actions.len());
}

#[test]
fn naive_mcts_iteration_budget_and_tree_invariants() {
    let gs = state();
    let mut ai = NaiveMCTS::with_parameters(
        -1,
        4,
        5,
        4,
        0.3,
        1.0,
        0.0,
        1.0,
        0.4,
        1.0,
        policy(11),
        constant_eval(0.5),
        true,
        11,
    );
    let action = ai.get_action(0, &gs).unwrap();
    action_is_legal(&gs, 0, &action);
    assert_eq!(ai.total_runs, 4);
    let nodes = ai.tree.as_ref().unwrap();
    assert_eq!(nodes[0].base.visit_count, 4);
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
}

#[test]
fn naive_backpropagation_updates_every_ancestor_and_unit_table() {
    let gs = state();
    let mut nodes = vec![NaiveMCTSNode::new(0, 1, gs.clone(), None, 0, 1.0, 0, true).unwrap()];
    let mut rng = JavaRandom::new(17);
    let selection = LeafSelection::Fixed {
        epsilon_l: 0.5,
        epsilon_g: 0.0,
        epsilon_0: 1.0,
        global_strategy: 0,
    };
    let leaf = select_leaf(&mut nodes, 0, 0, 1, selection, 10, 1, &mut rng, None).unwrap();
    assert_eq!(nodes[leaf].base.parent, Some(0));
    assert_eq!(nodes[leaf].base.depth, 1);

    propagate_evaluation(&mut nodes, leaf, 0.75);
    assert_eq!(nodes[0].base.visit_count, 1);
    approx(nodes[0].base.accum_evaluation, 0.75);
    assert_eq!(nodes[leaf].base.visit_count, 1);
    approx(nodes[leaf].base.accum_evaluation, 0.75);

    let root_action = nodes[0].base.actions.as_ref().unwrap()[0].clone();
    let table = nodes[0].unit_action_table.as_ref().unwrap();
    let mut table_visits = 0;
    for (unit, action) in &root_action.actions {
        let entry = table.iter().find(|entry| entry.u == *unit).unwrap();
        let index = entry
            .actions
            .iter()
            .position(|candidate| candidate.java_eq(action))
            .unwrap();
        assert_eq!(entry.visit_count[index], 1);
        approx(entry.accum_evaluation[index], 0.75);
        table_visits += 1;
    }
    assert_eq!(table_visits, root_action.actions.len());

    // The leaf's own unit table is not updated (Java passes child == null).
    if let Some(table) = nodes[leaf].unit_action_table.as_ref() {
        assert!(table
            .iter()
            .all(|entry| entry.visit_count.iter().all(|v| *v == 0)));
    }

    // A second propagation reaches the root through the same path.
    let leaf2 = select_leaf(&mut nodes, 0, 0, 1, selection, 10, 2, &mut rng, None).unwrap();
    propagate_evaluation(&mut nodes, leaf2, 0.25);
    assert_eq!(nodes[0].base.visit_count, 2);
    approx(nodes[0].base.accum_evaluation, 1.0);
}

#[test]
fn uct_scoring_quirks_match_java() {
    let gs = state();
    let root = UCTNode::new(0, 1, gs.clone(), None, 0, 1.0).unwrap();
    let mut child = UCTNode::new(0, 1, gs.clone(), Some(0), 1, 1.0).unwrap();
    child.base.accum_evaluation = 0.2;
    child.base.visit_count = 4;
    let exploration = ((8.0f64).ln() / 4.0).sqrt();
    approx(
        root.child_value(&child, 8, 0),
        0.05 * ((1.0 + 0.05) / 2.0) + exploration,
    );
    approx(
        root.child_value(&child, 8, 1),
        0.05 * ((1.0 - 0.05) / 2.0) + exploration,
    );

    let mut fpu_root = UCTNodeFirstPlayUrgency::new(0, 1, gs.clone(), None, 0, 1.0, 0.0).unwrap();
    let mut fpu_child =
        UCTNodeFirstPlayUrgency::new(0, 1, gs.clone(), Some(0), 1, 1.0, 0.0).unwrap();
    fpu_child.base.accum_evaluation = 0.2;
    fpu_child.base.visit_count = 4;
    fpu_root.base.visit_count = 8;
    approx(
        fpu_root.child_value(&fpu_child, 0),
        (1.0 + 0.05) / 2.0 + 0.05 * exploration,
    );

    let mut unit_root = UCTUnitActionsNode::new(0, 1, gs.clone(), None, 0, 1.0);
    let mut unit_child = UCTUnitActionsNode::new(0, 1, gs.clone(), Some(0), 1, 1.0);
    unit_child.base.accum_evaluation = 0.2;
    unit_child.base.visit_count = 4;
    unit_root.base.visit_count = 8;
    let ratio_exploration = ((8.0f64) / 4.0).ln().sqrt();
    approx(
        unit_root.child_value(&unit_child, 0),
        0.05 * ((1.0 + 0.05) / 2.0) + ratio_exploration,
    );
}

#[test]
fn downsampling_caps_the_root_action_list() {
    let gs = state();
    let mut ai =
        DownsamplingUCT::with_parameters(-1, 1, 3, 2, 10, policy(5), constant_eval(0.25), 5);
    let action = ai.get_action(0, &gs).unwrap();
    action_is_legal(&gs, 0, &action);
    assert_eq!(ai.total_runs, 1);
    let nodes = ai.tree.as_ref().unwrap();
    let root = &nodes[0];
    assert_eq!(root.base.actions.as_ref().unwrap().len(), 2);
    assert!(root.base.children.as_ref().unwrap().len() <= 2);
    assert_eq!(ai.max_actions, 2);
}

#[test]
fn uct_unit_actions_merges_same_cycle_layers() {
    let gs = state();
    let root = UCTUnitActionsNode::new(0, 1, gs.clone(), None, 0, 1.0);
    assert_eq!(root.base.node_type, 0);
    let action0 = root.base.actions.as_ref().unwrap()[0].clone();
    let mut action0_issued = action0.clone();
    let gs2 = root.base.gs.clone_issue(&mut action0_issued);
    let child = UCTUnitActionsNode::new(0, 1, gs2, Some(0), 1, 1.0);
    assert_eq!(child.base.node_type, 0, "expected a same-time max layer");
    let action1 = child.base.actions.as_ref().unwrap()[0].clone();
    let mut action1_issued = action1.clone();
    let gs3 = child.base.gs.clone_issue(&mut action1_issued);
    let grandchild = UCTUnitActionsNode::new(0, 1, gs3, Some(1), 2, 1.0);

    let mut nodes = vec![root, child, grandchild];
    nodes[0].base.actions = Some(vec![action0]);
    nodes[0].base.children = Some(vec![1]);
    nodes[0].base.visit_count = 10;
    nodes[1].base.actions = Some(vec![action1]);
    nodes[1].base.children = Some(vec![2]);
    nodes[1].base.visit_count = 6;
    nodes[2].base.visit_count = 2;

    let merged = get_most_visited(&nodes, 0, gs.get_time()).unwrap();
    assert_eq!(merged.actions.len(), 2);
    let units: HashSet<u64> = merged.actions.iter().map(|(unit, _)| unit.slot).collect();
    assert_eq!(units.len(), 2);
}

#[test]
fn first_play_urgency_expands_below_the_threshold() {
    let gs = state();
    let mut ai =
        UCTFirstPlayUrgency::with_parameters(-1, 1, 4, 10, 10.0, policy(7), constant_eval(0.0), 7);
    let action = ai.get_action(0, &gs).unwrap();
    action_is_legal(&gs, 0, &action);
    let nodes = ai.tree.as_ref().unwrap();
    assert_eq!(nodes[0].base.children.as_ref().unwrap().len(), 1);
    assert_eq!(nodes[0].children_map.len(), 1);
    assert_eq!(ai.total_runs, 1);
}

#[test]
fn mlps_budget_tree_and_ucb_helpers() {
    let gs = state();
    let mut ai = MLPSMCTS::with_parameters(-1, 3, 4, 4, 0.05, policy(13), constant_eval(0.5), 13);
    let action = ai.get_action(0, &gs).unwrap();
    action_is_legal(&gs, 0, &action);
    assert_eq!(ai.total_runs, 3);
    let nodes = ai.tree.as_ref().unwrap();
    assert_eq!(nodes[0].base.visit_count, 3);
    let root = &nodes[0];
    assert_eq!(
        root.base.actions.as_ref().unwrap().len(),
        root.base.children.as_ref().unwrap().len()
    );
    assert_eq!(
        root.children_map.len(),
        root.base.children.as_ref().unwrap().len()
    );
    assert_eq!(root.exploration_value(2, 10, 0), f64::MAX);
    let entry = &root.unit_action_table.as_ref().unwrap()[0];
    let mut entry = entry.clone();
    entry.visit_count[0] = 0;
    assert_eq!(root.action_exploitation_value(&entry, 0), 0.0);
    let unit_root = UCTUnitActionsNode::new(0, 1, gs.clone(), None, 0, 1.0);
    assert!(unit_root.base.actions.is_some());
}

#[test]
fn informed_priors_drive_the_first_joint_action() {
    struct FirstActionBias;
    impl UnitActionProbabilityDistribution for FirstActionBias {
        fn predict_distribution(
            &self,
            _unit: &Unit,
            _gs: &GameState,
            actions: &[UnitAction],
        ) -> microrts::Result<Vec<f64>> {
            let mut distribution = vec![0.0; actions.len()];
            distribution[0] = 1.0;
            Ok(distribution)
        }
        fn clone_box(&self) -> Box<dyn UnitActionProbabilityDistribution> {
            Box::new(FirstActionBias)
        }
        fn name(&self) -> &'static str {
            "FirstActionBias"
        }
    }

    let mut gs = state();
    // Keep one worker per player so the game is non-terminal but player 0 only
    // has a single unit whose prior-selected action cannot conflict.
    let keep: HashSet<u64> = gs
        .get_units()
        .iter()
        .filter(|unit| gs.utt().unit_types[unit.type_id].name == "Worker")
        .map(|unit| unit.slot)
        .collect();
    gs.pgs_mut().units.retain(|unit| keep.contains(&unit.slot));
    let mut ai = InformedNaiveMCTS::with_parameters(
        -1,
        2,
        4,
        5,
        1.0,
        1.0,
        0.0,
        1.0,
        0.0,
        1.0,
        policy(21),
        Box::new(FirstActionBias),
        constant_eval(0.5),
        21,
    );
    let action = ai.get_action(0, &gs).unwrap();
    action_is_legal(&gs, 0, &action);
    let nodes = ai.get_tree().unwrap();
    let table = nodes[0].unit_action_table.as_ref().unwrap();
    for entry in table {
        assert_eq!(entry.prior_distribution.as_ref().unwrap()[0], 1.0);
        assert!(entry.prior_distribution.as_ref().unwrap()[1..]
            .iter()
            .all(|value| *value == 0.0));
    }
    let root_action = &nodes[0].base.actions.as_ref().unwrap()[0];
    for (unit, chosen) in &root_action.actions {
        let entry = table.iter().find(|entry| entry.u == *unit).unwrap();
        assert!(entry.actions[0].java_eq(chosen));
    }
}

#[test]
fn two_phase_phase_counters_and_per_node_budget() {
    let gs = state();
    let mut ai = TwoPhaseNaiveMCTS::with_parameters(
        -1,
        4,
        4,
        4,
        0.3,
        0.0,
        1.0,
        0.3,
        0.0,
        0.0,
        0.5,
        policy(2),
        constant_eval(0.5),
        true,
        2,
    );
    ai.start_new_computation(0, gs.clone()).unwrap();
    assert_eq!(ai.n_phase1_iterations_left, 2);
    ai.iteration().unwrap();
    assert_eq!(ai.n_phase1_iterations_left, 1);
    ai.iteration().unwrap();
    assert_eq!(ai.n_phase1_iterations_left, 0);

    let mut per_node = TwoPhaseNaiveMCTSPerNode::with_parameters(
        -1,
        3,
        4,
        4,
        0.3,
        0.0,
        1.0,
        0.3,
        0.0,
        0.0,
        2,
        policy(4),
        constant_eval(0.5),
        true,
        4,
    );
    let action = per_node.get_action(0, &gs).unwrap();
    action_is_legal(&gs, 0, &action);
    assert_eq!(per_node.phase1_budget, 2);
    assert_eq!(per_node.inner.total_runs, 3);
}

#[test]
fn bs1_only_believes_hidden_buildings_and_keeps_reset_bug() {
    let gs = state();
    let po = PartiallyObservableGameState::new(&gs, 0);
    let enemy_base = gs
        .get_units()
        .iter()
        .find(|unit| unit.player == 1 && gs.utt().unit_types[unit.type_id].name == "Base")
        .unwrap()
        .clone();
    assert!(!po.observable(enemy_base.x, enemy_base.y));

    let mut ai = BS1_NaiveMCTS::new(1);
    ai.set_initial_believe_state(0, &gs, &po);
    let believed = ai.get_believe_units();
    assert_eq!(believed.len(), 1);
    assert_eq!(believed[0].type_id, enemy_base.type_id);
    assert_eq!(believed[0].x, enemy_base.x);
    assert_eq!(believed[0].y, enemy_base.y);

    let sampled = ai.sample_world(0, &po.state).unwrap();
    assert!(sampled
        .pgs()
        .get_unit_at(enemy_base.x, enemy_base.y)
        .is_some());

    // Reset only clears the pre-game state (Java bug).
    ai.initial_game_state = Some(gs.clone());
    ai.reset();
    assert!(ai.initial_game_state.is_none());
    assert_eq!(ai.get_believe_units().len(), 1);
}

#[test]
fn bs1_drops_a_believed_building_when_the_cell_is_visible_and_empty() {
    let gs = state();
    let enemy_base = gs
        .get_units()
        .iter()
        .find(|unit| unit.player == 1 && gs.utt().unit_types[unit.type_id].name == "Base")
        .unwrap()
        .clone();
    let po = PartiallyObservableGameState::new(&gs, 0);
    let mut ai = BS1_NaiveMCTS::new(1);
    ai.set_initial_believe_state(0, &gs, &po);
    assert_eq!(ai.get_believe_units().len(), 1);

    // Reveal the cell with a worker and remove the building from the world.
    let mut revealed = gs.clone();
    let worker_slot = revealed
        .get_units()
        .iter()
        .find(|unit| unit.player == 0 && gs.utt().unit_types[unit.type_id].name == "Worker")
        .unwrap()
        .slot;
    {
        let pgs = revealed.pgs_mut();
        let worker = pgs
            .units
            .iter_mut()
            .find(|unit| unit.slot == worker_slot)
            .unwrap();
        worker.x = enemy_base.x;
        worker.y = enemy_base.y - 1;
    }
    let base_slot = revealed
        .get_units()
        .iter()
        .find(|unit| unit.id == enemy_base.id)
        .unwrap()
        .slot;
    revealed.pgs_mut().remove_unit(base_slot);
    let revealed_po = PartiallyObservableGameState::new(&revealed, 0);
    assert!(revealed_po.observable(enemy_base.x, enemy_base.y));
    let sampled = ai.sample_world(0, &revealed_po.state).unwrap();
    assert!(ai.get_believe_units().is_empty());
    assert!(sampled
        .pgs()
        .get_unit_at(enemy_base.x, enemy_base.y)
        .is_none());
}

#[test]
fn bs2_tracks_all_hidden_enemy_units_and_samples_them() {
    let gs = state();
    let po = PartiallyObservableGameState::new(&gs, 0);
    let hidden: Vec<Unit> = gs
        .get_units()
        .iter()
        .filter(|unit| unit.player == 1 && !po.observable(unit.x, unit.y))
        .cloned()
        .collect();
    assert_eq!(hidden.len(), 2);

    let mut ai = BS2_NaiveMCTS::new(1);
    ai.set_initial_believe_state(0, &gs, &po);
    assert_eq!(ai.get_believe_units().len(), hidden.len());
    let sampled = ai.sample_world(0, &po.state).unwrap();
    for unit in &hidden {
        assert!(
            sampled.pgs().get_unit_at(unit.x, unit.y).is_some(),
            "hidden unit was not sampled"
        );
    }
}

#[test]
fn bs3_relocates_believed_units_and_infers_unseen_producers() {
    let gs = state();
    let po = PartiallyObservableGameState::new(&gs, 0);
    let mut ai = BS3_NaiveMCTS::new(1);
    ai.set_initial_believe_state(0, &gs, &po);
    assert_eq!(ai.get_believe_units().len(), 2);

    // A believed unit on a now-visible cell must move into the fog.
    let mut believed = ai.get_believe_units()[0].clone();
    let start_x = believed.x;
    let start_y = believed.y;
    let moved =
        ai.get_closest_not_observable_location_near(&po.state, &mut believed, start_x, start_y);
    assert!(moved);
    assert!(!po.observable(believed.x, believed.y));

    // Seeing a military unit whose producer type was never seen infers one.
    let mut with_light = gs.clone();
    let utt = with_light.utt().clone();
    let light_id = utt.get_unit_type_id("Light").unwrap();
    let barracks_id = utt.get_unit_type_id("Barracks").unwrap();
    assert!(utt.unit_types[light_id].produced_by.contains(&barracks_id));
    let light = Unit::new(1, light_id, utt.unit_types[light_id].hp, 2, 2, 0);
    with_light.pgs_mut().add_unit(light.clone()).unwrap();

    let mut ai = BS3_NaiveMCTS::new(1);
    let initial_po = PartiallyObservableGameState::new(&with_light, 0);
    assert!(initial_po.observable(2, 2));
    ai.last_observed_game = Some(initial_po.state.clone());
    ai.type_seen = vec![false; utt.unit_types.len()];
    ai.update_believe_state(0, &initial_po.state).unwrap();
    assert!(!ai.infered_units.is_empty());
    let inferred = &ai.infered_units[0];
    assert_eq!(inferred.type_id, barracks_id);
    assert!(!initial_po.observable(inferred.x, inferred.y));
}

#[test]
fn all_variants_return_legal_actions_and_are_seed_reproducible() {
    let gs = state();
    let po = PartiallyObservableGameState::new(&gs, 0);

    let mut ais: Vec<Box<dyn AI>> = vec![
        Box::new(UCT::with_parameters(
            -1,
            2,
            4,
            10,
            policy(1),
            constant_eval(0.25),
            1,
        )),
        Box::new(DownsamplingUCT::with_parameters(
            -1,
            2,
            4,
            3,
            10,
            policy(2),
            constant_eval(0.25),
            2,
        )),
        Box::new(UCTUnitActions::with_parameters(
            -1,
            2,
            4,
            10,
            policy(3),
            constant_eval(0.25),
            3,
        )),
        Box::new(UCTFirstPlayUrgency::with_parameters(
            -1,
            2,
            4,
            10,
            0.0,
            policy(4),
            constant_eval(0.25),
            4,
        )),
        Box::new(NaiveMCTS::with_parameters(
            -1,
            2,
            4,
            5,
            0.3,
            1.0,
            0.0,
            1.0,
            0.4,
            1.0,
            policy(5),
            constant_eval(0.25),
            true,
            5,
        )),
        Box::new(TwoPhaseNaiveMCTS::with_parameters(
            -1,
            2,
            4,
            5,
            0.3,
            0.0,
            1.0,
            0.3,
            0.0,
            0.0,
            0.5,
            policy(6),
            constant_eval(0.25),
            true,
            6,
        )),
        Box::new(TwoPhaseNaiveMCTSPerNode::with_parameters(
            -1,
            2,
            4,
            5,
            0.3,
            0.0,
            1.0,
            0.3,
            0.0,
            0.0,
            2,
            policy(7),
            constant_eval(0.25),
            true,
            7,
        )),
        Box::new(InformedNaiveMCTS::with_parameters(
            -1,
            2,
            4,
            5,
            0.3,
            1.0,
            0.0,
            1.0,
            0.4,
            1.0,
            policy(8),
            Box::new(UnitActionUniformDistribution),
            constant_eval(0.25),
            8,
        )),
        Box::new(MLPSMCTS::with_parameters(
            -1,
            2,
            4,
            5,
            0.05,
            policy(9),
            constant_eval(0.25),
            9,
        )),
    ];

    for ai in &mut ais {
        let action = ai.get_action(0, &gs).unwrap();
        action_is_legal(&gs, 0, &action);

        let mut clone = ai.clone_box();
        assert_eq!(clone.name(), ai.name());
        let cloned_action = clone.get_action(0, &gs).unwrap();
        action_is_legal(&gs, 0, &cloned_action);
    }

    let mut bs1 = BS1_NaiveMCTS::new(1);
    let mut bs2 = BS2_NaiveMCTS::new(1);
    let mut bs3 = BS3_NaiveMCTS::new(1);
    let belief_ais: [&mut dyn AI; 3] = [&mut bs1, &mut bs2, &mut bs3];
    for ai in belief_ais {
        ai.pre_game_analysis(&gs, 0).unwrap();
        let action = ai.get_action(0, &po).unwrap();
        action_is_legal(&po.state, 0, &action);

        let mut clone = ai.clone_box();
        assert_eq!(clone.name(), ai.name());
        clone.pre_game_analysis(&gs, 0).unwrap();
        let cloned_action = clone.get_action(0, &po).unwrap();
        action_is_legal(&po.state, 0, &cloned_action);
    }
    let make_naive = || {
        NaiveMCTS::with_parameters(
            -1,
            6,
            4,
            5,
            0.3,
            1.0,
            0.0,
            1.0,
            0.4,
            1.0,
            policy(99),
            constant_eval(0.5),
            true,
            99,
        )
    };
    let mut first = make_naive();
    let mut second = make_naive();
    let first_action = first.get_action(0, &gs.clone()).unwrap();
    let second_action = second.get_action(0, &gs.clone()).unwrap();
    assert_eq!(
        first_action.to_json(gs.utt()),
        second_action.to_json(gs.utt())
    );
}

#[test]
fn smoke_headless_matches_with_mcts_controllers() {
    use microrts::game::{Game, GameSettings};

    let naive = NaiveMCTS::with_parameters(
        -1,
        2,
        3,
        4,
        0.3,
        1.0,
        0.0,
        1.0,
        0.4,
        1.0,
        policy(31),
        constant_eval(0.25),
        true,
        31,
    );
    let settings = GameSettings {
        map: map_path(),
        max_cycles: 40,
        ..GameSettings::default()
    };
    let mut game =
        Game::with_ais(settings, Box::new(naive), Box::new(microrts::ai::PassiveAI)).unwrap();
    let result = game.run().unwrap();
    assert!(result.gameover || result.time <= 40);
    assert!((-1..=1).contains(&result.winner));

    // Partial-observability games exercise belief-state updates over frames.
    let belief_ais: Vec<Box<dyn AI>> = vec![
        Box::new(BS1_NaiveMCTS::new(1)),
        Box::new(BS2_NaiveMCTS::new(1)),
        Box::new(BS3_NaiveMCTS::new(1)),
    ];
    for bs in belief_ais {
        let settings = GameSettings {
            map: map_path(),
            max_cycles: 30,
            partially_observable: true,
            ..GameSettings::default()
        };
        let mut game = Game::with_ais(settings, bs, Box::new(microrts::ai::PassiveAI)).unwrap();
        let result = game.run().unwrap();
        assert!(result.gameover || result.time <= 30);
        assert!((-1..=1).contains(&result.winner));
    }
}

#[test]
fn java_class_names_are_registered() {
    let utt = UnitTypeTable::new(1, 1);
    let names = [
        ("UCT", "ai.mcts.uct.UCT"),
        ("DownsamplingUCT", "ai.mcts.uct.DownsamplingUCT"),
        ("UCTFirstPlayUrgency", "ai.mcts.uct.UCTFirstPlayUrgency"),
        ("UCTUnitActions", "ai.mcts.uct.UCTUnitActions"),
        ("NaiveMCTS", "ai.mcts.naivemcts.NaiveMCTS"),
        ("TwoPhaseNaiveMCTS", "ai.mcts.naivemcts.TwoPhaseNaiveMCTS"),
        (
            "TwoPhaseNaiveMCTSPerNode",
            "ai.mcts.naivemcts.TwoPhaseNaiveMCTSPerNode",
        ),
        (
            "InformedNaiveMCTS",
            "ai.mcts.informedmcts.InformedNaiveMCTS",
        ),
        ("BS1_NaiveMCTS", "ai.mcts.believestatemcts.BS1_NaiveMCTS"),
        ("BS2_NaiveMCTS", "ai.mcts.believestatemcts.BS2_NaiveMCTS"),
        ("BS3_NaiveMCTS", "ai.mcts.believestatemcts.BS3_NaiveMCTS"),
        ("MLPSMCTS", "ai.mcts.mlps.MLPSMCTS"),
    ];
    for (short, java) in names {
        let short_ai = make_ai_with_utt(short, 0, &utt).unwrap();
        let java_ai = make_ai_with_utt(java, 0, &utt).unwrap();
        assert_eq!(short_ai.name(), short);
        assert_eq!(java_ai.name(), short);
    }
    assert_eq!(make_ai_with_utt("UCT", 0, &utt).unwrap().name(), "UCT");
    assert!(make_ai_with_utt("ai.mcts.uct.NotAnAI", 0, &utt).is_err());
}

#[test]
fn budget_setters_propagate_through_clones() {
    let mut ai = NaiveMCTS::new(3);
    ai.set_time_budget(17);
    ai.set_iterations_budget(23);
    assert_eq!(ai.time_budget(), 17);
    assert_eq!(ai.iterations_budget(), 23);
    let cloned = ai.clone_box();
    let budgeted = ai.clone_budgeted();
    assert_eq!(cloned.name(), "NaiveMCTS");
    assert_eq!(budgeted.iterations_budget(), 23);
    assert_eq!(budgeted.time_budget(), 17);
}
