//! `GNS.GuidedGreedyNaiveMCTS` and `GNS.GuidedGreedyNaiveMCTSNode`.
//!
//! This is the search used by Droplet: a NaiveMCTS tree whose local unit-action
//! sampling is occasionally replaced by a joint action proposed by one of a
//! small array of scripts. The Java class is a copy of `NaiveMCTS` with that
//! one branch inserted, so this port keeps the NaiveMCTS selection,
//! backpropagation, budgets and statistics, and adds the guided expansion.
//!
//! Quirks preserved from Java:
//!
//! * the guide index is chosen by map size (8x8 -> WorkerRushPlusPlus,
//!   9x8 -> RangedRush, up to 16x16 -> EconomyLightRush only after one of the
//!   max player's Barracks exists, larger maps -> EconomyLightRush);
//! * `guide[i].reset()` is called before every guided proposal, discarding any
//!   script state accumulated between proposals;
//! * `getMostVisitedActionIdx` multiplies the best visit count by 0.75 when the
//!   best child is index 0, penalizing the first generated child;
//! * `startNewComputation` passes creation id 0 to the root and then sets
//!   `current_iteration = 1`;
//! * a guide action that is not present in the current unit-action table
//!   throws (`indexOf` returns -1 in Java); the Rust port returns an error.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use crate::action::{PlayerAction, PlayerActionGenerator};
use crate::ai::bots::droplet::fixes::DropletFixes;
use crate::ai::core::{
    AIWithComputationBudget, InterruptibleAI, ParameterSpecification, ParameterType, ParameterValue,
};
use crate::ai::evaluation::{EvaluationFunction, SimpleSqrtEvaluationFunction};
use crate::ai::mcts::naivemcts::UnitActionTableEntry;
use crate::ai::mcts::{
    advance_to_playable, base_resource_usage, discount, simulate_lookahead, weighted,
    weighted_outputs, BigUint, MCTSNode,
};
use crate::ai::{RandomBiasedAI, AI};
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;

pub type SharedScript = Rc<RefCell<Box<dyn AI>>>;

/// `GNS.GuidedGreedyNaiveMCTSNode`.
pub struct GuidedGreedyNaiveMCTSNode {
    pub base: MCTSNode,
    pub force_exploration_of_non_sampled_actions: bool,
    /// Dead in Java; retained for structural parity.
    #[allow(dead_code)]
    pub has_more_actions: bool,
    pub move_generator: Option<PlayerActionGenerator>,
    pub children_map: HashMap<BigUint, usize>,
    pub unit_action_table: Option<Vec<UnitActionTableEntry>>,
    pub evaluation_bound: f64,
    pub multipliers: Vec<BigUint>,
    pub fixes: DropletFixes,
}

impl GuidedGreedyNaiveMCTSNode {
    pub const E_GREEDY: i32 = 0;
    pub const UCB1: i32 = 1;
    pub const C: f32 = 0.05;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        maxplayer: i32,
        minplayer: i32,
        gs: GameState,
        parent: Option<usize>,
        depth: i32,
        evaluation_bound: f64,
        creation_id: i32,
        force_exploration_of_non_sampled_actions: bool,
        fixes: DropletFixes,
    ) -> Result<Self> {
        let mut base = MCTSNode::new(gs, -1, parent, depth);
        base.creation_id = creation_id;
        advance_to_playable(&mut base.gs);

        let mut move_generator = None;
        let mut unit_action_table = None;
        let mut multipliers = Vec::new();

        if base.gs.winner() != -1 || base.gs.gameover() {
            base.node_type = -1;
        } else {
            let acting = if base.gs.can_execute_any_action(maxplayer) {
                Some((maxplayer, 0))
            } else if base.gs.can_execute_any_action(minplayer) {
                Some((minplayer, 1))
            } else {
                None
            };
            match acting {
                Some((player, node_type)) => {
                    base.node_type = node_type;
                    let mut generator = PlayerActionGenerator::new(&base.gs, player, 10)?;
                    // Move the choice lists into the node table; the stored
                    // generator is only used for its branch-factor size.
                    let choices = std::mem::take(&mut generator.choices);
                    move_generator = Some(generator);
                    base.actions = Some(Vec::new());
                    base.children = Some(Vec::new());

                    let mut table = Vec::with_capacity(choices.len());
                    let mut multiplier_vec = vec![BigUint::one(); choices.len()];
                    let mut base_multiplier = BigUint::one();
                    for (index, (unit, actions)) in choices.into_iter().enumerate() {
                        let entry = UnitActionTableEntry::new(unit, actions);
                        multiplier_vec[index] = base_multiplier.clone();
                        base_multiplier = base_multiplier.mul_small(entry.nactions as u32);
                        table.push(entry);
                    }
                    unit_action_table = Some(table);
                    multipliers = multiplier_vec;
                }
                None => {
                    base.node_type = -1;
                    eprintln!("NaiveMCTSNode: This should not have happened...");
                }
            }
        }

        Ok(Self {
            base,
            force_exploration_of_non_sampled_actions,
            has_more_actions: true,
            move_generator,
            children_map: HashMap::new(),
            unit_action_table,
            evaluation_bound,
            multipliers,
            fixes,
        })
    }

    pub fn children_len(&self) -> usize {
        self.base.children.as_ref().map(Vec::len).unwrap_or(0)
    }
}

impl std::fmt::Display for GuidedGreedyNaiveMCTSNode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "GuidedGreedyNaiveMCTSNode(type={},depth={},visits={})",
            self.base.node_type, self.base.depth, self.base.visit_count
        )
    }
}

fn select_from_already_sampled_epsilon_greedy(
    nodes: &[GuidedGreedyNaiveMCTSNode],
    node_index: usize,
    epsilon_g: f32,
    rng: &mut JavaRandom,
) -> usize {
    let children = nodes[node_index]
        .base
        .children
        .as_ref()
        .expect("children exist");
    if rng.next_float() >= epsilon_g {
        let mut best: Option<usize> = None;
        for child_index in children {
            let child = &nodes[*child_index];
            let better = match best {
                None => true,
                Some(best_index) => {
                    let best = &nodes[best_index];
                    if nodes[node_index].base.node_type == 0 {
                        child.base.average_evaluation() > best.base.average_evaluation()
                    } else {
                        child.base.average_evaluation() < best.base.average_evaluation()
                    }
                }
            };
            if better {
                best = Some(*child_index);
            }
        }
        best.expect("children are non-empty")
    } else {
        let index = rng.next_int(children.len() as i32) as usize;
        children[index]
    }
}

fn select_from_already_sampled_ucb1(
    nodes: &[GuidedGreedyNaiveMCTSNode],
    node_index: usize,
    c: f32,
) -> usize {
    let node = &nodes[node_index];
    let children = node.base.children.as_ref().expect("children exist");
    let mut best: Option<usize> = None;
    let mut best_score = 0.0f64;
    for child_index in children {
        let child = &nodes[*child_index];
        let exploitation = child.base.average_evaluation();
        let exploration =
            ((node.base.visit_count as f64).ln() / child.base.visit_count as f64).sqrt();
        let exploitation = if node.base.node_type == 0 {
            (node.evaluation_bound + exploitation) / (2.0 * node.evaluation_bound)
        } else {
            (node.evaluation_bound - exploitation) / (2.0 * node.evaluation_bound)
        };
        let tmp = c as f64 * exploitation + exploration;
        if best.is_none() || tmp > best_score {
            best = Some(*child_index);
            best_score = tmp;
        }
    }
    best.expect("children are non-empty")
}

/// Java's recursive `selectLeaf`.
#[allow(clippy::too_many_arguments)]
pub fn select_leaf(
    nodes: &mut Vec<GuidedGreedyNaiveMCTSNode>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    epsilon_l: f32,
    epsilon_g: f32,
    epsilon_0: f32,
    epsilon_s: f32,
    global_strategy: i32,
    max_depth: i32,
    creation_id: i32,
    rng: &mut JavaRandom,
    guides: &mut [SharedScript],
) -> Result<usize> {
    if nodes[node_index].unit_action_table.is_none() {
        return Ok(node_index);
    }
    if nodes[node_index].base.depth >= max_depth {
        return Ok(node_index);
    }

    let has_children = nodes[node_index].children_len() > 0;
    if has_children && rng.next_float() >= epsilon_0 {
        let selected = if global_strategy == GuidedGreedyNaiveMCTSNode::E_GREEDY {
            select_from_already_sampled_epsilon_greedy(nodes, node_index, epsilon_g, rng)
        } else if global_strategy == GuidedGreedyNaiveMCTSNode::UCB1 {
            select_from_already_sampled_ucb1(nodes, node_index, GuidedGreedyNaiveMCTSNode::C)
        } else {
            return Err(Error::Invalid(format!(
                "unknown GuidedGreedyNaiveMCTS global strategy {global_strategy}"
            )));
        };
        return select_leaf(
            nodes,
            selected,
            maxplayer,
            minplayer,
            epsilon_l,
            epsilon_g,
            epsilon_0,
            epsilon_s,
            global_strategy,
            max_depth,
            creation_id,
            rng,
            guides,
        );
    }

    select_leaf_using_local_mabs(
        nodes,
        node_index,
        maxplayer,
        minplayer,
        epsilon_l,
        epsilon_g,
        epsilon_0,
        epsilon_s,
        global_strategy,
        max_depth,
        creation_id,
        rng,
        guides,
    )
}

#[allow(clippy::too_many_arguments)]
fn select_leaf_using_local_mabs(
    nodes: &mut Vec<GuidedGreedyNaiveMCTSNode>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    epsilon_l: f32,
    epsilon_g: f32,
    epsilon_0: f32,
    epsilon_s: f32,
    global_strategy: i32,
    max_depth: i32,
    creation_id: i32,
    rng: &mut JavaRandom,
    guides: &mut [SharedScript],
) -> Result<usize> {
    let children_empty = nodes[node_index].children_len() == 0;
    if children_empty || rng.next_float() < epsilon_s {
        return guided_expansion(
            nodes,
            node_index,
            maxplayer,
            minplayer,
            epsilon_l,
            epsilon_g,
            epsilon_0,
            epsilon_s,
            global_strategy,
            max_depth,
            creation_id,
            rng,
            guides,
        );
    }

    let node_type = nodes[node_index].base.node_type;
    let force_exploration = nodes[node_index].force_exploration_of_non_sampled_actions;

    let mut distributions: Vec<Vec<f64>> = Vec::new();
    let mut not_sampled_yet: Vec<usize> = Vec::new();
    {
        let table = nodes[node_index]
            .unit_action_table
            .as_ref()
            .expect("leaf with a table");
        for (entry_index, entry) in table.iter().enumerate() {
            let nactions = entry.nactions;
            let mut distribution = vec![0.0f64; nactions];
            let mut best_index: Option<usize> = None;
            let mut best_evaluation = 0.0f64;
            let mut visits = 0i32;

            for action_index in 0..nactions {
                let visit_count = entry.visit_count[action_index];
                let better = best_index.is_none()
                    || (visits != 0 && visit_count == 0)
                    || (visits != 0 && {
                        let evaluation = entry.accum_evaluation[action_index] / visit_count as f64;
                        if node_type == 0 {
                            evaluation > best_evaluation
                        } else {
                            evaluation < best_evaluation
                        }
                    });
                if better {
                    best_index = Some(action_index);
                    best_evaluation = if visit_count > 0 {
                        entry.accum_evaluation[action_index] / visit_count as f64
                    } else {
                        0.0
                    };
                    visits = visit_count;
                }
                distribution[action_index] = epsilon_l as f64 / nactions as f64;
            }

            let best_index = best_index.expect("unit action entries are non-empty");
            if entry.visit_count[best_index] != 0 {
                distribution[best_index] =
                    (1.0 - epsilon_l as f64) + epsilon_l as f64 / nactions as f64;
            } else if force_exploration {
                for (index, count) in entry.visit_count.iter().enumerate() {
                    if *count > 0 {
                        distribution[index] = 0.0;
                    }
                }
            }

            not_sampled_yet.push(entry_index);
            distributions.push(distribution);
        }
    }

    let mut pa2 = PlayerAction::new();
    let mut action_code = BigUint::zero();
    pa2.set_resource_usage(base_resource_usage(&nodes[node_index].base.gs));

    while !not_sampled_yet.is_empty() {
        let remove_index = rng.next_int(not_sampled_yet.len() as i32) as usize;
        let entry_index = not_sampled_yet.remove(remove_index);

        let entry = &nodes[node_index]
            .unit_action_table
            .as_ref()
            .expect("leaf with a table")[entry_index];
        let distribution = &distributions[entry_index];
        let pgs = nodes[node_index].base.gs.pgs();
        let utt = nodes[node_index].base.gs.utt();

        let mut code = weighted(rng, distribution);
        let mut ua = entry.actions[code].clone();
        let mut r2 = ua.resource_usage(&entry.u, pgs, utt);
        let mut accepted = pa2.r.consistent_with(&r2, pgs);

        if !accepted {
            let mut dist_l = distribution.clone();
            let mut dist_outputs: Vec<usize> = (0..distribution.len()).collect();
            while let Some(position) = dist_outputs.iter().position(|value| *value == code) {
                dist_l.remove(position);
                dist_outputs.remove(position);
                let Some(next_code) = weighted_outputs(rng, &dist_l, &dist_outputs) else {
                    break;
                };
                code = next_code;
                ua = entry.actions[code].clone();
                r2 = ua.resource_usage(&entry.u, pgs, utt);
                if pa2.r.consistent_with(&r2, pgs) {
                    accepted = true;
                    break;
                }
            }
        }

        if !accepted {
            // Java catches the exception thrown by an exhausted distribution
            // and simply omits this unit from the sampled joint action.
            eprintln!("GuidedGreedyNaiveMCTSNode: no consistent unit action found for a unit");
            continue;
        }

        if nodes[node_index].base.gs.get_unit(entry.u.id).is_none() {
            return Err(Error::Invalid(
                "Issuing an action to an inexisting unit!!!".to_string(),
            ));
        }

        pa2.r.merge(&r2);
        pa2.add_unit_action(entry.u.clone(), ua);
        action_code =
            action_code.add(&nodes[node_index].multipliers[entry_index].mul_small(code as u32));
    }

    let existing = nodes[node_index].children_map.get(&action_code).copied();
    if let Some(child_index) = existing {
        return select_leaf(
            nodes,
            child_index,
            maxplayer,
            minplayer,
            epsilon_l,
            epsilon_g,
            epsilon_0,
            epsilon_s,
            global_strategy,
            max_depth,
            creation_id,
            rng,
            guides,
        );
    }

    add_child(
        nodes,
        node_index,
        pa2,
        action_code,
        maxplayer,
        minplayer,
        creation_id,
    )
}

/// Guide index selected by `GuidedGreedyNaiveMCTSNode.selectLeafUsingLocalMABs`.
///
/// `node_type` is `0` for a max-player node and `1` for a min-player node.
/// Exposed so the acting-player correction can be tested without running a
/// search.
pub fn guide_index(
    gs: &GameState,
    maxplayer: i32,
    node_type: i32,
    fixes: DropletFixes,
) -> usize {
    let (width, height) = {
        let pgs = gs.pgs();
        (pgs.width(), pgs.height())
    };
    let acting_player = if maxplayer == 0 {
        node_type
    } else {
        1 - node_type
    };
    // Java always scans the max player's Barracks. The fixed variant scans the
    // player that is actually acting at this node.
    let barracks_player = if fixes.guide_index_acting_player {
        acting_player
    } else {
        maxplayer
    };
    let mut index = 0usize;
    if width <= 8 && height <= 8 {
        index = 1;
    } else if width <= 9 && height <= 8 {
        index = 2;
    } else if width <= 16 && height <= 16 {
        index = 1;
        for unit in gs.get_units() {
            if unit.player == barracks_player
                && gs
                    .utt()
                    .get_unit_type(unit.type_id)
                    .is_some_and(|t| t.name == "Barracks")
            {
                index = 0;
                break;
            }
        }
    }
    index
}

/// The `GNS.GuidedGreedyNaiveMCTSNode.selectLeafUsingLocalMABs` guidance
/// branch.
#[allow(clippy::too_many_arguments)]
fn guided_expansion(
    nodes: &mut Vec<GuidedGreedyNaiveMCTSNode>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    epsilon_l: f32,
    epsilon_g: f32,
    epsilon_0: f32,
    epsilon_s: f32,
    global_strategy: i32,
    max_depth: i32,
    creation_id: i32,
    rng: &mut JavaRandom,
    guides: &mut [SharedScript],
) -> Result<usize> {
    let node_type = nodes[node_index].base.node_type;
    let acting_player = if maxplayer == 0 {
        node_type
    } else {
        1 - node_type
    };
    let index = guide_index(
        &nodes[node_index].base.gs,
        maxplayer,
        node_type,
        nodes[node_index].fixes,
    );
    if guides.is_empty() || index >= guides.len() {
        return Err(Error::Invalid(format!(
            "GuidedGreedyNaiveMCTS has no guide script at index {index}"
        )));
    }

    // Java calls reset() before every guide query. The fixed search resets the
    // guides once per decision (in start_new_computation) and preserves their
    // state across guided expansions within that decision.
    let guidance = {
        let mut script = guides[index].borrow_mut();
        if !nodes[node_index].fixes.guide_reset_per_query {
            script.reset();
        }
        script.get_action(acting_player, &nodes[node_index].base.gs)?
    };

    let mut pa2 = PlayerAction::new();
    let mut action_code = BigUint::zero();
    {
        let table = nodes[node_index]
            .unit_action_table
            .as_ref()
            .expect("leaf with a table");
        for (guided_unit, guided_action) in &guidance.actions {
            for (entry_index, entry) in table.iter().enumerate() {
                if entry.u.id != guided_unit.id {
                    continue;
                }
                let Some(code) = entry
                    .actions
                    .iter()
                    .position(|candidate| candidate.java_eq(guided_action))
                else {
                    return Err(Error::Invalid(format!(
                        "guide action {guided_action} is not in the unit action table"
                    )));
                };
                pa2.add_unit_action(entry.u.clone(), entry.actions[code].clone());
                action_code = action_code
                    .add(&nodes[node_index].multipliers[entry_index].mul_small(code as u32));
            }
        }
    }

    let existing = nodes[node_index].children_map.get(&action_code).copied();
    if let Some(child_index) = existing {
        return select_leaf(
            nodes,
            child_index,
            maxplayer,
            minplayer,
            epsilon_l,
            epsilon_g,
            epsilon_0,
            epsilon_s,
            global_strategy,
            max_depth,
            creation_id,
            rng,
            guides,
        );
    }

    add_child(
        nodes,
        node_index,
        pa2,
        action_code,
        maxplayer,
        minplayer,
        creation_id,
    )
}

#[allow(clippy::too_many_arguments)]
fn add_child(
    nodes: &mut Vec<GuidedGreedyNaiveMCTSNode>,
    node_index: usize,
    mut pa2: PlayerAction,
    action_code: BigUint,
    maxplayer: i32,
    minplayer: i32,
    creation_id: i32,
) -> Result<usize> {
    let depth = nodes[node_index].base.depth + 1;
    let evaluation_bound = nodes[node_index].evaluation_bound;
    let force = nodes[node_index].force_exploration_of_non_sampled_actions;
    let fixes = nodes[node_index].fixes;
    let gs2 = nodes[node_index].base.gs.clone_issue(&mut pa2);
    let child = GuidedGreedyNaiveMCTSNode::new(
        maxplayer,
        minplayer,
        gs2,
        Some(node_index),
        depth,
        evaluation_bound,
        creation_id,
        force,
        fixes,
    )?;
    let child_index = nodes.len();
    nodes.push(child);
    nodes[node_index]
        .base
        .actions
        .as_mut()
        .expect("expanded node has actions")
        .push(pa2);
    nodes[node_index]
        .base
        .children
        .as_mut()
        .expect("expanded node has children")
        .push(child_index);
    nodes[node_index]
        .children_map
        .insert(action_code, child_index);
    Ok(child_index)
}

/// Java's `propagateEvaluation`.
pub fn propagate_evaluation(
    nodes: &mut [GuidedGreedyNaiveMCTSNode],
    leaf_index: usize,
    evaluation: f64,
) -> Result<()> {
    let mut current = Some(leaf_index);
    let mut child: Option<usize> = None;
    while let Some(index) = current {
        nodes[index].base.accum_evaluation += evaluation;
        nodes[index].base.visit_count += 1;

        if let Some(child_index) = child {
            let Some(position) = nodes[index]
                .base
                .children
                .as_ref()
                .and_then(|children| children.iter().position(|value| *value == child_index))
            else {
                return Err(Error::Invalid(
                    "propagateEvaluation: child not found".to_string(),
                ));
            };
            let pa = nodes[index]
                .base
                .actions
                .as_ref()
                .and_then(|actions| actions.get(position))
                .cloned()
                .ok_or_else(|| {
                    Error::Invalid("propagateEvaluation: action not found".to_string())
                })?;
            for (unit, action) in &pa.actions {
                let Some(entry_index) = nodes[index]
                    .unit_action_table
                    .as_ref()
                    .and_then(|table| table.iter().position(|entry| entry.u.slot == unit.slot))
                else {
                    return Err(Error::Invalid(
                        "Could not find Action Table Entry!".to_string(),
                    ));
                };
                let action_index = nodes[index]
                    .unit_action_table
                    .as_ref()
                    .expect("entry exists")[entry_index]
                    .actions
                    .iter()
                    .position(|candidate| candidate.java_eq(action))
                    .ok_or_else(|| {
                        Error::Invalid("propagateEvaluation: unit action not found".to_string())
                    })?;
                let entry = &mut nodes[index]
                    .unit_action_table
                    .as_mut()
                    .expect("entry exists")[entry_index];
                entry.accum_evaluation[action_index] += evaluation;
                entry.visit_count[action_index] += 1;
            }
        }

        child = Some(index);
        current = nodes[index].base.parent;
    }
    Ok(())
}

/// `GNS.GuidedGreedyNaiveMCTS`.
pub struct GuidedGreedyNaiveMCTS {
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub max_simulation_time: i32,
    pub max_tree_depth: i32,

    pub evaluation: Arc<dyn EvaluationFunction>,
    pub playout_policy: Box<dyn AI>,
    pub guides: Vec<SharedScript>,
    pub rng: JavaRandom,
    pub seed: i64,

    pub gs_to_start_from: Option<GameState>,
    pub tree: Option<Vec<GuidedGreedyNaiveMCTSNode>>,
    pub current_iteration: i32,
    pub player: i32,

    pub epsilon_0: f32,
    pub epsilon_l: f32,
    pub epsilon_g: f32,
    pub epsilon_s: f32,
    pub initial_epsilon_0: f32,
    pub initial_epsilon_l: f32,
    pub initial_epsilon_g: f32,
    pub discount_0: f32,
    pub discount_l: f32,
    pub discount_g: f32,

    pub global_strategy: i32,
    pub force_exploration_of_non_sampled_actions: bool,

    pub tree_depth: i32,
    pub max_actions_so_far: i64,
    pub total_runs: i64,
    pub total_cycles_executed: i64,
    pub total_actions_issued: i64,
    pub total_time: i64,

    pub fixes: DropletFixes,
}

impl GuidedGreedyNaiveMCTS {
    /// Java's `GuidedGreedyNaiveMCTS(UnitTypeTable)` parameter defaults, with
    /// the caller supplying the guide array (Java passes `null`, which would
    /// only fail once a guided branch is selected).
    pub fn java_default_with_seed(seed: i64, guides: Vec<Box<dyn AI>>) -> Self {
        Self::with_parameters(
            100,
            -1,
            100,
            10,
            0.3,
            1.0,
            0.0,
            1.0,
            0.4,
            1.0,
            0.33,
            Box::new(RandomBiasedAI::new(seed)),
            Arc::new(SimpleSqrtEvaluationFunction::number3()),
            guides,
            true,
            seed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        discount_l: f32,
        e_g: f32,
        discount_g: f32,
        e_0: f32,
        discount_0: f32,
        e_s: f32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        guides: Vec<Box<dyn AI>>,
        fensa: bool,
        seed: i64,
    ) -> Self {
        Self {
            time_budget_ms: available_time,
            iterations: max_playouts,
            max_simulation_time: lookahead,
            max_tree_depth: max_depth,
            evaluation,
            playout_policy: policy,
            guides: guides
                .into_iter()
                .map(|guide| Rc::new(RefCell::new(guide)))
                .collect(),
            rng: JavaRandom::new(seed),
            seed,
            gs_to_start_from: None,
            tree: None,
            current_iteration: 0,
            player: 0,
            epsilon_0: e_0,
            epsilon_l: e_l,
            epsilon_g: e_g,
            epsilon_s: e_s,
            initial_epsilon_0: e_0,
            initial_epsilon_l: e_l,
            initial_epsilon_g: e_g,
            discount_0,
            discount_l,
            discount_g,
            global_strategy: GuidedGreedyNaiveMCTSNode::E_GREEDY,
            force_exploration_of_non_sampled_actions: fensa,
            tree_depth: 0,
            max_actions_so_far: 0,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_time: 0,
            fixes: DropletFixes::NONE,
        }
    }

    /// The nine-argument Java constructor (all discounts are 1.0).
    #[allow(clippy::too_many_arguments)]
    pub fn with_short_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        e_g: f32,
        e_0: f32,
        e_s: f32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        guides: Vec<Box<dyn AI>>,
        fensa: bool,
        seed: i64,
    ) -> Self {
        Self::with_parameters(
            available_time,
            max_playouts,
            lookahead,
            max_depth,
            e_l,
            1.0,
            e_g,
            1.0,
            e_0,
            1.0,
            e_s,
            policy,
            evaluation,
            guides,
            fensa,
            seed,
        )
    }

    /// The twelve-argument Java constructor with an explicit global strategy.
    #[allow(clippy::too_many_arguments)]
    pub fn with_strategy_parameters(
        available_time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        e_g: f32,
        e_0: f32,
        e_s: f32,
        global_strategy: i32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        guides: Vec<Box<dyn AI>>,
        fensa: bool,
        seed: i64,
    ) -> Self {
        let mut search = Self::with_short_parameters(
            available_time,
            max_playouts,
            lookahead,
            max_depth,
            e_l,
            e_g,
            e_0,
            e_s,
            policy,
            evaluation,
            guides,
            fensa,
            seed,
        );
        search.global_strategy = global_strategy;
        search
    }

    fn create_root(&self, player: i32, gs: &GameState) -> Result<GuidedGreedyNaiveMCTSNode> {
        GuidedGreedyNaiveMCTSNode::new(
            player,
            1 - player,
            gs.clone(),
            None,
            0,
            self.evaluation.upper_bound(gs) as f64,
            self.current_iteration,
            self.force_exploration_of_non_sampled_actions,
            self.fixes,
        )
    }

    pub fn reset_search(&mut self) {
        self.tree = None;
        self.gs_to_start_from = None;
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.player = player;
        self.current_iteration = 0;
        if self.fixes.guide_reset_per_query {
            for guide in &mut self.guides {
                guide.borrow_mut().reset();
            }
        }
        let root = self.create_root(player, &gs)?;
        match &root.move_generator {
            Some(generator) => {
                self.max_actions_so_far = generator.get_size().max(self.max_actions_so_far);
            }
            None => self.max_actions_so_far = 0,
        }
        self.tree = Some(vec![root]);
        self.gs_to_start_from = Some(gs);
        self.current_iteration = 1;

        self.epsilon_l = self.initial_epsilon_l;
        self.epsilon_g = self.initial_epsilon_g;
        self.epsilon_0 = self.initial_epsilon_0;
        Ok(())
    }

    pub fn iteration(&mut self) -> Result<bool> {
        let creation_id = self.current_iteration;
        self.current_iteration += 1;

        let leaf = {
            let Some(nodes) = self.tree.as_mut() else {
                return Ok(false);
            };
            select_leaf(
                nodes,
                0,
                self.player,
                1 - self.player,
                self.epsilon_l,
                self.epsilon_g,
                self.epsilon_0,
                self.epsilon_s,
                self.global_strategy,
                self.max_tree_depth,
                creation_id,
                &mut self.rng,
                &mut self.guides,
            )?
        };

        if self.tree.as_ref().unwrap()[leaf].base.depth > self.tree_depth {
            self.tree_depth = self.tree.as_ref().unwrap()[leaf].base.depth;
        }

        let mut gs2 = self.tree.as_ref().unwrap()[leaf].base.gs.clone();
        simulate_lookahead(
            &mut gs2,
            self.max_simulation_time,
            self.playout_policy.as_mut(),
        );
        let start_time = self
            .gs_to_start_from
            .as_ref()
            .expect("search started")
            .get_time();
        let time = gs2.get_time() - start_time;
        let evaluation = discount(
            self.evaluation.evaluate(self.player, 1 - self.player, &gs2) as f64,
            time,
        );
        propagate_evaluation(self.tree.as_mut().unwrap(), leaf, evaluation)?;

        // Discount after the update, exactly like Java's iteration().
        self.epsilon_0 *= self.discount_0;
        self.epsilon_l *= self.discount_l;
        self.epsilon_g *= self.discount_g;
        self.total_runs += 1;
        Ok(true)
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        let start = Instant::now();
        let mut end = start;
        let mut count = 0i64;
        loop {
            if !self.iteration()? {
                break;
            }
            count += 1;
            end = Instant::now();
            if self.time_budget_ms >= 0
                && (end - start).as_millis() as i64 >= self.time_budget_ms as i64
            {
                break;
            }
            if self.iterations >= 0 && count >= self.iterations as i64 {
                break;
            }
        }
        self.total_time += (end - start).as_millis() as i64;
        self.total_cycles_executed += 1;
        Ok(())
    }

    pub fn simulate(&mut self, gs: &mut GameState, time: i32) {
        crate::ai::mcts::simulate(gs, time, self.playout_policy.as_mut());
    }

    pub fn get_most_visited_action_idx(&mut self) -> i32 {
        self.total_actions_issued += 1;
        let Some(nodes) = &self.tree else {
            return -1;
        };
        let Some(children) = &nodes[0].base.children else {
            return -1;
        };

        let mut best: Option<usize> = None;
        let mut best_idx = -1i32;
        let mut best_so_far = -1.0f64;
        for (index, child_index) in children.iter().enumerate() {
            let child = &nodes[*child_index];
            if best.is_none() || child.base.visit_count as f64 > best_so_far {
                best = Some(*child_index);
                best_idx = index as i32;
                best_so_far = child.base.visit_count as f64;
                if best_idx == 0 {
                    best_so_far *= 0.75;
                }
            }
        }
        best_idx
    }

    pub fn get_highest_evaluation_action_idx(&mut self) -> i32 {
        self.total_actions_issued += 1;
        let Some(nodes) = &self.tree else {
            return -1;
        };
        let Some(children) = &nodes[0].base.children else {
            return -1;
        };

        let mut best: Option<usize> = None;
        let mut best_idx = -1i32;
        for (index, child_index) in children.iter().enumerate() {
            let child = &nodes[*child_index];
            let better = match best {
                None => true,
                Some(best_index) => {
                    child.base.average_evaluation() > nodes[best_index].base.average_evaluation()
                }
            };
            if better {
                best = Some(*child_index);
                best_idx = index as i32;
            }
        }
        best_idx
    }

    pub fn action_for_idx(&self, index: i32) -> PlayerAction {
        if index < 0 {
            return PlayerAction::new();
        }
        self.tree
            .as_ref()
            .and_then(|nodes| nodes[0].base.actions.as_ref())
            .and_then(|actions| actions.get(index as usize))
            .cloned()
            .unwrap_or_default()
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        let index = self.get_most_visited_action_idx();
        if index == -1 {
            return Ok(PlayerAction::new());
        }
        Ok(self.action_for_idx(index))
    }

    pub fn get_tree(&self) -> Option<&[GuidedGreedyNaiveMCTSNode]> {
        self.tree.as_deref()
    }

    pub fn get_game_state_to_start_from(&self) -> Option<&GameState> {
        self.gs_to_start_from.as_ref()
    }

    pub fn statistics_string(&self) -> String {
        format!(
            "Total runs: {}, runs per action: {}, runs per cycle: {}, average time per cycle: {}, max branching factor: {}",
            self.total_runs,
            self.total_runs as f64 / self.total_actions_issued as f64,
            self.total_runs as f64 / self.total_cycles_executed as f64,
            self.total_time as f64 / self.total_cycles_executed as f64,
            self.max_actions_so_far
        )
    }

    /// Concrete clone used by tests and by fixed wrappers that need to inspect
    /// the cloned search configuration.
    pub fn clone_search(&self) -> Self {
        self.clone_internal()
    }

    pub(crate) fn clone_internal(&self) -> Self {
        Self {
            time_budget_ms: self.time_budget_ms,
            iterations: self.iterations,
            max_simulation_time: self.max_simulation_time,
            max_tree_depth: self.max_tree_depth,
            evaluation: Arc::clone(&self.evaluation),
            playout_policy: self.playout_policy.clone_box(),
            // Java shares the guide array; Rc preserves that.
            guides: self.guides.iter().map(Rc::clone).collect(),
            rng: JavaRandom::new(self.seed),
            seed: self.seed,
            gs_to_start_from: None,
            tree: None,
            current_iteration: 0,
            player: 0,
            // Java's clone constructor receives the current epsilon values and
            // makes them the new initial values.
            epsilon_0: self.epsilon_0,
            epsilon_l: self.epsilon_l,
            epsilon_g: self.epsilon_g,
            epsilon_s: self.epsilon_s,
            initial_epsilon_0: self.epsilon_0,
            initial_epsilon_l: self.epsilon_l,
            initial_epsilon_g: self.epsilon_g,
            discount_0: self.discount_0,
            discount_l: self.discount_l,
            discount_g: self.discount_g,
            // The Java clone uses the constructor without a global strategy, so
            // a custom strategy is lost. The fixed search keeps it.
            global_strategy: if self.fixes.clone_preserves_strategy {
                self.global_strategy
            } else {
                GuidedGreedyNaiveMCTSNode::E_GREEDY
            },
            force_exploration_of_non_sampled_actions: self.force_exploration_of_non_sampled_actions,
            tree_depth: 0,
            max_actions_so_far: 0,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_time: 0,
            fixes: self.fixes,
        }
    }
}

impl AI for GuidedGreedyNaiveMCTS {
    fn reset(&mut self) {
        self.tree = None;
        self.gs_to_start_from = None;
        self.total_runs = 0;
        self.total_cycles_executed = 0;
        self.total_actions_issued = 0;
        self.total_time = 0;
        self.current_iteration = 0;
        // Deliberately not reseeding: Java's Random persists across reset().
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            self.start_new_computation(player, gs.clone())?;
            self.compute_during_one_game_frame()?;
            self.get_best_action_so_far()
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_internal())
    }

    fn name(&self) -> &'static str {
        "GuidedGreedyNaiveMCTS"
    }

    fn statistics_string(&self) -> Option<String> {
        Some(self.statistics_string())
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new("TimeBudget", ParameterType::Int, ParameterValue::Int(100)),
            ParameterSpecification::new(
                "IterationsBudget",
                ParameterType::Int,
                ParameterValue::Int(-1),
            ),
            ParameterSpecification::new(
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(100),
            ),
            ParameterSpecification::new(
                "MaxTreeDepth",
                ParameterType::Int,
                ParameterValue::Int(10),
            ),
            ParameterSpecification::new("E_l", ParameterType::Float, ParameterValue::Float(0.3)),
            ParameterSpecification::new(
                "Discount_l",
                ParameterType::Float,
                ParameterValue::Float(1.0),
            ),
            ParameterSpecification::new("E_g", ParameterType::Float, ParameterValue::Float(0.0)),
            ParameterSpecification::new(
                "Discount_g",
                ParameterType::Float,
                ParameterValue::Float(1.0),
            ),
            ParameterSpecification::new("E_0", ParameterType::Float, ParameterValue::Float(0.4)),
            ParameterSpecification::new(
                "Discount_0",
                ParameterType::Float,
                ParameterValue::Float(1.0),
            ),
            ParameterSpecification::new(
                "DefaultPolicy",
                ParameterType::Custom("AI"),
                ParameterValue::String(self.playout_policy.name().to_string()),
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::Custom("EvaluationFunction"),
                ParameterValue::String(self.evaluation.name().to_string()),
            ),
            ParameterSpecification::new(
                "ForceExplorationOfNonSampledActions",
                ParameterType::Boolean,
                ParameterValue::Bool(true),
            ),
        ]
    }
}

impl AIWithComputationBudget for GuidedGreedyNaiveMCTS {
    fn time_budget(&self) -> i32 {
        self.time_budget_ms
    }
    fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget_ms = milliseconds;
    }
    fn iterations_budget(&self) -> i32 {
        self.iterations
    }
    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations = iterations;
    }
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_internal())
    }
}

impl InterruptibleAI for GuidedGreedyNaiveMCTS {
    fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        GuidedGreedyNaiveMCTS::start_new_computation(self, player, gs)
    }
    fn compute_during_one_game_frame(&mut self) -> Result<()> {
        GuidedGreedyNaiveMCTS::compute_during_one_game_frame(self)
    }
    fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        GuidedGreedyNaiveMCTS::get_best_action_so_far(self)
    }
    fn clone_interruptible(&self) -> Box<dyn InterruptibleAI> {
        Box::new(self.clone_internal())
    }
}
