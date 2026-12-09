//! `ai.mcts.naivemcts.NaiveMCTSNode`, `UnitActionTableEntry`, and the
//! `TwoPhaseNaiveMCTSNode` leaf-selection variant.

use std::collections::HashMap;

use crate::action::{PlayerActionGenerator, ResourceUsage, UnitAction};
use crate::ai::mcts::{is_game_over, weighted, weighted_outputs, BigUint, MCTSNode};
use crate::ai::stochastic::UnitActionProbabilityDistribution;
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::Unit;
use crate::PlayerAction;

/// Java's `ai.mcts.naivemcts.UnitActionTableEntry`, extended with the optional
/// prior distribution used by `InformedUnitActionTableEntry` (whose only extra
/// field is `prior_distribution`).
#[derive(Clone, Debug)]
pub struct UnitActionTableEntry {
    pub u: Unit,
    pub nactions: usize,
    pub actions: Vec<UnitAction>,
    pub prior_distribution: Option<Vec<f64>>,
    pub accum_evaluation: Vec<f64>,
    pub visit_count: Vec<i32>,
}

impl UnitActionTableEntry {
    pub fn new(u: Unit, actions: Vec<UnitAction>) -> Self {
        let nactions = actions.len();
        Self {
            u,
            nactions,
            actions,
            prior_distribution: None,
            accum_evaluation: vec![0.0; nactions],
            visit_count: vec![0; nactions],
        }
    }

    /// `InformedUnitActionTableEntry(Unit, List<UnitAction>, double[])`.
    pub fn informed(u: Unit, actions: Vec<UnitAction>, prior: Vec<f64>) -> Self {
        let nactions = actions.len();
        assert_eq!(prior.len(), nactions, "prior length must match actions");
        Self {
            u,
            nactions,
            actions,
            prior_distribution: Some(prior),
            accum_evaluation: vec![0.0; nactions],
            visit_count: vec![0; nactions],
        }
    }
}

/// Alias documenting that the Java informed entry is the naive entry plus a
/// prior distribution.
pub type InformedUnitActionTableEntry = UnitActionTableEntry;

/// A leaf-selection policy. Java encodes this in the overridden
/// `selectLeaf` methods of `NaiveMCTSNode` and `TwoPhaseNaiveMCTSNode`.
#[derive(Clone, Copy, Debug)]
pub enum LeafSelection {
    /// `NaiveMCTSNode.selectLeaf(...)` / `InformedNaiveMCTSNode.selectLeaf(...)`.
    Fixed {
        epsilon_l: f32,
        epsilon_g: f32,
        epsilon_0: f32,
        global_strategy: i32,
    },
    /// `TwoPhaseNaiveMCTSNode.selectLeaf(...)`: the phase is decided per node
    /// from the node's own `visit_count`.
    PerNode {
        epsilon_l1: f32,
        epsilon_g1: f32,
        epsilon_01: f32,
        global_strategy1: i32,
        epsilon_l2: f32,
        epsilon_g2: f32,
        epsilon_02: f32,
        global_strategy2: i32,
        phase1_budget: i32,
    },
}

impl LeafSelection {
    fn parameters(self, visit_count: i32) -> (f32, f32, f32, i32) {
        match self {
            LeafSelection::Fixed {
                epsilon_l,
                epsilon_g,
                epsilon_0,
                global_strategy,
            } => (epsilon_l, epsilon_g, epsilon_0, global_strategy),
            LeafSelection::PerNode {
                epsilon_l1,
                epsilon_g1,
                epsilon_01,
                global_strategy1,
                epsilon_l2,
                epsilon_g2,
                epsilon_02,
                global_strategy2,
                phase1_budget,
            } => {
                if visit_count < phase1_budget {
                    (epsilon_l1, epsilon_g1, epsilon_01, global_strategy1)
                } else {
                    (epsilon_l2, epsilon_g2, epsilon_02, global_strategy2)
                }
            }
        }
    }
}

/// Java's `ai.mcts.naivemcts.NaiveMCTSNode`.
pub struct NaiveMCTSNode {
    pub base: MCTSNode,
    pub force_exploration_of_non_sampled_actions: bool,
    /// Dead field in Java; preserved for structural parity.
    pub has_more_actions: bool,
    pub move_generator: Option<PlayerActionGenerator>,
    pub children_map: HashMap<BigUint, usize>,
    pub unit_action_table: Option<Vec<UnitActionTableEntry>>,
    pub evaluation_bound: f64,
    pub multipliers: Vec<BigUint>,
    /// For each unit action in the joint action that produced this node, the
    /// `(unit action table entry, action)` indices in the parent. Java looks
    /// these up with `children.indexOf`/`actions.indexOf` during
    /// backpropagation; recording them once at expansion is equivalent and
    /// avoids the searches and the `PlayerAction` clone.
    pub parent_action_links: Vec<(u32, u32)>,
    /// `GameState.getResourceUsage()` for this node's (never mutated) state.
    /// Java recomputes it before every local-MAB sample; the state is the same
    /// then as at expansion time.
    pub base_resource_usage: ResourceUsage,
}

impl NaiveMCTSNode {
    pub const E_GREEDY: i32 = 0;
    pub const UCB1: i32 = 1;
    pub const C: f32 = 0.05;

    pub fn new(
        maxplayer: i32,
        minplayer: i32,
        gs: GameState,
        parent: Option<usize>,
        depth: i32,
        evaluation_bound: f64,
        creation_id: i32,
        force_exploration_of_non_sampled_actions: bool,
    ) -> Result<Self> {
        Self::new_with_bias(
            maxplayer,
            minplayer,
            gs,
            parent,
            depth,
            evaluation_bound,
            creation_id,
            force_exploration_of_non_sampled_actions,
            None,
        )
    }

    /// Java's `InformedNaiveMCTSNode` constructor: the only structural
    /// difference is that each unit action entry carries a model prior.
    pub fn new_informed(
        maxplayer: i32,
        minplayer: i32,
        gs: GameState,
        parent: Option<usize>,
        depth: i32,
        evaluation_bound: f64,
        creation_id: i32,
        bias: &dyn UnitActionProbabilityDistribution,
    ) -> Result<Self> {
        Self::new_with_bias(
            maxplayer,
            minplayer,
            gs,
            parent,
            depth,
            evaluation_bound,
            creation_id,
            true,
            Some(bias),
        )
    }

    fn new_with_bias(
        maxplayer: i32,
        minplayer: i32,
        gs: GameState,
        parent: Option<usize>,
        depth: i32,
        evaluation_bound: f64,
        creation_id: i32,
        force_exploration_of_non_sampled_actions: bool,
        bias: Option<&dyn UnitActionProbabilityDistribution>,
    ) -> Result<Self> {
        let mut base = MCTSNode::new(gs, -1, parent, depth);
        base.creation_id = creation_id;
        crate::ai::mcts::advance_to_playable(&mut base.gs);

        let mut move_generator = None;
        let mut unit_action_table = None;
        let mut multipliers = Vec::new();
        let mut base_resource_usage = ResourceUsage::default();

        if is_game_over(&base.gs) {
            base.node_type = -1;
        } else {
            let player = if base.gs.can_execute_any_action(maxplayer) {
                Some((maxplayer, 0))
            } else if base.gs.can_execute_any_action(minplayer) {
                Some((minplayer, 1))
            } else {
                None
            };

            match player {
                Some((acting_player, node_type)) => {
                    base.node_type = node_type;
                    let generator = PlayerActionGenerator::new(&base.gs, acting_player, 10)?;
                    // `PlayerActionGenerator::new` already computed exactly the
                    // `GameState.getResourceUsage()` Java recomputes on every
                    // local-MAB sample; keep it for the node's immutable state.
                    base_resource_usage = generator.base_ru.clone();
                    let choices = generator.choices.clone();
                    move_generator = Some(generator);
                    base.actions = Some(Vec::new());
                    base.children = Some(Vec::new());

                    let mut multipliers_vec = Vec::with_capacity(choices.len());
                    let mut base_multiplier = BigUint::one();
                    let mut table = Vec::with_capacity(choices.len());
                    for (unit, actions) in choices.into_iter() {
                        let entry = match bias {
                            Some(model) => {
                                let prior =
                                    model.predict_distribution(&unit, &base.gs, &actions)?;
                                UnitActionTableEntry::informed(unit, actions, prior)
                            }
                            None => UnitActionTableEntry::new(unit, actions),
                        };
                        // Store the current multiplier and advance it without a
                        // redundant clone of the limb vector.
                        let next_multiplier = base_multiplier.mul_small(entry.nactions as u32);
                        multipliers_vec.push(std::mem::replace(
                            &mut base_multiplier,
                            next_multiplier,
                        ));
                        table.push(entry);
                    }
                    unit_action_table = Some(table);
                    multipliers = multipliers_vec;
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
            parent_action_links: Vec::new(),
            base_resource_usage,
        })
    }

    pub fn children_len(&self) -> usize {
        self.base.children.as_ref().map(Vec::len).unwrap_or(0)
    }

    /// Java's `TwoPhaseNaiveMCTSNode.selectLeaf`.
    #[allow(clippy::too_many_arguments)]
    pub fn select_leaf_two_phase(
        nodes: &mut Vec<NaiveMCTSNode>,
        node_index: usize,
        maxplayer: i32,
        minplayer: i32,
        epsilon_l1: f32,
        epsilon_g1: f32,
        epsilon_01: f32,
        global_strategy1: i32,
        epsilon_l2: f32,
        epsilon_g2: f32,
        epsilon_02: f32,
        global_strategy2: i32,
        phase1_budget: i32,
        max_depth: i32,
        creation_id: i32,
        rng: &mut JavaRandom,
        bias: Option<&dyn UnitActionProbabilityDistribution>,
    ) -> Result<usize> {
        select_leaf(
            nodes,
            node_index,
            maxplayer,
            minplayer,
            LeafSelection::PerNode {
                epsilon_l1,
                epsilon_g1,
                epsilon_01,
                global_strategy1,
                epsilon_l2,
                epsilon_g2,
                epsilon_02,
                global_strategy2,
                phase1_budget,
            },
            max_depth,
            creation_id,
            rng,
            bias,
        )
    }
}

/// The Java subclass stores no extra fields and only overrides `selectLeaf`.
/// The Rust tree uses [`NaiveMCTSNode`] with [`LeafSelection::PerNode`].
pub type TwoPhaseNaiveMCTSNode = NaiveMCTSNode;

/// The Java informed node is the naive node plus a prior per action entry.
pub type InformedNaiveMCTSNode = NaiveMCTSNode;

fn get_action_table_entry<'a>(
    node: &'a NaiveMCTSNode,
    unit: &Unit,
) -> Option<&'a UnitActionTableEntry> {
    node.unit_action_table
        .as_ref()?
        .iter()
        .find(|entry| entry.u == *unit)
}

/// Java's `selectLeaf`.
#[allow(clippy::too_many_arguments)]
pub fn select_leaf(
    nodes: &mut Vec<NaiveMCTSNode>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    selection: LeafSelection,
    max_depth: i32,
    creation_id: i32,
    rng: &mut JavaRandom,
    bias: Option<&dyn UnitActionProbabilityDistribution>,
) -> Result<usize> {
    if nodes[node_index].unit_action_table.is_none() {
        return Ok(node_index);
    }
    if nodes[node_index].base.depth >= max_depth {
        return Ok(node_index);
    }

    let (epsilon_l, epsilon_g, epsilon_0, global_strategy) =
        selection.parameters(nodes[node_index].base.visit_count);

    let has_children = nodes[node_index].children_len() > 0;
    if has_children && rng.next_float() >= epsilon_0 {
        let selected = if global_strategy == NaiveMCTSNode::E_GREEDY {
            select_from_already_sampled_epsilon_greedy(nodes, node_index, epsilon_g, rng)
        } else if global_strategy == NaiveMCTSNode::UCB1 {
            select_from_already_sampled_ucb1(nodes, node_index, NaiveMCTSNode::C)
        } else {
            // Java leaves `selected` null and throws a NullPointerException.
            return Err(Error::Invalid(format!(
                "unknown NaiveMCTS global strategy {global_strategy}"
            )));
        };
        return select_leaf(
            nodes,
            selected,
            maxplayer,
            minplayer,
            selection,
            max_depth,
            creation_id,
            rng,
            bias,
        );
    }

    select_leaf_using_local_mabs(
        nodes,
        node_index,
        maxplayer,
        minplayer,
        epsilon_l,
        selection,
        max_depth,
        creation_id,
        rng,
        bias,
    )
}

fn select_from_already_sampled_epsilon_greedy(
    nodes: &[NaiveMCTSNode],
    node_index: usize,
    epsilon_g: f32,
    rng: &mut JavaRandom,
) -> usize {
    let node = &nodes[node_index];
    let children = node.base.children.as_ref().expect("children exist");
    if rng.next_float() >= epsilon_g {
        let node_type = node.base.node_type;
        let (&first, rest) = children.split_first().expect("children are non-empty");
        let mut best = first;
        let mut best_evaluation =
            nodes[best].base.accum_evaluation / nodes[best].base.visit_count as f64;
        for &child_index in rest {
            let evaluation = nodes[child_index].base.accum_evaluation
                / nodes[child_index].base.visit_count as f64;
            let better = if node_type == 0 {
                evaluation > best_evaluation
            } else {
                evaluation < best_evaluation
            };
            if better {
                best = child_index;
                best_evaluation = evaluation;
            }
        }
        best
    } else {
        let index = rng.next_int(children.len() as i32) as usize;
        children[index]
    }
}

fn select_from_already_sampled_ucb1(nodes: &[NaiveMCTSNode], node_index: usize, c: f32) -> usize {
    let node = &nodes[node_index];
    let children = node.base.children.as_ref().expect("children exist");
    let node_type = node.base.node_type;
    let evaluation_bound = node.evaluation_bound;
    let two_evaluation_bound = 2.0 * evaluation_bound;
    let c = c as f64;
    let ln_parent_visits = (node.base.visit_count as f64).ln();
    let (&first, rest) = children.split_first().expect("children are non-empty");
    let mut best = first;
    let mut best_score = naive_ucb1_child_score(
        nodes[first].base.accum_evaluation,
        nodes[first].base.visit_count,
        node_type,
        evaluation_bound,
        two_evaluation_bound,
        c,
        ln_parent_visits,
    );
    for &child_index in rest {
        let tmp = naive_ucb1_child_score(
            nodes[child_index].base.accum_evaluation,
            nodes[child_index].base.visit_count,
            node_type,
            evaluation_bound,
            two_evaluation_bound,
            c,
            ln_parent_visits,
        );
        if tmp > best_score {
            best = child_index;
            best_score = tmp;
        }
    }
    best
}

/// `NaiveMCTSNode.selectFromAlreadySampledUCB1` with the parent-derived values
/// hoisted out of the child loop. Arithmetic order is unchanged.
#[inline]
fn naive_ucb1_child_score(
    child_accum_evaluation: f64,
    child_visit_count: i32,
    parent_type: i32,
    evaluation_bound: f64,
    two_evaluation_bound: f64,
    c: f64,
    ln_parent_visits: f64,
) -> f64 {
    let mut exploitation = child_accum_evaluation / child_visit_count as f64;
    let exploration = (ln_parent_visits / child_visit_count as f64).sqrt();
    exploitation = if parent_type == 0 {
        (evaluation_bound + exploitation) / two_evaluation_bound
    } else {
        (evaluation_bound - exploitation) / two_evaluation_bound
    };
    c * exploitation + exploration
}

#[allow(clippy::too_many_arguments)]
fn select_leaf_using_local_mabs(
    nodes: &mut Vec<NaiveMCTSNode>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    epsilon_l: f32,
    selection: LeafSelection,
    max_depth: i32,
    creation_id: i32,
    rng: &mut JavaRandom,
    bias: Option<&dyn UnitActionProbabilityDistribution>,
) -> Result<usize> {
    let node_type = nodes[node_index].base.node_type;
    let force_exploration = nodes[node_index].force_exploration_of_non_sampled_actions;

    let table_len = nodes[node_index]
        .unit_action_table
        .as_ref()
        .expect("leaf with a table")
        .len();
    // Entry distributions are stored back to back in one allocation; entry i
    // occupies `flat[offsets[i]..offsets[i + 1]]`. Values and order match the
    // per-entry `Vec<f64>` distribution arrays used before.
    let mut flat: Vec<f64> = Vec::new();
    let mut offsets: Vec<usize> = Vec::with_capacity(table_len + 1);
    let mut not_sampled_yet: Vec<usize> = Vec::with_capacity(table_len);
    {
        let table = nodes[node_index]
            .unit_action_table
            .as_ref()
            .expect("leaf with a table");
        for (entry_index, entry) in table.iter().enumerate() {
            let nactions = entry.nactions;
            let start = flat.len();
            offsets.push(start);
            flat.resize(start + nactions, 0.0);
            let distribution = &mut flat[start..start + nactions];
            let mut best_index: Option<usize> = None;
            let mut best_evaluation = 0.0f64;
            let mut visits = 0i32;
            let uniform = epsilon_l as f64 / nactions as f64;

            for action_index in 0..nactions {
                let visit_count = entry.visit_count[action_index];
                let evaluation = if visit_count > 0 {
                    entry.accum_evaluation[action_index] / visit_count as f64
                } else {
                    0.0
                };
                let better = match best_index {
                    None => true,
                    Some(_) => {
                        if visits != 0 && visit_count == 0 {
                            true
                        } else if visits != 0 {
                            if node_type == 0 {
                                evaluation > best_evaluation
                            } else {
                                evaluation < best_evaluation
                            }
                        } else {
                            false
                        }
                    }
                };
                if better {
                    best_index = Some(action_index);
                    best_evaluation = evaluation;
                    visits = visit_count;
                }
                distribution[action_index] = match &entry.prior_distribution {
                    Some(prior) => epsilon_l as f64 * prior[action_index],
                    None => uniform,
                };
            }

            let best_index = best_index.expect("at least one action");
            if entry.visit_count[best_index] != 0 {
                distribution[best_index] = match &entry.prior_distribution {
                    Some(prior) => (1.0 - epsilon_l as f64) + epsilon_l as f64 * prior[best_index],
                    None => (1.0 - epsilon_l as f64) + uniform,
                };
            } else {
                // The informed node has no `forceExplorationOfNonSampledActions`
                // flag and always prunes visited actions here.
                let force = entry.prior_distribution.is_some() || force_exploration;
                if force {
                    for (index, count) in entry.visit_count.iter().enumerate() {
                        if *count > 0 {
                            distribution[index] = 0.0;
                        }
                    }
                }
            }

            not_sampled_yet.push(entry_index);
        }
        offsets.push(flat.len());
    }

    let mut pa2 = PlayerAction::new();
    let mut action_code = BigUint::zero();
    pa2.set_resource_usage(nodes[node_index].base_resource_usage.clone());
    // `(unit action table entry, action)` indices of the accepted unit actions,
    // in the same order they are appended to `pa2`.
    let mut parent_action_links: Vec<(u32, u32)> = Vec::with_capacity(table_len);

    while !not_sampled_yet.is_empty() {
        let remove_index = rng.next_int(not_sampled_yet.len() as i32) as usize;
        let entry_index = not_sampled_yet.remove(remove_index);

        let entry = &nodes[node_index]
            .unit_action_table
            .as_ref()
            .expect("leaf with a table")[entry_index];
        let distribution = &flat[offsets[entry_index]..offsets[entry_index + 1]];
        let pgs = nodes[node_index].base.gs.pgs();
        let utt = nodes[node_index].base.gs.utt();

        let mut code = weighted(rng, distribution);
        let mut ua = entry.actions[code].clone();
        let mut r2 = ua.resource_usage(&entry.u, pgs, utt);
        let mut accepted = pa2.resource_usage().consistent_with(&r2, pgs);

        if !accepted {
            // Sample at random, eliminating the actions that have not worked.
            let mut dist_l = distribution.to_vec();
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
                if pa2.resource_usage().consistent_with(&r2, pgs) {
                    accepted = true;
                    break;
                }
            }
        }

        if !accepted {
            // Java catches the exception from an exhausted distribution and
            // simply omits this unit from the sampled player action.
            eprintln!("NaiveMCTSNode: no consistent unit action found for a unit");
            continue;
        }

        if nodes[node_index].base.gs.get_unit(entry.u.id).is_none() {
            eprintln!("Issuing an action to an inexisting unit!!!");
            continue;
        }

        pa2.r.merge(&r2);
        pa2.add_unit_action(entry.u.clone(), ua);
        parent_action_links.push((entry_index as u32, code as u32));
        // Exact in-place `action_code + multipliers[entry_index] * code`.
        action_code.add_product_assign(&nodes[node_index].multipliers[entry_index], code as u32);
    }

    let existing = nodes[node_index].children_map.get(&action_code).copied();
    if let Some(child_index) = existing {
        return select_leaf(
            nodes,
            child_index,
            maxplayer,
            minplayer,
            selection,
            max_depth,
            creation_id,
            rng,
            bias,
        );
    }

    let depth = nodes[node_index].base.depth + 1;
    let bound = nodes[node_index].evaluation_bound;
    let force = nodes[node_index].force_exploration_of_non_sampled_actions;
    let mut issued = pa2.clone();
    let gs2 = nodes[node_index].base.gs.clone_issue(&mut issued);
    let mut child = match bias {
        Some(model) => NaiveMCTSNode::new_informed(
            maxplayer,
            minplayer,
            gs2,
            Some(node_index),
            depth,
            bound,
            creation_id,
            model,
        )?,
        None => NaiveMCTSNode::new(
            maxplayer,
            minplayer,
            gs2,
            Some(node_index),
            depth,
            bound,
            creation_id,
            force,
        )?,
    };
    child.parent_action_links = parent_action_links;
    let child_index = nodes.len();
    nodes.push(child);
    nodes[node_index]
        .base
        .actions
        .as_mut()
        .expect("expanded node has actions")
        .push(issued);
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

/// Fallback for nodes created without recorded action links (e.g. a tree built
/// by hand): reproduces Java's `children.indexOf`/`actions.indexOf` lookup.
fn update_from_parent_action(
    nodes: &mut [NaiveMCTSNode],
    index: usize,
    child_index: usize,
    evaluation: f64,
) {
    let node = &mut nodes[index];
    let Some(children) = node.base.children.as_ref() else {
        return;
    };
    let Some(position) = children.iter().position(|value| *value == child_index) else {
        return;
    };
    let Some(pa) = node
        .base
        .actions
        .as_ref()
        .and_then(|actions| actions.get(position))
    else {
        return;
    };
    let Some(table) = node.unit_action_table.as_mut() else {
        return;
    };
    for (unit, action) in &pa.actions {
        let entry_index = table.iter().position(|entry| entry.u == *unit);
        let Some(entry_index) = entry_index else {
            eprintln!("Could not find Action Table Entry!");
            continue;
        };
        let action_index = table[entry_index]
            .actions
            .iter()
            .position(|candidate| candidate.java_eq(action));
        let Some(action_index) = action_index else {
            eprintln!("Looking for action: {action}");
            eprintln!("Available actions are: ...");
            continue;
        };
        let entry = &mut table[entry_index];
        entry.accum_evaluation[action_index] += evaluation;
        entry.visit_count[action_index] += 1;
    }
}

/// Java's `propagateEvaluation(double, NaiveMCTSNode)`. The leaf itself only
/// receives the evaluation; each ancestor additionally updates the per-unit
/// action table for the joint action leading to `child`.
pub fn propagate_evaluation(nodes: &mut [NaiveMCTSNode], leaf_index: usize, evaluation: f64) {
    let mut current = Some(leaf_index);
    let mut child: Option<usize> = None;
    while let Some(index) = current {
        nodes[index].base.accum_evaluation += evaluation;
        nodes[index].base.visit_count += 1;

        if let Some(child_index) = child {
            if index < child_index {
                // Arena order guarantees the parent was pushed first. Split the
                // slice so the parent's table can be mutated while reading the
                // child's recorded action links without cloning anything.
                let (parents, rest) = nodes.split_at_mut(child_index);
                let links = rest[0].parent_action_links.as_slice();
                if links.is_empty() {
                    update_from_parent_action(parents, index, child_index, evaluation);
                } else if let Some(table) = parents[index].unit_action_table.as_mut() {
                    for &(entry_index, action_index) in links {
                        let entry = &mut table[entry_index as usize];
                        entry.accum_evaluation[action_index as usize] += evaluation;
                        entry.visit_count[action_index as usize] += 1;
                    }
                }
            } else {
                update_from_parent_action(nodes, index, child_index, evaluation);
            }
        }

        child = Some(index);
        current = nodes[index].base.parent;
    }
}

/// Java's `getActionTableEntry`.
pub fn action_table_entry<'a>(
    node: &'a NaiveMCTSNode,
    unit: &Unit,
) -> Option<&'a UnitActionTableEntry> {
    get_action_table_entry(node, unit)
}
