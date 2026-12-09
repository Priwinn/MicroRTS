//! `ai.CMAB.GuidedA3NWithinMCTSNode`.
//!
//! This is an A3N search node with two extra pieces compared with
//! `NaiveMCTSNode`:
//! - the action generator is [`A3NWithinGenerator`], so only the manager-selected
//!   unit gets the full legal-action list while all other units get script
//!   actions;
//! - leaf selection has a 75% chance of following the first script's joint
//!   action exactly, which is the "guided" part of GRojoA3N.
//!
//! Java quirks preserved:
//! - The guidance joint action is issued without a base `ResourceUsage`, so the
//!   child is built with the script's actions but no accumulated usage.
//! - If the script proposes a unit action that is not in that unit's table, Java
//!   throws `IndexOutOfBoundsException`; this port reports an error instead of
//!   panicking.
//! - The static `MCTSNode.r` is replaced by the controller's seeded RNG; exact
//!   Java random streams are not expected.

use std::collections::HashMap;

use crate::action::{PlayerAction, UnitAction};
use crate::ai::bots::grojoa3n::generator::{A3NWithinGenerator, SharedScripts};
use crate::ai::mcts::node::{BigUint, MCTSNode};
use crate::ai::mcts::{advance_to_playable, base_resource_usage, weighted, weighted_outputs};
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeTable};

#[derive(Clone, Debug)]
pub struct GuidedUnitActionTableEntry {
    pub u: Unit,
    pub nactions: usize,
    pub actions: Vec<UnitAction>,
    pub accum_evaluation: Vec<f64>,
    pub visit_count: Vec<i32>,
}

impl GuidedUnitActionTableEntry {
    fn new(u: Unit, actions: Vec<UnitAction>) -> Self {
        let nactions = actions.len();
        Self {
            u,
            nactions,
            actions,
            accum_evaluation: vec![0.0; nactions],
            visit_count: vec![0; nactions],
        }
    }
}

pub struct GuidedA3NWithinMCTSNode {
    pub base: MCTSNode,
    pub force_exploration_of_non_sampled_actions: bool,
    /// Dead field in Java; kept for structural parity.
    pub has_more_actions: bool,
    pub move_generator: Option<A3NWithinGenerator>,
    pub children_map: HashMap<BigUint, usize>,
    pub unit_action_table: Option<Vec<GuidedUnitActionTableEntry>>,
    pub evaluation_bound: f64,
    pub multipliers: Vec<BigUint>,
    pub utt: UnitTypeTable,
    pub behavior: String,
    pub quantity_units: i32,
    pub abstraction: SharedScripts,
}

impl GuidedA3NWithinMCTSNode {
    pub const E_GREEDY: i32 = 0;
    pub const UCB1: i32 = 1;
    pub const HC: i32 = 2;
    pub const HC_ST: i32 = 3;
    pub const CLUSTER: i32 = 4;
    pub const GA: i32 = 5;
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
        utt: UnitTypeTable,
        behavior: String,
        quantity_units: i32,
        abstraction: SharedScripts,
    ) -> Result<Self> {
        let mut base = MCTSNode::new(gs, -1, parent, depth);
        base.creation_id = creation_id;
        advance_to_playable(&mut base.gs);

        let mut node = GuidedA3NWithinMCTSNode {
            base,
            force_exploration_of_non_sampled_actions,
            has_more_actions: true,
            move_generator: None,
            children_map: HashMap::new(),
            unit_action_table: None,
            evaluation_bound,
            multipliers: Vec::new(),
            utt,
            behavior,
            quantity_units,
            abstraction,
        };

        if node.base.gs.winner() != -1 || node.base.gs.gameover() {
            node.base.node_type = -1;
            return Ok(node);
        }

        let acting = if node.base.gs.can_execute_any_action(maxplayer) {
            Some((maxplayer, 0))
        } else if node.base.gs.can_execute_any_action(minplayer) {
            Some((minplayer, 1))
        } else {
            None
        };
        let Some((acting_player, node_type)) = acting else {
            node.base.node_type = -1;
            eprintln!("NaiveMCTSNode: This should not have happened...");
            return Ok(node);
        };
        node.base.node_type = node_type;

        let generator = {
            let mut scripts = node.abstraction.borrow_mut();
            A3NWithinGenerator::new(
                &node.base.gs,
                acting_player,
                &node.utt,
                &node.behavior,
                node.quantity_units,
                scripts.as_mut_slice(),
            )?
        };
        let choices = generator.get_choices().to_vec();
        let mut multipliers = vec![BigUint::one(); choices.len()];
        let mut base_multiplier = BigUint::one();
        let mut table = Vec::with_capacity(choices.len());
        for (index, (unit, actions)) in choices.into_iter().enumerate() {
            let entry = GuidedUnitActionTableEntry::new(unit, actions);
            multipliers[index] = base_multiplier.clone();
            base_multiplier = base_multiplier.mul_small(entry.nactions as u32);
            table.push(entry);
        }
        node.base.actions = Some(Vec::new());
        node.base.children = Some(Vec::new());
        node.unit_action_table = Some(table);
        node.multipliers = multipliers;
        node.move_generator = Some(generator);
        Ok(node)
    }

    pub fn children_len(&self) -> usize {
        self.base.children.as_ref().map(Vec::len).unwrap_or(0)
    }

    pub fn get_action_table_entry(&self, unit: &Unit) -> Option<&GuidedUnitActionTableEntry> {
        self.unit_action_table
            .as_ref()?
            .iter()
            .find(|entry| entry.u.slot == unit.slot)
    }

    pub fn print_unit_action_table(&self) {
        let Some(table) = &self.unit_action_table else {
            return;
        };
        for entry in table {
            println!("Actions for unit {:?}", entry.u);
            for (index, action) in entry.actions.iter().enumerate() {
                println!(
                    "   {} visited {} with average evaluation {}",
                    action,
                    entry.visit_count[index],
                    entry.accum_evaluation[index] / entry.visit_count[index] as f64
                );
            }
        }
    }
}

fn select_from_already_sampled_epsilon_greedy(
    nodes: &[GuidedA3NWithinMCTSNode],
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
            let replace = match best {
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
            if replace {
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
    nodes: &[GuidedA3NWithinMCTSNode],
    node_index: usize,
    c: f32,
) -> usize {
    let node = &nodes[node_index];
    let children = node.base.children.as_ref().expect("children exist");
    let mut best: Option<usize> = None;
    let mut best_score = 0.0f64;
    for child_index in children {
        let child = &nodes[*child_index];
        let mut exploitation = child.base.average_evaluation();
        let exploration =
            ((node.base.visit_count as f64).ln() / child.base.visit_count as f64).sqrt();
        exploitation = if node.base.node_type == 0 {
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

#[allow(clippy::too_many_arguments)]
pub fn select_leaf(
    nodes: &mut Vec<GuidedA3NWithinMCTSNode>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    epsilon_l: f32,
    epsilon_g: f32,
    epsilon_0: f32,
    global_strategy: i32,
    max_depth: i32,
    creation_id: i32,
    rng: &mut JavaRandom,
) -> Result<usize> {
    if nodes[node_index].unit_action_table.is_none() {
        return Ok(node_index);
    }
    if nodes[node_index].base.depth >= max_depth {
        return Ok(node_index);
    }

    let has_children = nodes[node_index].children_len() > 0;
    if has_children && rng.next_float() >= epsilon_0 {
        let selected = match global_strategy {
            GuidedA3NWithinMCTSNode::E_GREEDY => {
                select_from_already_sampled_epsilon_greedy(nodes, node_index, epsilon_g, rng)
            }
            GuidedA3NWithinMCTSNode::UCB1 => {
                select_from_already_sampled_ucb1(nodes, node_index, GuidedA3NWithinMCTSNode::C)
            }
            other => {
                return Err(Error::Invalid(format!(
                    "Unknown GuidedA3N global strategy {other}"
                )))
            }
        };
        return select_leaf(
            nodes,
            selected,
            maxplayer,
            minplayer,
            epsilon_l,
            epsilon_g,
            epsilon_0,
            global_strategy,
            max_depth,
            creation_id,
            rng,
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
        global_strategy,
        max_depth,
        creation_id,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
fn select_leaf_using_local_mabs(
    nodes: &mut Vec<GuidedA3NWithinMCTSNode>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    epsilon_l: f32,
    epsilon_g: f32,
    epsilon_0: f32,
    global_strategy: i32,
    max_depth: i32,
    creation_id: i32,
    rng: &mut JavaRandom,
) -> Result<usize> {
    let node_type = nodes[node_index].base.node_type;
    let force_exploration = nodes[node_index].force_exploration_of_non_sampled_actions;

    if nodes[node_index].children_len() == 0 || rng.next_float() < 0.75 {
        // Script-guided branch.
        let acting_player = if maxplayer == 0 {
            node_type
        } else {
            1 - node_type
        };
        let guidance = {
            // `get_action` takes the state by reference, so query the script
            // against the node's state directly instead of cloning the whole
            // GameState for every guided selection.
            let node = &nodes[node_index];
            let mut scripts = node.abstraction.borrow_mut();
            let script = scripts.first_mut().ok_or_else(|| {
                Error::Invalid("GuidedA3NWithinMCTSNode: script portfolio is empty".to_string())
            })?;
            script.get_action(acting_player, &node.base.gs)?
        };
        let mut pa2 = PlayerAction::new();
        let mut action_code = BigUint::zero();
        {
            let table = nodes[node_index]
                .unit_action_table
                .as_ref()
                .expect("guided node has a table");
            for (unit, guidance_action) in &guidance.actions {
                let Some(entry_index) = table.iter().position(|entry| entry.u.id == unit.id) else {
                    // Java skips actions whose unit is not in the table.
                    continue;
                };
                let entry = &table[entry_index];
                let Some(code) = entry
                    .actions
                    .iter()
                    .position(|action| action.java_eq(guidance_action))
                else {
                    return Err(Error::Invalid(format!(
                        "GuidedA3NWithinMCTSNode: script action {guidance_action} for unit {} is not in its table",
                        unit.id
                    )));
                };
                pa2.add_unit_action(entry.u.clone(), entry.actions[code].clone());
                action_code = action_code
                    .add(&nodes[node_index].multipliers[entry_index].mul_small(code as u32));
            }
        }

        if let Some(child_index) = nodes[node_index].children_map.get(&action_code).copied() {
            return select_leaf(
                nodes,
                child_index,
                maxplayer,
                minplayer,
                epsilon_l,
                epsilon_g,
                epsilon_0,
                global_strategy,
                max_depth,
                creation_id,
                rng,
            );
        }
        return create_child(
            nodes,
            node_index,
            maxplayer,
            minplayer,
            pa2,
            action_code,
            creation_id,
        );
    }

    // Local MAB branch.
    let mut distributions: Vec<Vec<f64>> = Vec::new();
    let mut not_sampled_yet: Vec<usize> = Vec::new();
    {
        let table = nodes[node_index]
            .unit_action_table
            .as_ref()
            .expect("guided node has a table");
        for (entry_index, entry) in table.iter().enumerate() {
            let nactions = entry.nactions;
            let mut distribution = vec![0.0f64; nactions];
            let mut best_index: Option<usize> = None;
            let mut best_evaluation = 0.0f64;
            let mut visits = 0i32;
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
                distribution[action_index] = epsilon_l as f64 / nactions as f64;
            }
            let best_index = best_index.expect("at least one action");
            if entry.visit_count[best_index] != 0 {
                distribution[best_index] =
                    1.0 - epsilon_l as f64 + epsilon_l as f64 / nactions as f64;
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
    let (action_code, existing) = {
        let node = &nodes[node_index];
        let table = node.unit_action_table.as_ref().expect("table");
        pa2.set_resource_usage(base_resource_usage(&node.base.gs));

        let mut action_code = BigUint::zero();
        while !not_sampled_yet.is_empty() {
            let remove_index = rng.next_int(not_sampled_yet.len() as i32) as usize;
            let entry_index = not_sampled_yet.remove(remove_index);
            let entry = &table[entry_index];
            let distribution = &distributions[entry_index];
            let multiplier = &node.multipliers[entry_index];
            let mut code = weighted(rng, distribution);
            let mut unit_action = entry.actions[code].clone();
            let pgs = node.base.gs.pgs();
            let utt = node.base.gs.utt();
            let mut usage = unit_action.resource_usage(&entry.u, pgs, utt);
            let mut accepted = pa2.resource_usage().consistent_with(&usage, pgs);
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
                    unit_action = entry.actions[code].clone();
                    usage = unit_action.resource_usage(&entry.u, pgs, utt);
                    if pa2.resource_usage().consistent_with(&usage, pgs) {
                        accepted = true;
                        break;
                    }
                }
            }
            if !accepted {
                // Java catches the exception raised when the distribution is
                // exhausted and silently omits this unit.
                continue;
            }
            if node.base.gs.get_unit(entry.u.id).is_none() {
                return Err(Error::Invalid(
                    "GuidedA3NWithinMCTSNode: issuing an action to an inexistent unit!"
                        .to_string(),
                ));
            }
            pa2.r.merge(&usage);
            pa2.add_unit_action(entry.u.clone(), unit_action);
            action_code = action_code.add(&multiplier.mul_small(code as u32));
        }
        let existing = node.children_map.get(&action_code).copied();
        (action_code, existing)
    };

    if let Some(child_index) = existing {
        return select_leaf(
            nodes,
            child_index,
            maxplayer,
            minplayer,
            epsilon_l,
            epsilon_g,
            epsilon_0,
            global_strategy,
            max_depth,
            creation_id,
            rng,
        );
    }
    create_child(
        nodes,
        node_index,
        maxplayer,
        minplayer,
        pa2,
        action_code,
        creation_id,
    )
}

#[allow(clippy::too_many_arguments)]
fn create_child(
    nodes: &mut Vec<GuidedA3NWithinMCTSNode>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    mut issued: PlayerAction,
    action_code: BigUint,
    creation_id: i32,
) -> Result<usize> {
    // Java's `cloneIssue` calls `issue`, which assigns a cancelled replacement
    // to a *local* `Pair` and never writes it back into the `PlayerAction`
    // stored in `actions`. Rust's core `issue` mutates the action in place, so
    // keep the original list entry for propagation parity.
    let stored_action = issued.clone();
    let gs2 = nodes[node_index].base.gs.clone_issue(&mut issued);
    let depth = nodes[node_index].base.depth + 1;
    let bound = nodes[node_index].evaluation_bound;
    let force = nodes[node_index].force_exploration_of_non_sampled_actions;
    let utt = nodes[node_index].utt.clone();
    let behavior = nodes[node_index].behavior.clone();
    let quantity_units = nodes[node_index].quantity_units;
    let abstraction = nodes[node_index].abstraction.clone();
    let child = GuidedA3NWithinMCTSNode::new(
        maxplayer,
        minplayer,
        gs2,
        Some(node_index),
        depth,
        bound,
        creation_id,
        force,
        utt,
        behavior,
        quantity_units,
        abstraction,
    )?;
    let child_index = nodes.len();
    nodes.push(child);
    nodes[node_index]
        .base
        .actions
        .as_mut()
        .expect("expanded node has actions")
        .push(stored_action);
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

/// Java's `propagateEvaluation(double, GuidedA3NWithinMCTSNode)`.
pub fn propagate_evaluation(
    nodes: &mut [GuidedA3NWithinMCTSNode],
    leaf_index: usize,
    evaluation: f64,
) {
    let mut current = Some(leaf_index);
    let mut child: Option<usize> = None;
    while let Some(index) = current {
        nodes[index].base.accum_evaluation += evaluation;
        nodes[index].base.visit_count += 1;

        if let Some(child_index) = child {
            let position = nodes[index]
                .base
                .children
                .as_ref()
                .and_then(|children| children.iter().position(|value| *value == child_index));
            if let Some(position) = position {
                let pa = nodes[index]
                    .base
                    .actions
                    .as_ref()
                    .and_then(|actions| actions.get(position))
                    .cloned();
                if let Some(pa) = pa {
                    for (unit, action) in &pa.actions {
                        let Some(entry_index) =
                            nodes[index].unit_action_table.as_ref().and_then(|table| {
                                table.iter().position(|entry| entry.u.slot == unit.slot)
                            })
                        else {
                            eprintln!("Could not find Action Table Entry!");
                            continue;
                        };
                        let action_index = nodes[index]
                            .unit_action_table
                            .as_ref()
                            .expect("entry exists")
                            .get(entry_index)
                            .and_then(|entry| {
                                entry
                                    .actions
                                    .iter()
                                    .position(|candidate| candidate.java_eq(action))
                            });
                        let Some(action_index) = action_index else {
                            eprintln!("Looking for action: {action}");
                            continue;
                        };
                        let entry = &mut nodes[index]
                            .unit_action_table
                            .as_mut()
                            .expect("entry exists")[entry_index];
                        entry.accum_evaluation[action_index] += evaluation;
                        entry.visit_count[action_index] += 1;
                    }
                }
            }
        }

        child = Some(index);
        current = nodes[index].base.parent;
    }
}
