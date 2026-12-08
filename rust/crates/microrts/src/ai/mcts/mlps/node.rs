//! `ai.mcts.mlps.MLPSNode`.

use std::collections::HashMap;

use crate::action::PlayerActionGenerator;
use crate::ai::mcts::naivemcts::node::UnitActionTableEntry;
use crate::ai::mcts::{advance_to_playable, base_resource_usage, MCTSNode};
use crate::error::Result;
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::PlayerAction;

/// Java's `ai.mcts.mlps.MLPSNode`.
pub struct MLPSNode {
    pub base: MCTSNode,
    /// Dead field in Java; preserved for structural parity.
    pub has_more_actions: bool,
    pub move_generator: Option<PlayerActionGenerator>,
    pub children_map: HashMap<i64, usize>,
    pub unit_action_table: Option<Vec<UnitActionTableEntry>>,
    pub ucb_exploration_scores: Vec<Vec<f64>>,
    pub ucb_exploitation_scores: Vec<Vec<f64>>,
    pub evaluation_bound: f64,
    pub max_nactions: i32,
    pub multipliers: Vec<i64>,
}

impl MLPSNode {
    pub fn new(
        maxplayer: i32,
        minplayer: i32,
        gs: GameState,
        parent: Option<usize>,
        depth: i32,
        evaluation_bound: f64,
        creation_id: i32,
    ) -> Result<Self> {
        let mut base = MCTSNode::new(gs, -1, parent, depth);
        base.creation_id = creation_id;
        advance_to_playable(&mut base.gs);

        let mut move_generator = None;
        let mut unit_action_table = None;
        let mut ucb_exploration_scores = Vec::new();
        let mut ucb_exploitation_scores = Vec::new();
        let mut multipliers = Vec::new();
        let mut max_nactions = 0i32;

        if base.gs.winner() != -1 || base.gs.gameover() {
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
                    let choices = generator.choices.clone();
                    move_generator = Some(generator);
                    base.actions = Some(Vec::new());
                    base.children = Some(Vec::new());
                    let mut table = Vec::with_capacity(choices.len());
                    let mut multiplier = 1i64;
                    let mut multipliers_vec = vec![0i64; choices.len()];
                    for (index, (unit, actions)) in choices.into_iter().enumerate() {
                        let nactions = actions.len();
                        if nactions as i32 > max_nactions {
                            max_nactions = nactions as i32;
                        }
                        let entry = UnitActionTableEntry::new(unit, actions);
                        table.push(entry);
                        ucb_exploration_scores.push(vec![0.0; nactions]);
                        ucb_exploitation_scores.push(vec![0.0; nactions]);
                        multipliers_vec[index] = multiplier;
                        // Java `long` arithmetic wraps on overflow.
                        multiplier = multiplier.wrapping_mul(nactions as i64);
                    }
                    unit_action_table = Some(table);
                    multipliers = multipliers_vec;
                }
                None => {
                    base.node_type = -1;
                    eprintln!("MLPSNode: This should not have happened...");
                }
            }
        }

        Ok(Self {
            base,
            has_more_actions: true,
            move_generator,
            children_map: HashMap::new(),
            unit_action_table,
            ucb_exploration_scores,
            ucb_exploitation_scores,
            evaluation_bound,
            max_nactions,
            multipliers,
        })
    }

    /// Java's `actionExploitationValue`.
    pub fn action_exploitation_value(&self, entry: &UnitActionTableEntry, action: usize) -> f64 {
        if entry.visit_count[action] == 0 {
            return 0.0;
        }
        entry.accum_evaluation[action] / entry.visit_count[action] as f64
    }

    /// Java's `explorationValue`.
    pub fn exploration_value(&self, m: i32, n: i32, n_ij: i32) -> f64 {
        if n_ij == 0 {
            return f64::MAX;
        }
        let m = m as f64;
        m * ((m + 1.0) * (n as f64).ln() / n_ij as f64).sqrt()
    }
}

fn select_best_code(
    exploitation: &[f64],
    exploration: &[f64],
    c: f64,
    max_exploration_score: f64,
    allowed: Option<&[usize]>,
) -> Option<usize> {
    let mut code: Option<usize> = None;
    match allowed {
        Some(allowed) => {
            for j in allowed {
                match code {
                    None => code = Some(*j),
                    Some(current) => {
                        let s1 = exploitation[*j] + c * exploration[*j].max(max_exploration_score);
                        let s2 = exploitation[current]
                            + c * exploration[current].max(max_exploration_score);
                        if s1 > s2 {
                            code = Some(*j);
                        }
                    }
                }
            }
        }
        None => {
            for j in 0..exploitation.len() {
                match code {
                    None => code = Some(j),
                    Some(current) => {
                        let s1 = exploitation[j] + c * exploration[j].max(max_exploration_score);
                        let s2 = exploitation[current]
                            + c * exploration[current].max(max_exploration_score);
                        if s1 > s2 {
                            code = Some(j);
                        }
                    }
                }
            }
        }
    }
    code
}

#[allow(clippy::too_many_arguments)]
pub fn select_leaf(
    nodes: &mut Vec<MLPSNode>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    c: f64,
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

    let mut not_sampled_yet_ids: Vec<usize> = Vec::new();
    {
        let node = &mut nodes[node_index];
        let table_len = node.unit_action_table.as_ref().expect("table").len();
        let max_nactions = node.max_nactions;
        let visit_count = node.base.visit_count;
        for entry_index in 0..table_len {
            let nactions = node.unit_action_table.as_ref().expect("table")[entry_index].nactions;
            for action_index in 0..nactions {
                let exploitation = node.action_exploitation_value(
                    &node.unit_action_table.as_ref().expect("table")[entry_index],
                    action_index,
                );
                let exploration = node.exploration_value(
                    max_nactions,
                    visit_count,
                    node.unit_action_table.as_ref().expect("table")[entry_index].visit_count
                        [action_index],
                );
                node.ucb_exploitation_scores[entry_index][action_index] = exploitation;
                node.ucb_exploration_scores[entry_index][action_index] = exploration;
            }
            not_sampled_yet_ids.push(entry_index);
        }
    }

    let base_ru = base_resource_usage(&nodes[node_index].base.gs);
    let mut best_pa: Option<PlayerAction> = None;
    let mut best_action_code: i64 = -1;
    let mut best_accum_ucb_score = 0.0f64;

    for _repeat in 0..10 {
        let mut pa2 = PlayerAction::new();
        let mut action_code = 0i64;
        let mut accum_ucb_score = 0.0f64;
        let mut max_exploration_score = 0.0f64;
        pa2.set_resource_usage(base_ru.clone());
        let mut not_sampled_yet_ids2 = not_sampled_yet_ids.clone();

        while !not_sampled_yet_ids2.is_empty() {
            let remove_index = rng.next_int(not_sampled_yet_ids2.len() as i32) as usize;
            let i = not_sampled_yet_ids2.remove(remove_index);
            let entry_actions_len = nodes[node_index].unit_action_table.as_ref().expect("table")[i]
                .actions
                .len();
            let (mut code, mut accepted);
            {
                let exploitation = &nodes[node_index].ucb_exploitation_scores[i];
                let exploration = &nodes[node_index].ucb_exploration_scores[i];
                let selected =
                    select_best_code(exploitation, exploration, c, max_exploration_score, None);
                let Some(selected) = selected else { continue };
                code = selected;
                let entry = &nodes[node_index].unit_action_table.as_ref().expect("table")[i];
                let pgs = nodes[node_index].base.gs.pgs();
                let utt = nodes[node_index].base.gs.utt();
                let mut ua = entry.actions[code].clone();
                let mut r2 = ua.resource_usage(&entry.u, pgs, utt);
                accepted = pa2.resource_usage().consistent_with(&r2, pgs);

                if !accepted {
                    let mut actions: Vec<usize> = (0..entry_actions_len)
                        .filter(|value| *value != code)
                        .collect();
                    loop {
                        let exploitation = &nodes[node_index].ucb_exploitation_scores[i];
                        let exploration = &nodes[node_index].ucb_exploration_scores[i];
                        let Some(next_code) = select_best_code(
                            exploitation,
                            exploration,
                            c,
                            max_exploration_score,
                            Some(&actions),
                        ) else {
                            break;
                        };
                        code = next_code;
                        if let Some(position) = actions.iter().position(|value| *value == code) {
                            actions.remove(position);
                        }
                        let entry =
                            &nodes[node_index].unit_action_table.as_ref().expect("table")[i];
                        ua = entry.actions[code].clone();
                        r2 = ua.resource_usage(&entry.u, pgs, utt);
                        if pa2.resource_usage().consistent_with(&r2, pgs) {
                            accepted = true;
                            break;
                        }
                        if actions.is_empty() {
                            break;
                        }
                    }
                }

                if !accepted {
                    // Java throws an exception here (caught by the outer
                    // try/catch) and omits the unit from this sample.
                    continue;
                }

                let exploitation = &nodes[node_index].ucb_exploitation_scores[i];
                let exploration = &nodes[node_index].ucb_exploration_scores[i];
                accum_ucb_score += c * exploitation[code];
                max_exploration_score = exploration[code].max(max_exploration_score);
                pa2.r.merge(&r2);
                pa2.add_unit_action(entry.u.clone(), ua);
                action_code = action_code
                    .wrapping_add((code as i64).wrapping_mul(nodes[node_index].multipliers[i]));
            }
        }

        accum_ucb_score += max_exploration_score;
        if best_pa.is_none() || accum_ucb_score > best_accum_ucb_score {
            best_pa = Some(pa2);
            best_accum_ucb_score = accum_ucb_score;
            best_action_code = action_code;
        }
    }

    let existing = nodes[node_index]
        .children_map
        .get(&best_action_code)
        .copied();
    if let Some(child_index) = existing {
        return select_leaf(
            nodes,
            child_index,
            maxplayer,
            minplayer,
            c,
            max_depth,
            creation_id,
            rng,
        );
    }

    let depth = nodes[node_index].base.depth + 1;
    let bound = nodes[node_index].evaluation_bound;
    let mut action = best_pa.unwrap_or_default();
    let gs2 = nodes[node_index].base.gs.clone_issue(&mut action);
    let child = MLPSNode::new(
        maxplayer,
        minplayer,
        gs2,
        Some(node_index),
        depth,
        bound,
        creation_id,
    )?;
    let child_index = nodes.len();
    nodes.push(child);
    nodes[node_index]
        .base
        .actions
        .as_mut()
        .expect("expanded node has actions")
        .push(action);
    nodes[node_index]
        .base
        .children
        .as_mut()
        .expect("expanded node has children")
        .push(child_index);
    nodes[node_index]
        .children_map
        .insert(best_action_code, child_index);
    Ok(child_index)
}

/// Java's `propagateEvaluation(float, MLPSNode)`.
pub fn propagate_evaluation(nodes: &mut [MLPSNode], leaf_index: usize, evaluation: f32) {
    let evaluation = evaluation as f64;
    let mut current = Some(leaf_index);
    let mut child: Option<usize> = None;
    while let Some(index) = current {
        nodes[index].base.accum_evaluation += evaluation;
        nodes[index].base.visit_count += 1;

        if let Some(child_index) = child {
            let Some(children) = nodes[index].base.children.as_ref() else {
                child = Some(index);
                current = nodes[index].base.parent;
                continue;
            };
            let Some(position) = children.iter().position(|value| *value == child_index) else {
                child = Some(index);
                current = nodes[index].base.parent;
                continue;
            };
            let pa = nodes[index]
                .base
                .actions
                .as_ref()
                .and_then(|actions| actions.get(position))
                .cloned();
            if let Some(pa) = pa {
                for (unit, action) in &pa.actions {
                    let Some(entry_index) = nodes[index]
                        .unit_action_table
                        .as_ref()
                        .and_then(|table| table.iter().position(|entry| entry.u == *unit))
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

        child = Some(index);
        current = nodes[index].base.parent;
    }
}
