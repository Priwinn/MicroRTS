//! `ai.mcts.mlps.MLPSNode`.
//!
//! The faithful node keeps Java's ten-attempt joint-action sampler. The
//! `MLPSMCTSFixed` path only prefers complete samples and runs
//! [`complete_partial_action`] when all ten attempts omitted one or more units.

use std::collections::HashMap;

use crate::action::PlayerActionGenerator;
use crate::ai::mcts::naivemcts::node::UnitActionTableEntry;
use crate::ai::mcts::{advance_to_playable, is_game_over, MctsFixes, MCTSNode};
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
    /// `(unit action table entry, action)` indices in the parent for the joint
    /// action that produced this node. Equivalent to Java's
    /// `children.indexOf`/`actions.indexOf` searches during propagation.
    pub parent_action_links: Vec<(u32, u32)>,
    /// `GameState.getResourceUsage()` for this node's immutable state.
    pub base_resource_usage: crate::action::ResourceUsage,
    pub fixes: MctsFixes,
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
        Self::new_with_fixes(
            maxplayer,
            minplayer,
            gs,
            parent,
            depth,
            evaluation_bound,
            creation_id,
            MctsFixes::FAITHFUL,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_fixes(
        maxplayer: i32,
        minplayer: i32,
        gs: GameState,
        parent: Option<usize>,
        depth: i32,
        evaluation_bound: f64,
        creation_id: i32,
        fixes: MctsFixes,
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
        let mut base_resource_usage = crate::action::ResourceUsage::default();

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
                    base_resource_usage = generator.base_ru.clone();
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
            parent_action_links: Vec::new(),
            base_resource_usage,
            fixes,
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
    let score = |j: usize| exploitation[j] + c * exploration[j].max(max_exploration_score);
    match allowed {
        Some(allowed) => {
            let (&first, rest) = allowed.split_first()?;
            let mut code = first;
            let mut best_score = score(first);
            for &j in rest {
                let s = score(j);
                if s > best_score {
                    code = j;
                    best_score = s;
                }
            }
            Some(code)
        }
        None => {
            if exploitation.is_empty() {
                return None;
            }
            let mut code = 0usize;
            let mut best_score = score(0);
            for j in 1..exploitation.len() {
                let s = score(j);
                if s > best_score {
                    code = j;
                    best_score = s;
                }
            }
            Some(code)
        }
    }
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
    select_leaf_with_fixes(
        nodes,
        node_index,
        maxplayer,
        minplayer,
        c,
        max_depth,
        creation_id,
        rng,
        MctsFixes::FAITHFUL,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn select_leaf_with_fixes(
    nodes: &mut Vec<MLPSNode>,
    node_index: usize,
    maxplayer: i32,
    minplayer: i32,
    c: f64,
    max_depth: i32,
    creation_id: i32,
    rng: &mut JavaRandom,
    fixes: MctsFixes,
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
        let max_nactions = node.max_nactions;
        // Java computes `Math.log(node.visit_count)` for every action; it is the
        // same value within this node visit, so hoist it (bit-identical).
        let ln_visit_count = (node.base.visit_count as f64).ln();
        let m = max_nactions as f64;
        let table = node.unit_action_table.as_ref().expect("table");
        let exploitation_scores = &mut node.ucb_exploitation_scores;
        let exploration_scores = &mut node.ucb_exploration_scores;
        for (entry_index, entry) in table.iter().enumerate() {
            let nactions = entry.nactions;
            for action_index in 0..nactions {
                let n_ij = entry.visit_count[action_index];
                let exploitation = if n_ij == 0 {
                    0.0
                } else {
                    entry.accum_evaluation[action_index] / n_ij as f64
                };
                let exploration = if n_ij == 0 {
                    f64::MAX
                } else {
                    m * ((m + 1.0) * ln_visit_count / n_ij as f64).sqrt()
                };
                exploitation_scores[entry_index][action_index] = exploitation;
                exploration_scores[entry_index][action_index] = exploration;
            }
            not_sampled_yet_ids.push(entry_index);
        }
    }

    let table_len = not_sampled_yet_ids.len();
    let base_ru = nodes[node_index].base_resource_usage.clone();
    let mut best_pa = PlayerAction::new();
    let mut have_best = false;
    let mut best_action_code: i64 = -1;
    let mut best_accum_ucb_score = 0.0f64;
    let mut best_links: Vec<(u32, u32)> = Vec::new();
    let mut not_sampled_yet_ids2: Vec<usize> = Vec::with_capacity(not_sampled_yet_ids.len());
    let mut fallback_actions: Vec<usize> = Vec::new();
    let mut sample_links: Vec<(u32, u32)> = Vec::with_capacity(not_sampled_yet_ids.len());
    // Reused across the ten samples; the winning sample is swapped out, so no
    // sample is ever allocated twice.
    let mut pa2 = PlayerAction::new();

    for _repeat in 0..10 {
        let mut action_code = 0i64;
        let mut accum_ucb_score = 0.0f64;
        let mut max_exploration_score = 0.0f64;
        pa2.actions.clear();
        pa2.set_resource_usage(base_ru.clone());
        not_sampled_yet_ids2.clear();
        not_sampled_yet_ids2.extend_from_slice(&not_sampled_yet_ids);
        sample_links.clear();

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
                    fallback_actions.clear();
                    fallback_actions.extend((0..entry_actions_len).filter(|value| *value != code));
                    loop {
                        let exploitation = &nodes[node_index].ucb_exploitation_scores[i];
                        let exploration = &nodes[node_index].ucb_exploration_scores[i];
                        let Some(next_code) = select_best_code(
                            exploitation,
                            exploration,
                            c,
                            max_exploration_score,
                            Some(&fallback_actions),
                        ) else {
                            break;
                        };
                        code = next_code;
                        if let Some(position) =
                            fallback_actions.iter().position(|value| *value == code)
                        {
                            fallback_actions.remove(position);
                        }
                        let entry =
                            &nodes[node_index].unit_action_table.as_ref().expect("table")[i];
                        ua = entry.actions[code].clone();
                        r2 = ua.resource_usage(&entry.u, pgs, utt);
                        if pa2.resource_usage().consistent_with(&r2, pgs) {
                            accepted = true;
                            break;
                        }
                        if fallback_actions.is_empty() {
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
                sample_links.push((i as u32, code as u32));
                action_code = action_code
                    .wrapping_add((code as i64).wrapping_mul(nodes[node_index].multipliers[i]));
            }
        }

        accum_ucb_score += max_exploration_score;
        let complete = sample_links.len() == table_len;
        let better = if !have_best {
            true
        } else if fixes.mlps_sampling {
            // A complete sample always beats an incomplete one. Among samples
            // of the same completeness, keep Java's score comparison.
            let best_complete = best_links.len() == table_len;
            (complete && !best_complete)
                || (complete == best_complete && accum_ucb_score > best_accum_ucb_score)
        } else {
            accum_ucb_score > best_accum_ucb_score
        };
        if better {
            // Keep the winning sample without an extra allocation: the next
            // repeat clears and rebuilds `pa2` from scratch anyway.
            std::mem::swap(&mut best_pa, &mut pa2);
            have_best = true;
            best_accum_ucb_score = accum_ucb_score;
            best_action_code = action_code;
            best_links.clear();
            best_links.extend_from_slice(&sample_links);
        }
    }

    if fixes.mlps_sampling && best_links.len() < table_len {
        // The capped ten-sample loop can omit a unit when every sampled
        // candidate for it conflicts. Complete the best sample greedily so a
        // legal unit action is not silently dropped.
        let mut completed_pa = best_pa.clone();
        let mut completed_links = best_links.clone();
        if complete_partial_action(
            &nodes[node_index],
            &mut completed_pa,
            &mut completed_links,
            &mut best_action_code,
            c,
        ) {
            best_pa = completed_pa;
            best_links = completed_links;
        }
    }

    let existing = nodes[node_index]
        .children_map
        .get(&best_action_code)
        .copied();
    if let Some(child_index) = existing {
        return select_leaf_with_fixes(
            nodes,
            child_index,
            maxplayer,
            minplayer,
            c,
            max_depth,
            creation_id,
            rng,
            fixes,
        );
    }

    let depth = nodes[node_index].base.depth + 1;
    let bound = nodes[node_index].evaluation_bound;
    let mut action = best_pa;
    let gs2 = nodes[node_index].base.gs.clone_issue(&mut action);
    let mut child = MLPSNode::new_with_fixes(
        maxplayer,
        minplayer,
        gs2,
        Some(node_index),
        depth,
        bound,
        creation_id,
        fixes,
    )?;
    child.parent_action_links = best_links;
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

/// Deterministically completes a partial MLPS sample.
///
/// `links` records the `(unit action table entry, action)` pairs already in
/// `pa`. Every remaining entry receives its highest-scoring action that is
/// consistent with the actions already chosen. Returns `false` if no consistent
/// action exists for some entry (i.e. no complete legal joint action can be
/// built from the table).
pub fn complete_partial_action(
    node: &MLPSNode,
    pa: &mut PlayerAction,
    links: &mut Vec<(u32, u32)>,
    action_code: &mut i64,
    c: f64,
) -> bool {
    let Some(table) = node.unit_action_table.as_ref() else {
        return false;
    };
    let pgs = node.base.gs.pgs();
    let utt = node.base.gs.utt();
    let mut assigned = vec![false; table.len()];
    for &(entry_index, _) in links.iter() {
        if let Some(slot) = assigned.get_mut(entry_index as usize) {
            *slot = true;
        }
    }

    for (entry_index, entry) in table.iter().enumerate() {
        if assigned[entry_index] {
            continue;
        }
        let mut chosen: Option<(usize, crate::action::ResourceUsage, f64)> = None;
        for code in 0..entry.nactions {
            let candidate = &entry.actions[code];
            let usage = candidate.resource_usage(&entry.u, pgs, utt);
            if !pa.resource_usage().consistent_with(&usage, pgs) {
                continue;
            }
            let exploitation = node
                .ucb_exploitation_scores
                .get(entry_index)
                .and_then(|scores| scores.get(code))
                .copied()
                .unwrap_or(0.0);
            let exploration = node
                .ucb_exploration_scores
                .get(entry_index)
                .and_then(|scores| scores.get(code))
                .copied()
                .unwrap_or(0.0);
            let score = exploitation + c * exploration;
            if chosen
                .as_ref()
                .map_or(true, |(_, _, best)| score > *best)
            {
                chosen = Some((code, usage, score));
            }
        }
        let Some((code, usage, _)) = chosen else {
            return false;
        };
        pa.r.merge(&usage);
        pa.add_unit_action(entry.u.clone(), entry.actions[code].clone());
        links.push((entry_index as u32, code as u32));
        *action_code = (*action_code)
            .wrapping_add((code as i64).wrapping_mul(node.multipliers[entry_index]));
        assigned[entry_index] = true;
    }
    true
}

/// Fallback for nodes created without recorded action links: reproduces Java's
/// `children.indexOf`/`actions.indexOf` lookup.
fn update_from_parent_action(
    nodes: &mut [MLPSNode],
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
            continue;
        };
        let entry = &mut table[entry_index];
        entry.accum_evaluation[action_index] += evaluation;
        entry.visit_count[action_index] += 1;
    }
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
            if index < child_index {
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
