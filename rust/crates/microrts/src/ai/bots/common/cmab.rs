//! `ai.competition.capivara` â€” asymmetric CMAB-MCTS node and action generator.
//!
//! MixedBot and Izanagi both use `CmabAssymetricMCTSNode`,
//! `CmabAssymetricGenerator` and `CmabAssymetricUnitActionTableEntry` from
//! `ai.competition.capivara` (the MixedBot jar only changes the package
//! prefix). The two ports had separate copies; this is the shared
//! implementation.
//!
//! The generator splits a player's units in two groups:
//!
//! 1. units selected by the asymmetric manager ([`super::manager`]), which get
//!    their full legal `Unit.getUnitActions` list;
//! 2. every other ready unit, which only gets the actions proposed by the
//!    script portfolio.
//!
//! # Port differences kept explicit
//!
//! [`CmabQuirks`] carries the five representation/edge-case choices where the
//! two Rust ports intentionally differ. Everything else follows the Java node:
//!
//! * `selectLeafUsingLocalMABs` gives the first unsampled action of each unit
//!   absolute priority and, with `forceExplorationOfNonSampledActions`, zeroes
//!   the weights of all visited actions.
//! * If no consistent action can be sampled for a unit (the Java `catch` in the
//!   sampling loop), the unit is omitted from the joint action and contributes
//!   code 0 to the action key.
//! * `propagateEvaluation(evaluation, null)` does not update the leaf's own
//!   action table.
//! * `getMostVisitedActionIdx` picks the most visited child, first on ties.
//!
//! Java's `BigInteger` action code is replaced by [`BigUint`], which has the
//! same exact mixed-radix deduplication semantics (including the 0 contribution
//! of skipped units). Java's `HashSet<UnitAction>` is represented by insertion
//! order; seeded runs stay reproducible.
//!
//! Safety deviations: Java would throw `NullPointerException` /
//! `IndexOutOfBoundsException` for a missing table entry or action during
//! propagation, and an `Error` for an action referencing a dead unit. The
//! shared implementation skips those entries instead. The reachable paths are
//! identical.

use std::collections::HashMap;

use crate::action::{PlayerAction, UnitAction};
use crate::ai::bots::common::manager::manager_by_name;
use crate::ai::mcts::{base_resource_usage, weighted, weighted_outputs, BigUint};
use crate::ai::AI;
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeTable};

pub const E_GREEDY: i32 = 0;
pub const UCB1: i32 = 1;
pub const UCB_C: f64 = 0.05;

/// Per-port edge-case choices that must not change behavior.
#[derive(Clone, Copy, Debug)]
pub struct CmabQuirks {
    /// Divide `epsilon_l` in `f32` before widening, as MixedBot's port does.
    /// Izanagi divides in `f64`.
    pub epsilon_l_in_f32: bool,
    /// Store the action *after* `cloneIssue` mutation in the parent's action
    /// list (Izanagi). MixedBot stores the pre-issue action, which is what Java
    /// does.
    pub store_issued_action: bool,
    /// Keep `None` entries for scripts that did not propose an action for a
    /// unit (Izanagi). MixedBot drops them.
    pub keep_missing_script_actions: bool,
    /// Report an error instead of a leaf when the advanced state has no player
    /// that can act (MixedBot's port). Java and Izanagi mark a leaf.
    pub error_when_no_player_can_act: bool,
    /// Report an error when a sampled action references a unit that is no
    /// longer in the node's state (Izanagi's port). MixedBot skips it.
    pub error_on_missing_unit: bool,
    /// Corrected mode for the `*Fixed` variants: never divide by zero in UCB1
    /// or the statistics string, and never return a child that has not been
    /// visited at least once.
    pub safe_edge_cases: bool,
}

impl Default for CmabQuirks {
    /// Izanagi's port choices.
    fn default() -> Self {
        Self {
            epsilon_l_in_f32: false,
            store_issued_action: true,
            keep_missing_script_actions: true,
            error_when_no_player_can_act: false,
            error_on_missing_unit: true,
            safe_edge_cases: false,
        }
    }
}

impl CmabQuirks {
    /// MixedBot's port choices.
    pub fn mixedbot() -> Self {
        Self {
            epsilon_l_in_f32: true,
            store_issued_action: false,
            keep_missing_script_actions: false,
            error_when_no_player_can_act: true,
            error_on_missing_unit: false,
            safe_edge_cases: false,
        }
    }

    /// Corrected edge-case handling, layered on top of either port's
    /// representation choices.
    pub fn with_safe_edge_cases(mut self) -> Self {
        self.safe_edge_cases = true;
        self
    }

    fn epsilon_distribution(&self, epsilon_l: f32, nactions: usize) -> f64 {
        if self.epsilon_l_in_f32 {
            (epsilon_l / nactions as f32) as f64
        } else {
            epsilon_l as f64 / nactions as f64
        }
    }

    fn best_action_mass(&self, epsilon_l: f32, nactions: usize) -> f64 {
        if self.epsilon_l_in_f32 {
            (1.0 - epsilon_l + epsilon_l / nactions as f32) as f64
        } else {
            (1.0 - epsilon_l as f64) + epsilon_l as f64 / nactions as f64
        }
    }
}

/// Data every node needs to build its action table.
#[derive(Clone, Debug)]
pub struct CmabTreeParams {
    /// Fixed unit type table, or `None` to use the game state's table.
    pub utt: Option<UnitTypeTable>,
    pub behavior: String,
    pub qtd_units: i32,
    pub quirks: CmabQuirks,
}

/// Unit equality for Java's `HashSet<UnitAction>`.
pub fn unit_action_eq(a: &UnitAction, b: &UnitAction) -> bool {
    a.java_eq(b)
}

/// `CmabAssymetricUnitActionTableEntry`.
#[derive(Clone, Debug)]
pub struct CmabUnitActionTableEntry {
    pub u: Unit,
    pub nactions: usize,
    pub actions: Vec<Option<UnitAction>>,
    pub accum_evaluation: Vec<f64>,
    pub visit_count: Vec<i32>,
}

impl CmabUnitActionTableEntry {
    pub fn new(u: Unit, actions: Vec<Option<UnitAction>>) -> Self {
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

/// `CmabAssymetricGenerator`.
#[derive(Clone, Debug)]
pub struct CmabAssymetricGenerator {
    pub choices: Vec<(Unit, Vec<Option<UnitAction>>)>,
    size: i64,
}

impl CmabAssymetricGenerator {
    pub fn new(
        gs: &GameState,
        player: i32,
        utt: Option<&UnitTypeTable>,
        behavior: &str,
        qtd_units: i32,
        scripts: &mut [Box<dyn AI>],
        keep_missing_script_actions: bool,
    ) -> Result<Self> {
        let utt = utt.unwrap_or_else(|| gs.utt());
        let mut manager =
            manager_by_name(behavior, player, qtd_units.max(0) as usize).map_err(|_| {
                Error::Unsupported(format!(
                    "CmabAssymetricGenerator: unsupported manager '{behavior}'"
                ))
            })?;
        let mut controlled = Vec::new();
        manager.control_units_for_ab(gs, &mut controlled);

        let mut generator = Self {
            choices: Vec::new(),
            size: 1,
        };

        for unit in &controlled {
            if unit.player == player && gs.get_action_assignment(unit).is_none() {
                let actions: Vec<Option<UnitAction>> = unit
                    .get_unit_actions(gs.pgs(), utt, 10)
                    .into_iter()
                    .map(Some)
                    .collect();
                generator.push_choice(unit.clone(), actions);
            }
        }

        // `script.getAction` mutates the script state and is shared by all tree
        // nodes, exactly like the Java generator.
        let mut player_actions: Vec<PlayerAction> = Vec::with_capacity(scripts.len());
        for script in scripts.iter_mut() {
            player_actions.push(script.get_action(player, gs)?);
        }

        for unit in gs.get_units() {
            if unit.player != player
                || controlled.iter().any(|u| u.id == unit.id)
                || gs.get_action_assignment(unit).is_some()
            {
                continue;
            }
            let mut actions: Vec<Option<UnitAction>> = Vec::new();
            for player_action in &player_actions {
                let action = player_action.get_action(unit).cloned();
                if keep_missing_script_actions {
                    if !actions.contains(&action) {
                        actions.push(action);
                    }
                } else if let Some(action) = action {
                    if !actions
                        .iter()
                        .any(|existing| existing.as_ref().is_some_and(|e| e.java_eq(&action)))
                    {
                        actions.push(Some(action));
                    }
                }
            }
            if !actions.is_empty() {
                generator.push_choice(unit.clone(), actions);
            }
        }

        if generator.choices.is_empty() {
            return Err(Error::Invalid(format!(
                "CmabAssymetricGenerator: no units can execute actions (status: {}, {})",
                gs.can_execute_any_action(0),
                gs.can_execute_any_action(1)
            )));
        }
        Ok(generator)
    }

    fn push_choice(&mut self, unit: Unit, actions: Vec<Option<UnitAction>>) {
        let count = actions.len() as i64;
        if count == 0 {
            return;
        }
        if i64::MAX / self.size <= count {
            self.size = i64::MAX;
        } else {
            self.size *= count;
        }
        self.choices.push((unit, actions));
    }

    pub fn size(&self) -> i64 {
        self.size
    }

    pub fn get_size(&self) -> i64 {
        self.size
    }

    pub fn get_choices(&self) -> &[(Unit, Vec<Option<UnitAction>>)] {
        &self.choices
    }
}

/// One `CmabAssymetricMCTSNode` in the arena.
pub struct CmabAssymetricMCTSNode {
    pub node_type: i32,
    pub parent: Option<usize>,
    pub gs: GameState,
    pub depth: i32,
    pub actions: Vec<PlayerAction>,
    pub children: Vec<usize>,
    pub children_map: HashMap<BigUint, usize>,
    pub unit_action_table: Option<Vec<CmabUnitActionTableEntry>>,
    pub evaluation_bound: f64,
    pub force_exploration: bool,
    pub accum_evaluation: f64,
    pub visit_count: i32,
    pub creation_id: i32,
    pub multipliers: Vec<BigUint>,
    pub move_generator: Option<CmabAssymetricGenerator>,
    pub quirks: CmabQuirks,
}

impl CmabAssymetricMCTSNode {
    pub fn average(&self) -> f64 {
        self.accum_evaluation / self.visit_count as f64
    }

    /// Average evaluation without the `0 / 0` NaN produced by an unvisited
    /// node. Used by the corrected edge-case mode.
    pub fn average_safe(&self) -> f64 {
        if self.visit_count > 0 {
            self.accum_evaluation / self.visit_count as f64
        } else {
            0.0
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params: &CmabTreeParams,
        maxplayer: i32,
        minplayer: i32,
        mut gs: GameState,
        parent: Option<usize>,
        depth: i32,
        evaluation_bound: f64,
        creation_id: i32,
        force_exploration: bool,
        scripts: &mut [Box<dyn AI>],
    ) -> Result<Self> {
        while gs.winner() == -1
            && !gs.gameover()
            && !gs.can_execute_any_action(maxplayer)
            && !gs.can_execute_any_action(minplayer)
        {
            gs.cycle()?;
        }
        let mut node = Self {
            node_type: -1,
            parent,
            gs,
            depth,
            actions: Vec::new(),
            children: Vec::new(),
            children_map: HashMap::new(),
            unit_action_table: None,
            evaluation_bound,
            force_exploration,
            accum_evaluation: 0.0,
            visit_count: 0,
            creation_id,
            multipliers: Vec::new(),
            move_generator: None,
            quirks: params.quirks,
        };
        if node.gs.winner() != -1 || node.gs.gameover() {
            node.node_type = -1;
        } else if node.gs.can_execute_any_action(maxplayer) {
            node.node_type = 0;
            node.build_table(maxplayer, params, scripts)?;
        } else if node.gs.can_execute_any_action(minplayer) {
            node.node_type = 1;
            node.build_table(minplayer, params, scripts)?;
        } else if params.quirks.error_when_no_player_can_act {
            return Err(Error::Invalid(
                "CmabAssymetricMCTSNode: no player can execute an action".to_string(),
            ));
        } else {
            // Java prints a warning and keeps the node as a leaf.
            node.node_type = -1;
            eprintln!("CmabAssymetricMCTSNode: This should not have happened...");
        }
        Ok(node)
    }

    fn build_table(
        &mut self,
        player: i32,
        params: &CmabTreeParams,
        scripts: &mut [Box<dyn AI>],
    ) -> Result<()> {
        let generator = CmabAssymetricGenerator::new(
            &self.gs,
            player,
            params.utt.as_ref(),
            &params.behavior,
            params.qtd_units,
            scripts,
            params.quirks.keep_missing_script_actions,
        )?;
        self.install_generator(generator);
        Ok(())
    }

    fn install_generator(&mut self, mut generator: CmabAssymetricGenerator) {
        let mut multipliers = vec![BigUint::one(); generator.choices.len()];
        let mut base_multiplier = BigUint::one();
        for (index, (_, actions)) in generator.choices.iter().enumerate() {
            multipliers[index] = base_multiplier.clone();
            base_multiplier = base_multiplier.mul_small(actions.len() as u32);
        }
        // Move the choices into the table instead of deep-copying every unit
        // and action list. The stored generator is only queried for its size.
        let choices = std::mem::take(&mut generator.choices);
        let table = choices
            .into_iter()
            .map(|(unit, actions)| CmabUnitActionTableEntry::new(unit, actions))
            .collect();
        self.unit_action_table = Some(table);
        self.multipliers = multipliers;
        self.move_generator = Some(generator);
    }
}

#[allow(clippy::too_many_arguments)]
fn select_from_already_sampled_e_greedy(
    nodes: &[CmabAssymetricMCTSNode],
    index: usize,
    epsilon_g: f32,
    rng: &mut JavaRandom,
) -> Option<usize> {
    let node = &nodes[index];
    let safe = node.quirks.safe_edge_cases;
    if rng.next_float() >= epsilon_g {
        let mut best: Option<usize> = None;
        for &child in &node.children {
            let child_node = &nodes[child];
            if safe && child_node.visit_count == 0 {
                continue;
            }
            let child_average = if safe {
                child_node.average_safe()
            } else {
                child_node.average()
            };
            let is_better = match best {
                None => true,
                Some(best_index) => {
                    let best_node = &nodes[best_index];
                    let best_average = if safe {
                        best_node.average_safe()
                    } else {
                        best_node.average()
                    };
                    if node.node_type == 0 {
                        child_average > best_average
                    } else {
                        child_average < best_average
                    }
                }
            };
            if is_better {
                best = Some(child);
            }
        }
        best
    } else if node.children.is_empty() {
        None
    } else {
        Some(node.children[rng.next_int(node.children.len() as i32) as usize])
    }
}

fn select_from_already_sampled_ucb1(
    nodes: &[CmabAssymetricMCTSNode],
    index: usize,
) -> Option<usize> {
    let node = &nodes[index];
    let safe = node.quirks.safe_edge_cases;
    let mut best: Option<usize> = None;
    let mut best_score = 0.0f64;
    for &child in &node.children {
        let child_node = &nodes[child];
        if safe && child_node.visit_count == 0 {
            continue;
        }
        let mut exploitation = if safe {
            child_node.average_safe()
        } else {
            child_node.average()
        };
        let exploration = if safe {
            let parent_visits = node.visit_count.max(1) as f64;
            let child_visits = child_node.visit_count.max(1) as f64;
            (parent_visits.ln() / child_visits).sqrt()
        } else {
            ((node.visit_count as f64).ln() / child_node.visit_count as f64).sqrt()
        };
        if safe {
            if node.evaluation_bound.abs() > f64::EPSILON {
                if node.node_type == 0 {
                    exploitation =
                        (node.evaluation_bound + exploitation) / (2.0 * node.evaluation_bound);
                } else {
                    exploitation =
                        (node.evaluation_bound - exploitation) / (2.0 * node.evaluation_bound);
                }
            }
        } else if node.node_type == 0 {
            exploitation = (node.evaluation_bound + exploitation) / (2.0 * node.evaluation_bound);
        } else {
            exploitation = (node.evaluation_bound - exploitation) / (2.0 * node.evaluation_bound);
        }
        let score = UCB_C * exploitation + exploration;
        if best.is_none() || score > best_score {
            best = Some(child);
            best_score = score;
        }
    }
    best
}

/// Java's `CmabAssymetricMCTSNode.selectLeaf`.
#[allow(clippy::too_many_arguments)]
pub fn select_leaf(
    nodes: &mut Vec<CmabAssymetricMCTSNode>,
    index: usize,
    maxplayer: i32,
    minplayer: i32,
    epsilon_l: f32,
    epsilon_g: f32,
    epsilon_0: f32,
    global_strategy: i32,
    max_depth: i32,
    creation_id: i32,
    rng: &mut JavaRandom,
    params: &CmabTreeParams,
    scripts: &mut [Box<dyn AI>],
) -> Result<Option<usize>> {
    if nodes[index].unit_action_table.is_none() {
        return Ok(Some(index));
    }
    if nodes[index].depth >= max_depth {
        return Ok(Some(index));
    }
    if !nodes[index].children.is_empty() && rng.next_float() >= epsilon_0 {
        let selected = if global_strategy == E_GREEDY {
            select_from_already_sampled_e_greedy(nodes, index, epsilon_g, rng)
        } else if global_strategy == UCB1 {
            select_from_already_sampled_ucb1(nodes, index)
        } else {
            // Java's alternate strategies throw `UnsupportedOperationException`.
            return Err(Error::Invalid(format!(
                "unknown CMAB global strategy {global_strategy}"
            )));
        };
        let Some(selected) = selected else {
            return Ok(None);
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
            params,
            scripts,
        );
    }
    select_leaf_using_local_mabs(
        nodes,
        index,
        maxplayer,
        minplayer,
        epsilon_l,
        epsilon_g,
        epsilon_0,
        global_strategy,
        max_depth,
        creation_id,
        rng,
        params,
        scripts,
    )
}

#[allow(clippy::too_many_arguments)]
fn select_leaf_using_local_mabs(
    nodes: &mut Vec<CmabAssymetricMCTSNode>,
    index: usize,
    maxplayer: i32,
    minplayer: i32,
    epsilon_l: f32,
    epsilon_g: f32,
    epsilon_0: f32,
    global_strategy: i32,
    max_depth: i32,
    creation_id: i32,
    rng: &mut JavaRandom,
    params: &CmabTreeParams,
    scripts: &mut [Box<dyn AI>],
) -> Result<Option<usize>> {
    let quirks = params.quirks;
    let mut pa2 = PlayerAction::new();
    // Read-only walk over the node state. Borrowing the table and multipliers
    // directly avoids the deep clone (`Unit`s, per-unit action vectors and the
    // evaluation counters) that used to happen on every leaf selection.
    let (action_code, existing) = {
        let node = &nodes[index];
        let node_type = node.node_type;
        let force = node.force_exploration;
        let table = node.unit_action_table.as_ref().expect("leaf with a table");
        let multipliers = &node.multipliers;

        let mut distributions: Vec<Vec<f64>> = Vec::with_capacity(table.len());
        let mut not_sampled_yet: Vec<usize> = Vec::with_capacity(table.len());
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
                distribution[action_index] = quirks.epsilon_distribution(epsilon_l, nactions);
            }
            let best_index = best_index.expect("at least one action");
            if entry.visit_count[best_index] != 0 {
                distribution[best_index] = quirks.best_action_mass(epsilon_l, nactions);
            } else if force {
                for (action_index, count) in entry.visit_count.iter().enumerate() {
                    if *count > 0 {
                        distribution[action_index] = 0.0;
                    }
                }
            }
            not_sampled_yet.push(entry_index);
            distributions.push(distribution);
        }

        let mut action_code = BigUint::zero();
        pa2.set_resource_usage(base_resource_usage(&node.gs));

        while !not_sampled_yet.is_empty() {
            let pick = rng.next_int(not_sampled_yet.len() as i32) as usize;
            let entry_index = not_sampled_yet.remove(pick);
            let entry = &table[entry_index];
            let distribution = &distributions[entry_index];

            let mut code = weighted(rng, distribution);
            let mut chosen_action: Option<UnitAction> = None;
            let mut chosen_usage = None;

            if let Some(action) = entry.actions.get(code).cloned().flatten() {
                let mut usage = action.resource_usage(&entry.u, node.gs.pgs(), node.gs.utt());
                if pa2.resource_usage().consistent_with(&usage, node.gs.pgs()) {
                    chosen_action = Some(action);
                    chosen_usage = Some(usage);
                } else {
                    let mut dist_l = distribution.clone();
                    let mut outputs: Vec<usize> = (0..distribution.len()).collect();
                    while let Some(position) = outputs.iter().position(|value| *value == code) {
                        dist_l.remove(position);
                        outputs.remove(position);
                        let Some(next_code) = weighted_outputs(rng, &dist_l, &outputs) else {
                            break;
                        };
                        code = next_code;
                        let Some(next_action) = entry.actions.get(code).cloned().flatten() else {
                            break;
                        };
                        usage = next_action.resource_usage(&entry.u, node.gs.pgs(), node.gs.utt());
                        if pa2.resource_usage().consistent_with(&usage, node.gs.pgs()) {
                            chosen_action = Some(next_action);
                            chosen_usage = Some(usage);
                            break;
                        }
                    }
                }
            } else {
                // Java's null action throws inside the sampling `try` and the
                // unit is silently skipped.
                continue;
            }

            let (Some(action), Some(usage)) = (chosen_action, chosen_usage) else {
                // Java catches the exhausted-distribution exception and skips
                // the unit entirely (it also contributes 0 to the action code).
                continue;
            };
            if node.gs.get_unit(entry.u.id).is_none() {
                if quirks.error_on_missing_unit {
                    return Err(Error::Invalid(
                        "CmabAssymetricMCTSNode: issuing an action to an inexistent unit"
                            .to_string(),
                    ));
                }
                continue;
            }
            pa2.r.merge(&usage);
            pa2.add_unit_action(entry.u.clone(), action);
            action_code = action_code.add(&multipliers[entry_index].mul_small(code as u32));
        }

        let existing = node.children_map.get(&action_code).copied();
        (action_code, existing)
    };

    if let Some(child) = existing {
        return select_leaf(
            nodes,
            child,
            maxplayer,
            minplayer,
            epsilon_l,
            epsilon_g,
            epsilon_0,
            global_strategy,
            max_depth,
            creation_id,
            rng,
            params,
            scripts,
        );
    }

    let mut issued = pa2.clone();
    let gs2 = nodes[index].gs.clone_issue(&mut issued);
    let stored_action = if quirks.store_issued_action {
        issued
    } else {
        pa2
    };
    let child = CmabAssymetricMCTSNode::new(
        params,
        maxplayer,
        minplayer,
        gs2,
        Some(index),
        nodes[index].depth + 1,
        nodes[index].evaluation_bound,
        creation_id,
        nodes[index].force_exploration,
        scripts,
    )?;
    let child_index = nodes.len();
    nodes.push(child);
    nodes[index].actions.push(stored_action);
    nodes[index].children.push(child_index);
    nodes[index].children_map.insert(action_code, child_index);
    Ok(Some(child_index))
}

/// Java's `propagateEvaluation`.
pub fn propagate_evaluation(
    nodes: &mut [CmabAssymetricMCTSNode],
    index: usize,
    evaluation: f64,
    child: Option<usize>,
) {
    {
        let node = &mut nodes[index];
        node.accum_evaluation += evaluation;
        node.visit_count += 1;
    }
    if let Some(child_index) = child {
        let action = {
            let node = &nodes[index];
            node.children
                .iter()
                .position(|c| *c == child_index)
                .and_then(|position| node.actions.get(position).cloned())
        };
        if let Some(action) = action {
            for (unit, unit_action) in &action.actions {
                let entry_index = {
                    let node = &nodes[index];
                    node.unit_action_table
                        .as_ref()
                        .and_then(|table| table.iter().position(|entry| entry.u.slot == unit.slot))
                };
                let Some(entry_index) = entry_index else {
                    continue;
                };
                let action_index = {
                    let node = &nodes[index];
                    node.unit_action_table.as_ref().unwrap()[entry_index]
                        .actions
                        .iter()
                        .position(|candidate| {
                            candidate
                                .as_ref()
                                .is_some_and(|candidate| candidate.java_eq(unit_action))
                        })
                };
                let Some(action_index) = action_index else {
                    continue;
                };
                let node = &mut nodes[index];
                let entry = &mut node.unit_action_table.as_mut().unwrap()[entry_index];
                entry.accum_evaluation[action_index] += evaluation;
                entry.visit_count[action_index] += 1;
            }
        }
    }
    let parent = nodes[index].parent;
    if let Some(parent) = parent {
        propagate_evaluation(nodes, parent, evaluation, Some(index));
    }
}

/// Java's `getMostVisitedActionIdx` on the arena root.
pub fn get_most_visited_action_idx(nodes: &[CmabAssymetricMCTSNode]) -> i32 {
    let root = &nodes[0];
    let safe = root.quirks.safe_edge_cases;
    let mut best_index = -1i32;
    let mut best_visits = -1i32;
    for (index, child_index) in root.children.iter().enumerate() {
        let visits = nodes[*child_index].visit_count;
        if best_index == -1 || visits > best_visits {
            best_index = index as i32;
            best_visits = visits;
        }
    }
    if safe && best_visits <= 0 {
        // No child has been evaluated yet: an empty action is safer than an
        // arbitrary, unexplored branch.
        return -1;
    }
    best_index
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::abstraction::POLightRush;
    use crate::ai::{ParameterSpecification, AI};
    use crate::pgs::PhysicalGameState;
    use std::path::Path;

    fn state() -> GameState {
        let utt = UnitTypeTable::new(1, 1);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .join("maps")
            .join("8x8")
            .join("basesWorkers8x8.xml");
        let pgs = PhysicalGameState::load(path.to_str().unwrap(), &utt).unwrap();
        GameState::new(pgs, utt)
    }

    #[test]
    fn generator_splits_controlled_and_script_units() {
        let gs = state();
        let utt = gs.utt().clone();
        let mut scripts: Vec<Box<dyn AI>> = vec![Box::new(POLightRush::new(utt.clone()))];
        let generator = CmabAssymetricGenerator::new(
            &gs,
            0,
            Some(&utt),
            "ManagerClosestEnemy",
            1,
            &mut scripts,
            false,
        )
        .unwrap();
        // ManagerClosestEnemy picks Base 6 (closer to the enemy); it gets the
        // full legal-action list, Worker 8 gets only the script action.
        assert_eq!(generator.choices[0].0.id, 6);
        assert!(generator.choices[0].1.len() > 1);
        assert_eq!(generator.choices[1].0.id, 8);
        assert_eq!(generator.choices[1].1.len(), 1);
        assert!(generator.size() > 1);
    }

    /// An AI that proposes nothing at all (not even `TYPE_NONE` actions).
    struct EmptyAI;

    impl AI for EmptyAI {
        fn reset(&mut self) {}
        fn get_action(&mut self, _player: i32, _gs: &GameState) -> Result<PlayerAction> {
            Ok(PlayerAction::new())
        }
        fn clone_box(&self) -> Box<dyn AI> {
            Box::new(EmptyAI)
        }
        fn name(&self) -> &'static str {
            "EmptyAI"
        }
        fn get_parameters(&self) -> Vec<ParameterSpecification> {
            Vec::new()
        }
    }

    #[test]
    fn missing_script_actions_are_kept_only_when_requested() {
        let gs = state();
        let mut kept_scripts: Vec<Box<dyn AI>> = vec![Box::new(EmptyAI) as Box<dyn AI>];
        let kept = CmabAssymetricGenerator::new(
            &gs,
            0,
            None,
            "ManagerClosestEnemy",
            1,
            &mut kept_scripts,
            true,
        )
        .unwrap();
        assert_eq!(kept.choices.len(), 2);
        assert_eq!(kept.choices[1].1, vec![None]);

        let mut dropped_scripts: Vec<Box<dyn AI>> = vec![Box::new(EmptyAI) as Box<dyn AI>];
        let dropped = CmabAssymetricGenerator::new(
            &gs,
            0,
            None,
            "ManagerClosestEnemy",
            1,
            &mut dropped_scripts,
            false,
        )
        .unwrap();
        assert_eq!(dropped.choices.len(), 1);
    }
}
