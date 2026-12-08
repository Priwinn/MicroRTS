//! Port of `ai.JZ.competition.capivara` (Capivara's `CmabAssymetricMCTS`)
//! plus its `ManagerClosestEnemy` unit manager.
//!
//! The search is the asymmetric CMAB MCTS used as MixedBot's tactical layer:
//! one manager-selected unit is expanded with all of its legal actions, and
//! every other free unit uses the union of the actions proposed by the
//! portfolio scripts. The node table and local/global MAB selection follow
//! `ai.CMAB.CmabAssymetricMCTSNode` exactly.
//!
//! Quirks preserved:
//! * `CmabAssymetricGenerator` calls every script once per generated node, so
//!   the portfolio scripts' internal abstract actions change many times during
//!   a single decision.
//! * `CmabAssymetricMCTSNode.selectLeafUsingLocalMABs` gives the first
//!   unsampled action of each unit absolute priority and, with
//!   `forceExplorationOfNonSampledActions`, zeroes the weights of all visited
//!   actions.
//! * If no consistent action can be sampled for a unit (the Java `catch` in the
//!   sampling loop), the unit is omitted from the joint action and contributes
//!   code 0 to the action key, exactly like Java.
//! * `getBestActionSoFar` picks the most visited child (first on ties) rather
//!   than the highest evaluation.
//! * The root's own action table is never updated by propagation
//!   (`propagateEvaluation(evaluation, null)` at the leaf).
//! * `ManagerClosestEnemy` dereferences the closest enemy without a null check;
//!   if there is no enemy unit at all, Java throws. The Rust port falls back to
//!   the first owned unit instead of panicking.
//!
//! Java's `BigInteger` action code is replaced by a `Vec<usize>` of per-unit
//! action indices. This has identical deduplication semantics (including the
//! 0 contribution of skipped units) without an arbitrary-precision dependency.
//!
//! Randomness: Java uses a `Random` field on the search plus the process-wide
//! `MCTSNode.r`. This port has one explicit seeded `JavaRandom` per search, so
//! seeded runs are reproducible.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use crate::action::{PlayerAction, UnitAction};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::{base_resource_usage, weighted};
use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, AI,
};
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeTable};

const E_GREEDY: i32 = 0;
const UCB1: i32 = 1;
const UCB_C: f64 = 0.05;

/// Unit equality for the Java `HashSet<UnitAction>` used by the generator.
pub fn unit_action_eq(a: &UnitAction, b: &UnitAction) -> bool {
    if a.action_type != b.action_type {
        return false;
    }
    match a.action_type {
        crate::action::TYPE_NONE
        | crate::action::TYPE_MOVE
        | crate::action::TYPE_HARVEST
        | crate::action::TYPE_RETURN => a.parameter == b.parameter,
        crate::action::TYPE_ATTACK_LOCATION => a.x == b.x && a.y == b.y,
        _ => a.parameter == b.parameter && a.unit_type == b.unit_type,
    }
}

fn player_units(gs: &GameState, player: i32) -> Vec<Unit> {
    gs.get_units()
        .iter()
        .filter(|u| u.player == player)
        .cloned()
        .collect()
}

fn closest_enemy(unit: &Unit, gs: &GameState, player: i32) -> Option<Unit> {
    let mut closest: Option<Unit> = None;
    let mut closest_distance = 0;
    for other in gs.get_units() {
        if other.player < 0 || other.player == player {
            continue;
        }
        let distance = (other.x - unit.x).abs() + (other.y - unit.y).abs();
        if closest.is_none() || distance < closest_distance {
            closest = Some(other.clone());
            closest_distance = distance;
        }
    }
    closest
}

fn distance_sq(a: &Unit, b: &Unit) -> f64 {
    let dx = (a.x - b.x) as f64;
    let dy = (a.y - b.y) as f64;
    dx * dx + dy * dy
}

/// `ai.asymmetric.ManagerUnits.ManagerClosestEnemy`.
pub fn control_units_for_ab(gs: &GameState, player: i32, num_units: i32) -> Vec<Unit> {
    let mut controlled: Vec<Unit> = Vec::new();
    if num_units == 0 {
        return controlled;
    }
    let units = player_units(gs, player);
    if units.is_empty() {
        // Java would throw IndexOutOfBoundsException in getIDUnitMoreClosest.
        return controlled;
    }
    if let Some(id) = id_unit_more_closest(gs, player) {
        if let Some(unit) = gs.pgs().get_unit(id) {
            controlled.push(unit.clone());
        }
    }
    if units.len() <= num_units as usize {
        return units;
    }
    if controlled.len() >= num_units as usize {
        return controlled;
    }
    let mut control = 0;
    while controlled.len() < num_units as usize && control < 20 {
        if !exist_units_to_add(gs, player, &controlled) {
            control += 1;
            continue;
        }
        if let Some(id) = id_unit_add(gs, player, &controlled) {
            if let Some(unit) = gs.pgs().get_unit(id) {
                controlled.push(unit.clone());
            }
        }
        control += 1;
    }
    controlled
}

fn id_unit_more_closest(gs: &GameState, player: i32) -> Option<u64> {
    let units = player_units(gs, player);
    let mut selected = units.first()?.clone();
    let mut min_distance = 1_000_000.0f64;
    for unit in &units {
        if let Some(enemy) = closest_enemy(unit, gs, player) {
            let distance = distance_sq(unit, &enemy);
            if distance < min_distance {
                min_distance = distance;
                selected = unit.clone();
            }
        }
    }
    Some(selected.id)
}

fn unit_exists(unit: &Unit, units: &[Unit]) -> bool {
    units.iter().any(|u| u.id == unit.id)
}

fn exist_units_to_add(gs: &GameState, player: i32, controlled: &[Unit]) -> bool {
    player_units(gs, player)
        .iter()
        .any(|unit| !unit_exists(unit, controlled))
}

fn id_unit_add(gs: &GameState, player: i32, controlled: &[Unit]) -> Option<u64> {
    let mut units: Vec<Unit> = player_units(gs, player)
        .into_iter()
        .filter(|unit| !unit_exists(unit, controlled))
        .collect();
    // Java insertion sort with a `>=` comparison, which reverses ties.
    for i in 1..units.len() {
        let key = units[i].clone();
        let key_distance = closest_enemy(&key, gs, player)
            .map(|enemy| distance_sq(&key, &enemy))
            .unwrap_or(f64::MAX);
        let mut j = i as isize - 1;
        while j >= 0 {
            let current = &units[j as usize];
            let current_distance = closest_enemy(current, gs, player)
                .map(|enemy| distance_sq(current, &enemy))
                .unwrap_or(f64::MAX);
            if current_distance >= key_distance {
                units[j as usize + 1] = units[j as usize].clone();
                j -= 1;
            } else {
                break;
            }
        }
        units[j as usize + 1] = key;
    }
    units.first().map(|u| u.id)
}

/// `CmabAssymetricGenerator`: the action generator used by every CMAB node.
#[derive(Clone, Debug)]
pub struct CmabAssymetricGenerator {
    pub choices: Vec<(Unit, Vec<UnitAction>)>,
    size: i64,
}

impl CmabAssymetricGenerator {
    pub fn new(
        gs: &GameState,
        player: i32,
        utt: &UnitTypeTable,
        behavior: &str,
        qtd_units: i32,
        scripts: &mut [Box<dyn AI>],
    ) -> Result<Self> {
        if behavior != "ManagerClosestEnemy" {
            return Err(Error::Unsupported(format!(
                "CmabAssymetricGenerator: unsupported manager '{behavior}'"
            )));
        }
        let controlled = control_units_for_ab(gs, player, qtd_units);
        let mut generator = Self {
            choices: Vec::new(),
            size: 1,
        };
        for unit in &controlled {
            if unit.player == player && gs.get_action_assignment(unit).is_none() {
                let actions = unit.get_unit_actions(gs.pgs(), utt, 10);
                generator.push_choice(unit.clone(), actions);
            }
        }
        let mut script_actions: Vec<PlayerAction> = Vec::with_capacity(scripts.len());
        for script in scripts.iter_mut() {
            script_actions.push(script.get_action(player, gs)?);
        }
        for unit in gs.get_units() {
            if unit.player != player || unit_exists(unit, &controlled) {
                continue;
            }
            if gs.get_action_assignment(unit).is_some() {
                continue;
            }
            let mut actions: Vec<UnitAction> = Vec::new();
            for action in &script_actions {
                if let Some(unit_action) = action.get_action(unit) {
                    if !actions
                        .iter()
                        .any(|existing| unit_action_eq(existing, unit_action))
                    {
                        actions.push(unit_action.clone());
                    }
                }
            }
            if !actions.is_empty() {
                generator.push_choice(unit.clone(), actions);
            }
        }
        if generator.choices.is_empty() {
            return Err(Error::invalid(format!(
                "CmabAssymetricGenerator: move generator for player {player} created with no units that can execute actions"
            )));
        }
        Ok(generator)
    }

    fn push_choice(&mut self, unit: Unit, actions: Vec<UnitAction>) {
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
}

/// `CmabAssymetricUnitActionTableEntry`.
#[derive(Clone, Debug)]
pub struct UnitActionTableEntry {
    pub u: Unit,
    pub nactions: usize,
    pub actions: Vec<UnitAction>,
    pub accum_evaluation: Vec<f64>,
    pub visit_count: Vec<i32>,
}

impl UnitActionTableEntry {
    fn new(unit: Unit, actions: Vec<UnitAction>) -> Self {
        let nactions = actions.len();
        Self {
            u: unit,
            nactions,
            actions,
            accum_evaluation: vec![0.0; nactions],
            visit_count: vec![0; nactions],
        }
    }
}

/// One CMAB tree node.
#[derive(Clone, Debug)]
pub struct CmabAssymetricMCTSNode {
    pub node_type: i32,
    pub parent: Option<usize>,
    pub gs: GameState,
    pub depth: i32,
    pub actions: Vec<PlayerAction>,
    pub children: Vec<usize>,
    pub children_map: HashMap<Vec<usize>, usize>,
    pub unit_action_table: Option<Vec<UnitActionTableEntry>>,
    pub evaluation_bound: f64,
    pub force_exploration: bool,
    pub accum_evaluation: f64,
    pub visit_count: i32,
    pub creation_id: i32,
}

impl CmabAssymetricMCTSNode {
    pub fn average(&self) -> f64 {
        self.accum_evaluation / self.visit_count as f64
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        maxplayer: i32,
        minplayer: i32,
        mut gs: GameState,
        parent: Option<usize>,
        evaluation_bound: f64,
        creation_id: i32,
        force_exploration: bool,
        utt: &UnitTypeTable,
        behavior: &str,
        qtd_units: i32,
        scripts: &mut [Box<dyn AI>],
    ) -> Result<Self> {
        while gs.winner() == -1
            && !gs.gameover()
            && !gs.can_execute_any_action(maxplayer)
            && !gs.can_execute_any_action(minplayer)
        {
            gs.cycle()?;
        }
        let depth = parent.map(|_| 0).unwrap_or(0);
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
        };
        if node.gs.winner() != -1 || node.gs.gameover() {
            node.node_type = -1;
        } else if node.gs.can_execute_any_action(maxplayer) {
            node.node_type = 0;
            node.build_table(maxplayer, utt, behavior, qtd_units, scripts)?;
        } else if node.gs.can_execute_any_action(minplayer) {
            node.node_type = 1;
            node.build_table(minplayer, utt, behavior, qtd_units, scripts)?;
        } else {
            return Err(Error::invalid(
                "CmabAssymetricMCTSNode: no player can execute an action",
            ));
        }
        Ok(node)
    }

    fn build_table(
        &mut self,
        player: i32,
        utt: &UnitTypeTable,
        behavior: &str,
        qtd_units: i32,
        scripts: &mut [Box<dyn AI>],
    ) -> Result<()> {
        let generator =
            CmabAssymetricGenerator::new(&self.gs, player, utt, behavior, qtd_units, scripts)?;
        let mut table = Vec::with_capacity(generator.choices.len());
        for (unit, actions) in generator.choices {
            table.push(UnitActionTableEntry::new(unit, actions));
        }
        self.unit_action_table = Some(table);
        Ok(())
    }
}

fn select_from_already_sampled_e_greedy(
    nodes: &[CmabAssymetricMCTSNode],
    index: usize,
    epsilon_g: f32,
    rng: &mut JavaRandom,
) -> Option<usize> {
    let node = &nodes[index];
    if rng.next_float() >= epsilon_g {
        let mut best: Option<usize> = None;
        for &child in &node.children {
            let child_node = &nodes[child];
            let is_better = match best {
                None => true,
                Some(best_index) => {
                    let best_node = &nodes[best_index];
                    if node.node_type == 0 {
                        child_node.average() > best_node.average()
                    } else {
                        child_node.average() < best_node.average()
                    }
                }
            };
            if is_better {
                best = Some(child);
            }
        }
        best
    } else {
        if node.children.is_empty() {
            None
        } else {
            let pick = rng.next_int(node.children.len() as i32) as usize;
            Some(node.children[pick])
        }
    }
}

fn select_from_already_sampled_ucb1(
    nodes: &[CmabAssymetricMCTSNode],
    index: usize,
) -> Option<usize> {
    let node = &nodes[index];
    let mut best: Option<usize> = None;
    let mut best_score = 0.0f64;
    for &child in &node.children {
        let child_node = &nodes[child];
        let mut exploitation = child_node.average();
        let exploration = ((node.visit_count as f64).ln() / child_node.visit_count as f64).sqrt();
        if node.node_type == 0 {
            exploitation = (node.evaluation_bound + exploitation) / (2.0 * node.evaluation_bound);
        } else {
            exploitation = (node.evaluation_bound - exploitation) / (2.0 * node.evaluation_bound);
        }
        let tmp = UCB_C * exploitation + exploration;
        if best.is_none() || tmp > best_score {
            best = Some(child);
            best_score = tmp;
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn select_leaf(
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
    utt: &UnitTypeTable,
    behavior: &str,
    qtd_units: i32,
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
            select_from_already_sampled_e_greedy(nodes, index, epsilon_g, rng)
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
            utt,
            behavior,
            qtd_units,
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
        utt,
        behavior,
        qtd_units,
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
    utt: &UnitTypeTable,
    behavior: &str,
    qtd_units: i32,
    scripts: &mut [Box<dyn AI>],
) -> Result<Option<usize>> {
    let node_type = nodes[index].node_type;
    let force = nodes[index].force_exploration;
    let mut distributions: Vec<Vec<f64>> = Vec::new();
    let mut not_sampled_yet: Vec<usize> = Vec::new();
    {
        let table = nodes[index]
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
                // Java computes this in float and stores it in a double array.
                distribution[action_index] = (epsilon_l / nactions as f32) as f64;
            }
            let best_index = best_index.expect("at least one action");
            if entry.visit_count[best_index] != 0 {
                distribution[best_index] = (1.0 - epsilon_l + epsilon_l / nactions as f32) as f64;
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
    }

    let mut pa2 = PlayerAction::new();
    let mut action_code = vec![0usize; distributions.len()];
    let base_ru = base_resource_usage(&nodes[index].gs);
    pa2.set_resource_usage(base_ru);

    while !not_sampled_yet.is_empty() {
        let pick = rng.next_int(not_sampled_yet.len() as i32) as usize;
        let entry_index = not_sampled_yet.remove(pick);
        let (unit, actions, distribution) = {
            let entry = &nodes[index].unit_action_table.as_ref().unwrap()[entry_index];
            (
                entry.u.clone(),
                entry.actions.clone(),
                distributions[entry_index].clone(),
            )
        };
        let pgs = nodes[index].gs.pgs();
        let utt = nodes[index].gs.utt();
        let mut code = weighted(rng, &distribution);
        let mut unit_action = actions[code].clone();
        let mut usage = unit_action.resource_usage(&unit, pgs, utt);
        let mut accepted = pa2.resource_usage().consistent_with(&usage, pgs);
        if !accepted {
            let mut dist_l = distribution.clone();
            let mut dist_outputs: Vec<usize> = (0..distribution.len()).collect();
            loop {
                let Some(position) = dist_outputs.iter().position(|value| *value == code) else {
                    break;
                };
                dist_l.remove(position);
                dist_outputs.remove(position);
                if dist_l.is_empty() {
                    break;
                }
                let total: f64 = dist_l.iter().sum();
                let sampled = if total == 0.0 {
                    dist_outputs[rng.next_int(dist_outputs.len() as i32) as usize]
                } else {
                    let target = rng.next_double() * total;
                    let mut accum = 0.0;
                    let mut chosen = dist_outputs[dist_outputs.len() - 1];
                    for (i, value) in dist_l.iter().enumerate() {
                        accum += *value;
                        if accum >= target {
                            chosen = dist_outputs[i];
                            break;
                        }
                    }
                    chosen
                };
                code = sampled;
                unit_action = actions[code].clone();
                usage = unit_action.resource_usage(&unit, pgs, utt);
                if pa2.resource_usage().consistent_with(&usage, pgs) {
                    accepted = true;
                    break;
                }
            }
        }
        if !accepted {
            // Java catches the exhausted-distribution exception and skips the
            // unit entirely (it also contributes 0 to the action code).
            continue;
        }
        if nodes[index].gs.get_unit(unit.id).is_none() {
            continue;
        }
        pa2.r.merge(&usage);
        pa2.add_unit_action(unit, unit_action);
        action_code[entry_index] = code;
    }

    if let Some(&child) = nodes[index].children_map.get(&action_code) {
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
            utt,
            behavior,
            qtd_units,
            scripts,
        );
    }

    let mut issued = pa2.clone();
    let gs2 = nodes[index].gs.clone_issue(&mut issued);
    let depth = nodes[index].depth + 1;
    let bound = nodes[index].evaluation_bound;
    let child = CmabAssymetricMCTSNode::new(
        maxplayer,
        minplayer,
        gs2,
        Some(index),
        bound,
        creation_id,
        force,
        utt,
        behavior,
        qtd_units,
        scripts,
    )?;
    let mut child = child;
    child.depth = depth;
    let child_index = nodes.len();
    nodes.push(child);
    nodes[index].actions.push(pa2);
    nodes[index].children.push(child_index);
    nodes[index].children_map.insert(action_code, child_index);
    Ok(Some(child_index))
}

fn propagate_evaluation(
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
                        .position(|candidate| unit_action_eq(candidate, unit_action))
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

/// `ai.competition.capivara.CmabAssymetricMCTS`.
pub struct CmabAssymetricMCTS {
    evaluation: Arc<dyn EvaluationFunction>,
    playout_policy: Box<dyn AI>,
    max_simulation_time: i32,
    max_tree_depth: i32,
    epsilon_l: f32,
    epsilon_g: f32,
    epsilon_0: f32,
    initial_epsilon_l: f32,
    initial_epsilon_g: f32,
    initial_epsilon_0: f32,
    discount_l: f32,
    discount_g: f32,
    discount_0: f32,
    global_strategy: i32,
    force_exploration_of_non_sampled_actions: bool,
    utt: UnitTypeTable,
    behavior: String,
    qtd_units: i32,
    scripts: Vec<Box<dyn AI>>,
    name: String,
    time_budget: i32,
    iterations_budget: i32,
    start_time: Instant,
    gs_to_start_from: Option<GameState>,
    tree: Vec<CmabAssymetricMCTSNode>,
    tree_root: Option<usize>,
    player: i32,
    current_iteration: i32,
    rng: JavaRandom,
    max_actions_so_far: i64,
    total_runs: u64,
    total_cycles_executed: u64,
    total_actions_issued: u64,
    total_time: u64,
}

impl CmabAssymetricMCTS {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        utt: UnitTypeTable,
        time: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        e_g: f32,
        e_0: f32,
        global_strategy: i32,
        policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        force_exploration_of_non_sampled_actions: bool,
        behavior: &str,
        qtd_units: i32,
        scripts: Vec<Box<dyn AI>>,
        name: &str,
        seed: i64,
    ) -> Self {
        Self {
            evaluation,
            playout_policy: policy,
            max_simulation_time: lookahead,
            max_tree_depth: max_depth,
            epsilon_l: e_l,
            epsilon_g: e_g,
            epsilon_0: e_0,
            initial_epsilon_l: e_l,
            initial_epsilon_g: e_g,
            initial_epsilon_0: e_0,
            discount_l: 1.0,
            discount_g: 1.0,
            discount_0: 1.0,
            global_strategy,
            force_exploration_of_non_sampled_actions,
            utt,
            behavior: behavior.to_string(),
            qtd_units,
            scripts,
            name: name.to_string(),
            time_budget: time,
            iterations_budget: max_playouts,
            start_time: Instant::now(),
            gs_to_start_from: None,
            tree: Vec::new(),
            tree_root: None,
            player: 0,
            current_iteration: 0,
            rng: JavaRandom::new(seed),
            max_actions_so_far: 0,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_time: 0,
        }
    }

    fn elapsed_ms(&self) -> i64 {
        self.start_time.elapsed().as_millis() as i64
    }

    pub fn start_new_computation(&mut self, player: i32, gs: &GameState) -> Result<()> {
        self.player = player;
        self.current_iteration = 0;
        self.tree.clear();
        self.tree_root = None;
        self.gs_to_start_from = Some(gs.clone());
        let root = CmabAssymetricMCTSNode::new(
            player,
            1 - player,
            gs.clone(),
            None,
            self.evaluation.upper_bound(gs) as f64,
            0,
            self.force_exploration_of_non_sampled_actions,
            &self.utt,
            &self.behavior,
            self.qtd_units,
            &mut self.scripts,
        )?;
        self.max_actions_so_far =
            self.max_actions_so_far
                .max(root.unit_action_table.as_ref().map_or(0, |table| {
                    let mut product = 1i64;
                    for entry in table {
                        product = product.saturating_mul(entry.nactions as i64);
                    }
                    product
                }));
        self.tree.push(root);
        self.tree_root = Some(0);
        self.current_iteration = 1;
        self.epsilon_l = self.initial_epsilon_l;
        self.epsilon_g = self.initial_epsilon_g;
        self.epsilon_0 = self.initial_epsilon_0;
        Ok(())
    }

    fn simulate(&mut self, gs: &mut GameState, time: i32) -> Result<()> {
        let mut gameover = false;
        loop {
            if self.elapsed_ms() > self.time_budget as i64 {
                return Ok(());
            }
            if gs.is_complete() {
                gameover = gs.cycle()?;
            } else {
                let mut pa0 = self.playout_policy.get_action(0, gs)?;
                gs.issue(&mut pa0);
                let mut pa1 = self.playout_policy.get_action(1, gs)?;
                gs.issue(&mut pa1);
            }
            if gameover || gs.get_time() >= time {
                break;
            }
        }
        Ok(())
    }

    fn iteration(&mut self) -> Result<bool> {
        let Some(root) = self.tree_root else {
            return Ok(false);
        };
        let leaf = select_leaf(
            &mut self.tree,
            root,
            self.player,
            1 - self.player,
            self.epsilon_l,
            self.epsilon_g,
            self.epsilon_0,
            self.global_strategy,
            self.max_tree_depth,
            self.current_iteration,
            &mut self.rng,
            &self.utt,
            &self.behavior,
            self.qtd_units,
            &mut self.scripts,
        )?;
        self.current_iteration += 1;
        let Some(leaf) = leaf else {
            return Ok(false);
        };
        let mut gs2 = self.tree[leaf].gs.clone();
        let target = gs2.get_time() + self.max_simulation_time;
        self.simulate(&mut gs2, target)?;
        let start_time = self
            .gs_to_start_from
            .as_ref()
            .map(|gs| gs.get_time())
            .unwrap_or(0);
        let delta = gs2.get_time() - start_time;
        let evaluation = self.evaluation.evaluate(self.player, 1 - self.player, &gs2) as f64
            * 0.99f64.powf(delta as f64 / 10.0);
        propagate_evaluation(&mut self.tree, leaf, evaluation, None);
        self.epsilon_0 *= self.discount_0;
        self.epsilon_l *= self.discount_l;
        self.epsilon_g *= self.discount_g;
        self.total_runs += 1;
        Ok(self.elapsed_ms() <= self.time_budget as i64)
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        let start = Instant::now();
        self.start_time = start;
        let mut count = 0i32;
        loop {
            if !self.iteration()? {
                break;
            }
            count += 1;
            let elapsed = self.elapsed_ms();
            if self.time_budget >= 0 && elapsed >= self.time_budget as i64 {
                break;
            }
            if self.iterations_budget >= 0 && count >= self.iterations_budget {
                break;
            }
        }
        self.total_time += self.elapsed_ms().max(0) as u64;
        self.total_cycles_executed += 1;
        Ok(())
    }

    pub fn get_best_action_so_far(&mut self) -> PlayerAction {
        self.total_actions_issued += 1;
        let Some(root) = self.tree_root else {
            return PlayerAction::new();
        };
        let mut best_index: Option<usize> = None;
        let mut best: Option<usize> = None;
        for (index, child) in self.tree[root].children.iter().enumerate() {
            let node = &self.tree[*child];
            if best.is_none() || node.visit_count > self.tree[best.unwrap()].visit_count {
                best = Some(*child);
                best_index = Some(index);
            }
        }
        let Some(index) = best_index else {
            return PlayerAction::new();
        };
        self.tree[root].actions[index].clone()
    }

    pub fn get_most_visited_action_idx(&mut self) -> i32 {
        self.total_actions_issued += 1;
        let Some(root) = self.tree_root else {
            return -1;
        };
        let mut best_index = -1;
        let mut best: Option<usize> = None;
        for (index, child) in self.tree[root].children.iter().enumerate() {
            let node = &self.tree[*child];
            if best.is_none() || node.visit_count > self.tree[best.unwrap()].visit_count {
                best = Some(*child);
                best_index = index as i32;
            }
        }
        best_index
    }

    pub fn tree(&self) -> &[CmabAssymetricMCTSNode] {
        &self.tree
    }

    pub fn statistics_string(&self) -> String {
        format!(
            "Total runs: {}, runs per action: {}, runs per cycle: {}, average time per cycle: {}, max branching factor: {}",
            self.total_runs,
            self.total_runs as f64 / self.total_actions_issued.max(1) as f64,
            self.total_runs as f64 / self.total_cycles_executed.max(1) as f64,
            self.total_time as f64 / self.total_cycles_executed.max(1) as f64,
            self.max_actions_so_far
        )
    }

    pub fn set_playout_policy(&mut self, policy: Box<dyn AI>) {
        self.playout_policy = policy;
    }
}

impl AI for CmabAssymetricMCTS {
    fn reset(&mut self) {
        self.tree.clear();
        self.tree_root = None;
        self.gs_to_start_from = None;
        self.total_runs = 0;
        self.total_cycles_executed = 0;
        self.total_actions_issued = 0;
        self.total_time = 0;
        self.current_iteration = 0;
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            let clone = gs.clone();
            self.start_new_computation(player, &clone)?;
            self.compute_during_one_game_frame()?;
            Ok(self.get_best_action_so_far())
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        // Java's clone uses the constructor that forgets utt/behavior/scripts
        // and is unusable. Keep this one functional instead.
        Box::new(Self::new(
            self.utt.clone(),
            self.time_budget,
            self.iterations_budget,
            self.max_simulation_time,
            self.max_tree_depth,
            self.epsilon_l,
            self.epsilon_g,
            self.epsilon_0,
            self.global_strategy,
            self.playout_policy.clone_box(),
            Arc::clone(&self.evaluation),
            self.force_exploration_of_non_sampled_actions,
            &self.behavior,
            self.qtd_units,
            self.scripts.clone(),
            &self.name,
            0,
        ))
    }

    fn name(&self) -> &'static str {
        "CmabAssymetricMCTS"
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
        ]
    }

    fn statistics_string(&self) -> Option<String> {
        Some(self.statistics_string())
    }
}

impl AIWithComputationBudget for CmabAssymetricMCTS {
    fn time_budget(&self) -> i32 {
        self.time_budget
    }
    fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget = milliseconds;
    }
    fn iterations_budget(&self) -> i32 {
        self.iterations_budget
    }
    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations_budget = iterations;
    }
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(Self::new(
            self.utt.clone(),
            self.time_budget,
            self.iterations_budget,
            self.max_simulation_time,
            self.max_tree_depth,
            self.epsilon_l,
            self.epsilon_g,
            self.epsilon_0,
            self.global_strategy,
            self.playout_policy.clone_box(),
            Arc::clone(&self.evaluation),
            self.force_exploration_of_non_sampled_actions,
            &self.behavior,
            self.qtd_units,
            self.scripts.clone(),
            &self.name,
            0,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_action_equality_matches_java() {
        let none_a = UnitAction::none(10);
        let mut none_b = UnitAction::none(10);
        assert!(unit_action_eq(&none_a, &none_b));
        none_b.parameter = 3;
        assert!(!unit_action_eq(&none_a, &none_b));
        let attack_a = UnitAction::attack_location(1, 2);
        let attack_b = UnitAction::attack_location(1, 2);
        assert!(unit_action_eq(&attack_a, &attack_b));
        assert!(!unit_action_eq(
            &attack_a,
            &UnitAction::attack_location(2, 1)
        ));
        assert_eq!(UnitAction::none(1).action_type, crate::action::TYPE_NONE);
    }
}
