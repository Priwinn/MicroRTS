//! `ai.competition.capivara` asymmetric CMAB-MCTS used by Izanagi.
//!
//! Ported from `lib/bots/Izanagi.jar` (upstream commit
//! `f7f44cd07db0b928d0e35e3b934b582f98d5596f`):
//!
//! * `ai.competition.capivara.CmabAssymetricMCTS`
//! * `ai.competition.capivara.CmabAssymetricMCTSNode`
//! * `ai.competition.capivara.CmabAssymetricGenerator`
//! * `ai.competition.capivara.CmabAssymetricUnitActionTableEntry`
//! * `ai.asymmetric.ManagerUnits.ManagerClosestEnemy` (the only manager Izanagi
//!   instantiates; the Java code chooses it reflectively by name)
//!
//! The search structure mirrors the Java `NaiveMCTS` family, but the action
//! generator is asymmetric: a small manager-selected group gets the full unit
//! action list, while the remaining units only get the actions proposed by the
//! configurable-script portfolio.
//!
//! # Java quirks preserved
//!
//! * The manager's `HashSet<Unit>` and the script action `HashSet<UnitAction>`
//!   have no defined iteration order in Java. This port uses insertion order
//!   (controlled units first, then the script units in state order) so runs are
//!   reproducible. This changes joint-action numbering but not the search.
//! * Scripts are shared by all tree nodes and are mutated by every expansion
//!   (`script.getAction` runs on the node's game state). The Rust port keeps
//!   them in an `Rc<RefCell<...>>` for the same aliasing.
//! * `CmabAssymetricGenerator.base_ru` is computed and never used.
//! * A script that has no action for a unit contributes a `null` action to the
//!   choice set. Java keeps the `null`; selecting it throws inside the local-MAB
//!   `try` and the unit is silently skipped. The Rust generator keeps `None`
//!   entries and skips them the same way.
//! * The root call `leaf.propagateEvaluation(eval, null)` does not update the
//!   root's own unit-action table; tables are updated on the way back up from
//!   the child that was just expanded.
//! * `getBestActionSoFar` returns the child with the strictly largest visit
//!   count, first one on ties, and an empty action when there are no children.
//! * `clone()` in Java loses the script portfolio and the unit type table. The
//!   Rust clone is intentionally valid (fresh scripts, same configuration), as
//!   is already done by the other Rust ports.
//!
//! Randomized: Java uses one static `MCTSNode.r`, one static `util.Sampler.r`,
//! and another `Random` per AI. This port uses a single seeded
//! [`JavaRandom`] per search object, so seeded runs are reproducible but not
//! action-stream identical to Java.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use crate::action::{PlayerAction, UnitAction};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::mcts::{
    base_resource_usage, simulate_lookahead, weighted, weighted_outputs, BigUint, MCTSNode,
};
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, AI};
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::Unit;

pub const E_GREEDY: i32 = 0;
pub const UCB1: i32 = 1;
pub const HC: i32 = 2;
pub const HC_ST: i32 = 3;
pub const CLUSTER: i32 = 4;
pub const GA: i32 = 5;

pub type SharedScripts = Rc<RefCell<Vec<Box<dyn AI>>>>;

/// The only asymmetric manager Izanagi uses:
/// `ai.asymmetric.ManagerUnits.ManagerClosestEnemy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManagerKind {
    ClosestEnemy,
}

impl ManagerKind {
    pub fn from_java_name(name: &str) -> Option<Self> {
        match name {
            "ManagerClosestEnemy" => Some(ManagerKind::ClosestEnemy),
            _ => None,
        }
    }
}

fn num_units_player(gs: &GameState, player: i32) -> usize {
    gs.pgs().units.iter().filter(|u| u.player == player).count()
}

fn units_player(gs: &GameState, player: i32) -> Vec<Unit> {
    gs.pgs()
        .units
        .iter()
        .filter(|u| u.player == player)
        .cloned()
        .collect()
}

fn closest_enemy_unit(gs: &GameState, unit: &Unit, player: i32) -> Option<Unit> {
    let mut closest: Option<Unit> = None;
    let mut closest_distance = 0;
    for other in &gs.pgs().units {
        if other.player >= 0 && other.player != player {
            let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            if closest.is_none() || d < closest_distance {
                closest = Some(other.clone());
                closest_distance = d;
            }
        }
    }
    closest
}

fn distance_sq(x1: i32, y1: i32, x2: i32, y2: i32) -> f64 {
    let dx = (x1 - x2) as f64;
    let dy = (y1 - y2) as f64;
    dx * dx + dy * dy
}

fn contains_unit_id(units: &[Unit], id: u64) -> bool {
    units.iter().any(|u| u.id == id)
}

fn exist_units_to_add(gs: &GameState, player: i32, controlled: &[Unit]) -> bool {
    units_player(gs, player)
        .iter()
        .any(|u| !contains_unit_id(controlled, u.id))
}

fn id_unit_more_closest(gs: &GameState, player: i32) -> Option<u64> {
    let own = units_player(gs, player);
    let mut selected = own.first()?.id;
    let mut min_distance = 1_000_000.0;
    for unit in &own {
        let Some(enemy) = closest_enemy_unit(gs, unit, player) else {
            // Java NPEs when the enemy player has no units.
            continue;
        };
        let distance = distance_sq(unit.x, unit.y, enemy.x, enemy.y);
        if distance < min_distance {
            min_distance = distance;
            selected = unit.id;
        }
    }
    Some(selected)
}

/// Java's `ManagerClosestEnemy.sortUnits` insertion sort, literally.
fn sort_units_closest_enemy(units: &mut [Unit], gs: &GameState, player: i32) {
    for i in 1..units.len() {
        let key = units[i].clone();
        let mut j = i as i32 - 1;
        let mut enemy = closest_enemy_unit(gs, &units[j as usize], player);
        let key_enemy = closest_enemy_unit(gs, &key, player);
        loop {
            if j < 0 {
                break;
            }
            let Some(enemy_unit) = enemy.clone() else {
                break;
            };
            let Some(key_enemy_unit) = key_enemy.clone() else {
                break;
            };
            let left = distance_sq(
                units[j as usize].x,
                units[j as usize].y,
                enemy_unit.x,
                enemy_unit.y,
            );
            let right = distance_sq(key.x, key.y, key_enemy_unit.x, key_enemy_unit.y);
            if left < right {
                break;
            }
            units[(j + 1) as usize] = units[j as usize].clone();
            j -= 1;
            if j >= 0 {
                enemy = closest_enemy_unit(gs, &units[j as usize], player);
            }
        }
        units[(j + 1) as usize] = key;
    }
}

fn id_unit_add(gs: &GameState, player: i32, controlled: &[Unit]) -> Option<u64> {
    let mut candidates: Vec<Unit> = units_player(gs, player)
        .into_iter()
        .filter(|u| !contains_unit_id(controlled, u.id))
        .collect();
    sort_units_closest_enemy(&mut candidates, gs, player);
    candidates.first().map(|u| u.id)
}

/// `ManagerClosestEnemy.controlUnitsForAB`.
pub fn control_units_for_ab(
    gs: &GameState,
    player: i32,
    num_units: i32,
    units_controlled: &mut Vec<Unit>,
) {
    units_controlled.clear();
    if num_units == 0 {
        return;
    }
    if units_controlled.is_empty() {
        if let Some(id) = id_unit_more_closest(gs, player) {
            if let Some(unit) = gs.get_unit(id) {
                units_controlled.push(unit.clone());
            }
        }
    }

    if num_units_player(gs, player) <= num_units as usize {
        units_controlled.clear();
        units_controlled.extend(units_player(gs, player));
    } else if units_controlled.len() < num_units as usize {
        let mut control = 0;
        while units_controlled.len() < num_units as usize && control < 20 {
            if exist_units_to_add(gs, player, units_controlled) {
                if let Some(id) = id_unit_add(gs, player, units_controlled) {
                    if let Some(unit) = gs.get_unit(id) {
                        units_controlled.push(unit.clone());
                    }
                }
            }
            control += 1;
        }
    }
}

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

/// `ai.competition.capivara.CmabAssymetricGenerator`.
#[derive(Clone, Debug)]
pub struct CmabAssymetricGenerator {
    pub choices: Vec<(Unit, Vec<Option<UnitAction>>)>,
    pub size: u64,
}

impl CmabAssymetricGenerator {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gs: &GameState,
        player: i32,
        manager: ManagerKind,
        num_units: i32,
        scripts: &mut [Box<dyn AI>],
    ) -> Result<Self> {
        let mut controlled: Vec<Unit> = Vec::new();
        match manager {
            ManagerKind::ClosestEnemy => {
                control_units_for_ab(gs, player, num_units, &mut controlled)
            }
        }

        let mut choices: Vec<(Unit, Vec<Option<UnitAction>>)> = Vec::new();
        let mut size: u64 = 1;

        for unit in &controlled {
            if unit.player == player && gs.get_action_assignment(unit).is_none() {
                let actions: Vec<Option<UnitAction>> = unit
                    .get_unit_actions(gs.pgs(), gs.utt(), 10)
                    .into_iter()
                    .map(Some)
                    .collect();
                add_choice(&mut choices, &mut size, unit, actions);
            }
        }

        // `script.getAction` mutates the script state and is shared for all
        // tree nodes, exactly like the Java generator.
        let mut player_actions: Vec<PlayerAction> = Vec::with_capacity(scripts.len());
        for script in scripts.iter_mut() {
            player_actions.push(script.get_action(player, gs)?);
        }

        for unit in &gs.pgs().units {
            if unit.player == player
                && !contains_unit_id(&controlled, unit.id)
                && gs.get_action_assignment(unit).is_none()
            {
                let actions = unit_actions_from_scripts(unit, &player_actions);
                if !actions.is_empty() {
                    add_choice(&mut choices, &mut size, unit, actions);
                }
            }
        }

        if choices.is_empty() {
            return Err(Error::Invalid(format!(
                "CmabAssymetricGenerator: no units can execute actions (status: {}, {})",
                gs.can_execute_any_action(0),
                gs.can_execute_any_action(1)
            )));
        }

        Ok(Self { choices, size })
    }

    pub fn get_size(&self) -> u64 {
        self.size
    }

    pub fn get_choices(&self) -> &[(Unit, Vec<Option<UnitAction>>)] {
        &self.choices
    }
}

fn add_choice(
    choices: &mut Vec<(Unit, Vec<Option<UnitAction>>)>,
    size: &mut u64,
    unit: &Unit,
    actions: Vec<Option<UnitAction>>,
) {
    if actions.is_empty() {
        return;
    }
    let count = actions.len() as u64;
    if u64::MAX / *size <= count {
        *size = u64::MAX;
    } else {
        *size *= count;
    }
    choices.push((unit.clone(), actions));
}

fn unit_actions_from_scripts(
    unit: &Unit,
    player_actions: &[PlayerAction],
) -> Vec<Option<UnitAction>> {
    // Java uses a HashSet; this port keeps insertion order for reproducibility.
    let mut unique: Vec<Option<UnitAction>> = Vec::new();
    for player_action in player_actions {
        let action = player_action.get_action(unit).cloned();
        if !unique.contains(&action) {
            unique.push(action);
        }
    }
    unique
}

/// `ai.competition.capivara.CmabAssymetricMCTSNode`, in an arena.
pub struct CmabAssymetricMctsNode {
    pub base: MCTSNode,
    pub force_exploration_of_non_sampled_actions: bool,
    /// Dead field in Java; preserved for structural parity.
    pub has_more_actions: bool,
    pub move_generator: Option<CmabAssymetricGenerator>,
    pub children_map: HashMap<BigUint, usize>,
    pub unit_action_table: Option<Vec<CmabUnitActionTableEntry>>,
    pub evaluation_bound: f64,
    pub multipliers: Vec<BigUint>,
}

impl CmabAssymetricMctsNode {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        maxplayer: i32,
        minplayer: i32,
        mut gs: GameState,
        parent: Option<usize>,
        depth: i32,
        evaluation_bound: f64,
        creation_id: i32,
        force_exploration_of_non_sampled_actions: bool,
        manager: ManagerKind,
        qtd_units: i32,
        scripts: &mut [Box<dyn AI>],
    ) -> Result<Self> {
        crate::ai::mcts::advance_to_playable(&mut gs);
        let mut base = MCTSNode::new(gs, -1, parent, depth);
        base.creation_id = creation_id;

        let mut move_generator = None;
        let mut unit_action_table = None;
        let mut multipliers = Vec::new();

        if base.gs.winner() != -1 || base.gs.gameover() {
            base.node_type = -1;
        } else if base.gs.can_execute_any_action(maxplayer) {
            base.node_type = 0;
            let generator =
                CmabAssymetricGenerator::new(&base.gs, maxplayer, manager, qtd_units, scripts)?;
            base.actions = Some(Vec::new());
            base.children = Some(Vec::new());
            unit_action_table = Some(build_table(&generator, &mut multipliers));
            move_generator = Some(generator);
        } else if base.gs.can_execute_any_action(minplayer) {
            base.node_type = 1;
            let generator =
                CmabAssymetricGenerator::new(&base.gs, minplayer, manager, qtd_units, scripts)?;
            base.actions = Some(Vec::new());
            base.children = Some(Vec::new());
            unit_action_table = Some(build_table(&generator, &mut multipliers));
            move_generator = Some(generator);
        } else {
            base.node_type = -1;
            eprintln!("CmabAssymetricMCTSNode: This should not have happened...");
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
        })
    }

    pub fn children_len(&self) -> usize {
        self.base.children.as_ref().map(Vec::len).unwrap_or(0)
    }
}

fn build_table(
    generator: &CmabAssymetricGenerator,
    multipliers: &mut Vec<BigUint>,
) -> Vec<CmabUnitActionTableEntry> {
    let mut table = Vec::with_capacity(generator.choices.len());
    multipliers.clear();
    let mut base_multiplier = BigUint::one();
    for (unit, actions) in &generator.choices {
        multipliers.push(base_multiplier.clone());
        base_multiplier = base_multiplier.mul_small(actions.len() as u32);
        table.push(CmabUnitActionTableEntry::new(unit.clone(), actions.clone()));
    }
    table
}

fn select_from_already_sampled_epsilon_greedy(
    nodes: &[CmabAssymetricMctsNode],
    node_index: usize,
    epsilon_g: f32,
    rng: &mut JavaRandom,
) -> Result<usize> {
    let children = nodes[node_index]
        .base
        .children
        .as_ref()
        .ok_or_else(|| Error::Invalid("children missing".to_string()))?
        .clone();
    if rng.next_float() >= epsilon_g {
        let mut best: Option<usize> = None;
        for child_index in children {
            let child = &nodes[child_index];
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
                best = Some(child_index);
            }
        }
        best.ok_or_else(|| Error::Invalid("no children".to_string()))
    } else {
        Ok(children[rng.next_int(children.len() as i32) as usize])
    }
}

fn select_from_already_sampled_ucb1(
    nodes: &[CmabAssymetricMctsNode],
    node_index: usize,
    c: f32,
) -> Result<usize> {
    let children = nodes[node_index]
        .base
        .children
        .as_ref()
        .ok_or_else(|| Error::Invalid("children missing".to_string()))?
        .clone();
    let evaluation_bound = nodes[node_index].evaluation_bound;
    let parent_visits = nodes[node_index].base.visit_count as f64;
    let mut best: Option<usize> = None;
    let mut best_score = 0.0;
    for child_index in children {
        let child = &nodes[child_index];
        let exploitation = child.base.accum_evaluation / child.base.visit_count as f64;
        let exploration = (parent_visits.ln() / child.base.visit_count as f64).sqrt();
        let exploitation = if nodes[node_index].base.node_type == 0 {
            (evaluation_bound + exploitation) / (2.0 * evaluation_bound)
        } else {
            (evaluation_bound - exploitation) / (2.0 * evaluation_bound)
        };
        let tmp = c as f64 * exploitation + exploration;
        if best.is_none() || tmp > best_score {
            best = Some(child_index);
            best_score = tmp;
        }
    }
    best.ok_or_else(|| Error::Invalid("no children".to_string()))
}

/// Java's `CmabAssymetricMCTSNode.selectLeaf`.
#[allow(clippy::too_many_arguments)]
pub fn select_leaf(
    nodes: &mut Vec<CmabAssymetricMctsNode>,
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
    manager: ManagerKind,
    qtd_units: i32,
    scripts: &mut [Box<dyn AI>],
) -> Result<usize> {
    if nodes[node_index].unit_action_table.is_none() {
        return Ok(node_index);
    }
    if nodes[node_index].base.depth >= max_depth {
        return Ok(node_index);
    }

    if nodes[node_index].children_len() > 0 && rng.next_float() >= epsilon_0 {
        let selected = if global_strategy == E_GREEDY {
            select_from_already_sampled_epsilon_greedy(nodes, node_index, epsilon_g, rng)?
        } else if global_strategy == UCB1 {
            select_from_already_sampled_ucb1(nodes, node_index, 0.05)?
        } else {
            // Java leaves `selected` null and throws a NullPointerException.
            return Err(Error::Invalid(format!(
                "unknown CMAB global strategy {global_strategy}"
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
            global_strategy,
            max_depth,
            creation_id,
            rng,
            manager,
            qtd_units,
            scripts,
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
        manager,
        qtd_units,
        scripts,
    )
}

#[allow(clippy::too_many_arguments)]
fn select_leaf_using_local_mabs(
    nodes: &mut Vec<CmabAssymetricMctsNode>,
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
    manager: ManagerKind,
    qtd_units: i32,
    scripts: &mut [Box<dyn AI>],
) -> Result<usize> {
    let node_type = nodes[node_index].base.node_type;
    let force_exploration = nodes[node_index].force_exploration_of_non_sampled_actions;
    let table = nodes[node_index]
        .unit_action_table
        .as_ref()
        .ok_or_else(|| Error::Invalid("unit action table missing".to_string()))?
        .clone();
    let multipliers = nodes[node_index].multipliers.clone();
    let node_gs = nodes[node_index].base.gs.clone();

    let mut distributions: Vec<Vec<f64>> = Vec::with_capacity(table.len());
    let mut not_sampled_yet: Vec<usize> = Vec::with_capacity(table.len());
    for entry in &table {
        let mut dist = vec![0.0; entry.nactions];
        let mut best_idx: i32 = -1;
        let mut best_evaluation = 0.0;
        let mut visits = 0;
        for i in 0..entry.nactions {
            let better = if node_type == 0 {
                best_idx == -1
                    || (visits != 0 && entry.visit_count[i] == 0)
                    || (visits != 0
                        && (entry.accum_evaluation[i] / entry.visit_count[i] as f64)
                            > best_evaluation)
            } else {
                best_idx == -1
                    || (visits != 0 && entry.visit_count[i] == 0)
                    || (visits != 0
                        && (entry.accum_evaluation[i] / entry.visit_count[i] as f64)
                            < best_evaluation)
            };
            if better {
                best_idx = i as i32;
                best_evaluation = if entry.visit_count[i] > 0 {
                    entry.accum_evaluation[i] / entry.visit_count[i] as f64
                } else {
                    0.0
                };
                visits = entry.visit_count[i];
            }
            dist[i] = epsilon_l as f64 / entry.nactions as f64;
        }
        let best_idx = best_idx.max(0) as usize;
        if entry.visit_count[best_idx] != 0 {
            dist[best_idx] = (1.0 - epsilon_l as f64) + epsilon_l as f64 / entry.nactions as f64;
        } else if force_exploration {
            for j in 0..dist.len() {
                if entry.visit_count[j] > 0 {
                    dist[j] = 0.0;
                }
            }
        }
        not_sampled_yet.push(distributions.len());
        distributions.push(dist);
    }

    let mut pa2 = PlayerAction::new();
    let mut action_code = BigUint::zero();
    pa2.set_resource_usage(base_resource_usage(&node_gs));

    while !not_sampled_yet.is_empty() {
        let choice = rng.next_int(not_sampled_yet.len() as i32) as usize;
        let i = not_sampled_yet.remove(choice);
        let entry = &table[i];
        let distribution = &distributions[i];

        let mut code = weighted(rng, distribution);
        let mut chosen_action: Option<UnitAction> = None;
        let mut chosen_usage = None;

        if let Some(action) = entry.actions.get(code).cloned().flatten() {
            let mut usage = action.resource_usage(&entry.u, node_gs.pgs(), node_gs.utt());
            if pa2.consistent_with(&usage, node_gs.pgs()) {
                chosen_action = Some(action);
                chosen_usage = Some(usage);
            } else {
                let mut dist_l = distribution.clone();
                let mut outputs: Vec<usize> = (0..distribution.len()).collect();
                let mut resolved = false;
                loop {
                    let Some(position) = outputs.iter().position(|x| *x == code) else {
                        break;
                    };
                    dist_l.remove(position);
                    outputs.remove(position);
                    let Some(next_code) = weighted_outputs(rng, &dist_l, &outputs) else {
                        break;
                    };
                    code = next_code;
                    let Some(next_action) = entry.actions.get(code).cloned().flatten() else {
                        break;
                    };
                    usage = next_action.resource_usage(&entry.u, node_gs.pgs(), node_gs.utt());
                    if pa2.consistent_with(&usage, node_gs.pgs()) {
                        chosen_action = Some(next_action);
                        chosen_usage = Some(usage);
                        resolved = true;
                        break;
                    }
                }
                if !resolved {
                    // Java's `catch (Exception e)` silently skips this unit.
                    continue;
                }
            }
        } else {
            // Java's null action makes `resourceUsage` throw and is skipped.
            continue;
        }

        if node_gs.pgs().get_unit_by_slot(entry.u.slot).is_none() {
            // Java throws an `Error` here (not caught by `catch (Exception)`).
            return Err(Error::Invalid(
                "Issuing an action to an inexisting unit".to_string(),
            ));
        }
        let action = chosen_action.expect("action checked above");
        let usage = chosen_usage.expect("usage checked above");
        pa2.r.merge(&usage);
        pa2.add_unit_action(entry.u.clone(), action);
        action_code = action_code.add(&multipliers[i].mul_small(code as u32));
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
            manager,
            qtd_units,
            scripts,
        );
    }

    let depth = nodes[node_index].base.depth + 1;
    let bound = nodes[node_index].evaluation_bound;
    let mut issued = pa2.clone();
    let gs2 = node_gs.clone_issue(&mut issued);
    nodes[node_index]
        .base
        .actions
        .as_mut()
        .ok_or_else(|| Error::Invalid("actions missing".to_string()))?
        .push(issued);
    let child = CmabAssymetricMctsNode::new(
        maxplayer,
        minplayer,
        gs2,
        Some(node_index),
        depth,
        bound,
        creation_id,
        force_exploration,
        manager,
        qtd_units,
        scripts,
    )?;
    let child_index = nodes.len();
    nodes[node_index]
        .children_map
        .insert(action_code, child_index);
    nodes[node_index]
        .base
        .children
        .as_mut()
        .ok_or_else(|| Error::Invalid("children missing".to_string()))?
        .push(child_index);
    nodes.push(child);
    Ok(child_index)
}

/// Java's `propagateEvaluation`.
pub fn propagate_evaluation(
    nodes: &mut Vec<CmabAssymetricMctsNode>,
    node_index: usize,
    evaluation: f64,
    child: Option<usize>,
) -> Result<()> {
    nodes[node_index].base.accum_evaluation += evaluation;
    nodes[node_index].base.visit_count += 1;

    if let Some(child_index) = child {
        let child_position = nodes[node_index]
            .base
            .children
            .as_ref()
            .ok_or_else(|| Error::Invalid("children missing".to_string()))?
            .iter()
            .position(|index| *index == child_index)
            .ok_or_else(|| Error::Invalid("child not found".to_string()))?;
        let player_action = nodes[node_index]
            .base
            .actions
            .as_ref()
            .ok_or_else(|| Error::Invalid("actions missing".to_string()))?[child_position]
            .clone();
        for (unit, action) in player_action.actions {
            let table = nodes[node_index]
                .unit_action_table
                .as_mut()
                .ok_or_else(|| Error::Invalid("unit action table missing".to_string()))?;
            let entry = table
                .iter_mut()
                .find(|entry| entry.u.slot == unit.slot)
                .ok_or_else(|| Error::Invalid("Could not find Action Table Entry".to_string()))?;
            let action_index = entry
                .actions
                .iter()
                .position(|candidate| candidate.as_ref() == Some(&action))
                .ok_or_else(|| Error::Invalid("action not found in table".to_string()))?;
            entry.accum_evaluation[action_index] += evaluation;
            entry.visit_count[action_index] += 1;
        }
    }

    if let Some(parent) = nodes[node_index].base.parent {
        propagate_evaluation(nodes, parent, evaluation, Some(node_index))?;
    }
    Ok(())
}

pub fn get_most_visited_action_idx(nodes: &[CmabAssymetricMctsNode]) -> i32 {
    let root = &nodes[0];
    let Some(children) = root.base.children.as_ref() else {
        return -1;
    };
    let mut best_index = -1;
    let mut best_visits = -1;
    for (index, child_index) in children.iter().enumerate() {
        let visits = nodes[*child_index].base.visit_count;
        if best_index == -1 || visits > best_visits {
            best_index = index as i32;
            best_visits = visits;
        }
    }
    best_index
}

/// The `ai.competition.capivara.CmabAssymetricMCTS` controller.
pub struct CmabAssymetricMCTS {
    pub time_budget_ms: i32,
    pub iterations_budget: i32,
    pub max_simulation_time: i32,
    pub max_tree_depth: i32,
    pub epsilon_l: f32,
    pub epsilon_g: f32,
    pub epsilon_0: f32,
    pub initial_epsilon_l: f32,
    pub initial_epsilon_g: f32,
    pub initial_epsilon_0: f32,
    pub discount_l: f32,
    pub discount_g: f32,
    pub discount_0: f32,
    pub global_strategy: i32,
    pub force_exploration_of_non_sampled_actions: bool,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub playout_policy: Box<dyn AI>,
    pub manager: ManagerKind,
    pub qtd_units: i32,
    pub scripts: SharedScripts,
    pub display_name: String,
    pub tree: Option<Vec<CmabAssymetricMctsNode>>,
    pub gs_to_start_from: Option<GameState>,
    pub player: i32,
    pub current_iteration: i32,
    pub max_actions_so_far: i64,
    pub rng: JavaRandom,
    pub seed: i64,

    pub total_runs: i64,
    pub total_cycles_executed: i64,
    pub total_actions_issued: i64,
    pub total_time: i64,
}

impl CmabAssymetricMCTS {
    /// Java's asymmetric constructor used by Izanagi, plus an explicit seed for
    /// the unseedable `Random` fields.
    #[allow(clippy::too_many_arguments)]
    pub fn java_asymmetric(
        time_budget: i32,
        max_playouts: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        e_g: f32,
        e_0: f32,
        global_strategy: i32,
        playout_policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        force_exploration: bool,
        manager_name: &str,
        qtd_units: i32,
        scripts: Vec<Box<dyn AI>>,
        name: &str,
        seed: i64,
    ) -> Result<Self> {
        let manager = ManagerKind::from_java_name(manager_name)
            .ok_or_else(|| Error::Unsupported(format!("unknown manager '{manager_name}'")))?;
        Ok(Self::with_parameters(
            time_budget,
            max_playouts,
            lookahead,
            max_depth,
            e_l,
            1.0,
            e_g,
            1.0,
            e_0,
            1.0,
            global_strategy,
            playout_policy,
            evaluation,
            force_exploration,
            manager,
            qtd_units,
            scripts,
            name,
            seed,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_parameters(
        time_budget: i32,
        iterations_budget: i32,
        lookahead: i32,
        max_depth: i32,
        e_l: f32,
        discount_l: f32,
        e_g: f32,
        discount_g: f32,
        e_0: f32,
        discount_0: f32,
        global_strategy: i32,
        playout_policy: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        force_exploration: bool,
        manager: ManagerKind,
        qtd_units: i32,
        scripts: Vec<Box<dyn AI>>,
        name: &str,
        seed: i64,
    ) -> Self {
        Self {
            time_budget_ms: time_budget,
            iterations_budget,
            max_simulation_time: lookahead,
            max_tree_depth: max_depth,
            epsilon_l: e_l,
            epsilon_g: e_g,
            epsilon_0: e_0,
            initial_epsilon_l: e_l,
            initial_epsilon_g: e_g,
            initial_epsilon_0: e_0,
            discount_l,
            discount_g,
            discount_0,
            global_strategy,
            force_exploration_of_non_sampled_actions: force_exploration,
            evaluation,
            playout_policy,
            manager,
            qtd_units,
            scripts: Rc::new(RefCell::new(scripts)),
            display_name: name.to_string(),
            tree: None,
            gs_to_start_from: None,
            player: 0,
            current_iteration: 0,
            max_actions_so_far: 0,
            rng: JavaRandom::new(seed),
            seed,
            total_runs: 0,
            total_cycles_executed: 0,
            total_actions_issued: 0,
            total_time: 0,
        }
    }

    pub fn reset_search(&mut self) {
        self.tree = None;
        self.gs_to_start_from = None;
    }

    pub fn start_new_computation(&mut self, player: i32, gs: GameState) -> Result<()> {
        self.player = player;
        self.current_iteration = 0;
        let bound = self.evaluation.upper_bound(&gs) as f64;
        let root = {
            let mut scripts = self.scripts.borrow_mut();
            CmabAssymetricMctsNode::new(
                player,
                1 - player,
                gs.clone(),
                None,
                0,
                bound,
                self.current_iteration,
                self.force_exploration_of_non_sampled_actions,
                self.manager,
                self.qtd_units,
                &mut scripts,
            )?
        };
        self.current_iteration += 1;
        if let Some(generator) = &root.move_generator {
            self.max_actions_so_far = self.max_actions_so_far.max(generator.size as i64);
        } else {
            self.max_actions_so_far = 0;
        }
        // Java passes the same `GameState` object to the root node and stores it
        // as `gs_to_start_from`; the node constructor may have advanced it past
        // idle cycles, so keep the advanced state.
        self.gs_to_start_from = Some(root.base.gs.clone());
        self.tree = Some(vec![root]);

        self.epsilon_l = self.initial_epsilon_l;
        self.epsilon_g = self.initial_epsilon_g;
        self.epsilon_0 = self.initial_epsilon_0;
        Ok(())
    }

    pub fn compute_during_one_game_frame(&mut self) -> Result<()> {
        let start = Instant::now();
        let mut count = 0;
        loop {
            if !self.iteration()? {
                break;
            }
            count += 1;
            let elapsed = start.elapsed().as_millis() as i64;
            if self.time_budget_ms >= 0 && elapsed >= self.time_budget_ms as i64 {
                break;
            }
            if self.iterations_budget >= 0 && count >= self.iterations_budget {
                break;
            }
        }
        self.total_time += start.elapsed().as_millis() as i64;
        self.total_cycles_executed += 1;
        Ok(())
    }

    pub fn iteration(&mut self) -> Result<bool> {
        let player = self.player;
        let max_depth = self.max_tree_depth;
        let epsilon_l = self.epsilon_l;
        let epsilon_g = self.epsilon_g;
        let epsilon_0 = self.epsilon_0;
        let global_strategy = self.global_strategy;
        let creation_id = self.current_iteration;
        self.current_iteration += 1;

        let leaf = {
            let nodes = self
                .tree
                .as_mut()
                .ok_or_else(|| Error::Invalid("search not started".to_string()))?;
            let mut scripts = self.scripts.borrow_mut();
            select_leaf(
                nodes,
                0,
                player,
                1 - player,
                epsilon_l,
                epsilon_g,
                epsilon_0,
                global_strategy,
                max_depth,
                creation_id,
                &mut self.rng,
                self.manager,
                self.qtd_units,
                &mut scripts,
            )?
        };

        let nodes = self
            .tree
            .as_mut()
            .ok_or_else(|| Error::Invalid("search not started".to_string()))?;
        let mut gs2 = nodes[leaf].base.gs.clone();
        simulate_lookahead(
            &mut gs2,
            self.max_simulation_time,
            self.playout_policy.as_mut(),
        );
        let start_time = self
            .gs_to_start_from
            .as_ref()
            .ok_or_else(|| Error::Invalid("search not started".to_string()))?
            .get_time();
        let time = gs2.get_time() - start_time;
        let evaluation = self.evaluation.evaluate(player, 1 - player, &gs2) as f64
            * 0.99f64.powf(time as f64 / 10.0);
        propagate_evaluation(nodes, leaf, evaluation, None)?;

        self.epsilon_0 *= self.discount_0;
        self.epsilon_l *= self.discount_l;
        self.epsilon_g *= self.discount_g;
        self.total_runs += 1;
        Ok(true)
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        let index = self.get_most_visited_action_idx();
        if index == -1 {
            return Ok(PlayerAction::new());
        }
        let nodes = self
            .tree
            .as_ref()
            .ok_or_else(|| Error::Invalid("search not started".to_string()))?;
        Ok(nodes[0]
            .base
            .actions
            .as_ref()
            .ok_or_else(|| Error::Invalid("actions missing".to_string()))?[index as usize]
            .clone())
    }

    pub fn get_most_visited_action_idx(&mut self) -> i32 {
        self.total_actions_issued += 1;
        self.tree
            .as_ref()
            .map(|nodes| get_most_visited_action_idx(nodes))
            .unwrap_or(-1)
    }

    pub fn statistics_string(&self) -> String {
        let runs_per_action = self.total_runs as f64 / self.total_actions_issued as f64;
        let runs_per_cycle = self.total_runs as f64 / self.total_cycles_executed as f64;
        let average_time = self.total_time as f64 / self.total_cycles_executed as f64;
        format!(
            "Total runs: {}, runs per action: {}, runs per cycle: {}, average time per cycle: {}, max branching factor: {}",
            self.total_runs,
            runs_per_action,
            runs_per_cycle,
            average_time,
            self.max_actions_so_far
        )
    }

    fn fresh_clone(&self) -> Self {
        let scripts = self
            .scripts
            .borrow()
            .iter()
            .map(|script| script.clone_box())
            .collect();
        Self::with_parameters(
            self.time_budget_ms,
            self.iterations_budget,
            self.max_simulation_time,
            self.max_tree_depth,
            self.initial_epsilon_l,
            self.discount_l,
            self.initial_epsilon_g,
            self.discount_g,
            self.initial_epsilon_0,
            self.discount_0,
            self.global_strategy,
            self.playout_policy.clone_box(),
            Arc::clone(&self.evaluation),
            self.force_exploration_of_non_sampled_actions,
            self.manager,
            self.qtd_units,
            scripts,
            &self.display_name,
            self.seed,
        )
    }
}

impl AI for CmabAssymetricMCTS {
    fn reset(&mut self) {
        self.tree = None;
        self.gs_to_start_from = None;
        self.total_runs = 0;
        self.total_cycles_executed = 0;
        self.total_actions_issued = 0;
        self.total_time = 0;
        self.current_iteration = 0;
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
        Box::new(self.fresh_clone())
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
                ParameterType::String,
                ParameterValue::String("RandomBiasedAI".to_string()),
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::String,
                ParameterValue::String("SimpleSqrtEvaluationFunction3".to_string()),
            ),
            ParameterSpecification::new(
                "ForceExplorationOfNonSampledActions",
                ParameterType::Boolean,
                ParameterValue::Bool(true),
            ),
        ]
    }

    fn statistics_string(&self) -> Option<String> {
        Some(self.statistics_string())
    }
}

impl crate::ai::AIWithComputationBudget for CmabAssymetricMCTS {
    fn time_budget(&self) -> i32 {
        self.time_budget_ms
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget_ms = milliseconds;
    }

    fn iterations_budget(&self) -> i32 {
        self.iterations_budget
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations_budget = iterations;
    }

    fn clone_budgeted(&self) -> Box<dyn crate::ai::AIWithComputationBudget> {
        Box::new(self.fresh_clone())
    }
}
