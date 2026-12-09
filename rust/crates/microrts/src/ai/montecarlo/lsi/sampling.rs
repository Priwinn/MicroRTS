//! Sampling helpers for LSI (`ai.montecarlo.lsi.Sampling`).
//!
//! The Java class uses `HashSet<PlayerAction>` and `HashSet<Integer>` in a few
//! places. Java's `PlayerAction` does not override `hashCode`, so those sets use
//! object identity and effectively never deduplicate independently constructed
//! actions. This port keeps every generated action in insertion order rather
//! than pretending that the collections are structural sets.
//!
//! The Java implementation also creates a fresh `java.util.Random` inside
//! `generatePlayerActionOneDist`; that is replaced by this instance's seeded RNG
//! so seeded experiments are reproducible.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use crate::action::{PlayerAction, ResourceUsage, UnitAction, TYPE_NONE};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::AI;
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId};

/// Java's `Double.MIN_VALUE`: the smallest positive subnormal, not Rust's
/// `f64::MIN_POSITIVE`.
pub const JAVA_DOUBLE_MIN_VALUE: f64 = f64::from_bits(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentOrderingType {
    Random,
    Entropy,
}

/// `Sampling.UnitActionTableEntry`.
#[derive(Clone, Debug)]
pub struct UnitActionTableEntry {
    pub idx: usize,
    pub u: Unit,
    pub nactions: usize,
    pub actions: Vec<UnitAction>,
    pub accum_evaluation: Vec<f64>,
    pub visit_count: Vec<i32>,
}

impl UnitActionTableEntry {
    pub fn new(idx: usize, unit: Unit, actions: Vec<UnitAction>) -> Self {
        let nactions = actions.len();
        Self {
            idx,
            u: unit,
            nactions,
            actions,
            accum_evaluation: vec![JAVA_DOUBLE_MIN_VALUE; nactions],
            visit_count: vec![0; nactions],
        }
    }
}

/// A joint action with an accumulated evaluation (`Pair<PlayerAction, Pair<..>>`
/// in Java's halving-elite sampler).
#[derive(Clone, Debug)]
pub struct ScoredPlayerAction {
    pub action: PlayerAction,
    pub evaluation_sum: f64,
    pub count: i32,
}

impl ScoredPlayerAction {
    pub fn average(&self) -> f64 {
        self.evaluation_sum / self.count as f64
    }
}

/// A joint action with a single running evaluation (`Pair<PlayerAction, Double>`
/// in Java's original halving sampler).
#[derive(Clone, Debug)]
pub struct EvaluatedPlayerAction {
    pub action: PlayerAction,
    pub evaluation: f64,
}

pub type SharedSimulationAI = Rc<RefCell<Box<dyn AI>>>;

pub struct Sampling {
    pub agent_ordering_type: AgentOrderingType,
    pub look_ahead: i32,
    pub eval_function: Arc<dyn EvaluationFunction>,
    /// Java's `simulationAi` is the same object held by `LSI`, not a clone.
    pub simulation_ai: SharedSimulationAI,
    pub simulation_count: i32,
    pub rng: JavaRandom,
}

impl Sampling {
    pub fn new(
        agent_ordering_type: AgentOrderingType,
        look_ahead: i32,
        simulation_ai: Box<dyn AI>,
        eval_function: Arc<dyn EvaluationFunction>,
        seed: i64,
    ) -> Self {
        Self::from_shared(
            agent_ordering_type,
            look_ahead,
            Rc::new(RefCell::new(simulation_ai)),
            eval_function,
            seed,
        )
    }

    pub fn from_shared(
        agent_ordering_type: AgentOrderingType,
        look_ahead: i32,
        simulation_ai: SharedSimulationAI,
        eval_function: Arc<dyn EvaluationFunction>,
        seed: i64,
    ) -> Self {
        Self {
            agent_ordering_type,
            look_ahead,
            eval_function,
            simulation_ai,
            simulation_count: 0,
            rng: JavaRandom::new(seed),
        }
    }

    pub fn evaluate_player_action(
        &mut self,
        player: i32,
        gs: &GameState,
        player_action: &PlayerAction,
        num_eval: i32,
    ) -> Result<f64> {
        let mut eval_mean = 0.0;
        for step in 0..num_eval {
            let mut action = player_action.clone();
            let mut gs3 = gs.clone_issue(&mut action);
            // Java clones twice here (`cloneIssue` followed by `clone`), but the
            // intermediate state is not observed: simulating the owned result of
            // `cloneIssue` directly leaves the rollout bit-identical and avoids
            // one full game-state copy per evaluation.
            let start_time = gs3.get_time();
            let lookahead_time = start_time + self.look_ahead;
            self.simulate(&mut gs3, lookahead_time)?;
            let time = gs3.get_time() - start_time;
            let eval = self.eval_function.evaluate(player, 1 - player, &gs3) as f64
                * 0.99f64.powf(time as f64 / 10.0);
            eval_mean = (step as f64 * eval_mean + eval) / (step + 1) as f64;
        }
        Ok(eval_mean)
    }

    fn simulate(&mut self, gs: &mut GameState, lookahead_time: i32) -> Result<()> {
        self.simulation_count += 1;
        let mut gameover = false;
        loop {
            if gs.is_complete() {
                gameover = gs.cycle()?;
            } else {
                let mut simulation_ai = self.simulation_ai.borrow_mut();
                let mut action0 = simulation_ai.get_action(0, gs)?;
                gs.issue(&mut action0);
                let mut action1 = simulation_ai.get_action(1, gs)?;
                gs.issue(&mut action1);
            }
            if gameover || gs.get_time() >= lookahead_time {
                break;
            }
        }
        Ok(())
    }

    fn shuffled_indices(&mut self, n: usize) -> Vec<usize> {
        let mut indices: Vec<usize> = (0..n).collect();
        // java.util.Collections.shuffle(List, Random).
        for i in (2..=n).rev() {
            let j = self.rng.next_int(i as i32) as usize;
            indices.swap(i - 1, j);
        }
        indices
    }

    pub fn generate_player_action_given_dist(
        &mut self,
        unit_action_table: &[UnitActionTableEntry],
        _player: i32,
        game_state: &GameState,
        distributions: &[Vec<f64>],
        forced_agent_order: Option<&[usize]>,
    ) -> Result<PlayerAction> {
        let mut base_ru = ResourceUsage::default();
        let pgs = game_state.pgs();
        for unit in &pgs.units {
            if let Some(assignment) = game_state.get_action_assignment(unit) {
                let ru = assignment
                    .action
                    .resource_usage(unit, pgs, game_state.utt());
                base_ru.merge(&ru);
            }
        }

        let mut player_action = PlayerAction::new();
        player_action.set_resource_usage(base_ru);

        let mut ent_list: Vec<(usize, f64)> = Vec::with_capacity(distributions.len());
        if let Some(forced) = forced_agent_order {
            for &agent_index in forced {
                ent_list.push((agent_index, 0.0));
            }
        } else {
            for (index, distribution) in distributions.iter().enumerate() {
                ent_list.push((index, Self::entropy(distribution)));
            }
            match self.agent_ordering_type {
                AgentOrderingType::Random => {
                    let order = self.shuffled_indices(ent_list.len());
                    let original = ent_list.clone();
                    for (target, source) in order.into_iter().enumerate() {
                        ent_list[target] = original[source];
                    }
                }
                AgentOrderingType::Entropy => {
                    ent_list.sort_by(|a, b| a.1.total_cmp(&b.1));
                }
            }
        }

        for (index, _) in ent_list {
            let distribution = distributions
                .get(index)
                .ok_or_else(|| Error::Invalid("invalid agent index".to_string()))?;
            let entry = unit_action_table
                .get(index)
                .ok_or_else(|| Error::Invalid("invalid action table index".to_string()))?;
            let mut code = Self::weighted_index(&mut self.rng, distribution);
            let mut action = entry.actions[code].clone();
            let mut action_usage = action.resource_usage(&entry.u, pgs, game_state.utt());

            if !player_action.r.consistent_with(&action_usage, pgs) {
                let mut distribution_list = distribution.clone();
                let mut outputs: Vec<usize> = (0..distribution.len()).collect();
                loop {
                    let position = outputs
                        .iter()
                        .position(|candidate| *candidate == code)
                        .ok_or_else(|| {
                            Error::Invalid("sampled action missing from distribution".to_string())
                        })?;
                    distribution_list.remove(position);
                    outputs.remove(position);
                    if outputs.is_empty() {
                        return Err(Error::Invalid(
                            "no consistent action remains in distribution".to_string(),
                        ));
                    }
                    code = Self::weighted_index_with_outputs(
                        &mut self.rng,
                        &distribution_list,
                        &outputs,
                    );
                    action = entry.actions[code].clone();
                    action_usage = action.resource_usage(&entry.u, pgs, game_state.utt());
                    if player_action.r.consistent_with(&action_usage, pgs) {
                        break;
                    }
                }
            }

            player_action.r.merge(&action_usage);
            player_action.add_unit_action(entry.u.clone(), action);
        }

        Ok(Self::reorder_player_action(
            player_action,
            unit_action_table,
        ))
    }

    pub fn generate_player_action_one_dist(
        &mut self,
        unit_action_table: &[UnitActionTableEntry],
        _player: i32,
        game_state: &GameState,
        distributions: &[Vec<f64>],
    ) -> Result<PlayerAction> {
        let mut base_ru = ResourceUsage::default();
        let pgs = game_state.pgs();
        for unit in &pgs.units {
            if let Some(assignment) = game_state.get_action_assignment(unit) {
                let ru = assignment
                    .action
                    .resource_usage(unit, pgs, game_state.utt());
                base_ru.merge(&ru);
            }
        }

        let mut player_action = PlayerAction::new();
        player_action.set_resource_usage(base_ru);

        let mut index_table: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut dist_table: Vec<(f64, Vec<f64>)> = Vec::new();
        for (index, action_dist) in distributions.iter().enumerate() {
            let sum: f64 = action_dist.iter().sum();
            dist_table.push((sum, action_dist.clone()));
            index_table.push((index, (0..action_dist.len()).collect()));
        }

        let mut density: f64 = dist_table.iter().map(|(sum, _)| *sum).sum();
        while !dist_table.is_empty() {
            let mut random = self.rng.next_double() * density;
            for x in 0..dist_table.len() {
                if random > dist_table[x].0 {
                    random -= dist_table[x].0;
                    continue;
                }

                let mut y = 0;
                while y < dist_table[x].1.len() {
                    if random > dist_table[x].1[y] {
                        random -= dist_table[x].1[y];
                        y += 1;
                        continue;
                    }

                    let table_index = index_table[x].0;
                    let action_index = index_table[x].1[y];
                    let entry = &unit_action_table[table_index];
                    let action = entry.actions[action_index].clone();
                    let action_usage = action.resource_usage(&entry.u, pgs, game_state.utt());

                    if !player_action.r.consistent_with(&action_usage, pgs) {
                        density -= dist_table[x].1[y];
                        dist_table[x].0 -= dist_table[x].1[y];
                        dist_table[x].1.remove(y);
                        index_table[x].1.remove(y);
                        // Java does not break here: y is incremented and the
                        // element after the removed one is skipped.
                        y += 1;
                    } else {
                        density -= dist_table[x].0;
                        dist_table.remove(x);
                        index_table.remove(x);
                        player_action.r.merge(&action_usage);
                        player_action.add_unit_action(entry.u.clone(), action);
                        break;
                    }
                }
                break;
            }
        }
        Ok(player_action)
    }

    pub fn generate_player_action_all(
        &self,
        unit_action_table: &[UnitActionTableEntry],
        _player: i32,
        game_state: &GameState,
        include_noops: bool,
    ) -> Result<Vec<PlayerAction>> {
        let mut base_ru = ResourceUsage::default();
        let pgs = game_state.pgs();
        for unit in &pgs.units {
            if let Some(assignment) = game_state.get_action_assignment(unit) {
                let ru = assignment
                    .action
                    .resource_usage(unit, pgs, game_state.utt());
                base_ru.merge(&ru);
            }
        }

        // Java uses HashSet<Integer> for each domain; iteration is ascending for
        // the small non-negative action indices used here.
        let domains: Vec<Vec<usize>> = unit_action_table
            .iter()
            .map(|entry| {
                entry
                    .actions
                    .iter()
                    .enumerate()
                    .filter(|(_, action)| action.action_type != TYPE_NONE || include_noops)
                    .map(|(index, _)| index)
                    .collect()
            })
            .collect();

        let mut size: i64 = 1;
        for domain in &domains {
            size = size.saturating_mul(domain.len() as i64);
        }

        let mut action_set = Vec::new();
        if !domains.is_empty() {
            for element_index in 0..size {
                let mut remaining = element_index;
                let mut element = Vec::with_capacity(domains.len());
                let mut overflow = false;
                for domain in &domains {
                    if domain.is_empty() {
                        overflow = true;
                        break;
                    }
                    let current = remaining % domain.len() as i64;
                    remaining /= domain.len() as i64;
                    element.push(domain[current as usize]);
                }
                if overflow || remaining > 0 {
                    continue;
                }

                let mut player_action = PlayerAction::new();
                player_action.set_resource_usage(base_ru.clone());
                let mut valid = true;
                for (i, action_index) in element.into_iter().enumerate() {
                    let entry = &unit_action_table[i];
                    let action = entry.actions[action_index].clone();
                    let usage = action.resource_usage(&entry.u, pgs, game_state.utt());
                    if !player_action.consistent_with(&usage, pgs) {
                        valid = false;
                        break;
                    }
                    // Java does not merge the usage here; preserve that bug.
                    player_action.add_unit_action(entry.u.clone(), action);
                }
                if valid {
                    action_set.push(player_action);
                }
            }
        }
        if action_set.is_empty() {
            action_set.push(PlayerAction::new());
        }
        Ok(action_set)
    }

    pub fn halved_sampling(
        &mut self,
        mut action_list: Vec<ScoredPlayerAction>,
        game_state: &GameState,
        player: i32,
        num: i32,
    ) -> Result<Vec<ScoredPlayerAction>> {
        for pair in &mut action_list {
            let eval = self.evaluate_player_action(player, game_state, &pair.action, num)?;
            pair.evaluation_sum += eval;
            pair.count += num;
        }
        action_list.sort_by(|a, b| b.average().total_cmp(&a.average()));
        let keep = action_list.len() / 2 + 1;
        action_list.truncate(keep);
        Ok(action_list)
    }

    pub fn halved_original_sampling(
        &mut self,
        mut action_list: Vec<EvaluatedPlayerAction>,
        game_state: &GameState,
        player: i32,
        num_eval: i32,
        num_eval_previous: i32,
    ) -> Result<Vec<EvaluatedPlayerAction>> {
        for pair in &mut action_list {
            let eval = self.evaluate_player_action(player, game_state, &pair.action, num_eval)?;
            pair.evaluation = (pair.evaluation * num_eval_previous as f64 + eval * num_eval as f64)
                / (num_eval_previous + num_eval) as f64;
        }
        action_list.sort_by(|a, b| b.evaluation.total_cmp(&a.evaluation));
        let keep = action_list.len() / 2 + 1;
        action_list.truncate(keep);
        Ok(action_list)
    }

    pub fn halved_original_sampling_fill(
        &mut self,
        mut action_list: Vec<EvaluatedPlayerAction>,
        game_state: &GameState,
        player: i32,
        num_eval: i32,
        num_eval_previous: i32,
    ) -> Result<Vec<EvaluatedPlayerAction>> {
        for pair in &mut action_list {
            let eval = self.evaluate_player_action(player, game_state, &pair.action, num_eval)?;
            pair.evaluation = (pair.evaluation * num_eval_previous as f64 + eval * num_eval as f64)
                / (num_eval_previous + num_eval) as f64;
        }
        action_list.sort_by(|a, b| b.evaluation.total_cmp(&a.evaluation));
        let keep = action_list.len() / 2;
        action_list.truncate(keep);
        Ok(action_list)
    }

    pub fn entropy(distribution: &[f64]) -> f64 {
        let sum: f64 = distribution.iter().sum();
        let mut ent = 0.0;
        for prob in distribution {
            if *prob == 0.0 {
                continue;
            }
            ent -= (prob / sum) * Self::log(*prob / sum, 2.0);
        }
        ent
    }

    pub fn difference(
        &self,
        unit_action_table: &[UnitActionTableEntry],
        distributions: &[Vec<f64>],
        player_action: &PlayerAction,
        agent_index: usize,
    ) -> f64 {
        let action = &player_action.actions[agent_index].1;
        let mut j = 0;
        for candidate in &unit_action_table[agent_index].actions {
            if candidate.java_eq(action) {
                break;
            }
            j += 1;
        }
        let distribution = &distributions[agent_index];
        distribution[j] - distribution[distribution.len() - 1]
    }

    pub fn reset_simulation_count(&mut self) {
        self.simulation_count = 0;
    }

    pub fn simulation_count(&self) -> i32 {
        self.simulation_count
    }

    pub fn increase_simulation_count(&mut self, amount: f64) {
        // Java's compound assignment converts the double back to int.
        self.simulation_count += amount as i32;
    }

    pub fn log(x: f64, base: f64) -> f64 {
        x.ln() / base.ln()
    }

    pub fn weighted_index(rng: &mut JavaRandom, distribution: &[f64]) -> usize {
        let total: f64 = distribution.iter().sum();
        if total == 0.0 {
            return rng.next_int(distribution.len() as i32) as usize;
        }
        let tmp = rng.next_double() * total;
        let mut accum = 0.0;
        for (index, value) in distribution.iter().enumerate() {
            accum += *value;
            if accum >= tmp {
                return index;
            }
        }
        distribution.len() - 1
    }

    fn weighted_index_with_outputs(
        rng: &mut JavaRandom,
        distribution: &[f64],
        outputs: &[usize],
    ) -> usize {
        let total: f64 = distribution.iter().sum();
        if total == 0.0 {
            return outputs[rng.next_int(outputs.len() as i32) as usize];
        }
        let tmp = rng.next_double() * total;
        let mut accum = 0.0;
        for (index, value) in distribution.iter().enumerate() {
            accum += *value;
            if accum >= tmp {
                return outputs[index];
            }
        }
        *outputs.last().unwrap()
    }

    pub fn reorder_player_action(
        player_action: PlayerAction,
        unit_action_table: &[UnitActionTableEntry],
    ) -> PlayerAction {
        let mut ordered = PlayerAction::new();
        for entry in unit_action_table {
            for (unit, action) in &player_action.actions {
                if unit.slot == entry.u.slot {
                    ordered.add_unit_action(unit.clone(), action.clone());
                }
            }
        }
        ordered
    }
}

/// The unit type of a table entry, useful to callers that only have the table.
pub fn entry_unit_type(entry: &UnitActionTableEntry) -> UnitTypeId {
    entry.u.type_id
}
