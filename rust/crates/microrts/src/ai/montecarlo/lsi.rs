//! Local Search Inspired (LSI) Monte Carlo agent
//! (`ai.montecarlo.lsi.LSI`).
//!
//! The implementation follows the Java control flow, including the less
//! intuitive parts: `HALVING` is routed to `stageEvaluateHalvingFill`, the
//! per-agent generation loop uses Java's identity-based collections, and
//! several normalization passes are deliberately preserved even when they can
//! produce negative weights.
//!
//! Java's `HashSet<PlayerAction>` and `LinkedHashMap<PlayerAction, ...>` rely on
//! object identity (`PlayerAction` overrides `equals` but not `hashCode`). This
//! port therefore keeps generated joint actions in vectors and does not
//! deduplicate structurally equal actions. The iteration order of those Java
//! identity hash collections is not reproducible; insertion order is used here.

pub mod sampling;

pub use sampling::{
    AgentOrderingType, EvaluatedPlayerAction, ScoredPlayerAction, UnitActionTableEntry,
    JAVA_DOUBLE_MIN_VALUE,
};

use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;
use std::sync::Arc;

use crate::action::PlayerActionGenerator;
use crate::ai::evaluation::{EvaluationFunction, SimpleSqrtEvaluationFunction};
use crate::ai::montecarlo::lsi::sampling::{Sampling, SharedSimulationAI};
use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, RandomBiasedAI,
    AI,
};
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::UnitTypeTable;
use crate::PlayerAction;

const NORMALIZATION_EPSILON: f64 = 0.01;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EstimateType {
    RandomTail,
    RandomTailElite,
    NoopTail,
    Random,
    AllCombinations,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EstimateReuseType {
    All,
    Single,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerateType {
    OneDist,
    PerAgent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvaluateType {
    Halving,
    HalvingElite,
    Best,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelaxationType {
    None,
    PreRandom,
    Epoch,
    Max,
    Mean,
    Median,
    MaxEnt,
    MinEnt,
    PostRandom,
    PostEntropyMax,
    PostEntropyMin,
    PostMaxDiff,
    PostMaxTimeNormalize,
}

#[derive(Clone)]
struct ElitePlayerAction {
    action: PlayerAction,
    evaluation_sum: f64,
    count: i32,
}

pub struct LSI {
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub lookahead: i32,
    pub split: f64,
    pub estimate_type: EstimateType,
    pub estimate_reuse_type: EstimateReuseType,
    pub generate_type: GenerateType,
    pub agent_ordering_type: AgentOrderingType,
    pub evaluate_type: EvaluateType,
    pub elite_reuse: bool,
    pub relaxation_type: RelaxationType,
    pub relaxation_limit: i32,
    pub epochal: bool,
    /// Shared with `sampling`, exactly like Java's single `simulationAi` object.
    pub simulation_ai: SharedSimulationAI,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub seed: i64,
    pub rnd: JavaRandom,
    pub sampling: Sampling,

    pub nof_plays: i32,
    pub nof_noops: i32,
    pub nof_samples: i32,
    pub nof_played_units: i32,
    pub nof_actions: i32,
    pub action_count: i32,

    elite_player_actions: Vec<ElitePlayerAction>,
    next_epoch_units: Vec<u64>,
    epoch_units: Option<Vec<u64>>,
}

impl LSI {
    pub fn new(_utt: UnitTypeTable) -> Self {
        Self::with_seed(0)
    }

    pub fn with_seed(seed: i64) -> Self {
        let simulation_ai: Box<dyn AI> = Box::new(RandomBiasedAI::new(seed));
        Self::with_config(
            100,
            100,
            0.25,
            EstimateType::RandomTail,
            EstimateReuseType::All,
            GenerateType::PerAgent,
            AgentOrderingType::Entropy,
            EvaluateType::Halving,
            false,
            RelaxationType::None,
            2,
            false,
            simulation_ai,
            Arc::new(SimpleSqrtEvaluationFunction::number3()),
            seed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_config(
        available_simulation_count: i32,
        lookahead: i32,
        split: f64,
        estimate_type: EstimateType,
        estimate_reuse_type: EstimateReuseType,
        generate_type: GenerateType,
        agent_ordering_type: AgentOrderingType,
        evaluate_type: EvaluateType,
        elite_reuse: bool,
        relaxation_type: RelaxationType,
        relaxation_limit: i32,
        epochal: bool,
        simulation_ai: Box<dyn AI>,
        evaluation: Arc<dyn EvaluationFunction>,
        seed: i64,
    ) -> Self {
        Self::with_shared_simulation_ai(
            available_simulation_count,
            lookahead,
            split,
            estimate_type,
            estimate_reuse_type,
            generate_type,
            agent_ordering_type,
            evaluate_type,
            elite_reuse,
            relaxation_type,
            relaxation_limit,
            epochal,
            Rc::new(RefCell::new(simulation_ai)),
            evaluation,
            seed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_shared_simulation_ai(
        available_simulation_count: i32,
        lookahead: i32,
        split: f64,
        estimate_type: EstimateType,
        estimate_reuse_type: EstimateReuseType,
        generate_type: GenerateType,
        agent_ordering_type: AgentOrderingType,
        evaluate_type: EvaluateType,
        elite_reuse: bool,
        relaxation_type: RelaxationType,
        relaxation_limit: i32,
        epochal: bool,
        simulation_ai: SharedSimulationAI,
        evaluation: Arc<dyn EvaluationFunction>,
        seed: i64,
    ) -> Self {
        let sampling = Sampling::from_shared(
            agent_ordering_type,
            lookahead,
            Rc::clone(&simulation_ai),
            Arc::clone(&evaluation),
            seed,
        );
        Self {
            time_budget_ms: -1,
            iterations: available_simulation_count,
            lookahead,
            split,
            estimate_type,
            estimate_reuse_type,
            generate_type,
            agent_ordering_type,
            evaluate_type,
            elite_reuse,
            relaxation_type,
            relaxation_limit,
            epochal,
            simulation_ai,
            evaluation,
            seed,
            rnd: JavaRandom::new(seed),
            sampling,
            nof_plays: 0,
            nof_noops: 0,
            nof_samples: 0,
            nof_played_units: 0,
            nof_actions: 0,
            action_count: 0,
            elite_player_actions: Vec::new(),
            next_epoch_units: Vec::new(),
            epoch_units: None,
        }
    }

    /// Java's `getSimulationAI`. The name is returned rather than the trait
    /// object so the shared mutable ownership stays encapsulated.
    pub fn get_simulation_ai_name(&self) -> String {
        self.simulation_ai.borrow().name().to_string()
    }

    /// Java's `setSimulationAI` updates the LSI field but not the `Sampling`
    /// helper constructed earlier. That bug is preserved here.
    pub fn set_simulation_ai(&mut self, simulation_ai: Box<dyn AI>) {
        self.simulation_ai = Rc::new(RefCell::new(simulation_ai));
    }

    fn log2int(n: i32) -> i32 {
        assert!(n > 0, "n must be positive");
        31 - n.leading_zeros() as i32
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (2..=values.len()).rev() {
            let j = self.rnd.next_int(i as i32) as usize;
            values.swap(i - 1, j);
        }
    }

    fn get_relaxed_agent_indices_random(
        &mut self,
        unit_action_table: &[UnitActionTableEntry],
    ) -> Vec<usize> {
        let mut indices = Vec::new();
        let no_to_remove = unit_action_table.len() as i64 - self.relaxation_limit as i64;
        if no_to_remove > 0 {
            for i in 0..unit_action_table.len() {
                indices.push(i);
            }
            self.shuffle(&mut indices);
            indices.truncate(no_to_remove as usize);
            indices.sort_unstable();
            indices.reverse();
        }
        indices
    }

    /// Java's `isPlayerActionValid`, with the resource usage of the actions
    /// already in progress supplied by the caller. The game state does not
    /// change during an estimate/generate stage, so one computation per stage
    /// is equivalent to Java's per-candidate scan.
    fn is_player_action_valid_with_base(
        gs: &GameState,
        player_action: &mut PlayerAction,
        state_resource_usage: &crate::action::ResourceUsage,
    ) -> bool {
        let pgs = gs.pgs();
        let mut action_resource_usage = crate::action::ResourceUsage::default();
        for (unit, action) in &player_action.actions {
            let usage = action.resource_usage(unit, pgs, gs.utt());
            action_resource_usage.merge(&usage);
        }
        player_action.set_resource_usage(action_resource_usage);
        player_action.consistent_with(state_resource_usage, pgs)
    }

    fn prepare_unit_action_table(
        &mut self,
        game_state: &GameState,
        player: i32,
    ) -> Result<Vec<UnitActionTableEntry>> {
        let generator = PlayerActionGenerator::new(game_state, player, 10)?;
        let mut table = Vec::new();
        self.action_count = 0;
        for (index, (unit, actions)) in generator.choices.into_iter().enumerate() {
            let entry = UnitActionTableEntry::new(index, unit, actions);
            self.action_count += entry.nactions as i32;
            table.push(entry);
        }
        Ok(table)
    }

    fn stage_generate_noop_tail(
        &mut self,
        player: i32,
        game_state: &GameState,
        unit_action_table: &[UnitActionTableEntry],
    ) -> Result<Vec<Vec<f64>>> {
        let mut current_player_action = PlayerAction::new();
        current_player_action.fill_with_nones(game_state, player, 10);
        let base_usage = game_state.get_resource_usage();

        let mut reduced_action_count = self.action_count;
        for (i, entry) in unit_action_table.iter().enumerate() {
            for action in &entry.actions {
                let mut neighbour = current_player_action.clone();
                neighbour.actions[i] = (entry.u.clone(), action.clone());
                if !Self::is_player_action_valid_with_base(
                    game_state,
                    &mut neighbour,
                    &base_usage,
                ) {
                    reduced_action_count -= 1;
                }
            }
        }

        let mut distributions = Vec::new();
        for (i, entry) in unit_action_table.iter().enumerate() {
            let mut distribution = vec![0.0; entry.nactions];
            let mut min = f64::INFINITY;
            for (idx, action) in entry.actions.iter().enumerate() {
                let mut neighbour = current_player_action.clone();
                neighbour.actions[i] = (entry.u.clone(), action.clone());
                if Self::is_player_action_valid_with_base(game_state, &mut neighbour, &base_usage) {
                    let evaluation = self.sampling.evaluate_player_action(
                        player,
                        game_state,
                        &neighbour,
                        (self.iterations as f64 * self.split / reduced_action_count as f64) as i32,
                    )?;
                    distribution[idx] = evaluation;
                    if evaluation < min {
                        min = evaluation;
                    }
                } else {
                    distribution[idx] = f64::NEG_INFINITY;
                }
            }

            for value in &mut distribution {
                if value.is_infinite() {
                    *value = 0.0;
                }
                if *value == JAVA_DOUBLE_MIN_VALUE {
                    *value = NORMALIZATION_EPSILON;
                } else {
                    *value -= min - NORMALIZATION_EPSILON;
                }
                if *value < 0.0 || value.is_nan() {
                    eprintln!("Negative/NaN distribution!");
                }
            }
            distributions.push(distribution);
        }
        Ok(distributions)
    }

    fn update_action_eval_single(
        unit_action_table: &mut [UnitActionTableEntry],
        player_action: &PlayerAction,
        agent_index: usize,
        evaluation: f64,
    ) {
        let agent_entry = &mut unit_action_table[agent_index];
        for (action_index, action) in agent_entry.actions.iter().enumerate() {
            if action.java_eq(&player_action.actions[agent_index].1) {
                let count = agent_entry.visit_count[action_index] as f64;
                agent_entry.accum_evaluation[action_index] =
                    (agent_entry.accum_evaluation[action_index] * count + evaluation)
                        / (count + 1.0);
                agent_entry.visit_count[action_index] += 1;
            }
        }
    }

    fn update_action_eval_all(
        unit_action_table: &mut [UnitActionTableEntry],
        player_action: &PlayerAction,
        _agent_index: usize,
        evaluation: f64,
    ) {
        for (agent_index, agent_entry) in unit_action_table.iter_mut().enumerate() {
            for (action_index, action) in agent_entry.actions.iter().enumerate() {
                if action.java_eq(&player_action.actions[agent_index].1) {
                    let count = agent_entry.visit_count[action_index] as f64;
                    agent_entry.accum_evaluation[action_index] =
                        (agent_entry.accum_evaluation[action_index] * count + evaluation)
                            / (count + 1.0);
                    agent_entry.visit_count[action_index] += 1;
                }
            }
        }
    }

    fn update_action_eval(
        &self,
        unit_action_table: &mut [UnitActionTableEntry],
        player_action: &PlayerAction,
        agent_index: usize,
        evaluation: f64,
    ) {
        match self.estimate_reuse_type {
            EstimateReuseType::Single => Self::update_action_eval_single(
                unit_action_table,
                player_action,
                agent_index,
                evaluation,
            ),
            EstimateReuseType::All => Self::update_action_eval_all(
                unit_action_table,
                player_action,
                agent_index,
                evaluation,
            ),
        }
    }

    fn stage_generate_random_tail(
        &mut self,
        player: i32,
        game_state: &GameState,
        unit_action_table: &[UnitActionTableEntry],
    ) -> Result<Vec<Vec<f64>>> {
        let mut action_dist: Vec<Vec<f64>> = unit_action_table
            .iter()
            .map(|entry| vec![0.0; entry.nactions])
            .collect();

        let mut sample = 0i32;
        let mut complete_once = false;
        let mut mutable_table = unit_action_table.to_vec();
        let base_usage = game_state.get_resource_usage();
        'roundrobin: loop {
            for (agent_index, entry) in unit_action_table.iter().enumerate() {
                for (action_index, _action) in entry.actions.iter().enumerate() {
                    // Java constructs and shuffles this order, but then never
                    // uses it. Consume the same random draws anyway.
                    let mut agent_order: Vec<usize> = (0..unit_action_table.len())
                        .filter(|index| *index != agent_index)
                        .collect();
                    self.shuffle(&mut agent_order);
                    agent_order.insert(0, agent_index);

                    action_dist[agent_index][action_index] = 1.0;
                    let mut neighbour = self.sampling.generate_player_action_given_dist(
                        unit_action_table,
                        player,
                        game_state,
                        &action_dist,
                        None,
                    )?;
                    action_dist[agent_index][action_index] = 0.0;
                    neighbour = Sampling::reorder_player_action(neighbour, unit_action_table);

                    if !Self::is_player_action_valid_with_base(
                        game_state,
                        &mut neighbour,
                        &base_usage,
                    ) {
                        return Err(Error::Invalid(
                            "Should generate only valid combinations!".to_string(),
                        ));
                    }

                    let evaluation = self
                        .sampling
                        .evaluate_player_action(player, game_state, &neighbour, 1)?;
                    self.update_action_eval(
                        &mut mutable_table,
                        &neighbour,
                        agent_index,
                        evaluation,
                    );
                    sample += 1;
                    if sample as f64 >= self.iterations as f64 * self.split {
                        break 'roundrobin;
                    }
                }
            }
            complete_once = true;
        }
        if !complete_once {
            eprintln!(
                "Generate did not complete even one round! {} >= ({} * {})",
                sample, self.iterations, self.split
            );
        }

        let mut distributions = Vec::new();
        for entry in &mutable_table {
            let mut min = f64::INFINITY;
            for accum_eval in &entry.accum_evaluation {
                if *accum_eval < min {
                    min = *accum_eval;
                }
            }
            let mut normalized = Vec::with_capacity(entry.accum_evaluation.len());
            for value in &entry.accum_evaluation {
                let mut value = *value;
                if value == JAVA_DOUBLE_MIN_VALUE {
                    if self.elite_reuse {
                        value = NORMALIZATION_EPSILON;
                    } else {
                        value -= min - NORMALIZATION_EPSILON;
                    }
                } else {
                    value -= min - NORMALIZATION_EPSILON;
                }
                if value < 0.0 || value.is_nan() {
                    eprintln!("Negative/NaN distribution!");
                }
                normalized.push(value);
            }
            distributions.push(normalized);
        }
        Ok(distributions)
    }

    fn stage_generate_random(&self, unit_action_table: &[UnitActionTableEntry]) -> Vec<Vec<f64>> {
        unit_action_table
            .iter()
            .map(|entry| vec![0.0; entry.nactions])
            .collect()
    }

    fn stage_generate_random_tail_elite(
        &mut self,
        player: i32,
        game_state: &GameState,
        unit_action_table: &[UnitActionTableEntry],
    ) -> Result<Vec<Vec<f64>>> {
        let mut sample = 0i32;
        let mut mutable_table = unit_action_table.to_vec();
        let base_usage = game_state.get_resource_usage();
        while (sample as f64) < self.iterations as f64 * self.split {
            for (agent_index, entry) in unit_action_table.iter().enumerate() {
                for action in &entry.actions {
                    let mut neighbour = PlayerAction::new();
                    for random_entry in unit_action_table {
                        let index = self.rnd.next_int(random_entry.nactions as i32) as usize;
                        neighbour.add_unit_action(
                            random_entry.u.clone(),
                            random_entry.actions[index].clone(),
                        );
                    }
                    neighbour.actions[agent_index] = (entry.u.clone(), action.clone());

                    if Self::is_player_action_valid_with_base(
                        game_state,
                        &mut neighbour,
                        &base_usage,
                    ) {
                        sample += 1;
                        let evaluation = self
                            .sampling
                            .evaluate_player_action(player, game_state, &neighbour, 1)?;
                        if self.elite_reuse {
                            // Java's map keys are identities, so a newly built
                            // joint action never matches an existing entry.
                            self.elite_player_actions.push(ElitePlayerAction {
                                action: neighbour.clone(),
                                evaluation_sum: evaluation,
                                count: 1,
                            });
                        }
                        self.update_action_eval(
                            &mut mutable_table,
                            &neighbour,
                            agent_index,
                            evaluation,
                        );
                    }
                }
            }
        }

        let mut distributions = Vec::new();
        for entry in &mutable_table {
            let mut min = f64::INFINITY;
            for accum_eval in &entry.accum_evaluation {
                if *accum_eval < min {
                    min = *accum_eval;
                }
            }
            let mut normalized = Vec::with_capacity(entry.accum_evaluation.len());
            for value in &entry.accum_evaluation {
                let mut value = *value;
                value -= min - NORMALIZATION_EPSILON;
                if value < 0.0 || value.is_nan() {
                    eprintln!("Negative/NaN distribution!");
                }
                normalized.push(value);
            }
            distributions.push(normalized);
        }
        Ok(distributions)
    }

    fn stage_choose_player_actions_all_relaxation(
        &mut self,
        distributions: &mut [Vec<f64>],
        player: i32,
        game_state: &GameState,
        unit_action_table: &mut Vec<UnitActionTableEntry>,
    ) -> Result<Vec<PlayerAction>> {
        if self.relaxation_limit > 0
            && unit_action_table.len() as i64 - self.relaxation_limit as i64 >= 1
        {
            let mut chosen_actions: Vec<(usize, f64)> = Vec::new();
            for (index, distribution) in distributions.iter_mut().enumerate() {
                let value = match self.relaxation_type {
                    RelaxationType::Max => {
                        distribution.sort_by(|a, b| a.total_cmp(b));
                        *distribution.last().unwrap()
                    }
                    RelaxationType::Mean => {
                        distribution.iter().sum::<f64>() / distribution.len() as f64
                    }
                    RelaxationType::Median => {
                        distribution.sort_by(|a, b| a.total_cmp(b));
                        if distribution.len() % 2 == 0 {
                            (distribution[distribution.len() / 2]
                                + distribution[distribution.len() / 2 - 1])
                                / 2.0
                        } else {
                            distribution[distribution.len() / 2]
                        }
                    }
                    RelaxationType::MaxEnt => Sampling::entropy(distribution),
                    RelaxationType::MinEnt => 1.0 / Sampling::entropy(distribution),
                    _ => {
                        return Err(Error::Invalid("Unknown RelaxationType".to_string()));
                    }
                };
                chosen_actions.push((index, value));
            }

            chosen_actions.sort_by(|a, b| a.1.total_cmp(&b.1));
            let keep = chosen_actions.len() - self.relaxation_limit as usize;
            chosen_actions.truncate(keep);
            chosen_actions.sort_by_key(|action| std::cmp::Reverse(action.0));
            for (index, _) in chosen_actions {
                unit_action_table.remove(index);
            }
        }
        self.sampling
            .generate_player_action_all(unit_action_table, player, game_state, false)
    }

    fn stage_choose_player_action_by_dist(
        &mut self,
        distributions: &[Vec<f64>],
        player: i32,
        game_state: &GameState,
        unit_action_table: &[UnitActionTableEntry],
    ) -> Result<Vec<PlayerAction>> {
        let budget = (self.iterations as f64 * (1.0 - self.split)) as i32;
        let mut action_count = 1i32;
        loop {
            action_count += 1;
            let ratio =
                (budget / action_count) as f64 / Sampling::log(action_count as f64, 2.0).ceil();
            if ratio as i32 == 1 {
                break;
            }
        }

        let mut action_set = Vec::new();
        for _ in 0..action_count {
            let player_action = match self.generate_type {
                GenerateType::PerAgent => self.sampling.generate_player_action_given_dist(
                    unit_action_table,
                    player,
                    game_state,
                    distributions,
                    None,
                )?,
                GenerateType::OneDist => self.sampling.generate_player_action_one_dist(
                    unit_action_table,
                    player,
                    game_state,
                    distributions,
                )?,
            };
            // Java's HashSet keys are identities, so every generated action is
            // added even when it is structurally identical to an earlier one.
            action_set.push(player_action);
        }
        Ok(action_set)
    }

    pub fn stage_evaluate_halving(
        &mut self,
        action_set: Vec<PlayerAction>,
        player: i32,
        game_state: &GameState,
    ) -> Result<PlayerAction> {
        let budget = (self.iterations as f64 * (1.0 - self.split)) as i32;
        let mut action_list: Vec<EvaluatedPlayerAction> = action_set
            .into_iter()
            .map(|action| EvaluatedPlayerAction {
                action,
                evaluation: 0.0,
            })
            .collect();
        self.action_count = action_list.len() as i32;
        let log2ceil = Sampling::log(action_list.len() as f64, 2.0).ceil();
        let r_sup = Self::log2int(action_list.len() as i32);
        let mut residue_action_count = action_list.len() as i32;
        let mut residue_sample_count = 0i32;
        for _ in 0..r_sup {
            let sample_count = budget / residue_action_count / log2ceil as i32;
            residue_sample_count += sample_count * residue_action_count;
            residue_action_count /= 2;
        }
        let mut residue = budget - residue_sample_count;
        let mut sample_count_sum = 0i32;
        for _ in 0..r_sup - 1 {
            let mut sample_count = budget / action_list.len() as i32 / log2ceil as i32;
            sample_count += residue / action_list.len() as i32;
            residue -= residue / action_list.len() as i32 * action_list.len() as i32;
            action_list = self.sampling.halved_original_sampling(
                action_list,
                game_state,
                player,
                sample_count,
                sample_count_sum,
            )?;
            sample_count_sum += sample_count;
        }
        let final_count = (budget - self.sampling.simulation_count()) / action_list.len() as i32;
        action_list = self.sampling.halved_original_sampling(
            action_list,
            game_state,
            player,
            final_count,
            sample_count_sum,
        )?;
        Ok(action_list[0].action.clone())
    }

    fn stage_evaluate_halving_fill(
        &mut self,
        action_set: Vec<PlayerAction>,
        player: i32,
        game_state: &GameState,
    ) -> Result<PlayerAction> {
        let budget = (self.iterations as f64 * (1.0 - self.split)) as i32;
        let mut action_list: Vec<EvaluatedPlayerAction> = action_set
            .into_iter()
            .map(|action| EvaluatedPlayerAction {
                action,
                evaluation: 0.0,
            })
            .collect();
        self.action_count = action_list.len() as i32;
        let no_of_layers = Self::log2int(action_list.len() as i32);
        let mut residue_action_count = action_list.len() as i32;
        let mut residue_sample_count = 0i32;
        for _ in 0..no_of_layers {
            let sample_count = budget / residue_action_count / no_of_layers;
            residue_sample_count += sample_count * residue_action_count;
            residue_action_count /= 2;
        }
        let mut residue = budget - residue_sample_count;
        let mut sample_count_sum = 0i32;
        for _ in 0..no_of_layers {
            let mut sample_count = budget / action_list.len() as i32 / no_of_layers;
            sample_count += residue / action_list.len() as i32;
            residue -= residue / action_list.len() as i32 * action_list.len() as i32;
            action_list = self.sampling.halved_original_sampling_fill(
                action_list,
                game_state,
                player,
                sample_count,
                sample_count_sum,
            )?;
            sample_count_sum += sample_count;
        }
        Ok(action_list[0].action.clone())
    }

    fn stage_evaluate_elite_halving(
        &mut self,
        action_set: Vec<PlayerAction>,
        player: i32,
        game_state: &GameState,
    ) -> Result<PlayerAction> {
        let budget = (self.iterations as f64 * (1.0 - self.split)) as i32;
        let mut action_list: Vec<ScoredPlayerAction> = action_set
            .into_iter()
            .map(|action| ScoredPlayerAction {
                action,
                evaluation_sum: 0.0,
                count: 0,
            })
            .collect();

        if self.elite_reuse {
            let mut elite_entries = self.elite_player_actions.clone();
            elite_entries.sort_by(|a, b| {
                (b.evaluation_sum / b.count as f64).total_cmp(&(a.evaluation_sum / a.count as f64))
            });
            let action_count = action_list.len();
            while !elite_entries.is_empty() {
                let elite = elite_entries.remove(0);
                // Identity-keyed Java set/map: never a structural match.
                action_list.push(ScoredPlayerAction {
                    action: elite.action,
                    evaluation_sum: elite.evaluation_sum,
                    count: elite.count,
                });
                if action_list.len() >= action_count {
                    break;
                }
            }
        }

        self.action_count = action_list.len() as i32;
        let log2ceil = Sampling::log(action_list.len() as f64, 2.0).ceil();
        let r_sup = Self::log2int(action_list.len() as i32);
        let mut residue_action_count = action_list.len() as i32;
        let mut residue_sample_count = 0i32;
        for _ in 0..r_sup {
            let sample_count = budget / residue_action_count / log2ceil as i32;
            residue_sample_count += sample_count * residue_action_count;
            residue_action_count /= 2;
        }
        let mut residue = budget - residue_sample_count;

        for _ in 0..r_sup - 1 {
            let mut sample_count = budget / action_list.len() as i32 / log2ceil as i32;
            sample_count += residue / action_list.len() as i32;
            residue -= residue / action_list.len() as i32 * action_list.len() as i32;
            action_list =
                self.sampling
                    .halved_sampling(action_list, game_state, player, sample_count)?;
        }
        let final_count =
            (self.iterations - self.sampling.simulation_count()) / action_list.len() as i32;
        action_list =
            self.sampling
                .halved_sampling(action_list, game_state, player, final_count)?;
        Ok(action_list[0].action.clone())
    }

    fn stage_evaluate_best(
        &mut self,
        action_set: Vec<PlayerAction>,
        player: i32,
        game_state: &GameState,
    ) -> Result<PlayerAction> {
        let budget = (self.iterations as f64 * (1.0 - self.split)) as i32;
        let mut action_list: Vec<ScoredPlayerAction> = action_set
            .into_iter()
            .map(|action| ScoredPlayerAction {
                action,
                evaluation_sum: 0.0,
                count: 0,
            })
            .collect();
        self.action_count = action_list.len() as i32;
        for pair in &mut action_list {
            let evaluation =
                self.sampling
                    .evaluate_player_action(player, game_state, &pair.action, 1)?;
            pair.evaluation_sum += evaluation;
            pair.count += 1;
        }

        for _ in 0..=(budget - self.action_count) {
            action_list.sort_by(|a, b| b.average().total_cmp(&a.average()));
            let evaluation = self.sampling.evaluate_player_action(
                player,
                game_state,
                &action_list[0].action,
                1,
            )?;
            action_list[0].evaluation_sum += evaluation;
            action_list[0].count += 1;
        }
        Ok(action_list[0].action.clone())
    }

    fn increment_action_counter(
        &mut self,
        player_action: &PlayerAction,
        unit_action_table: &[UnitActionTableEntry],
    ) {
        self.nof_plays += 1;
        self.nof_noops += player_action.has_nam_none_actions() as i32;
        self.nof_samples += self.sampling.simulation_count();
        self.nof_played_units += player_action.actions.len() as i32;
        for entry in unit_action_table {
            self.nof_actions += entry.nactions as i32;
        }
    }

    #[allow(clippy::collapsible_match)]
    fn post_relaxation(
        &mut self,
        player_action: &mut PlayerAction,
        unit_action_table: &mut [UnitActionTableEntry],
        distributions: Option<&[Vec<f64>]>,
        game_state: &GameState,
    ) -> Result<()> {
        match self.relaxation_type {
            RelaxationType::PostRandom => {
                let indices = self.get_relaxed_agent_indices_random(unit_action_table);
                for index in indices {
                    if index < player_action.actions.len() {
                        player_action.actions.remove(index);
                    }
                }
            }
            RelaxationType::PostEntropyMax
            | RelaxationType::PostEntropyMin
            | RelaxationType::PostMaxDiff
            | RelaxationType::PostMaxTimeNormalize => {
                if unit_action_table.len() as i64 - self.relaxation_limit as i64 >= 1 {
                    let no_to_remove =
                        unit_action_table.len() as i64 - self.relaxation_limit as i64;
                    let mut evaluated_indices: Vec<(usize, f64)> = Vec::new();
                    for i in 0..unit_action_table.len() {
                        let evaluator = match self.relaxation_type {
                            RelaxationType::PostMaxDiff => {
                                let distributions = distributions.ok_or_else(|| {
                                    Error::Invalid(
                                        "POST_MAX_DIFF requires distributions".to_string(),
                                    )
                                })?;
                                self.sampling.difference(
                                    unit_action_table,
                                    distributions,
                                    player_action,
                                    i,
                                )
                            }
                            RelaxationType::PostMaxTimeNormalize => {
                                let distributions = distributions.ok_or_else(|| {
                                    Error::Invalid(
                                        "POST_MAX_TIME_NORMALIZE requires distributions"
                                            .to_string(),
                                    )
                                })?;
                                let entry = &unit_action_table[i];
                                let mut evaluator = f64::NEG_INFINITY;
                                for j in 0..entry.nactions {
                                    let duration = entry.actions[j].eta(&entry.u, game_state.utt());
                                    let eval = distributions[entry.idx][j] / duration as f64;
                                    if eval > evaluator {
                                        evaluator = eval;
                                    }
                                }
                                evaluator
                            }
                            RelaxationType::PostEntropyMax | RelaxationType::PostEntropyMin => {
                                let distributions = distributions.ok_or_else(|| {
                                    Error::Invalid(
                                        "entropy relaxation requires distributions".to_string(),
                                    )
                                })?;
                                Sampling::entropy(&distributions[i])
                            }
                            _ => unreachable!(),
                        };
                        evaluated_indices.push((i, evaluator));
                    }

                    match self.relaxation_type {
                        RelaxationType::PostEntropyMax
                        | RelaxationType::PostMaxDiff
                        | RelaxationType::PostMaxTimeNormalize => {
                            evaluated_indices.sort_by(|a, b| a.1.total_cmp(&b.1));
                        }
                        RelaxationType::PostEntropyMin => {
                            evaluated_indices.sort_by(|a, b| b.1.total_cmp(&a.1));
                        }
                        _ => unreachable!(),
                    }
                    evaluated_indices.truncate(no_to_remove as usize);
                    evaluated_indices.sort_by_key(|entry| std::cmp::Reverse(entry.0));
                    for (index, _) in evaluated_indices {
                        if index < player_action.actions.len() {
                            player_action.actions.remove(index);
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

impl AI for LSI {
    fn reset(&mut self) {}

    fn get_action(&mut self, player: i32, game_state: &GameState) -> Result<PlayerAction> {
        if !game_state.can_execute_any_action(player) || game_state.winner() != -1 {
            return Ok(PlayerAction::new());
        }

        self.sampling.reset_simulation_count();
        self.elite_player_actions.clear();
        let mut unit_action_table = self.prepare_unit_action_table(game_state, player)?;

        if self.epochal {
            if self.epoch_units.is_none() {
                self.epoch_units =
                    Some(unit_action_table.iter().map(|entry| entry.u.slot).collect());
            }
            if let Some(epoch_units) = &mut self.epoch_units {
                for entry in &unit_action_table {
                    if !epoch_units.contains(&entry.u.slot)
                        && !self.next_epoch_units.contains(&entry.u.slot)
                    {
                        if epoch_units.is_empty() {
                            epoch_units.push(entry.u.slot);
                        } else {
                            self.next_epoch_units.push(entry.u.slot);
                        }
                    }
                }
                unit_action_table.retain(|entry| epoch_units.contains(&entry.u.slot));
            }
        }

        if self.relaxation_type == RelaxationType::PreRandom {
            let indices = self.get_relaxed_agent_indices_random(&unit_action_table);
            for index in indices {
                if index < unit_action_table.len() {
                    unit_action_table.remove(index);
                }
            }
        }

        let mut player_action = PlayerAction::new();
        if !unit_action_table.is_empty() {
            let mut distributions: Option<Vec<Vec<f64>>> = None;
            let action_set: Vec<PlayerAction>;
            if self.estimate_type == EstimateType::AllCombinations {
                action_set = self.sampling.generate_player_action_all(
                    &unit_action_table,
                    player,
                    game_state,
                    true,
                )?;
                self.sampling
                    .increase_simulation_count(self.iterations as f64 * self.split);
            } else {
                let generated = match self.estimate_type {
                    EstimateType::Random => {
                        let distributions = self.stage_generate_random(&unit_action_table);
                        self.sampling
                            .increase_simulation_count(self.iterations as f64 * self.split);
                        distributions
                    }
                    EstimateType::NoopTail => {
                        self.stage_generate_noop_tail(player, game_state, &unit_action_table)?
                    }
                    EstimateType::RandomTail => {
                        self.stage_generate_random_tail(player, game_state, &unit_action_table)?
                    }
                    EstimateType::RandomTailElite => self.stage_generate_random_tail_elite(
                        player,
                        game_state,
                        &unit_action_table,
                    )?,
                    EstimateType::AllCombinations => unreachable!(),
                };
                distributions = Some(generated);
                let mut current_distributions = distributions.take().unwrap();
                let relaxed = match self.relaxation_type {
                    RelaxationType::Max
                    | RelaxationType::Mean
                    | RelaxationType::Median
                    | RelaxationType::MaxEnt
                    | RelaxationType::MinEnt => self.stage_choose_player_actions_all_relaxation(
                        &mut current_distributions,
                        player,
                        game_state,
                        &mut unit_action_table,
                    )?,
                    _ => self.stage_choose_player_action_by_dist(
                        &current_distributions,
                        player,
                        game_state,
                        &unit_action_table,
                    )?,
                };
                distributions = Some(current_distributions);
                action_set = relaxed;
            }

            player_action = match self.evaluate_type {
                EvaluateType::Halving => {
                    self.stage_evaluate_halving_fill(action_set, player, game_state)?
                }
                EvaluateType::HalvingElite => {
                    self.stage_evaluate_elite_halving(action_set, player, game_state)?
                }
                EvaluateType::Best => self.stage_evaluate_best(action_set, player, game_state)?,
            };

            self.post_relaxation(
                &mut player_action,
                &mut unit_action_table,
                distributions.as_deref(),
                game_state,
            )?;
        }

        if self.epochal {
            if let Some(epoch_units) = &mut self.epoch_units {
                for (unit, _) in &player_action.actions {
                    epoch_units.retain(|slot| *slot != unit.slot);
                }
                if epoch_units.is_empty() {
                    self.epoch_units = Some(self.next_epoch_units.clone());
                    self.next_epoch_units.clear();
                }
            }
        }

        self.increment_action_counter(&player_action, &unit_action_table);
        Ok(player_action)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self::with_shared_simulation_ai(
            self.iterations,
            self.lookahead,
            self.split,
            self.estimate_type,
            self.estimate_reuse_type,
            self.generate_type,
            self.agent_ordering_type,
            self.evaluate_type,
            self.elite_reuse,
            self.relaxation_type,
            self.relaxation_limit,
            self.epochal,
            Rc::clone(&self.simulation_ai),
            Arc::clone(&self.evaluation),
            self.seed,
        ))
    }

    fn name(&self) -> &'static str {
        "LSI"
    }

    fn statistics_string(&self) -> Option<String> {
        Some(format!(
            "{}\t{}\t{}\t{}\t{}",
            self.nof_plays,
            self.nof_noops,
            self.nof_samples,
            self.nof_played_units as f64 / self.nof_plays as f64,
            self.nof_actions as f64 / self.nof_plays as f64
        ))
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        let mut parameters = vec![
            ParameterSpecification::new(
                "IterationsBudget",
                ParameterType::Int,
                ParameterValue::Int(500),
            ),
            ParameterSpecification::new(
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(100),
            ),
        ];
        let mut split = ParameterSpecification::new(
            "Split",
            ParameterType::Double,
            ParameterValue::Float(0.25),
        );
        split.set_range(0.0, 1.0);
        parameters.push(split);

        let mut estimate = ParameterSpecification::new(
            "EstimateType",
            ParameterType::Custom("EstimateType"),
            ParameterValue::String("RANDOM_TAIL".to_string()),
        );
        for value in [
            "RANDOM_TAIL",
            "RANDOM_TAIL_ELITE",
            "NOOP_TAIL",
            "RANDOM",
            "ALL_COMBINATIONS",
        ] {
            estimate.add_possible_value(ParameterValue::String(value.to_string()));
        }
        parameters.push(estimate);

        let mut reuse = ParameterSpecification::new(
            "EstimateReuseType",
            ParameterType::Custom("EstimateReuseType"),
            ParameterValue::String("ALL".to_string()),
        );
        for value in ["ALL", "SINGLE"] {
            reuse.add_possible_value(ParameterValue::String(value.to_string()));
        }
        parameters.push(reuse);

        let mut generate = ParameterSpecification::new(
            "GenerateType",
            ParameterType::Custom("GenerateType"),
            ParameterValue::String("PER_AGENT".to_string()),
        );
        for value in ["ONE_DIST", "PER_AGENT"] {
            generate.add_possible_value(ParameterValue::String(value.to_string()));
        }
        parameters.push(generate);

        let mut ordering = ParameterSpecification::new(
            "AgentOrderingType",
            ParameterType::Custom("AgentOrderingType"),
            ParameterValue::String("ENTROPY".to_string()),
        );
        for value in ["RANDOM", "ENTROPY"] {
            ordering.add_possible_value(ParameterValue::String(value.to_string()));
        }
        parameters.push(ordering);

        let mut evaluate = ParameterSpecification::new(
            "EvaluateType",
            ParameterType::Custom("EvaluateType"),
            ParameterValue::String("HALVING".to_string()),
        );
        for value in ["HALVING", "HALVING_ELITE", "BEST"] {
            evaluate.add_possible_value(ParameterValue::String(value.to_string()));
        }
        parameters.push(evaluate);

        parameters.push(ParameterSpecification::new(
            "EliteReuse",
            ParameterType::Boolean,
            ParameterValue::Bool(false),
        ));

        let mut relaxation = ParameterSpecification::new(
            "RelaxationType",
            ParameterType::Custom("RelaxationType"),
            ParameterValue::String("NONE".to_string()),
        );
        for value in [
            "NONE",
            "PRE_RANDOM",
            "EPOCH",
            "MAX",
            "MEAN",
            "MEDIAN",
            "MAX_ENT",
            "MIN_ENT",
            "POST_RANDOM",
            "POST_ENTROPY_MAX",
            "POST_ENTROPY_MIN",
            "POST_MAX_DIFF",
            "POST_MAX_TIME_NORMALIZE",
        ] {
            relaxation.add_possible_value(ParameterValue::String(value.to_string()));
        }
        parameters.push(relaxation);

        parameters.push(ParameterSpecification::new(
            "RelaxationLimit",
            ParameterType::Int,
            ParameterValue::Int(2),
        ));
        parameters.push(ParameterSpecification::new(
            "Epochal",
            ParameterType::Boolean,
            ParameterValue::Bool(self.epochal),
        ));
        parameters.push(ParameterSpecification::new(
            "SimulationAI",
            ParameterType::Custom("AI"),
            ParameterValue::String(self.get_simulation_ai_name()),
        ));
        parameters.push(ParameterSpecification::new(
            "EvaluationFunction",
            ParameterType::Custom("EvaluationFunction"),
            ParameterValue::String(self.evaluation.name().to_string()),
        ));
        parameters
    }
}

impl AIWithComputationBudget for LSI {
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
        Box::new(Self::with_shared_simulation_ai(
            self.iterations,
            self.lookahead,
            self.split,
            self.estimate_type,
            self.estimate_reuse_type,
            self.generate_type,
            self.agent_ordering_type,
            self.evaluate_type,
            self.elite_reuse,
            self.relaxation_type,
            self.relaxation_limit,
            self.epochal,
            Rc::clone(&self.simulation_ai),
            Arc::clone(&self.evaluation),
            self.seed,
        ))
    }
}

impl fmt::Display for LSI {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LSI({}, {}, {}, {:?}, {:?}, {:?}, {:?}, {:?}, {}, {:?}, {}, {}, {}, {})",
            self.iterations,
            self.lookahead,
            self.split,
            self.estimate_type,
            self.estimate_reuse_type,
            self.generate_type,
            self.agent_ordering_type,
            self.evaluate_type,
            self.elite_reuse,
            self.relaxation_type,
            self.relaxation_limit,
            self.epochal,
            self.get_simulation_ai_name(),
            self.evaluation.name()
        )
    }
}
