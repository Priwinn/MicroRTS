//! Environment configuration and step result types.

/// Weighted reward components.
///
/// The field order and defaults follow the usual Gym-RTS setup:
/// win/loss, resource gathering, worker production, building production,
/// attacks, and combat-unit production.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RewardConfig {
    pub win_loss: f32,
    pub resource_gather: f32,
    pub produce_worker: f32,
    pub produce_building: f32,
    pub attack: f32,
    pub produce_combat: f32,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            win_loss: 10.0,
            resource_gather: 1.0,
            produce_worker: 1.0,
            produce_building: 0.2,
            attack: 1.0,
            produce_combat: 4.0,
        }
    }
}

/// Unweighted reward terms produced by one step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RewardComponents {
    pub win_loss: f32,
    pub resource_gather: f32,
    pub produce_worker: f32,
    pub produce_building: f32,
    pub attack: f32,
    pub produce_combat: f32,
}

impl RewardComponents {
    /// Dot product with the configured weights.
    pub fn total(&self, weights: &RewardConfig) -> f32 {
        self.win_loss * weights.win_loss
            + self.resource_gather * weights.resource_gather
            + self.produce_worker * weights.produce_worker
            + self.produce_building * weights.produce_building
            + self.attack * weights.attack
            + self.produce_combat * weights.produce_combat
    }
}

/// Who supplies the opponent's actions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum OpponentConfig {
    /// The opponent issues no unit actions.
    #[default]
    Passive,
    /// A scripted controller from the `microrts` AI registry, e.g.
    /// `ai.abstraction.WorkerRush` or `CoacAIJava`.
    Scripted(String),
    /// The caller supplies the opponent action through
    /// [`crate::GymRtsEnv::step_grid_both`] / `step_units_both`.
    External,
}

/// Environment construction parameters.
#[derive(Clone, Debug)]
pub struct EnvConfig {
    /// Path to a microRTS XML map.
    pub map_path: String,
    /// `UnitTypeTable` version (1 = original, 2 = finetuned, 3 = non-deterministic).
    pub utt_version: i32,
    /// Move conflict policy (1 = cancel both, 2 = random, 3 = alternating).
    pub conflict_policy: i32,
    /// Episode step limit.
    pub max_steps: u32,
    /// Emit the two extra visibility planes (31 channels instead of 29).
    pub partial_obs: bool,
    /// Controlled player (usually 0).
    pub agent_player: i32,
    /// Seed passed to the opponent AI and the engine RNG.
    pub seed: i64,
    /// Opponent controller.
    pub opponent: OpponentConfig,
    /// Reward weights.
    pub reward: RewardConfig,
}

impl Default for EnvConfig {
    fn default() -> Self {
        Self {
            map_path: "maps/8x8/basesWorkers8x8.xml".to_string(),
            utt_version: 1,
            conflict_policy: 1,
            max_steps: 2000,
            partial_obs: false,
            agent_player: 0,
            seed: 0,
            opponent: OpponentConfig::Passive,
            reward: RewardConfig::default(),
        }
    }
}

/// Diagnostics for one step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepInfo {
    pub time: i32,
    pub winner: i32,
    pub issued_actions: usize,
    pub invalid_actions: usize,
    pub agent_units: usize,
    pub opponent_units: usize,
}

/// Result of one environment step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepResult {
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
    pub components: RewardComponents,
    pub info: StepInfo,
}

impl StepResult {
    pub fn is_done(&self) -> bool {
        self.terminated || self.truncated
    }
}
