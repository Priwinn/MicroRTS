//! Environment implementation and batched wrapper.

use microrts::action::{
    PlayerAction, UnitAction, TYPE_ATTACK_LOCATION, TYPE_HARVEST, TYPE_MOVE, TYPE_NONE,
    TYPE_PRODUCE, TYPE_RETURN,
};
use microrts::ai::{make_ai_with_utt, AI};
use microrts::error::{Error, Result};
use microrts::pgs::PhysicalGameState;
use microrts::state::GameState;
use microrts::units::UnitTypeTable;

use crate::config::{EnvConfig, OpponentConfig, RewardComponents, StepInfo, StepResult};
use crate::layout::ActionLayout;
use crate::observation::{encode_observation, Observation, ObservationLayout};

/// One unit action for the native (non-grid) API.
#[derive(Clone, Debug)]
pub struct UnitActionCmd {
    pub slot: u64,
    pub action: UnitAction,
}

impl UnitActionCmd {
    pub fn new(slot: u64, action: UnitAction) -> Self {
        Self { slot, action }
    }
}

struct Decoded {
    action: PlayerAction,
    commands: Vec<(u64, UnitAction)>,
    invalid: usize,
}

/// Single microRTS environment with a Gymnasium-style API.
pub struct GymRtsEnv {
    config: EnvConfig,
    utt: UnitTypeTable,
    initial_pgs: PhysicalGameState,
    layout: ActionLayout,
    gs: GameState,
    opponent: Option<Box<dyn AI>>,
    steps: u32,
    done: bool,
    observation: Observation,
    mask: Vec<u8>,
    source_mask: Vec<u8>,
}

impl GymRtsEnv {
    /// Builds the environment from a map and configuration.
    pub fn new(config: EnvConfig) -> Result<Self> {
        if config.agent_player != 0 && config.agent_player != 1 {
            return Err(Error::Invalid(format!(
                "agent_player must be 0 or 1, got {}",
                config.agent_player
            )));
        }
        let utt = UnitTypeTable::new(config.utt_version, config.conflict_policy);
        let initial_pgs = PhysicalGameState::load(&config.map_path, &utt)?;
        let height = initial_pgs.height() as usize;
        let width = initial_pgs.width() as usize;
        let layout = ActionLayout::new(&utt);
        let observation_layout = ObservationLayout::new(utt.unit_types.len(), config.partial_obs);
        let observation = Observation::new(height, width, observation_layout.channels);
        let cells = height * width;
        let mask = vec![0; cells * layout.action_dim];
        let source_mask = vec![0; cells];

        let opponent = match &config.opponent {
            OpponentConfig::Passive | OpponentConfig::External => None,
            OpponentConfig::Scripted(name) => Some(make_ai_with_utt(name, config.seed, &utt)?),
        };

        let gs = GameState::new(initial_pgs.clone(), utt.clone());
        let mut env = Self {
            config,
            utt,
            initial_pgs,
            layout,
            gs,
            opponent,
            steps: 0,
            done: true,
            observation,
            mask,
            source_mask,
        };
        env.refresh();
        Ok(env)
    }

    /// Map height in cells.
    pub fn height(&self) -> usize {
        self.observation.height
    }

    /// Map width in cells.
    pub fn width(&self) -> usize {
        self.observation.width
    }

    /// Current observation buffer.
    pub fn observation(&self) -> &Observation {
        &self.observation
    }

    /// Flattened action mask, `[cell * action_dim + component]`.
    pub fn action_mask(&self) -> &[u8] {
        &self.mask
    }

    /// Per-cell source mask: `1` when the agent has an idle unit on that cell.
    pub fn source_mask(&self) -> &[u8] {
        &self.source_mask
    }

    /// Multi-discrete dimensions of one cell's action.
    pub fn action_dims(&self) -> [usize; 7] {
        self.layout.dims
    }

    /// Total number of values in one cell's action.
    pub fn action_dim(&self) -> usize {
        self.layout.action_dim
    }

    /// Number of game cycles executed since reset.
    pub fn steps(&self) -> u32 {
        self.steps
    }

    /// Whether the episode has ended.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Current game state.
    pub fn game_state(&self) -> &GameState {
        &self.gs
    }

    /// Resets the episode and returns the initial observation.
    pub fn reset(&mut self) -> &Observation {
        self.gs = GameState::new(self.initial_pgs.clone(), self.utt.clone());
        self.steps = 0;
        self.done = false;
        if let Some(opponent) = &mut self.opponent {
            opponent.reset();
        }
        self.refresh();
        &self.observation
    }

    /// Steps the environment with a flat grid action for the agent.
    pub fn step_grid(&mut self, action: &[i32]) -> Result<StepResult> {
        self.ensure_running()?;
        if self.config.opponent == OpponentConfig::External {
            return Err(Error::Invalid(
                "opponent is External; use step_grid_both".to_string(),
            ));
        }
        let agent = self.decode_grid(self.config.agent_player, action)?;
        let opponent = Decoded {
            action: self.opponent_action()?,
            commands: Vec::new(),
            invalid: 0,
        };
        self.apply_step(agent, opponent)
    }

    /// Steps the environment with the compact Gym-RTS action:
    /// `height * width * 7` values, one 7-component vector per cell
    /// (`type, move, harvest, return, produce_dir, produce_type, attack`).
    pub fn step_compact(&mut self, action: &[i32]) -> Result<StepResult> {
        self.ensure_running()?;
        if self.config.opponent == OpponentConfig::External {
            return Err(Error::Invalid(
                "opponent is External; use step_compact_both".to_string(),
            ));
        }
        let agent = self.decode_compact(self.config.agent_player, action)?;
        let opponent = Decoded {
            action: self.opponent_action()?,
            commands: Vec::new(),
            invalid: 0,
        };
        self.apply_step(agent, opponent)
    }

    /// Compact two-player step, for self-play or external opponents.
    pub fn step_compact_both(
        &mut self,
        agent_action: &[i32],
        opponent_action: &[i32],
    ) -> Result<StepResult> {
        self.ensure_running()?;
        let agent = self.decode_compact(self.config.agent_player, agent_action)?;
        let opponent = self.decode_compact(1 - self.config.agent_player, opponent_action)?;
        self.apply_step(agent, opponent)
    }

    /// Steps both players with flat grid actions.
    pub fn step_grid_both(
        &mut self,
        agent_action: &[i32],
        opponent_action: &[i32],
    ) -> Result<StepResult> {
        self.ensure_running()?;
        let agent = self.decode_grid(self.config.agent_player, agent_action)?;
        let opponent = self.decode_grid(1 - self.config.agent_player, opponent_action)?;
        self.apply_step(agent, opponent)
    }

    /// Steps the agent with validated unit actions.
    pub fn step_units(&mut self, actions: &[UnitActionCmd]) -> Result<StepResult> {
        self.ensure_running()?;
        if self.config.opponent == OpponentConfig::External {
            return Err(Error::Invalid(
                "opponent is External; use step_units_both".to_string(),
            ));
        }
        let agent = self.decode_units(self.config.agent_player, actions)?;
        let opponent = Decoded {
            action: self.opponent_action()?,
            commands: Vec::new(),
            invalid: 0,
        };
        self.apply_step(agent, opponent)
    }

    /// Steps both players with unit actions.
    pub fn step_units_both(
        &mut self,
        agent_actions: &[UnitActionCmd],
        opponent_actions: &[UnitActionCmd],
    ) -> Result<StepResult> {
        self.ensure_running()?;
        let agent = self.decode_units(self.config.agent_player, agent_actions)?;
        let opponent = self.decode_units(1 - self.config.agent_player, opponent_actions)?;
        self.apply_step(agent, opponent)
    }

    fn ensure_running(&self) -> Result<()> {
        if self.done {
            return Err(Error::Invalid(
                "environment is done; call reset before step".to_string(),
            ));
        }
        Ok(())
    }

    fn other_player(&self) -> i32 {
        1 - self.config.agent_player
    }

    fn opponent_action(&mut self) -> Result<PlayerAction> {
        let player = self.other_player();
        if !self.gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }
        let state = &self.gs;
        match self.opponent.as_mut() {
            Some(ai) => ai.get_action(player, state),
            None => Ok(PlayerAction::new()),
        }
    }

    fn refresh(&mut self) {
        encode_observation(
            &self.gs,
            self.config.agent_player,
            self.config.partial_obs,
            &mut self.observation,
        );
        self.build_mask();
    }

    fn build_mask(&mut self) {
        self.mask.fill(0);
        self.source_mask.fill(0);
        let width = self.observation.width;
        let agent = self.config.agent_player;
        let action_dim = self.layout.action_dim;
        let layout = self.layout.clone();

        let pgs = self.gs.pgs();
        for unit in &pgs.units {
            if unit.player != agent || unit.player < 0 {
                continue;
            }
            if self.gs.get_action_assignment(unit).is_some() {
                continue;
            }
            let cell = unit.y as usize * width + unit.x as usize;
            self.source_mask[cell] = 1;
            let base = cell * action_dim;
            for action in self.gs.get_unit_actions(unit) {
                let type_index = action.action_type as usize;
                if type_index < layout.dims[0] {
                    self.mask[base + layout.type_offset + type_index] = 1;
                }
                match action.action_type {
                    TYPE_MOVE | TYPE_HARVEST | TYPE_RETURN => {
                        if (0..4).contains(&action.parameter) {
                            let offset = match action.action_type {
                                TYPE_MOVE => layout.move_offset,
                                TYPE_HARVEST => layout.harvest_offset,
                                _ => layout.return_offset,
                            };
                            self.mask[base + offset + action.parameter as usize] = 1;
                        }
                    }
                    TYPE_PRODUCE => {
                        if (0..4).contains(&action.parameter) {
                            self.mask
                                [base + layout.produce_dir_offset + action.parameter as usize] = 1;
                        }
                        if let Some(type_id) = action.unit_type {
                            if type_id < layout.dims[5] {
                                self.mask[base + layout.produce_type_offset + type_id] = 1;
                            }
                        }
                    }
                    TYPE_ATTACK_LOCATION => {
                        if self.config.partial_obs
                            && !self.gs.observable_in_po(agent, action.x, action.y)
                        {
                            continue;
                        }
                        if let Some(index) =
                            layout.attack_index(action.x - unit.x, action.y - unit.y)
                        {
                            self.mask[base + layout.attack_offset + index] = 1;
                        }
                    }
                    TYPE_NONE => {}
                    _ => {}
                }
            }
        }
    }

    fn decode_grid(&self, player: i32, action: &[i32]) -> Result<Decoded> {
        let cells = self.observation.height * self.observation.width;
        let action_dim = self.layout.action_dim;
        if action.len() != cells * action_dim {
            return Err(Error::Invalid(format!(
                "action has {} values, expected {}",
                action.len(),
                cells * action_dim
            )));
        }

        let width = self.observation.width;
        let pgs = self.gs.pgs();
        let mut unit_at = vec![usize::MAX; cells];
        for (index, unit) in pgs.units.iter().enumerate() {
            if unit.player == player {
                unit_at[unit.y as usize * width + unit.x as usize] = index;
            }
        }

        let mut decoded = PlayerAction::new();
        let mut commands = Vec::new();
        let mut invalid = 0usize;
        for cell in 0..cells {
            let unit_index = unit_at[cell];
            if unit_index == usize::MAX {
                continue;
            }
            let unit = &pgs.units[unit_index];
            if self.gs.get_action_assignment(unit).is_some() {
                continue;
            }
            let values = &action[cell * action_dim..(cell + 1) * action_dim];
            let action_type = values[self.layout.type_offset];
            if action_type == TYPE_NONE {
                continue;
            }
            let candidate = match action_type {
                TYPE_MOVE | TYPE_HARVEST | TYPE_RETURN => {
                    let parameter = values[match action_type {
                        TYPE_MOVE => self.layout.move_offset,
                        TYPE_HARVEST => self.layout.harvest_offset,
                        _ => self.layout.return_offset,
                    }];
                    if !(0..4).contains(&parameter) {
                        invalid += 1;
                        continue;
                    }
                    UnitAction::with_parameter(action_type, parameter)
                }
                TYPE_PRODUCE => {
                    let parameter = values[self.layout.produce_dir_offset];
                    let type_id = values[self.layout.produce_type_offset];
                    if !(0..4).contains(&parameter)
                        || type_id < 0
                        || type_id as usize >= self.layout.dims[5]
                    {
                        invalid += 1;
                        continue;
                    }
                    UnitAction::with_unit_type(TYPE_PRODUCE, parameter, type_id as usize)
                }
                TYPE_ATTACK_LOCATION => {
                    let index = values[self.layout.attack_offset];
                    if index < 0 {
                        invalid += 1;
                        continue;
                    }
                    let Some((dx, dy)) = self.layout.attack_delta(index as usize) else {
                        invalid += 1;
                        continue;
                    };
                    UnitAction::attack_location(unit.x + dx, unit.y + dy)
                }
                _ => {
                    invalid += 1;
                    continue;
                }
            };

            if !unit.can_execute_action(&candidate, pgs, self.gs.utt()) {
                invalid += 1;
                continue;
            }
            if self.config.partial_obs
                && player == self.config.agent_player
                && candidate.action_type == TYPE_ATTACK_LOCATION
                && !self.gs.observable_in_po(player, candidate.x, candidate.y)
            {
                invalid += 1;
                continue;
            }
            decoded.add_unit_action(unit.clone(), candidate.clone());
            commands.push((unit.slot, candidate));
        }

        Ok(Decoded {
            action: decoded,
            commands,
            invalid,
        })
    }

    fn decode_compact(&self, player: i32, action: &[i32]) -> Result<Decoded> {
        let cells = self.observation.height * self.observation.width;
        if action.len() != cells * 7 {
            return Err(Error::Invalid(format!(
                "compact action has {} values, expected {}",
                action.len(),
                cells * 7
            )));
        }
        let width = self.observation.width;
        let pgs = self.gs.pgs();
        let mut unit_at = vec![usize::MAX; cells];
        for (index, unit) in pgs.units.iter().enumerate() {
            if unit.player == player {
                unit_at[unit.y as usize * width + unit.x as usize] = index;
            }
        }

        let mut decoded = PlayerAction::new();
        let mut commands = Vec::new();
        let mut invalid = 0usize;
        for cell in 0..cells {
            let unit_index = unit_at[cell];
            if unit_index == usize::MAX {
                continue;
            }
            let unit = &pgs.units[unit_index];
            if self.gs.get_action_assignment(unit).is_some() {
                continue;
            }
            let values = &action[cell * 7..(cell + 1) * 7];
            let action_type = values[0];
            if action_type == TYPE_NONE {
                continue;
            }
            let candidate = match action_type {
                TYPE_MOVE | TYPE_HARVEST | TYPE_RETURN => {
                    let parameter = values[action_type as usize];
                    if !(0..4).contains(&parameter) {
                        invalid += 1;
                        continue;
                    }
                    UnitAction::with_parameter(action_type, parameter)
                }
                TYPE_PRODUCE => {
                    let parameter = values[4];
                    let type_id = values[5];
                    if !(0..4).contains(&parameter)
                        || type_id < 0
                        || type_id as usize >= self.layout.dims[5]
                    {
                        invalid += 1;
                        continue;
                    }
                    UnitAction::with_unit_type(TYPE_PRODUCE, parameter, type_id as usize)
                }
                TYPE_ATTACK_LOCATION => {
                    let index = values[6];
                    if index < 0 {
                        invalid += 1;
                        continue;
                    }
                    let Some((dx, dy)) = self.layout.attack_delta(index as usize) else {
                        invalid += 1;
                        continue;
                    };
                    UnitAction::attack_location(unit.x + dx, unit.y + dy)
                }
                _ => {
                    invalid += 1;
                    continue;
                }
            };
            if !unit.can_execute_action(&candidate, pgs, self.gs.utt()) {
                invalid += 1;
                continue;
            }
            if self.config.partial_obs
                && player == self.config.agent_player
                && candidate.action_type == TYPE_ATTACK_LOCATION
                && !self.gs.observable_in_po(player, candidate.x, candidate.y)
            {
                invalid += 1;
                continue;
            }
            decoded.add_unit_action(unit.clone(), candidate.clone());
            commands.push((unit.slot, candidate));
        }
        Ok(Decoded {
            action: decoded,
            commands,
            invalid,
        })
    }

    fn decode_units(&self, player: i32, actions: &[UnitActionCmd]) -> Result<Decoded> {
        let pgs = self.gs.pgs();
        let mut decoded = PlayerAction::new();
        let mut commands = Vec::with_capacity(actions.len());
        let mut invalid = 0usize;
        for command in actions {
            let Some(unit) = pgs.get_unit_by_slot(command.slot) else {
                invalid += 1;
                continue;
            };
            if unit.player != player || unit.player < 0 {
                invalid += 1;
                continue;
            }
            if self.gs.get_action_assignment(unit).is_some()
                || !unit.can_execute_action(&command.action, pgs, self.gs.utt())
            {
                invalid += 1;
                continue;
            }
            if self.config.partial_obs
                && player == self.config.agent_player
                && command.action.action_type == TYPE_ATTACK_LOCATION
                && !self
                    .gs
                    .observable_in_po(player, command.action.x, command.action.y)
            {
                invalid += 1;
                continue;
            }
            decoded.add_unit_action(unit.clone(), command.action.clone());
            commands.push((unit.slot, command.action.clone()));
        }
        Ok(Decoded {
            action: decoded,
            commands,
            invalid,
        })
    }

    fn reward_components(&self, commands: &[(u64, UnitAction)]) -> RewardComponents {
        let mut components = RewardComponents::default();
        let pgs = self.gs.pgs();
        let agent = self.config.agent_player;
        let opponent = self.other_player();

        for (slot, action) in commands {
            let Some(unit) = pgs.get_unit_by_slot(*slot) else {
                continue;
            };
            if unit.player != agent {
                continue;
            }
            match action.action_type {
                TYPE_HARVEST | TYPE_RETURN => {
                    components.resource_gather += 1.0;
                }
                TYPE_ATTACK_LOCATION => {
                    if let Some(target) = pgs.get_unit_at(action.x, action.y) {
                        if target.player == opponent {
                            components.attack += 1.0;
                        } else if target.player == agent {
                            components.attack -= 1.0;
                        }
                    }
                }
                TYPE_PRODUCE => {
                    let Some(type_id) = action.unit_type else {
                        continue;
                    };
                    let Some(unit_type) = self.gs.utt().get_unit_type(type_id) else {
                        continue;
                    };
                    match unit_type.name.as_str() {
                        "Worker" => components.produce_worker += 1.0,
                        "Base" | "Barracks" => components.produce_building += 1.0,
                        "Light" | "Heavy" | "Ranged" => components.produce_combat += 1.0,
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        components
    }

    fn apply_step(&mut self, agent: Decoded, opponent: Decoded) -> Result<StepResult> {
        let mut components = self.reward_components(&agent.commands);
        let issued_actions = agent.action.actions.len();
        let mut agent_action = agent.action;
        let mut opponent_action = opponent.action;

        self.gs.issue(&mut agent_action);
        if !opponent_action.actions.is_empty() {
            self.gs.issue(&mut opponent_action);
        }
        self.gs.cycle()?;
        self.steps += 1;

        let terminated = self.gs.gameover();
        let truncated = !terminated && self.steps >= self.config.max_steps;
        self.done = terminated || truncated;

        if terminated {
            let winner = self.gs.winner();
            components.win_loss = if winner == self.config.agent_player {
                1.0
            } else if winner == self.other_player() {
                -1.0
            } else {
                0.0
            };
        }

        let reward = components.total(&self.config.reward);
        let agent_units = self
            .gs
            .pgs()
            .units
            .iter()
            .filter(|unit| unit.player == self.config.agent_player)
            .count();
        let opponent_units = self
            .gs
            .pgs()
            .units
            .iter()
            .filter(|unit| unit.player == self.other_player())
            .count();
        let info = StepInfo {
            time: self.gs.get_time(),
            winner: self.gs.winner(),
            issued_actions,
            invalid_actions: agent.invalid + opponent.invalid,
            agent_units,
            opponent_units,
        };

        self.refresh();
        Ok(StepResult {
            reward,
            terminated,
            truncated,
            components,
            info,
        })
    }
}

/// A sequential vector of independent environments.
///
/// The environments are stepped in order; no threads are spawned. This keeps
/// reset/step deterministic and gives callers full control over parallelism.
pub struct VecEnv {
    envs: Vec<GymRtsEnv>,
}

impl VecEnv {
    pub fn new(configs: Vec<EnvConfig>) -> Result<Self> {
        let envs = configs
            .into_iter()
            .map(GymRtsEnv::new)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { envs })
    }

    pub fn len(&self) -> usize {
        self.envs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.envs.is_empty()
    }

    pub fn envs(&self) -> &[GymRtsEnv] {
        &self.envs
    }

    pub fn envs_mut(&mut self) -> &mut [GymRtsEnv] {
        &mut self.envs
    }

    pub fn reset_all(&mut self) {
        for env in &mut self.envs {
            env.reset();
        }
    }

    pub fn step_batch(&mut self, actions: &[Vec<i32>]) -> Result<Vec<StepResult>> {
        if actions.len() != self.envs.len() {
            return Err(Error::Invalid(format!(
                "got {} action batches for {} environments",
                actions.len(),
                self.envs.len()
            )));
        }
        self.envs
            .iter_mut()
            .zip(actions)
            .map(|(env, action)| env.step_grid(action))
            .collect()
    }

    pub fn step_batch_both(
        &mut self,
        agent_actions: &[Vec<i32>],
        opponent_actions: &[Vec<i32>],
    ) -> Result<Vec<StepResult>> {
        if agent_actions.len() != self.envs.len() || opponent_actions.len() != self.envs.len() {
            return Err(Error::Invalid(
                "action batch count does not match environment count".to_string(),
            ));
        }
        self.envs
            .iter_mut()
            .zip(agent_actions)
            .zip(opponent_actions)
            .map(|((env, agent), opponent)| env.step_grid_both(agent, opponent))
            .collect()
    }

    pub fn step_batch_compact(&mut self, actions: &[Vec<i32>]) -> Result<Vec<StepResult>> {
        if actions.len() != self.envs.len() {
            return Err(Error::Invalid(format!(
                "got {} action batches for {} environments",
                actions.len(),
                self.envs.len()
            )));
        }
        self.envs
            .iter_mut()
            .zip(actions)
            .map(|(env, action)| env.step_compact(action))
            .collect()
    }

    pub fn step_batch_compact_both(
        &mut self,
        agent_actions: &[Vec<i32>],
        opponent_actions: &[Vec<i32>],
    ) -> Result<Vec<StepResult>> {
        if agent_actions.len() != self.envs.len() || opponent_actions.len() != self.envs.len() {
            return Err(Error::Invalid(
                "action batch count does not match environment count".to_string(),
            ));
        }
        self.envs
            .iter_mut()
            .zip(agent_actions)
            .zip(opponent_actions)
            .map(|((env, agent), opponent)| env.step_compact_both(agent, opponent))
            .collect()
    }
}
