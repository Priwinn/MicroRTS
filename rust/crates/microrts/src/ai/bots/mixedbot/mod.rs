//! MixedBot (`ai.JZ.MixedBot`), the 2022 microRTS competition entry.
//!
//! The jar's integration is a three-layer composition:
//!
//! 1. [`MixedBot`] selects strategy/tactics weights from the map dimensions and
//!    lazily creates an [`ImprovedStrategyTactics`] on the first frame.
//! 2. [`ImprovedStrategyTactics`] builds a *reduced* game state (units that are
//!    not within sight of an enemy are removed), chooses dynamic weights from
//!    the number of attack units and `decay_base`, splits the time budget, runs
//!    the strategy (Tiamat) and tactics (Capivara) searches, and merges their
//!    actions: tactical attack/move/none actions win when legal, and strategy
//!    actions fill every unit the tactics did not claim.
//! 3. [`ImprovedTiamat`] wraps `EditedSSSmRTS`/`EditedPGSmRTS` (unit-script
//!    portfolio search) and [`ImprovedCapivara`] wraps `CmabAssymetricMCTS`
//!    (asymmetric CMAB MCTS). Both lazily build their base AI from the
//!    `ScriptsCreator` reduced set.
//!
//! Dynamic time allocation is the `ImprovedStrategyTactics` code:
//!
//! ```text
//! decay      = attack_units / decay_base                    (0 when decay_base = 0)
//! strategy_w = max(weightStrategy, (int)(100 * (1 - decay)))
//! tactics_w  = min(weightTactics,  (int)(100 * decay))
//! strategy_t = TIME_BUDGET * strategy_w / (strategy_w + tactics_w) - 5
//! tactics_t  = max(0, TIME_BUDGET * tactics_w / (strategy_w + tactics_w) - 5)
//! ```
//!
//! When the reduced state is missing a player, or the acting player has no
//! unit that can act in it, the tactics layer is disabled and the strategy gets
//! `TIME_BUDGET - 10`.
//!
//! Quirks preserved:
//! * The first `MixedBot` action goes through `ImprovedStrategyTactics.getAction`,
//!   which calls `preGameAnalysis` (which builds the Tiamat/Capivara base AIs)
//!   before `startNewComputation`.
//! * Each sub-AI resets its own timer when `getBestActionSoFar` reaches it, so
//!   the two "split" budgets are effectively sequential full budgets rather
//!   than a single shared 100 ms window.
//! * `ImprovedTiamat`/`ImprovedCapivara.getBestActionSoFar` return an empty
//!   action the first time they are called without `preGameAnalysis`; the
//!   MixedBot path always pre-analyses, so this is mainly visible when the
//!   classes are used directly.
//! * `ImprovedStrategyTactics.reset()` resets the sub-AIs but not its `start`
//!   flag.
//! * The tactics merge adds strategy actions without re-checking consistency,
//!   and starts from an empty `ResourceUsage` rather than the game's current
//!   usage.
//! * `ImprovedTiamat`/`ImprovedCapivara.setTimeBudget` only forwards to the base
//!   AI if it has already been created; the first construction always uses the
//!   class default (100/200).
//! * `MixedBot.setTimeBudget` changes only MixedBot's own inherited budget; the
//!   MixedBot code never reads it. The port keeps that behavior.
//! * `MixedBot`'s public `LOOKAHEAD/I/R` fields and `decodeScripts` are unused
//!   by the actual `ai.JZ` entry path (the filtered `javap` confirms they are
//!   only getters/setters); they are represented here for API completeness.
//! * Java's static `AdaptableStratType` refinement state is per search instance
//!   in the Rust port (see `sss`).
//! * Java's HashMap/HashSet iteration order is replaced by stable unit/table
//!   order; seeded games remain reproducible.
//! * `MixedBot.sc`/`scriptsCompleteSet` and the private `decodeScripts` helper
//!   are constructed but never used on the `ai.JZ` entry path. The Rust port
//!   does not materialize them; the Tiamat/Capivara wrappers build their own
//!   reduced configuration lists.

pub mod capivara;
pub mod scripts;
pub mod sss;

use std::sync::Arc;

use crate::action::{PlayerAction, TYPE_HARVEST, TYPE_PRODUCE, TYPE_RETURN};
use crate::ai::abstraction::POWorkerRush;
use crate::ai::bots::mixedbot::capivara::CmabAssymetricMCTS;
use crate::ai::bots::mixedbot::scripts::{ScriptConfig, ScriptsCreator};
use crate::ai::bots::mixedbot::sss::{EditedPGSmRTS, EditedSSSmRTS};
use crate::ai::evaluation::{
    EvaluationFunction, LanchesterEvaluationFunction, SimpleSqrtEvaluationFunction,
};
use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, RandomBiasedAI,
    AI,
};
use crate::error::{Error, Result};
use crate::pgs::PhysicalGameState;
use crate::state::GameState;
use crate::units::UnitTypeTable;

fn mix_seed(seed: i64, tag: u64) -> i64 {
    (seed as u64 ^ tag.wrapping_mul(0x9E37_79B9_7F4A_7C15)) as i64
}

/// `Standard.ReducedGameState` (in the jar: `ai.JZ.competition.ReducedGameState`).
///
/// Java replaces the physical state with `cloneKeepingUnits()` (same unit
/// objects) and copies the assignment map, then removes every unit that cannot
/// see an enemy *of its own player* within `sightRadius + 1`. The port clones
/// the state and removes the same units by slot.
pub fn reduced_game_state(gs: &GameState) -> GameState {
    let mut reduced = gs.deep_clone();
    // Java's ReducedGameState is a plain GameState even when the source is a
    // PartiallyObservableGameState.
    reduced.observer = None;
    let slots: Vec<u64> = reduced
        .pgs()
        .units
        .iter()
        .filter(|unit| !observable(reduced.pgs(), gs.utt(), unit.x, unit.y, unit.player))
        .map(|unit| unit.slot)
        .collect();
    for slot in slots {
        reduced.remove_unit(slot);
    }
    reduced
}

fn observable(pgs: &PhysicalGameState, utt: &UnitTypeTable, x: i32, y: i32, player: i32) -> bool {
    for unit in &pgs.units {
        if unit.player >= 0 && unit.player != player {
            let sight = utt
                .get_unit_type(unit.type_id)
                .map(|t| t.sight_radius)
                .unwrap_or(0);
            let dx = unit.x - x;
            let dy = unit.y - y;
            if dx * dx + dy * dy <= (sight + 1) * (sight + 1) {
                return true;
            }
        }
    }
    false
}

/// Corrected `ReducedGameState` visibility check: a unit is kept when *its own*
/// sight radius reaches an enemy of its player. The faithful Java code checks
/// the enemy's sight radius instead, which is wrong when the two unit types
/// have different vision.
pub fn reduced_game_state_fixed(gs: &GameState) -> GameState {
    let mut reduced = gs.deep_clone();
    reduced.observer = None;
    let slots: Vec<u64> = reduced
        .pgs()
        .units
        .iter()
        .filter(|unit| !observable_fixed(reduced.pgs(), gs.utt(), unit.x, unit.y, unit.player))
        .map(|unit| unit.slot)
        .collect();
    for slot in slots {
        reduced.remove_unit(slot);
    }
    reduced
}

fn observable_fixed(
    pgs: &PhysicalGameState,
    utt: &UnitTypeTable,
    x: i32,
    y: i32,
    player: i32,
) -> bool {
    let Some(unit) = pgs.get_unit_at(x, y) else {
        return false;
    };
    let sight = utt
        .get_unit_type(unit.type_id)
        .map(|t| t.sight_radius)
        .unwrap_or(0);
    for other in &pgs.units {
        if other.player < 0 || other.player == player {
            continue;
        }
        let dx = other.x - x;
        let dy = other.y - y;
        if dx * dx + dy * dy <= (sight + 1) * (sight + 1) {
            return true;
        }
    }
    false
}

/// The exact dynamic weight computation from `ImprovedStrategyTactics`.
pub fn dynamic_weights(
    weight_strategy: i32,
    weight_tactics: i32,
    attack_unit_count: i32,
    decay_base: i32,
) -> (i32, i32) {
    if decay_base == 0 {
        return (weight_strategy, weight_tactics);
    }
    let weight_decay = attack_unit_count as f64 / decay_base as f64;
    let mut dynamic_strategy = (100.0 * (1.0 - weight_decay)) as i32;
    if dynamic_strategy < weight_strategy {
        dynamic_strategy = weight_strategy;
    }
    let mut dynamic_tactics = (100.0 * weight_decay) as i32;
    if dynamic_tactics > weight_tactics {
        dynamic_tactics = weight_tactics;
    }
    (dynamic_strategy, dynamic_tactics)
}

/// The exact integer split from `ImprovedStrategyTactics.startNewComputation`.
pub fn split_budgets(time_budget: i32, dynamic_strategy: i32, dynamic_tactics: i32) -> (i32, i32) {
    let total = dynamic_strategy + dynamic_tactics;
    if total == 0 {
        return (time_budget - 5, 0);
    }
    let strategy_time = time_budget * dynamic_strategy / total - 5;
    let tactics_time = (time_budget * dynamic_tactics / total - 5).max(0);
    (strategy_time, tactics_time)
}

/// `ai.JZ.competition.ImprovedStrategyTactics`.
pub struct ImprovedStrategyTactics {
    strategy_ai: ImprovedTiamat,
    tactics_ai: ImprovedCapivara,
    start: bool,
    debug: i32,
    weight_strategy: i32,
    weight_tactics: i32,
    #[allow(dead_code)]
    orig_time_budget: i32,
    #[allow(dead_code)]
    orig_it_budget: i32,
    decay_base: i32,
    _gs: Option<GameState>,
    time_budget: i32,
    iterations_budget: i32,
    seed: i64,
    /// Corrected `MixedBotFixed` behavior.
    fixed: bool,
}

impl ImprovedStrategyTactics {
    pub fn new(
        strategy_ai: ImprovedTiamat,
        tactics_ai: ImprovedCapivara,
        weight_strategy: i32,
        weight_tactics: i32,
        decay_base: i32,
        seed: i64,
    ) -> Self {
        Self {
            strategy_ai,
            tactics_ai,
            start: false,
            debug: 0,
            weight_strategy,
            weight_tactics,
            orig_time_budget: 100,
            orig_it_budget: -1,
            decay_base,
            _gs: None,
            time_budget: 100,
            iterations_budget: -1,
            seed,
            fixed: false,
        }
    }

    /// Corrected constructor. The supplied sub-AIs should normally come from
    /// [`ImprovedTiamat::new_fixed`] and [`ImprovedCapivara::new_fixed`].
    pub fn new_fixed(
        strategy_ai: ImprovedTiamat,
        tactics_ai: ImprovedCapivara,
        weight_strategy: i32,
        weight_tactics: i32,
        decay_base: i32,
        seed: i64,
    ) -> Self {
        let mut base = Self::new(
            strategy_ai,
            tactics_ai,
            weight_strategy,
            weight_tactics,
            decay_base,
            seed,
        );
        base.fixed = true;
        base
    }

    pub fn fixed_mode(&self) -> bool {
        self.fixed
    }

    pub fn set_debug(&mut self, debug: i32) {
        self.debug = debug;
    }

    pub fn strategy_ai(&self) -> &ImprovedTiamat {
        &self.strategy_ai
    }

    pub fn tactics_ai(&self) -> &ImprovedCapivara {
        &self.tactics_ai
    }

    pub fn strategy_ai_mut(&mut self) -> &mut ImprovedTiamat {
        &mut self.strategy_ai
    }

    pub fn tactics_ai_mut(&mut self) -> &mut ImprovedCapivara {
        &mut self.tactics_ai
    }

    pub fn java_string(&self) -> String {
        format!(
            "ImprovedStrategyTactics({}, {})",
            self.strategy_ai.name(),
            self.tactics_ai.name()
        )
    }

    pub fn start_new_computation(&mut self, player: i32, gs: &GameState) -> Result<()> {
        let gs = gs.clone();
        self._gs = Some(gs.clone());
        let reduced = if self.fixed {
            reduced_game_state_fixed(&gs)
        } else {
            reduced_game_state(&gs)
        };
        let mut p0 = false;
        let mut p1 = false;
        let mut attack_unit_count = 0;
        for unit in reduced.get_units() {
            match unit.player {
                0 => p0 = true,
                1 => p1 = true,
                _ => {}
            }
            // The corrected weight uses only the acting player's army.
            if self.fixed && unit.player != player {
                continue;
            }
            if gs
                .utt()
                .get_unit_type(unit.type_id)
                .map(|t| t.can_attack)
                .unwrap_or(false)
            {
                attack_unit_count += 1;
            }
        }
        let (dynamic_strategy, dynamic_tactics) = dynamic_weights(
            self.weight_strategy,
            self.weight_tactics,
            attack_unit_count,
            self.decay_base,
        );
        if !(p0 && p1) || !reduced.can_execute_any_action(player) {
            if self.debug >= 1 {
                println!("Strategy only");
            }
            let strategy_budget = if self.fixed {
                (self.time_budget - 10).max(0)
            } else {
                self.time_budget - 10
            };
            self.strategy_ai.set_time_budget(strategy_budget);
            self.strategy_ai.start_new_computation(player, &gs);
            self.tactics_ai.set_time_budget(0);
        } else {
            let total = dynamic_strategy + dynamic_tactics;
            let strategy_time = if total == 0 {
                (self.time_budget - 5).max(0)
            } else {
                self.time_budget * dynamic_strategy / total - 5
            };
            let strategy_time = if self.fixed {
                strategy_time.max(0)
            } else {
                strategy_time
            };
            self.strategy_ai.set_time_budget(strategy_time);
            self.strategy_ai.start_new_computation(player, &gs);
            let tactics_time = if total == 0 {
                0
            } else {
                (self.time_budget * dynamic_tactics / total - 5).max(0)
            };
            self.tactics_ai.set_time_budget(tactics_time);
            self.tactics_ai.start_new_computation(player, &reduced);
        }
        Ok(())
    }

    pub fn compute_during_one_game_frame(&mut self) {
        // Java only calls tactics.computeDuringOneGameFrame() when DEBUG >= 2,
        // and ImprovedCapivara's implementation is empty.
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        if self.fixed && !self.start {
            if let Some(gs) = self._gs.clone() {
                self.pre_game_analysis(&gs, 100)?;
                self.start = true;
            }
        }
        if self.tactics_ai.time_budget() <= 0 {
            return self.strategy_ai.get_best_action_so_far();
        }
        let pa_strategy = self.strategy_ai.get_best_action_so_far()?;
        let mut pa_tactics = self.tactics_ai.get_best_action_so_far()?;

        // Remove every tactical action that is not an attack/move/none from an
        // attack-capable unit (produce/harvest/return and non-attackers).
        pa_tactics.actions.retain(|(unit, action)| {
            let can_attack = self
                ._gs
                .as_ref()
                .and_then(|gs| gs.utt().get_unit_type(unit.type_id))
                .map(|t| t.can_attack)
                .unwrap_or(false);
            can_attack
                && (if self.fixed {
                    action.action_type == crate::action::TYPE_NONE
                        || action.action_type == crate::action::TYPE_MOVE
                        || action.action_type == crate::action::TYPE_ATTACK_LOCATION
                } else {
                    action.action_type != TYPE_PRODUCE
                        && action.action_type != TYPE_HARVEST
                        && action.action_type != TYPE_RETURN
                })
        });

        let mut pa_full = PlayerAction::new();
        let mut skip: Vec<u64> = Vec::new();
        let gs = self
            ._gs
            .as_ref()
            .ok_or_else(|| Error::invalid("ImprovedStrategyTactics: no game state"))?;
        let pgs = gs.pgs();
        if self.fixed {
            // Java starts from an empty reservation set, so a tactical move can
            // collide with a unit that is already executing another action.
            pa_full.set_resource_usage(gs.get_resource_usage());
        }
        for (unit, action) in &pa_tactics.actions {
            if self.fixed
                && action.action_type != crate::action::TYPE_NONE
                && !gs.is_unit_action_allowed(unit, action)
            {
                continue;
            }
            let resource_usage = action.resource_usage(unit, pgs, gs.utt());
            let mut target_occupied = false;
            for position in &resource_usage.positions_used {
                let y = *position as i32 / pgs.width();
                let x = *position as i32 % pgs.width();
                if x < 0
                    || y < 0
                    || x >= pgs.width()
                    || y >= pgs.height()
                    || pgs.get_terrain(x, y) != crate::pgs::TERRAIN_NONE
                    || pgs.get_unit_at(x, y).is_some()
                {
                    target_occupied = true;
                    break;
                }
            }
            let consistent = if self.fixed {
                pa_full.r.consistent_with(&resource_usage, pgs)
            } else {
                resource_usage.consistent_with(&pa_strategy.r, pgs)
            };
            if !target_occupied && consistent {
                pa_full.add_unit_action(unit.clone(), action.clone());
                pa_full.r.merge(&resource_usage);
                skip.push(unit.slot);
            }
        }

        for (unit, action) in &pa_strategy.actions {
            if skip.contains(&unit.slot) {
                continue;
            }
            if self.fixed {
                if pa_full.actions.iter().any(|(u, _)| u.slot == unit.slot) {
                    continue;
                }
                if action.action_type != crate::action::TYPE_NONE
                    && !gs.is_unit_action_allowed(unit, action)
                {
                    continue;
                }
                let usage = action.resource_usage(unit, pgs, gs.utt());
                if !pa_full.r.consistent_with(&usage, pgs) {
                    continue;
                }
                pa_full.r.merge(&usage);
            } else {
                pa_full.r.merge(&action.resource_usage(unit, pgs, gs.utt()));
            }
            pa_full.add_unit_action(unit.clone(), action.clone());
        }
        Ok(pa_full)
    }

    fn clone_ai(&self) -> Self {
        Self {
            strategy_ai: self.strategy_ai.clone_ai(),
            tactics_ai: self.tactics_ai.clone_ai(),
            start: self.start,
            debug: self.debug,
            weight_strategy: self.weight_strategy,
            weight_tactics: self.weight_tactics,
            orig_time_budget: self.orig_time_budget,
            orig_it_budget: self.orig_it_budget,
            decay_base: self.decay_base,
            _gs: self._gs.clone(),
            time_budget: self.time_budget,
            iterations_budget: self.iterations_budget,
            seed: self.seed,
            fixed: self.fixed,
        }
    }
}

impl AI for ImprovedStrategyTactics {
    fn reset(&mut self) {
        self.strategy_ai.reset();
        self.tactics_ai.reset();
        if self.fixed {
            // A new game must run pre-game analysis again.
            self.start = false;
            self._gs = None;
        }
        // Java leaves `start` set; the faithful variant preserves that.
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            if !self.start {
                self.pre_game_analysis(gs, 100)?;
                self.start = true;
            }
            self.start_new_computation(player, &gs.clone())?;
            self.compute_during_one_game_frame();
            self.get_best_action_so_far()
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_ai())
    }

    fn name(&self) -> &'static str {
        "ImprovedStrategyTactics"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        Vec::new()
    }

    fn pre_game_analysis(&mut self, gs: &GameState, milliseconds: i64) -> Result<()> {
        self.strategy_ai.pre_game_analysis(gs, milliseconds)?;
        self.tactics_ai.pre_game_analysis(gs, milliseconds)?;
        Ok(())
    }
}

impl AIWithComputationBudget for ImprovedStrategyTactics {
    fn time_budget(&self) -> i32 {
        self.time_budget
    }
    fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget = milliseconds;
        if self.fixed {
            self.strategy_ai.set_time_budget(milliseconds);
        }
    }
    fn iterations_budget(&self) -> i32 {
        self.iterations_budget
    }
    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations_budget = iterations;
        if self.fixed {
            self.strategy_ai.set_iterations_budget(iterations);
            self.tactics_ai.set_iterations_budget(iterations);
        }
    }
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_ai())
    }
}

/// `ai.JZ.competition.tiamat.ImprovedTiamat`.
pub struct ImprovedTiamat {
    utt: UnitTypeTable,
    started: bool,
    base_ai: Option<Box<dyn AIWithComputationBudget>>,
    gs_to_start_from: Option<GameState>,
    player_for_this_computation: i32,
    lookahead: i32,
    i: i32,
    r: i32,
    time_budget: i32,
    iterations_budget: i32,
    configs: Vec<ScriptConfig>,
    seed: i64,
    fixed: bool,
}

impl ImprovedTiamat {
    pub fn new(utt: UnitTypeTable, seed: i64) -> Self {
        let creator = ScriptsCreator::new(&utt, 300);
        Self {
            utt,
            started: false,
            base_ai: None,
            gs_to_start_from: None,
            player_for_this_computation: 0,
            lookahead: 200,
            i: 0,
            r: 0,
            time_budget: 100,
            iterations_budget: -1,
            configs: creator.reduced,
            seed,
            fixed: false,
        }
    }

    pub fn new_fixed(utt: UnitTypeTable, seed: i64) -> Self {
        let mut ai = Self::new(utt, seed);
        ai.fixed = true;
        ai
    }

    pub fn fixed_mode(&self) -> bool {
        self.fixed
    }

    fn make_scripts(&self, ids: &[usize]) -> Vec<Box<dyn AI>> {
        ids.iter()
            .filter_map(|index| self.configs.get(*index))
            .map(|config| Box::new(scripts::make_script(self.utt.clone(), config)) as Box<dyn AI>)
            .collect()
    }

    fn initialize(&mut self, gs: &GameState) -> Result<()> {
        let pgs = gs.pgs();
        let height = pgs.height();
        let width = pgs.width();
        let base: Box<dyn AIWithComputationBudget> = if height == 8 && width == 8 {
            let mut scripts = self.make_scripts(&[48, 0]);
            scripts.push(Box::new(POWorkerRush::new(self.utt.clone())));
            Box::new(
                EditedSSSmRTS::new(self.utt.clone(), scripts, "Tiamat", 4, 200)
                    .with_seed(mix_seed(self.seed, 0x5453)),
            )
        } else if height == 8 && width == 9 {
            Box::new(
                EditedPGSmRTS::new(
                    self.utt.clone(),
                    self.make_scripts(&[203, 3]),
                    "Tiamat",
                    4,
                    200,
                )
                .with_seed(mix_seed(self.seed, 0x5047)),
            )
        } else if (9..=16).contains(&height) && (9..=16).contains(&width) {
            Box::new(
                EditedSSSmRTS::new(
                    self.utt.clone(),
                    self.make_scripts(&[1, 270]),
                    "Tiamat",
                    4,
                    200,
                )
                .with_seed(mix_seed(self.seed, 0x5453)),
            )
        } else if (17..=24).contains(&height) && (17..=24).contains(&width) {
            Box::new(
                EditedPGSmRTS::new(
                    self.utt.clone(),
                    self.make_scripts(&[93, 45, 264, 211, 42]),
                    "Tiamat",
                    4,
                    200,
                )
                .with_seed(mix_seed(self.seed, 0x5047)),
            )
        } else if (25..=32).contains(&height) && (25..=32).contains(&width) {
            Box::new(
                EditedSSSmRTS::new(
                    self.utt.clone(),
                    self.make_scripts(&[1, 285, 244, 272, 198]),
                    "Tiamat",
                    4,
                    200,
                )
                .with_seed(mix_seed(self.seed, 0x5453)),
            )
        } else {
            Box::new(
                EditedSSSmRTS::new(
                    self.utt.clone(),
                    self.make_scripts(&[297, 158, 256]),
                    "Tiamat",
                    4,
                    200,
                )
                .with_seed(mix_seed(self.seed, 0x5453)),
            )
        };
        self.base_ai = Some(base);
        if self.fixed {
            // The inner search classes are constructed with Java's default
            // 100 ms; apply the budget that was set on this wrapper.
            if let Some(base) = &mut self.base_ai {
                base.set_time_budget(self.time_budget);
                base.set_iterations_budget(self.iterations_budget);
            }
        }
        Ok(())
    }

    pub fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget = milliseconds;
        if let Some(base) = &mut self.base_ai {
            base.set_time_budget(milliseconds);
        }
    }

    pub fn start_new_computation(&mut self, player: i32, gs: &GameState) {
        self.player_for_this_computation = player;
        self.gs_to_start_from = Some(gs.clone());
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        if !self.started {
            let Some(gs) = self.gs_to_start_from.clone() else {
                return Ok(PlayerAction::new());
            };
            self.initialize(&gs)?;
            self.started = true;
            if !self.fixed {
                // Legacy first-call behavior: initialize only.
                return Ok(PlayerAction::new());
            }
        }
        let Some(base) = &mut self.base_ai else {
            return Ok(PlayerAction::new());
        };
        let Some(gs) = &self.gs_to_start_from else {
            return Ok(PlayerAction::new());
        };
        base.get_action(self.player_for_this_computation, gs)
    }

    fn clone_ai(&self) -> Self {
        Self {
            utt: self.utt.clone(),
            started: false,
            base_ai: None,
            gs_to_start_from: None,
            player_for_this_computation: 0,
            lookahead: self.lookahead,
            i: self.i,
            r: self.r,
            time_budget: self.time_budget,
            iterations_budget: self.iterations_budget,
            configs: self.configs.clone(),
            seed: self.seed,
            fixed: self.fixed,
        }
    }

    pub fn java_class(&self) -> &'static str {
        "ai.JZ.competition.tiamat.ImprovedTiamat"
    }
}

impl AI for ImprovedTiamat {
    fn reset(&mut self) {
        self.started = false;
        self.base_ai = None;
        self.gs_to_start_from = None;
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            if !self.started {
                self.initialize(gs)?;
                self.started = true;
            }
            self.start_new_computation(player, gs);
            self.get_best_action_so_far()
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_ai())
    }

    fn name(&self) -> &'static str {
        "ImprovedTiamat"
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
                ParameterValue::Int(200),
            ),
        ]
    }

    fn pre_game_analysis(&mut self, gs: &GameState, _milliseconds: i64) -> Result<()> {
        self.started = true;
        self.initialize(gs)
    }
}

impl AIWithComputationBudget for ImprovedTiamat {
    fn time_budget(&self) -> i32 {
        self.time_budget
    }
    fn set_time_budget(&mut self, milliseconds: i32) {
        ImprovedTiamat::set_time_budget(self, milliseconds);
    }
    fn iterations_budget(&self) -> i32 {
        self.iterations_budget
    }
    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations_budget = iterations;
    }
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_ai())
    }
}

/// `ai.JZ.competition.capivara.ImprovedCapivara`.
pub struct ImprovedCapivara {
    utt: UnitTypeTable,
    started: bool,
    base_ai: Option<Box<dyn AIWithComputationBudget>>,
    gs_to_start_from: Option<GameState>,
    player_for_this_computation: i32,
    time_budget: i32,
    iterations_budget: i32,
    configs: Vec<ScriptConfig>,
    seed: i64,
    fixed: bool,
}

impl ImprovedCapivara {
    pub fn new(utt: UnitTypeTable, seed: i64) -> Self {
        let creator = ScriptsCreator::new(&utt, 300);
        Self {
            utt,
            started: false,
            base_ai: None,
            gs_to_start_from: None,
            player_for_this_computation: 0,
            time_budget: 100,
            iterations_budget: -1,
            configs: creator.reduced,
            seed,
            fixed: false,
        }
    }

    pub fn new_fixed(utt: UnitTypeTable, seed: i64) -> Self {
        let mut ai = Self::new(utt, seed);
        ai.fixed = true;
        ai
    }

    pub fn fixed_mode(&self) -> bool {
        self.fixed
    }

    fn make_scripts(&self, ids: &[usize]) -> Vec<Box<dyn AI>> {
        ids.iter()
            .filter_map(|index| self.configs.get(*index))
            .map(|config| Box::new(scripts::make_script(self.utt.clone(), config)) as Box<dyn AI>)
            .collect()
    }

    fn initialize(&mut self, gs: &GameState) -> Result<()> {
        let pgs = gs.pgs();
        let height = pgs.height();
        let width = pgs.width();
        let lanchester: Arc<dyn EvaluationFunction> = Arc::new(LanchesterEvaluationFunction);
        let simple: Arc<dyn EvaluationFunction> = Arc::new(SimpleSqrtEvaluationFunction::number3());
        let (scripts, evaluation): (Vec<Box<dyn AI>>, Arc<dyn EvaluationFunction>) =
            if height == 8 && width == 8 {
                (self.make_scripts(&[48, 0]), Arc::clone(&lanchester))
            } else if height == 8 && width == 9 {
                (self.make_scripts(&[203, 3]), Arc::clone(&simple))
            } else if (9..=16).contains(&height) && (9..=16).contains(&width) {
                let mut scripts = self.make_scripts(&[1, 270]);
                scripts.push(Box::new(POWorkerRush::new(self.utt.clone())));
                (scripts, Arc::clone(&lanchester))
            } else if (17..=24).contains(&height) && (17..=24).contains(&width) {
                (self.make_scripts(&[93, 45, 211]), Arc::clone(&simple))
            } else if (25..=32).contains(&height) && (25..=32).contains(&width) {
                (self.make_scripts(&[1, 285, 244]), Arc::clone(&simple))
            } else {
                (self.make_scripts(&[297, 158, 256]), Arc::clone(&simple))
            };
        let policy = Box::new(RandomBiasedAI::new(mix_seed(self.seed, 0xC0FFEE)));
        let mut cmab = CmabAssymetricMCTS::new(
            self.utt.clone(),
            100,
            -1,
            100,
            1,
            0.3,
            0.0,
            0.4,
            0,
            policy,
            evaluation,
            true,
            "ManagerClosestEnemy",
            1,
            scripts,
            "",
            mix_seed(self.seed, 0xCAFE),
        );
        if self.fixed {
            cmab.enable_fixed_edge_cases();
        }
        self.base_ai = Some(Box::new(cmab));
        if self.fixed {
            if let Some(base) = &mut self.base_ai {
                base.set_time_budget(self.time_budget);
                base.set_iterations_budget(self.iterations_budget);
            }
        }
        Ok(())
    }

    pub fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget = milliseconds;
        if let Some(base) = &mut self.base_ai {
            base.set_time_budget(milliseconds);
        }
    }

    pub fn start_new_computation(&mut self, player: i32, gs: &GameState) {
        self.player_for_this_computation = player;
        self.gs_to_start_from = Some(gs.clone());
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        if !self.started {
            let Some(gs) = self.gs_to_start_from.clone() else {
                return Ok(PlayerAction::new());
            };
            self.initialize(&gs)?;
            self.started = true;
            if !self.fixed {
                return Ok(PlayerAction::new());
            }
        }
        let Some(base) = &mut self.base_ai else {
            return Ok(PlayerAction::new());
        };
        let Some(gs) = &self.gs_to_start_from else {
            return Ok(PlayerAction::new());
        };
        base.get_action(self.player_for_this_computation, gs)
    }

    fn clone_ai(&self) -> Self {
        Self {
            utt: self.utt.clone(),
            started: false,
            base_ai: None,
            gs_to_start_from: None,
            player_for_this_computation: 0,
            time_budget: self.time_budget,
            iterations_budget: self.iterations_budget,
            configs: self.configs.clone(),
            seed: self.seed,
            fixed: self.fixed,
        }
    }

    pub fn java_class(&self) -> &'static str {
        "ai.JZ.competition.capivara.ImprovedCapivara"
    }
}

impl AI for ImprovedCapivara {
    fn reset(&mut self) {
        self.started = false;
        self.base_ai = None;
        self.gs_to_start_from = None;
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            if !self.started {
                self.initialize(gs)?;
                self.started = true;
            }
            self.start_new_computation(player, gs);
            self.get_best_action_so_far()
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_ai())
    }

    fn name(&self) -> &'static str {
        "ImprovedCapivara"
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
        ]
    }

    fn pre_game_analysis(&mut self, gs: &GameState, _milliseconds: i64) -> Result<()> {
        self.started = true;
        self.initialize(gs)
    }
}

impl AIWithComputationBudget for ImprovedCapivara {
    fn time_budget(&self) -> i32 {
        self.time_budget
    }
    fn set_time_budget(&mut self, milliseconds: i32) {
        ImprovedCapivara::set_time_budget(self, milliseconds);
    }
    fn iterations_budget(&self) -> i32 {
        self.iterations_budget
    }
    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations_budget = iterations;
    }
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_ai())
    }
}

/// `ai.JZ.MixedBot`.
pub struct MixedBot {
    utt: UnitTypeTable,
    started: bool,
    base_ai: Option<ImprovedStrategyTactics>,
    gs_to_start_from: Option<GameState>,
    player_for_this_computation: i32,
    lookahead: i32,
    i: i32,
    r: i32,
    time_budget: i32,
    iterations_budget: i32,
    seed: i64,
    /// Test hook: when set, it replaces the 100 ms default of the internal
    /// `ImprovedStrategyTactics` (and the 60 ms large-map fallback). `None`
    /// keeps the Java defaults.
    search_budget_override: Option<i32>,
    fixed: bool,
}

impl MixedBot {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::with_seed(utt, 0)
    }

    pub fn with_seed(utt: UnitTypeTable, seed: i64) -> Self {
        Self {
            utt,
            started: false,
            base_ai: None,
            gs_to_start_from: None,
            player_for_this_computation: 0,
            lookahead: 200,
            i: 0,
            r: 0,
            time_budget: 100,
            iterations_budget: 200,
            seed,
            search_budget_override: None,
            fixed: false,
        }
    }

    pub fn with_seed_fixed(utt: UnitTypeTable, seed: i64) -> Self {
        let mut ai = Self::with_seed(utt, seed);
        ai.fixed = true;
        ai
    }

    pub fn fixed_mode(&self) -> bool {
        self.fixed
    }

    /// Test/diagnostic hook used by `tests/ai_bot_mixedbot.rs` to keep smoke
    /// games short. It does not exist in Java; `None` restores the default.
    pub fn set_search_budget_override(&mut self, budget: Option<i32>) {
        self.search_budget_override = budget;
    }

    pub fn set_debug(&mut self, debug: i32) {
        if let Some(base) = &mut self.base_ai {
            base.set_debug(debug);
        }
    }

    fn initialize_ai(&mut self, gs: &GameState) -> Result<()> {
        let pgs = gs.pgs();
        let height = pgs.height();
        let width = pgs.width();
        let (weight_strategy, weight_tactics, decay_base) = if height == 8 && width == 8 {
            (30, 70, 0)
        } else if height == 8 && width == 9 {
            (60, 40, 0)
        } else if (9..=16).contains(&height) && (9..=16).contains(&width) {
            (40, 60, 10)
        } else if (17..=24).contains(&height) && (17..=24).contains(&width) {
            (80, 20, 10)
        } else if (25..=32).contains(&height) && (25..=32).contains(&width) {
            (60, 40, 0)
        } else {
            (20, 80, 5)
        };
        let (strategy, tactics) = if self.fixed {
            (
                ImprovedTiamat::new_fixed(self.utt.clone(), mix_seed(self.seed, 0x71A7)),
                ImprovedCapivara::new_fixed(self.utt.clone(), mix_seed(self.seed, 0xCA91)),
            )
        } else {
            (
                ImprovedTiamat::new(self.utt.clone(), mix_seed(self.seed, 0x71A7)),
                ImprovedCapivara::new(self.utt.clone(), mix_seed(self.seed, 0xCA91)),
            )
        };
        let mut base = if self.fixed {
            ImprovedStrategyTactics::new_fixed(
                strategy,
                tactics,
                weight_strategy,
                weight_tactics,
                decay_base,
                self.seed,
            )
        } else {
            ImprovedStrategyTactics::new(
                strategy,
                tactics,
                weight_strategy,
                weight_tactics,
                decay_base,
                self.seed,
            )
        };
        if self.fixed {
            base.set_time_budget(self.time_budget);
            base.set_iterations_budget(self.iterations_budget);
        }
        if let Some(budget) = self.search_budget_override {
            base.set_time_budget(budget);
        }
        let oversized = !((height == 8 && (width == 8 || width == 9))
            || ((9..=16).contains(&height) && (9..=16).contains(&width))
            || ((17..=24).contains(&height) && (17..=24).contains(&width))
            || ((25..=32).contains(&height) && (25..=32).contains(&width)));
        if oversized {
            base.set_time_budget(self.search_budget_override.unwrap_or(60));
        }
        self.base_ai = Some(base);
        Ok(())
    }

    pub fn start_new_computation(&mut self, player: i32, gs: &GameState) {
        self.player_for_this_computation = player;
        self.gs_to_start_from = Some(gs.clone());
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        if self.base_ai.is_none() && self.fixed {
            if let Some(gs) = self.gs_to_start_from.clone() {
                self.initialize_ai(&gs)?;
                self.started = true;
            }
        }
        let Some(base) = &mut self.base_ai else {
            return Ok(PlayerAction::new());
        };
        let Some(gs) = &self.gs_to_start_from else {
            return Ok(PlayerAction::new());
        };
        base.get_action(self.player_for_this_computation, gs)
    }

    pub fn utt(&self) -> &UnitTypeTable {
        &self.utt
    }

    pub fn base_time_budget(&self) -> Option<i32> {
        self.base_ai.as_ref().map(|base| base.time_budget())
    }

    pub fn strategy_time_budget(&self) -> Option<i32> {
        self.base_ai
            .as_ref()
            .map(|base| base.strategy_ai().time_budget())
    }

    pub fn tactics_time_budget(&self) -> Option<i32> {
        self.base_ai
            .as_ref()
            .map(|base| base.tactics_ai().time_budget())
    }

    fn clone_ai(&self) -> Self {
        Self {
            utt: self.utt.clone(),
            started: false,
            base_ai: None,
            gs_to_start_from: None,
            player_for_this_computation: 0,
            lookahead: self.lookahead,
            i: self.i,
            r: self.r,
            time_budget: self.time_budget,
            iterations_budget: self.iterations_budget,
            seed: self.seed,
            search_budget_override: self.search_budget_override,
            fixed: self.fixed,
        }
    }

    pub fn java_class(&self) -> &'static str {
        "ai.JZ.MixedBot"
    }
}

impl AI for MixedBot {
    fn reset(&mut self) {
        self.started = false;
        self.base_ai = None;
        self.gs_to_start_from = None;
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            if !self.started {
                self.initialize_ai(gs)?;
                self.started = true;
            }
            self.start_new_computation(player, gs);
            self.get_best_action_so_far()
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(self.clone_ai())
    }

    fn name(&self) -> &'static str {
        "MixedBot"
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
                ParameterValue::Int(200),
            ),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::Custom("EvaluationFunction"),
                ParameterValue::None,
            ),
            ParameterSpecification::new(
                "PathFinding",
                ParameterType::Custom("PathFinding"),
                ParameterValue::None,
            ),
        ]
    }

    fn pre_game_analysis(&mut self, gs: &GameState, milliseconds: i64) -> Result<()> {
        self.initialize_ai(gs)?;
        self.started = true;
        if let Some(base) = &mut self.base_ai {
            base.pre_game_analysis(gs, milliseconds)?;
        }
        Ok(())
    }
}

impl AIWithComputationBudget for MixedBot {
    fn time_budget(&self) -> i32 {
        self.time_budget
    }
    fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget = milliseconds;
        if self.fixed {
            if let Some(base) = &mut self.base_ai {
                base.set_time_budget(milliseconds);
            }
        }
    }
    fn iterations_budget(&self) -> i32 {
        self.iterations_budget
    }
    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations_budget = iterations;
        if self.fixed {
            if let Some(base) = &mut self.base_ai {
                base.set_iterations_budget(iterations);
            }
        }
    }
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(self.clone_ai())
    }
}

impl MixedBot {
    pub fn playout_lookahead(&self) -> i32 {
        self.lookahead
    }
    pub fn set_playout_lookahead(&mut self, lookahead: i32) {
        self.lookahead = lookahead;
    }
    pub fn i(&self) -> i32 {
        self.i
    }
    pub fn set_i(&mut self, i: i32) {
        self.i = i;
    }
    pub fn r(&self) -> i32 {
        self.r
    }
    pub fn set_r(&mut self, r: i32) {
        self.r = r;
    }
}

/// Corrected MixedBot variant.
///
/// Changes relative to the faithful [`MixedBot`]:
/// * the HP bucket mode is the guarded multiply/divide formula shared through
///   [`crate::ai::bots::common::strat::AdaptableStratState::with_safe_hp_buckets`];
/// * `set_time_budget`/`set_iterations_budget` reach the strategy/tactics
///   layers, including a lazily created base AI;
/// * the first `get_best_action_so_far` runs the initialization and returns a
///   real action instead of an empty one;
/// * `reset` clears the pre-analysis flag;
/// * the reduced state uses the unit's own sight radius;
/// * dynamic weights count the acting player's army and the strategy/tactics
///   budget split never goes negative;
/// * the merged action starts from the board's current reservations and skips
///   illegal/inconsistent/duplicate unit actions.
pub struct MixedBotFixed {
    inner: MixedBot,
}

impl MixedBotFixed {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::with_seed(utt, 0)
    }

    pub fn with_seed(utt: UnitTypeTable, seed: i64) -> Self {
        Self {
            inner: MixedBot::with_seed_fixed(utt, seed),
        }
    }

    pub fn inner(&self) -> &MixedBot {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut MixedBot {
        &mut self.inner
    }

    pub fn set_search_budget_override(&mut self, budget: Option<i32>) {
        self.inner.set_search_budget_override(budget);
    }

    pub fn base_time_budget(&self) -> Option<i32> {
        self.inner.base_time_budget()
    }

    pub fn strategy_time_budget(&self) -> Option<i32> {
        self.inner.strategy_time_budget()
    }

    pub fn tactics_time_budget(&self) -> Option<i32> {
        self.inner.tactics_time_budget()
    }

    pub fn start_new_computation(&mut self, player: i32, gs: &GameState) {
        self.inner.start_new_computation(player, gs);
    }

    pub fn get_best_action_so_far(&mut self) -> Result<PlayerAction> {
        self.inner.get_best_action_so_far()
    }
}

impl AI for MixedBotFixed {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        self.inner.get_action(player, gs)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            inner: self.inner.clone_ai(),
        })
    }

    fn name(&self) -> &'static str {
        "MixedBotFixed"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new(
                "TimeBudget",
                ParameterType::Int,
                ParameterValue::Int(self.inner.time_budget as i64),
            ),
            ParameterSpecification::new(
                "IterationsBudget",
                ParameterType::Int,
                ParameterValue::Int(self.inner.iterations_budget as i64),
            ),
            ParameterSpecification::new(
                "PlayoutLookahead",
                ParameterType::Int,
                ParameterValue::Int(self.inner.lookahead as i64),
            ),
        ]
    }

    fn pre_game_analysis(&mut self, gs: &GameState, milliseconds: i64) -> Result<()> {
        self.inner.pre_game_analysis(gs, milliseconds)
    }
}

impl AIWithComputationBudget for MixedBotFixed {
    fn time_budget(&self) -> i32 {
        self.inner.time_budget()
    }
    fn set_time_budget(&mut self, milliseconds: i32) {
        self.inner.set_time_budget(milliseconds);
    }
    fn iterations_budget(&self) -> i32 {
        self.inner.iterations_budget()
    }
    fn set_iterations_budget(&mut self, iterations: i32) {
        self.inner.set_iterations_budget(iterations);
    }
    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(Self {
            inner: self.inner.clone_ai(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_weights_match_java_table() {
        assert_eq!(dynamic_weights(30, 70, 0, 0), (30, 70));
        assert_eq!(dynamic_weights(40, 60, 0, 10), (100, 0));
        assert_eq!(dynamic_weights(40, 60, 2, 10), (80, 20));
        assert_eq!(dynamic_weights(40, 60, 5, 10), (50, 50));
        assert_eq!(dynamic_weights(40, 60, 20, 10), (40, 60));
        assert_eq!(dynamic_weights(20, 80, 0, 5), (100, 0));
        assert_eq!(dynamic_weights(20, 80, 8, 5), (20, 80));
    }

    #[test]
    fn budgets_match_java_integer_math() {
        assert_eq!(split_budgets(100, 30, 70), (25, 65));
        assert_eq!(split_budgets(100, 100, 0), (95, 0));
        assert_eq!(split_budgets(60, 20, 80), (7, 43));
        assert_eq!(split_budgets(100, 0, 0).1, 0);
    }
}
