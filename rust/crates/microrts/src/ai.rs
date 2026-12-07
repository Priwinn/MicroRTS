//! Minimal controller interface and the baseline AIs needed by the Rust runner.
//!
//! The 300+ research AIs in `src/ai` are intentionally out of scope for the core
//! migration. The trait mirrors `ai.core.AI` closely enough to port them later.

use crate::action::{PlayerAction, PlayerActionGenerator};
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;

pub trait AI {
    fn reset(&mut self);
    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction>;
    fn clone_box(&self) -> Box<dyn AI>;
    fn game_over(&mut self, _winner: i32) -> Result<()> {
        Ok(())
    }
    fn pre_game_analysis(&mut self, _gs: &GameState, _milliseconds: i64) -> Result<()> {
        Ok(())
    }
    fn name(&self) -> &'static str;
}

impl Clone for Box<dyn AI> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

/// Equivalent to `ai.RandomAI`, with an explicit per-instance seed.
pub struct RandomAI {
    rng: JavaRandom,
}

impl RandomAI {
    pub fn new(seed: i64) -> Self {
        RandomAI {
            rng: JavaRandom::new(seed),
        }
    }
}

impl Default for RandomAI {
    fn default() -> Self {
        RandomAI::new(0)
    }
}

impl AI for RandomAI {
    fn reset(&mut self) {
        // Java's RandomAI has no state to reset. Keeping the RNG state makes
        // seeded runs reproducible across resets; call `new` for a new stream.
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if !gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }
        match PlayerActionGenerator::new(gs, player, 10) {
            Ok(generator) => Ok(generator.get_random_with(&mut self.rng)),
            Err(_) => Ok(PlayerAction::new()),
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(RandomAI {
            rng: self.rng.clone(),
        })
    }

    fn name(&self) -> &'static str {
        "RandomAI"
    }
}

/// Equivalent to `ai.RandomBiasedAI`: attack/harvest/return actions are five
/// times as likely as the other legal actions.
pub struct RandomBiasedAI {
    rng: JavaRandom,
}

impl RandomBiasedAI {
    pub const REGULAR_ACTION_WEIGHT: f64 = 1.0;
    pub const BIASED_ACTION_WEIGHT: f64 = 5.0;

    pub fn new(seed: i64) -> Self {
        RandomBiasedAI {
            rng: JavaRandom::new(seed),
        }
    }
}

impl Default for RandomBiasedAI {
    fn default() -> Self {
        RandomBiasedAI::new(0)
    }
}

impl AI for RandomBiasedAI {
    fn reset(&mut self) {}

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let pgs = gs.pgs();
        let mut pa = PlayerAction::new();
        if !gs.can_execute_any_action(player) {
            return Ok(pa);
        }

        // Base resource usage of actions already in progress.
        for u in &pgs.units {
            if let Some(a) = gs.get_action_assignment(u) {
                let ru = a.action.resource_usage(u, pgs, gs.utt());
                pa.r.merge(&ru);
            }
        }

        for u in &pgs.units {
            if u.player != player || gs.get_action_assignment(u).is_some() {
                continue;
            }
            let actions = u.get_unit_actions(pgs, gs.utt(), 10);
            let none = actions
                .iter()
                .find(|a| a.action_type == crate::action::TYPE_NONE)
                .cloned()
                .unwrap_or_else(|| crate::action::UnitAction::none(10));
            let mut distribution = Vec::with_capacity(actions.len());
            for a in &actions {
                if a.action_type == crate::action::TYPE_ATTACK_LOCATION
                    || a.action_type == crate::action::TYPE_HARVEST
                    || a.action_type == crate::action::TYPE_RETURN
                {
                    distribution.push(Self::BIASED_ACTION_WEIGHT);
                } else {
                    distribution.push(Self::REGULAR_ACTION_WEIGHT);
                }
            }
            let idx = weighted(&mut self.rng, &distribution);
            let ua = &actions[idx];
            let ru = ua.resource_usage(u, pgs, gs.utt());
            if ru.consistent_with(pa.resource_usage(), pgs) {
                pa.r.merge(&ru);
                pa.add_unit_action(u.clone(), ua.clone());
            } else {
                pa.add_unit_action(u.clone(), none);
            }
        }
        Ok(pa)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(RandomBiasedAI {
            rng: self.rng.clone(),
        })
    }

    fn name(&self) -> &'static str {
        "RandomBiasedAI"
    }
}

fn weighted(rng: &mut JavaRandom, distribution: &[f64]) -> usize {
    let total: f64 = distribution.iter().sum();
    if total == 0.0 {
        return rng.next_int(distribution.len() as i32) as usize;
    }
    let tmp = rng.next_double() * total;
    let mut accum = 0.0;
    for (i, w) in distribution.iter().enumerate() {
        accum += *w;
        if accum >= tmp {
            return i;
        }
    }
    distribution.len() - 1
}

/// Does nothing, like `ai.PassiveAI`.
pub struct PassiveAI;

impl AI for PassiveAI {
    fn reset(&mut self) {}
    fn get_action(&mut self, _player: i32, _gs: &GameState) -> Result<PlayerAction> {
        Ok(PlayerAction::new())
    }
    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(PassiveAI)
    }
    fn name(&self) -> &'static str {
        "PassiveAI"
    }
}

pub fn make_ai(name: &str, seed: i64) -> Result<Box<dyn AI>> {
    match name {
        "random" | "ai.RandomAI" | "RandomAI" => Ok(Box::new(RandomAI::new(seed))),
        "biased" | "ai.RandomBiasedAI" | "RandomBiasedAI" => {
            Ok(Box::new(RandomBiasedAI::new(seed)))
        }
        "passive" | "ai.PassiveAI" | "PassiveAI" => Ok(Box::new(PassiveAI)),
        other => Err(Error::Unsupported(format!("unknown AI '{other}'"))),
    }
}
