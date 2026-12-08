//! Headless game loop and a deterministic benchmark controller.

use crate::actions::PlayerAction;
use crate::engine::GameState;
use crate::generator::{PlayerActionGenerator, MAX_ACTIONS};
use crate::types::JavaRandom;
use std::time::Instant;

/// Mirrors the AI hooks used by Java's `rts.Game` (headless subset).
pub trait Controller {
    fn reset(&mut self) {}
    fn pre_game_analysis(&mut self, _gs: &GameState, _player: i32) {}
    fn game_over(&mut self, _winner: i32) {}

    fn get_action(&mut self, player: i32, gs: &GameState) -> PlayerAction;
}

/// A controller that picks a legal action using a Java-seeded RNG. Used by the
/// cross-language benchmark so Java and Rust execute exactly the same game.
pub struct SeededAi {
    rng: JavaRandom,
    /// Diagnostic counters (used by the benchmark's `profile` mode).
    pub construction_ns: u128,
    pub enumeration_ns: u128,
}

impl SeededAi {
    pub fn new(seed: i64) -> Self {
        Self {
            rng: JavaRandom::new(seed),
            construction_ns: 0,
            enumeration_ns: 0,
        }
    }
}

impl Controller for SeededAi {
    fn get_action(&mut self, player: i32, gs: &GameState) -> PlayerAction {
        if !gs.can_execute_any_action(player) {
            return PlayerAction::new();
        }
        let tick = Instant::now();
        let constructed = PlayerActionGenerator::new(gs, player, 10);
        self.construction_ns += tick.elapsed().as_nanos();
        match constructed {
            Ok(mut generator) => {
                let tick = Instant::now();
                // Count-then-select avoids materializing thousands of candidate
                // PlayerActions; the chosen action and RNG draw are identical to
                // Java's `all.get(rng.nextInt(all.size()))`.
                let selected = generator.select_one(&mut self.rng, MAX_ACTIONS);
                self.enumeration_ns += tick.elapsed().as_nanos();
                selected.unwrap_or_else(PlayerAction::new)
            }
            Err(_) => PlayerAction::new(),
        }
    }
}

/// Mirrors `rts.Game` in headless mode: both controllers observe the same state,
/// issue actions in player order, then one cycle is executed.
pub struct Game<A: Controller> {
    pub gs: GameState,
    pub max_cycles: i32,
    pub controllers: [A; 2],
}

impl<A: Controller> Game<A> {
    pub fn new(gs: GameState, max_cycles: i32, controller0: A, controller1: A) -> Self {
        Self {
            gs,
            max_cycles,
            controllers: [controller0, controller1],
        }
    }

    pub fn run(&mut self) -> i32 {
        self.controllers[0].reset();
        self.controllers[1].reset();
        self.controllers[0].pre_game_analysis(&self.gs, 0);
        self.controllers[1].pre_game_analysis(&self.gs, 1);

        let mut gameover = false;
        while !gameover && self.gs.time < self.max_cycles {
            let action0 = self.controllers[0].get_action(0, &self.gs);
            let action1 = self.controllers[1].get_action(1, &self.gs);
            let mut action0 = action0;
            let mut action1 = action1;
            self.gs.issue_safe(&mut action0);
            self.gs.issue_safe(&mut action1);
            gameover = self.gs.cycle();
        }
        let winner = self.gs.winner();
        self.controllers[0].game_over(winner);
        self.controllers[1].game_over(winner);
        winner
    }
}
