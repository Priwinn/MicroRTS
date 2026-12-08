//! Headless match runner (`rts.Game`) and settings.

use crate::ai::{make_ai_with_utt, AI};
use crate::error::{Error, Result};
use crate::observation::PartiallyObservableGameState;
use crate::pgs::PhysicalGameState;
use crate::state::GameState;
use crate::trace::{Trace, TraceEntry};
use crate::units::UnitTypeTable;

#[derive(Clone, Debug)]
pub struct GameSettings {
    pub map: String,
    pub utt_version: i32,
    pub conflict_policy: i32,
    pub max_cycles: i32,
    pub partially_observable: bool,
    pub seed: i64,
    pub ai1: String,
    pub ai2: String,
    pub record_trace: bool,
}

impl Default for GameSettings {
    fn default() -> Self {
        GameSettings {
            map: String::new(),
            utt_version: 1,
            conflict_policy: 1,
            max_cycles: 5000,
            partially_observable: false,
            seed: 0,
            ai1: "random".to_string(),
            ai2: "random".to_string(),
            record_trace: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GameResult {
    pub winner: i32,
    pub time: i32,
    pub gameover: bool,
}

pub struct Game {
    pub settings: GameSettings,
    pub gs: GameState,
    pub ai1: Box<dyn AI>,
    pub ai2: Box<dyn AI>,
    pub trace: Option<Trace>,
}

impl Game {
    pub fn new(settings: GameSettings) -> Result<Self> {
        if settings.map.is_empty() {
            return Err(Error::Invalid("no map specified".to_string()));
        }
        let utt = UnitTypeTable::new(settings.utt_version, settings.conflict_policy);
        let pgs = PhysicalGameState::load(&settings.map, &utt)?;
        let gs = GameState::new(pgs, utt.clone());
        let ai1 = make_ai_with_utt(&settings.ai1, settings.seed, &utt)?;
        let ai2 = make_ai_with_utt(&settings.ai2, settings.seed.wrapping_add(0x9E3779B9), &utt)?;
        let trace = if settings.record_trace {
            Some(Trace::new(utt))
        } else {
            None
        };
        Ok(Game {
            settings,
            gs,
            ai1,
            ai2,
            trace,
        })
    }

    pub fn with_ais(settings: GameSettings, ai1: Box<dyn AI>, ai2: Box<dyn AI>) -> Result<Self> {
        let utt = UnitTypeTable::new(settings.utt_version, settings.conflict_policy);
        let pgs = PhysicalGameState::load(&settings.map, &utt)?;
        let gs = GameState::new(pgs, utt.clone());
        let trace = if settings.record_trace {
            Some(Trace::new(utt))
        } else {
            None
        };
        Ok(Game {
            settings,
            gs,
            ai1,
            ai2,
            trace,
        })
    }

    pub fn state(&self) -> &GameState {
        &self.gs
    }

    /// Runs the Java `Game` loop: reset/pre-game, ask both AIs, issue player 0
    /// then player 1, and cycle. Observations are rebuilt per frame when partial
    /// observability is enabled.
    pub fn run(&mut self) -> Result<GameResult> {
        let utt = self.gs.utt().clone();
        self.ai1.reset_with_utt(&utt);
        self.ai2.reset_with_utt(&utt);
        self.ai1.pre_game_analysis(&self.gs, 0)?;
        self.ai2.pre_game_analysis(&self.gs, 0)?;

        if let Some(trace) = &mut self.trace {
            trace.add_entry(TraceEntry::new(self.gs.pgs().clone(), self.gs.time));
        }

        let mut gameover = false;
        while !gameover && self.gs.time < self.settings.max_cycles {
            let (mut pa1, mut pa2) = if self.settings.partially_observable {
                let po1 = PartiallyObservableGameState::new(&self.gs, 0);
                let po2 = PartiallyObservableGameState::new(&self.gs, 1);
                (self.ai1.get_action(0, &po1)?, self.ai2.get_action(1, &po2)?)
            } else {
                (
                    self.ai1.get_action(0, &self.gs)?,
                    self.ai2.get_action(1, &self.gs)?,
                )
            };

            if let Some(trace) = &mut self.trace {
                if !pa1.is_empty() || !pa2.is_empty() {
                    let mut entry = TraceEntry::new(self.gs.pgs().clone(), self.gs.time);
                    entry.add_player_action(&pa1);
                    entry.add_player_action(&pa2);
                    trace.add_entry(entry);
                }
            }

            self.gs.issue_safe(&mut pa1)?;
            self.gs.issue_safe(&mut pa2)?;
            gameover = self.gs.cycle()?;
        }

        if let Some(trace) = &mut self.trace {
            trace.add_entry(TraceEntry::new(self.gs.pgs().clone(), self.gs.time));
        }

        let winner = self.gs.winner();
        self.ai1.game_over(winner)?;
        self.ai2.game_over(winner)?;
        Ok(GameResult {
            winner,
            time: self.gs.time,
            gameover,
        })
    }
}
