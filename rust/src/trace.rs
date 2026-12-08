//! `rts.Trace` / `rts.TraceEntry`: recorded games that can be replayed to any
//! cycle. Used by trace-based experiments and as an equivalence cross-check.

use crate::actions::{PlayerAction, UnitAction};
use crate::engine::{GameState, PhysicalGameState};
use crate::types::UnitTypeTable;

#[derive(Clone, Debug)]
pub struct TraceEntry {
    /// Game time at which these actions were issued.
    pub time: i32,
    pub pgs: PhysicalGameState,
    pub actions: Vec<(i64, UnitAction)>,
}

#[derive(Clone, Debug)]
pub struct Trace {
    pub utt: UnitTypeTable,
    pub entries: Vec<TraceEntry>,
}

impl Trace {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self {
            utt,
            entries: Vec::new(),
        }
    }

    pub fn add_entry(&mut self, time: i32, pgs: PhysicalGameState, actions: Vec<(i64, UnitAction)>) {
        self.entries.push(TraceEntry { time, pgs, actions });
    }

    pub fn get_length(&self) -> i32 {
        self.entries.last().map(|e| e.time).unwrap_or(-1)
    }

    pub fn winner(&self) -> i32 {
        self.entries.last().map(|e| e.pgs.winner()).unwrap_or(-1)
    }

    /// Rebuild the game state at `cycle` by replaying recorded actions with
    /// `issueSafe` + `cycle`, resolving units by ID (and by coordinates/type as
    /// a fallback, like Java's `Trace.getGameStateAtCycle`).
    pub fn get_game_state_at_cycle(
        &self,
        cycle: i32,
        damage_seed: i64,
        conflict_seed: i64,
    ) -> Result<GameState, String> {
        let first = self.entries.first().ok_or("empty trace")?;
        let mut gs = GameState::with_seeds(
            first.pgs.clone(),
            self.utt.clone(),
            damage_seed,
            conflict_seed,
        );
        gs.time = first.time;

        for entry in &self.entries {
            // Actions issued at `cycle` belong to the *next* recorded state.
            if entry.time >= cycle {
                break;
            }
            // Reach the entry's issue time before applying its actions.
            while gs.time < entry.time {
                gs.cycle();
            }
            let mut actions = [PlayerAction::new(), PlayerAction::new()];
            for (id, action) in &entry.actions {
                let slot = match gs.pgs.unit_by_id(*id) {
                    Some(slot) => slot,
                    None => {
                        let original = entry.pgs.units.iter().find(|u| u.id == *id);
                        let substitute = original.and_then(|u| {
                            gs.pgs.order.iter().copied().find(|&slot| {
                                let candidate = &gs.pgs.units[slot];
                                candidate.x == u.x && candidate.y == u.y && candidate.type_id == u.type_id
                            })
                        });
                        match substitute {
                            Some(slot) => slot,
                            None => continue,
                        }
                    }
                };
                let player = gs.pgs.units[slot].player;
                if player == 0 || player == 1 {
                    actions[player as usize].add(slot, action.clone());
                }
            }
            gs.issue_safe(&mut actions[0]);
            gs.issue_safe(&mut actions[1]);
        }
        while gs.time < cycle {
            gs.cycle();
        }
        Ok(gs)
    }
}
