//! `ai.competition.rojobot.Rojo`.
//!
//! Rojo is the script portfolio used by GRojoA3N, and it is also a standalone
//! competition entry in the jar. Its map-dependent script selection is copied
//! verbatim from `Rojo.initializeIA`.
//!
//! Quirk: `Rojo.reset` drops the initialized script, but `Rojo.clone` in Java
//! shares the `baseAI` object with the original (`newRojo.baseAI = this.baseAI`).
//! Rust clones the script object instead; the scripts have small per-unit
//! histories, so sharing them between two simultaneously used clones would make
//! action streams depend on evaluation order. The clone still starts with the
//! same script state at the moment of cloning, which is what matters for the
//! normal "clone for a new game" use.

use crate::ai::bots::grojoa3n::fixes::GrojoFixes;
use crate::ai::bots::grojoa3n::scripts::ChromosomeAI;
use crate::ai::{ParameterSpecification, AI};
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::UnitTypeTable;
use crate::PlayerAction;

pub struct Rojo {
    utt: UnitTypeTable,
    started: bool,
    base_ai: Option<ChromosomeAI>,
    rand: JavaRandom,
    seed: i64,
    fixes: GrojoFixes,
}

const SCRIPT_FOUR_BASES_8X8: &str = "for(u) (attack(Worker,closest,u)) if(HaveQtdUnitsAttacking(Worker,4)) (harvest(50)) if(HaveQtdEnemiesbyType(Worker,2)) (moveToUnit(Worker,Ally,lessHealthy)) for(u) (attack(Worker,lessHealthy,u)) for(u) (harvest(50,u)) train(Worker,50,Up) for(u) (moveToUnit(Worker,Ally,lessHealthy,u))";

const SCRIPT_8X8: &str = "for(u) (train(Worker,50,Down,u)) for(u) (if(HaveQtdUnitsHarversting(1,u)) (attack(Worker,closest,u)) (harvest(50,u))) for(u) (attack(Worker,closest,u))";

const SCRIPT_TWO_BASES_BARRACKS_16X16: &str = "train(Light,50,EnemyDir) train(Worker,50,Right) attack(Light,closest) for(u) (harvest(50,u)) for(u) (attack(Worker,mostHealthy,u)) for(u) (moveToUnit(Worker,Ally,farthest,u)) attack(Light,strongest)";

const SCRIPT_16X16: &str = "for(u) (if(HaveUnitsToDistantToEnemy(Worker,4,u)) (attack(Worker,closest,u)) (harvest(50,u)) train(Worker,50,EnemyDir,u)) for(u) (moveToUnit(Worker,Ally,lessHealthy,u)) for(u) (harvest(50,u)) attack(Worker,farthest)";

const SCRIPT_9X8: &str = "build(Barrack,50,Right) for(u) (if(HaveQtdUnitsbyType(Worker,4,u)) (train(Ranged,50,Up,u)) (train(Worker,50,Right))) attack(Ranged,closest) for(u) (harvest(50,u)) for(u) (if(HaveQtdUnitsbyType(Worker,4,u)) (moveToUnit(Worker,Ally,mostHealthy,u))) for(u) (train(Ranged,50,Up))";

const SCRIPT_24X24: &str = "if(HaveQtdEnemiesbyType(Worker,2)) (train(Worker,50,Up)) (train(Worker,50,Up)) for(u) (if(HaveQtdUnitsHarversting(2,u)) (attack(Worker,closest,u)) harvest(50,u)) if(HaveQtdUnitsbyType(Worker,6)) (moveToUnit(Worker,Ally,mostHealthy))";

const SCRIPT_32X32: &str =
    "for(u) (attack(Worker,closest,u)) train(Worker,50,Right) for(u) (moveaway(Worker,u))";

const SCRIPT_64X64: &str = "for(u) (train(Worker,50,Left,u)) for(u) (if(HaveUnitsToDistantToEnemy(Worker,18,u)) (attack(Worker,closest,u))) for(u) (harvest(50,u)) for(u) (attack(Worker,closest,u))";

/// The eight scripts selected by `Rojo.initializeIA`, in the same order used by
/// the fallback `rand.nextInt(8)`.
pub const ROJO_SCRIPTS: [&str; 8] = [
    SCRIPT_FOUR_BASES_8X8,
    SCRIPT_8X8,
    SCRIPT_TWO_BASES_BARRACKS_16X16,
    SCRIPT_16X16,
    SCRIPT_9X8,
    SCRIPT_24X24,
    SCRIPT_32X32,
    SCRIPT_64X64,
];

impl Rojo {
    pub fn new(utt: &UnitTypeTable) -> Self {
        Self::with_seed(utt, 0)
    }

    pub fn with_seed(utt: &UnitTypeTable, seed: i64) -> Self {
        Self::with_seed_and_fixes(utt, seed, GrojoFixes::NONE)
    }

    pub fn with_seed_and_fixes(utt: &UnitTypeTable, seed: i64, fixes: GrojoFixes) -> Self {
        Self {
            utt: utt.clone(),
            started: false,
            base_ai: None,
            rand: JavaRandom::new(seed),
            seed,
            fixes,
        }
    }

    pub fn fixes(&self) -> GrojoFixes {
        self.fixes
    }

    pub fn utt(&self) -> &UnitTypeTable {
        &self.utt
    }

    pub fn seed(&self) -> i64 {
        self.seed
    }

    fn count_units_by_name(gs: &GameState, player: i32, name: &str) -> i32 {
        let type_id = gs.utt().index_of_name(name);
        gs.get_units()
            .iter()
            .filter(|u| u.player == player && Some(u.type_id) == type_id)
            .count() as i32
    }

    fn initialize_ia(&mut self, player: i32, gs: &GameState) -> Result<()> {
        let pgs = gs.pgs();
        let (height, width) = (pgs.height(), pgs.width());
        let script = if height == 8 && width == 8 {
            if Self::count_units_by_name(gs, player, "Base") == 4 {
                SCRIPT_FOUR_BASES_8X8
            } else {
                SCRIPT_8X8
            }
        } else if height == 16 && width == 16 {
            if Self::count_units_by_name(gs, player, "Base") == 2
                && Self::count_units_by_name(gs, player, "Barracks") == 2
            {
                SCRIPT_TWO_BASES_BARRACKS_16X16
            } else {
                SCRIPT_16X16
            }
        } else if height == 8 && width == 9 {
            SCRIPT_9X8
        } else if height == 24 && width == 24 {
            SCRIPT_24X24
        } else if height == 32 && width == 32 {
            SCRIPT_32X32
        } else if height == 64 && width == 64 {
            SCRIPT_64X64
        } else {
            let choice = self.rand.next_int(8) as usize;
            ROJO_SCRIPTS[choice]
        };
        self.base_ai = Some(ChromosomeAI::from_grammar_with_fixes(
            &self.utt,
            script,
            self.fixes,
        )?);
        Ok(())
    }

    /// Java's `decodeScripts`, exposed for tests and for symmetry with the
    /// original public method.
    pub fn decode_scripts(&self, utt: &UnitTypeTable, code: &str) -> Result<ChromosomeAI> {
        ChromosomeAI::from_grammar_with_fixes(utt, code, self.fixes)
    }
}

impl AI for Rojo {
    fn reset(&mut self) {
        self.started = false;
        self.base_ai = None;
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.can_execute_any_action(player) {
            if !self.started {
                self.initialize_ia(player, gs)?;
                self.started = true;
            }
            let Some(base) = self.base_ai.as_mut() else {
                return Err(Error::Invalid(
                    "Rojo: base script was not initialized".to_string(),
                ));
            };
            base.get_action(player, gs)
        } else {
            Ok(PlayerAction::new())
        }
    }

    fn clone_box(&self) -> Box<dyn AI> {
        let base_ai = self
            .base_ai
            .as_ref()
            .and_then(|script| script.clone_script().ok());
        Box::new(Rojo {
            utt: self.utt.clone(),
            started: self.started,
            base_ai,
            rand: self.rand.clone(),
            seed: self.seed,
            fixes: self.fixes,
        })
    }

    fn name(&self) -> &'static str {
        "Rojo"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        // Java returns null here (not an empty list).
        Vec::new()
    }
}
