//! Minimal controller interface and the baseline AIs needed by the Rust runner.
//!
//! The 300+ research AIs in `src/ai` are intentionally out of scope for the core
//! migration. The trait mirrors `ai.core.AI` closely enough to port them later.

use crate::action::{PlayerAction, PlayerActionGenerator};
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::UnitTypeTable;

pub mod abstraction;
pub mod ahtn;
pub mod bots;
pub mod core;
pub mod evaluation;
pub mod machinelearning;
pub mod mcts;
pub mod minimax;
pub mod montecarlo;
pub mod portfolio;
pub mod puppet;
pub mod reward;
pub mod stochastic;

pub use core::{
    AIWithComputationBudget, ContinuingAI, InterruptibleAI, ParameterSpecification, ParameterType,
    ParameterValue, PseudoContinuingAI,
};

pub trait AI {
    fn reset(&mut self);
    fn reset_with_utt(&mut self, _utt: &UnitTypeTable) {
        self.reset();
    }
    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction>;
    fn clone_box(&self) -> Box<dyn AI>;
    fn game_over(&mut self, _winner: i32) -> Result<()> {
        Ok(())
    }
    fn pre_game_analysis(&mut self, _gs: &GameState, _milliseconds: i64) -> Result<()> {
        Ok(())
    }
    fn pre_game_analysis_with_folder(
        &mut self,
        gs: &GameState,
        milliseconds: i64,
        _read_write_folder: &str,
    ) -> Result<()> {
        self.pre_game_analysis(gs, milliseconds)
    }
    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        Vec::new()
    }
    fn statistics_string(&self) -> Option<String> {
        None
    }
    fn print_stats(&self) {
        if let Some(stats) = self.statistics_string() {
            println!("{stats}");
        }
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

/// `ai.RandomBiasedSingleUnitAI`: picks one ready unit per frame and biases
/// toward attack/harvest/return actions.
pub struct RandomBiasedSingleUnitAI {
    /// Java's instance `Random r`, used for `unitsReadyForAction.get(...)`.
    unit_rng: JavaRandom,
    /// Java's `util.Sampler.generator` used by `Sampler.weighted`.
    sampler_rng: JavaRandom,
}

impl RandomBiasedSingleUnitAI {
    pub fn new(seed: i64) -> Self {
        Self {
            unit_rng: JavaRandom::new(seed),
            sampler_rng: JavaRandom::new(seed),
        }
    }
}

impl Default for RandomBiasedSingleUnitAI {
    fn default() -> Self {
        Self::new(0)
    }
}

impl AI for RandomBiasedSingleUnitAI {
    fn reset(&mut self) {}

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let pgs = gs.pgs();
        let mut pa = PlayerAction::new();
        if !gs.can_execute_any_action(player) {
            return Ok(pa);
        }
        for u in &pgs.units {
            if let Some(assignment) = gs.get_action_assignment(u) {
                pa.r.merge(&assignment.action.resource_usage(u, pgs, gs.utt()));
            }
        }
        let ready: Vec<&crate::units::Unit> = pgs
            .units
            .iter()
            .filter(|u| u.player == player && gs.get_action_assignment(u).is_none())
            .collect();
        if let Some(unit) = ready.get(self.unit_rng.next_int(ready.len() as i32) as usize) {
            let actions = gs.get_unit_actions(unit);
            let none = actions
                .iter()
                .find(|a| a.action_type == crate::action::TYPE_NONE)
                .cloned()
                .unwrap_or_else(|| crate::action::UnitAction::none(10));
            let distribution: Vec<f64> = actions
                .iter()
                .map(|a| {
                    if a.action_type == crate::action::TYPE_ATTACK_LOCATION
                        || a.action_type == crate::action::TYPE_HARVEST
                        || a.action_type == crate::action::TYPE_RETURN
                    {
                        RandomBiasedAI::BIASED_ACTION_WEIGHT
                    } else {
                        RandomBiasedAI::REGULAR_ACTION_WEIGHT
                    }
                })
                .collect();
            let chosen = actions[weighted(&mut self.sampler_rng, &distribution)].clone();
            let ru = chosen.resource_usage(unit, pgs, gs.utt());
            if ru.consistent_with(pa.resource_usage(), pgs) {
                pa.r.merge(&ru);
                pa.add_unit_action((*unit).clone(), chosen);
            } else {
                pa.add_unit_action((*unit).clone(), none);
            }
        }
        pa.fill_with_nones(gs, player, 10);
        Ok(pa)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            unit_rng: self.unit_rng.clone(),
            sampler_rng: self.sampler_rng.clone(),
        })
    }

    fn name(&self) -> &'static str {
        "RandomBiasedSingleUnitAI"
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
    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let mut action = PlayerAction::new();
        action.fill_with_nones(gs, player, 10);
        Ok(action)
    }
    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(PassiveAI)
    }
    fn name(&self) -> &'static str {
        "PassiveAI"
    }
}

pub fn make_ai(name: &str, seed: impl Into<Option<i64>>) -> Result<Box<dyn AI>> {
    let utt = UnitTypeTable::new(
        crate::units::VERSION_ORIGINAL,
        crate::units::MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH,
    );
    make_ai_with_utt(name, seed, &utt)
}

/// Canonical faithful/fixed pairs. The faithful implementation is exposed as
/// `<base>Java`; the corrected implementation is exposed as `<base>`.
const AI_PAIRS: &[(&str, &str)] = &[
    ("Mayari", "MayariFixed"),
    ("CoacAI", "CoacAIFixed"),
    ("MixedBot", "MixedBotFixed"),
    ("WorkerRush", "WorkerRushFixed"),
    ("LightRush", "LightRushFixed"),
    ("HeavyRush", "HeavyRushFixed"),
    ("RangedRush", "RangedRushFixed"),
    ("WorkerDefense", "WorkerDefenseFixed"),
    ("LightDefense", "LightDefenseFixed"),
    ("HeavyDefense", "HeavyDefenseFixed"),
    ("RangedDefense", "RangedDefenseFixed"),
    ("CRush_V1", "CRush_V1Fixed"),
    ("CRush_V2", "CRush_V2Fixed"),
    ("WorkerRushPlusPlus", "WorkerRushPlusPlusFixed"),
    ("POWorkerRush", "POWorkerRushFixed"),
    ("POLightRush", "POLightRushFixed"),
    ("POHeavyRush", "POHeavyRushFixed"),
    ("PORangedRush", "PORangedRushFixed"),
    ("ABCD", "ABCDFixed"),
    ("IDABCD", "IDABCDFixed"),
    ("IDRTMinimaxRandomized", "IDRTMinimaxRandomizedFixed"),
    ("UCT", "UCTFixed"),
    ("UCTUnitActions", "UCTUnitActionsFixed"),
    ("BS1_NaiveMCTS", "BS1_NaiveMCTSFixed"),
    ("BS2_NaiveMCTS", "BS2_NaiveMCTSFixed"),
    ("BS3_NaiveMCTS", "BS3_NaiveMCTSFixed"),
    ("MLPSMCTS", "MLPSMCTSFixed"),
    ("AHTNAI", "AHTNAIFixed"),
    ("GuidedRojoA3N", "GuidedRojoA3NFixed"),
    ("Rojo", "RojoFixed"),
    ("GuidedA3NW", "GuidedA3NWFixed"),
    ("PuppetNoPlan", "PuppetNoPlanFixed"),
    ("PuppetSearchAB", "PuppetSearchABFixed"),
    ("PuppetSearchMCTS", "PuppetSearchMCTSFixed"),
    ("Tiamat", "TiamatFixed"),
    ("Droplet", "DropletFixed"),
    ("Izanagi", "IzanagiFixed"),
];

/// Every canonical registry name: `<Name>` for the corrected variant and
/// `<Name>Java` for its faithful counterpart, plus controllers without a
/// corrected variant.
pub fn canonical_ai_names() -> Vec<String> {
    let mut names = Vec::with_capacity(2 * AI_PAIRS.len() + 22);
    names.push("PassiveAI".to_string());
    for (base, _) in AI_PAIRS {
        names.push((*base).to_string());
        names.push(format!("{base}Java"));
    }
    for name in [
        "RandomAI",
        "RandomBiasedAI",
        "RandomBiasedSingleUnitAI",
        "NaiveMCTS",
        "TwoPhaseNaiveMCTS",
        "TwoPhaseNaiveMCTSPerNode",
        "InformedNaiveMCTS",
        "DownsamplingUCT",
        "UCTFirstPlayUrgency",
        "RTMinimax",
        "IDRTMinimax",
        "MonteCarlo",
        "LSI",
        "PortfolioAI",
        "PGSAI",
        "UnitActionProbabilityDistributionAI",
        "EconomyRush",
        "SimpleEconomyRush",
        "EconomyMilitaryRush",
        "EconomyRushBurster",
        "EMRDeterministico",
    ] {
        names.push(name.to_string());
    }
    names
}

/// Map canonical names to the internal registry key.
///
/// `XJava` -> faithful implementation, `X` -> fixed implementation. The old
/// `XFixed` canonical names are rejected; Java class-name aliases containing
/// dots are still accepted for engine fidelity.
fn canonical_ai_name(name: &str) -> Result<&str> {
    if let Some(base) = name.strip_suffix("Java") {
        return Ok(base);
    }
    if !name.contains('.') && name.ends_with("Fixed") {
        return Err(Error::Unsupported(format!(
            "unknown AI '{name}'; use '{name}' without the Fixed suffix, or its Java variant"
        )));
    }
    if let Some((_, fixed)) = AI_PAIRS.iter().find(|(base, _)| *base == name) {
        return Ok(fixed);
    }
    Ok(name)
}

/// Registry for the ported controllers. Java class names and short names are
/// both accepted; unknown names are reported rather than silently falling back.
pub fn make_ai_with_utt(
    name: &str,
    seed: impl Into<Option<i64>>,
    utt: &UnitTypeTable,
) -> Result<Box<dyn AI>> {
    let seed = seed.into().unwrap_or_else(crate::rng::entropy_seed);
    use crate::ai::abstraction::{
        CRush_V1, CRush_V1Fixed, CRush_V2, CRush_V2Fixed, EMRDeterministico, EconomyMilitaryRush,
        EconomyRush, EconomyRushBurster, HeavyDefense, HeavyDefenseFixed, HeavyRush,
        HeavyRushFixed, LightDefense, LightDefenseFixed, LightRush, LightRushFixed, POHeavyRush,
        POHeavyRushFixed, POLightRush, POLightRushFixed, PORangedRush, PORangedRushFixed,
        POWorkerRush, POWorkerRushFixed, RangedDefense, RangedDefenseFixed, RangedRush,
        RangedRushFixed, SimpleEconomyRush, WorkerDefense, WorkerDefenseFixed, WorkerRush,
        WorkerRushFixed, WorkerRushPlusPlus, WorkerRushPlusPlusFixed,
    };
    use crate::ai::ahtn::{AHTNAIFixed, AHTNAI};
    use crate::ai::bots::coac::CoacAIFixed;
    use crate::ai::bots::grojoa3n::{
        GuidedA3NW, GuidedA3NWFixed, GuidedRojoA3N, GuidedRojoA3NFixed, Rojo, RojoFixed,
    };
    use crate::ai::bots::izanagi::{Izanagi, IzanagiFixed};
    use crate::ai::bots::mayari::{Mayari, MayariFixed};
    use crate::ai::bots::mixedbot::MixedBotFixed;
    use crate::ai::bots::tiamat::{Tiamat, TiamatConfig, TiamatFixed};
    use crate::ai::bots::{Droplet, DropletFixed};
    use crate::ai::mcts::{
        BS1_NaiveMCTS, BS1_NaiveMCTSFixed, BS2_NaiveMCTS, BS2_NaiveMCTSFixed, BS3_NaiveMCTS,
        BS3_NaiveMCTSFixed, DownsamplingUCT, InformedNaiveMCTS, MLPSMCTSFixed, NaiveMCTS,
        TwoPhaseNaiveMCTS, TwoPhaseNaiveMCTSPerNode, UCTFirstPlayUrgency, UCTFixed, UCTUnitActions,
        UCTUnitActionsFixed, MLPSMCTS, UCT,
    };
    use crate::ai::minimax::{
        ABCDFixed, IDABCDFixed, IDRTMinimax, IDRTMinimaxRandomized, IDRTMinimaxRandomizedFixed,
        RTMinimax, ABCD, IDABCD,
    };
    use crate::ai::montecarlo::lsi::LSI;
    use crate::ai::montecarlo::MonteCarlo;
    use crate::ai::portfolio::portfoliogreedysearch::PGSAI;
    use crate::ai::portfolio::PortfolioAI;
    use crate::ai::puppet::{
        PuppetNoPlan, PuppetNoPlanFixed, PuppetSearchAB, PuppetSearchABFixed, PuppetSearchMCTS,
        PuppetSearchMCTSFixed,
    };
    use crate::ai::stochastic::UnitActionProbabilityDistributionAI;

    let name = canonical_ai_name(name)?;
    match name {
        "random" | "ai.RandomAI" | "RandomAI" => Ok(Box::new(RandomAI::new(seed))),
        "biased" | "ai.RandomBiasedAI" | "RandomBiasedAI" => {
            Ok(Box::new(RandomBiasedAI::new(seed)))
        }
        "single" | "ai.RandomBiasedSingleUnitAI" | "RandomBiasedSingleUnitAI" => {
            Ok(Box::new(RandomBiasedSingleUnitAI::new(seed)))
        }
        "passive" | "ai.PassiveAI" | "PassiveAI" => Ok(Box::new(PassiveAI)),
        "Mayari" | "mayari" | "mayariBot.mayari" => Ok(Box::new(Mayari::new(utt.clone()))),
        "MayariFixed" | "ai.fixed.mayari.MayariFixed" => {
            Ok(Box::new(MayariFixed::new(utt.clone())))
        }
        "CoacAI" | "ai.coac.CoacAI" => Ok(Box::new(crate::ai::bots::coac::CoacAI::with_seed(
            utt, seed,
        ))),
        "CoacAIFixed" | "ai.fixed.coac.CoacAIFixed" => {
            Ok(Box::new(CoacAIFixed::with_seed(utt, seed)))
        }
        "MixedBot" | "ai.JZ.MixedBot" => Ok(Box::new(
            crate::ai::bots::mixedbot::MixedBot::with_seed(utt.clone(), seed),
        )),
        "MixedBotFixed" | "ai.fixed.mixedbot.MixedBot" | "ai.fixed.mixedbot.MixedBotFixed" => {
            Ok(Box::new(MixedBotFixed::with_seed(utt.clone(), seed)))
        }
        "WorkerRush" | "ai.abstraction.WorkerRush" => Ok(Box::new(WorkerRush::new(utt.clone()))),
        "LightRush" | "ai.abstraction.LightRush" => Ok(Box::new(LightRush::new(utt.clone()))),
        "HeavyRush" | "ai.abstraction.HeavyRush" => Ok(Box::new(HeavyRush::new(utt.clone()))),
        "RangedRush" | "ai.abstraction.RangedRush" => Ok(Box::new(RangedRush::new(utt.clone()))),
        "WorkerDefense" | "ai.abstraction.WorkerDefense" => {
            Ok(Box::new(WorkerDefense::new(utt.clone())))
        }
        "LightDefense" | "ai.abstraction.LightDefense" => {
            Ok(Box::new(LightDefense::new(utt.clone())))
        }
        "HeavyDefense" | "ai.abstraction.HeavyDefense" => {
            Ok(Box::new(HeavyDefense::new(utt.clone())))
        }
        "RangedDefense" | "ai.abstraction.RangedDefense" => {
            Ok(Box::new(RangedDefense::new(utt.clone())))
        }
        "WorkerRushFixed" | "ai.fixed.abstraction.WorkerRushFixed" => {
            Ok(Box::new(WorkerRushFixed::new(utt.clone())))
        }
        "LightRushFixed" | "ai.fixed.abstraction.LightRushFixed" => {
            Ok(Box::new(LightRushFixed::new(utt.clone())))
        }
        "HeavyRushFixed" | "ai.fixed.abstraction.HeavyRushFixed" => {
            Ok(Box::new(HeavyRushFixed::new(utt.clone())))
        }
        "RangedRushFixed" | "ai.fixed.abstraction.RangedRushFixed" => {
            Ok(Box::new(RangedRushFixed::new(utt.clone())))
        }
        "WorkerDefenseFixed" | "ai.fixed.abstraction.WorkerDefenseFixed" => {
            Ok(Box::new(WorkerDefenseFixed::new(utt.clone())))
        }
        "LightDefenseFixed" | "ai.fixed.abstraction.LightDefenseFixed" => {
            Ok(Box::new(LightDefenseFixed::new(utt.clone())))
        }
        "HeavyDefenseFixed" | "ai.fixed.abstraction.HeavyDefenseFixed" => {
            Ok(Box::new(HeavyDefenseFixed::new(utt.clone())))
        }
        "RangedDefenseFixed" | "ai.fixed.abstraction.RangedDefenseFixed" => {
            Ok(Box::new(RangedDefenseFixed::new(utt.clone())))
        }
        "CRush_V1Fixed" | "ai.fixed.abstraction.CRush_V1Fixed" => {
            Ok(Box::new(CRush_V1Fixed::new(utt.clone())))
        }
        "CRush_V2Fixed" | "ai.fixed.abstraction.CRush_V2Fixed" => {
            Ok(Box::new(CRush_V2Fixed::new(utt.clone())))
        }
        "WorkerRushPlusPlusFixed" | "ai.fixed.abstraction.WorkerRushPlusPlusFixed" => {
            Ok(Box::new(WorkerRushPlusPlusFixed::new(utt.clone())))
        }
        "POWorkerRushFixed" | "ai.fixed.abstraction.POWorkerRushFixed" => {
            Ok(Box::new(POWorkerRushFixed::new(utt.clone())))
        }
        "POLightRushFixed" | "ai.fixed.abstraction.POLightRushFixed" => {
            Ok(Box::new(POLightRushFixed::new(utt.clone())))
        }
        "POHeavyRushFixed" | "ai.fixed.abstraction.POHeavyRushFixed" => {
            Ok(Box::new(POHeavyRushFixed::new(utt.clone())))
        }
        "PORangedRushFixed" | "ai.fixed.abstraction.PORangedRushFixed" => {
            Ok(Box::new(PORangedRushFixed::new(utt.clone())))
        }
        "EconomyRush" | "ai.abstraction.EconomyRush" => {
            Ok(Box::new(EconomyRush::with_seed(utt.clone(), seed)))
        }
        "SimpleEconomyRush" | "ai.abstraction.SimpleEconomyRush" => {
            Ok(Box::new(SimpleEconomyRush::with_seed(utt.clone(), seed)))
        }
        "EconomyMilitaryRush" | "ai.abstraction.EconomyMilitaryRush" => {
            Ok(Box::new(EconomyMilitaryRush::with_seed(utt.clone(), seed)))
        }
        "EconomyRushBurster" | "ai.abstraction.EconomyRushBurster" => {
            Ok(Box::new(EconomyRushBurster::with_seed(utt.clone(), seed)))
        }
        "EMRDeterministico" | "ai.abstraction.EMRDeterministico" => {
            Ok(Box::new(EMRDeterministico::with_seed(utt.clone(), seed)))
        }
        "WorkerRushPlusPlus" | "ai.abstraction.WorkerRushPlusPlus" => {
            Ok(Box::new(WorkerRushPlusPlus::new(utt.clone())))
        }
        "CRush_V1" | "ai.abstraction.cRush.CRush_V1" => Ok(Box::new(CRush_V1::new(utt.clone()))),
        "CRush_V2" | "ai.abstraction.cRush.CRush_V2" => Ok(Box::new(CRush_V2::new(utt.clone()))),
        "POWorkerRush" | "ai.abstraction.partialobservability.POWorkerRush" => {
            Ok(Box::new(POWorkerRush::new(utt.clone())))
        }
        "POLightRush" | "ai.abstraction.partialobservability.POLightRush" => {
            Ok(Box::new(POLightRush::new(utt.clone())))
        }
        "POHeavyRush" | "ai.abstraction.partialobservability.POHeavyRush" => {
            Ok(Box::new(POHeavyRush::new(utt.clone())))
        }
        "PORangedRush" | "ai.abstraction.partialobservability.PORangedRush" => {
            Ok(Box::new(PORangedRush::new(utt.clone())))
        }
        "RTMinimax" | "ai.minimax.RTMiniMax.RTMinimax" => Ok(Box::new(RTMinimax::new(50))),
        "IDRTMinimax" | "ai.minimax.RTMiniMax.IDRTMinimax" => {
            Ok(Box::new(IDRTMinimax::with_utt(utt)))
        }
        "ABCD" | "ai.minimax.ABCD.ABCD" => Ok(Box::new(ABCD::with_utt(utt))),
        "IDABCD" | "ai.minimax.ABCD.IDABCD" => Ok(Box::new(IDABCD::with_utt(utt))),
        "IDRTMinimaxRandomized"
        | "ai.minimax.RTMiniMax.IDRTMinimaxRandomized"
        | "RTMinimaxRandomized" => Ok(Box::new(IDRTMinimaxRandomized::with_utt(utt))),
        "ABCDFixed" | "ai.fixed.minimax.ABCDFixed" => Ok(Box::new(ABCDFixed::with_utt(utt))),
        "IDABCDFixed" | "ai.fixed.minimax.IDABCDFixed" => Ok(Box::new(IDABCDFixed::with_utt(utt))),
        "IDRTMinimaxRandomizedFixed" | "ai.fixed.minimax.IDRTMinimaxRandomizedFixed" => {
            Ok(Box::new(IDRTMinimaxRandomizedFixed::with_utt(utt)))
        }
        "UCT" | "ai.mcts.uct.UCT" => Ok(Box::new(UCT::java_default_with_seed(seed))),
        "NaiveMCTS" | "ai.mcts.naivemcts.NaiveMCTS" => {
            Ok(Box::new(NaiveMCTS::java_default_with_seed(seed)))
        }
        "TwoPhaseNaiveMCTS" | "ai.mcts.naivemcts.TwoPhaseNaiveMCTS" => {
            Ok(Box::new(TwoPhaseNaiveMCTS::java_default_with_seed(seed)))
        }
        "TwoPhaseNaiveMCTSPerNode" | "ai.mcts.naivemcts.TwoPhaseNaiveMCTSPerNode" => Ok(Box::new(
            TwoPhaseNaiveMCTSPerNode::java_default_with_seed(seed),
        )),
        "InformedNaiveMCTS" | "ai.mcts.informedmcts.InformedNaiveMCTS" => {
            Ok(Box::new(InformedNaiveMCTS::java_default_with_seed(seed)))
        }
        "BS1_NaiveMCTS" | "ai.mcts.believestatemcts.BS1_NaiveMCTS" => {
            Ok(Box::new(BS1_NaiveMCTS::java_default_with_seed(seed)))
        }
        "BS2_NaiveMCTS" | "ai.mcts.believestatemcts.BS2_NaiveMCTS" => {
            Ok(Box::new(BS2_NaiveMCTS::java_default_with_seed(seed)))
        }
        "BS3_NaiveMCTS" | "ai.mcts.believestatemcts.BS3_NaiveMCTS" => {
            Ok(Box::new(BS3_NaiveMCTS::java_default_with_seed(seed)))
        }
        "MLPSMCTS" | "ai.mcts.mlps.MLPSMCTS" => {
            Ok(Box::new(MLPSMCTS::java_default_with_seed(seed)))
        }
        "DownsamplingUCT" | "ai.mcts.uct.DownsamplingUCT" => {
            Ok(Box::new(DownsamplingUCT::java_default_with_seed(seed)))
        }
        "UCTUnitActions" | "ai.mcts.uct.UCTUnitActions" => {
            Ok(Box::new(UCTUnitActions::java_default_with_seed(seed)))
        }
        "UCTFirstPlayUrgency" | "ai.mcts.uct.UCTFirstPlayUrgency" => {
            Ok(Box::new(UCTFirstPlayUrgency::java_default_with_seed(seed)))
        }
        "UCTFixed" | "ai.fixed.mcts.UCTFixed" => {
            Ok(Box::new(UCTFixed::java_default_with_seed(seed)))
        }
        "UCTUnitActionsFixed" | "ai.fixed.mcts.UCTUnitActionsFixed" => {
            Ok(Box::new(UCTUnitActionsFixed::java_default_with_seed(seed)))
        }
        "BS1_NaiveMCTSFixed" | "ai.fixed.mcts.BS1_NaiveMCTSFixed" => {
            Ok(Box::new(BS1_NaiveMCTSFixed::java_default_with_seed(seed)))
        }
        "BS2_NaiveMCTSFixed" | "ai.fixed.mcts.BS2_NaiveMCTSFixed" => {
            Ok(Box::new(BS2_NaiveMCTSFixed::java_default_with_seed(seed)))
        }
        "BS3_NaiveMCTSFixed" | "ai.fixed.mcts.BS3_NaiveMCTSFixed" => {
            Ok(Box::new(BS3_NaiveMCTSFixed::java_default_with_seed(seed)))
        }
        "MLPSMCTSFixed" | "ai.fixed.mcts.MLPSMCTSFixed" => {
            Ok(Box::new(MLPSMCTSFixed::java_default_with_seed(seed)))
        }
        "AHTNAI" | "ai.ahtn.AHTNAI" => Ok(Box::new(AHTNAI::new(utt.clone())?)),
        "AHTNAIFixed" | "ai.fixed.ahtn.AHTNAIFixed" => Ok(Box::new(AHTNAIFixed::new(utt.clone())?)),
        "GuidedRojoA3N" | "ai.competition.GRojoA3N.GuidedRojoA3N" => {
            Ok(Box::new(GuidedRojoA3N::with_seed(utt, seed)))
        }
        "GuidedRojoA3NFixed" | "ai.fixed.grojoa3n.GuidedRojoA3NFixed" => {
            Ok(Box::new(GuidedRojoA3NFixed::with_seed(utt, seed)))
        }
        "Rojo" | "ai.competition.rojobot.Rojo" => Ok(Box::new(Rojo::with_seed(utt, seed))),
        "RojoFixed" | "ai.fixed.grojoa3n.RojoFixed" => {
            Ok(Box::new(RojoFixed::with_seed(utt, seed)))
        }
        "GuidedA3NW" | "ai.CMAB.GuidedA3NW" => Ok(Box::new(GuidedA3NW::with_utt_seed(utt, seed))),
        "GuidedA3NWFixed" | "ai.fixed.grojoa3n.GuidedA3NWFixed" => {
            Ok(Box::new(GuidedA3NWFixed::with_utt_seed(utt, seed)))
        }
        "PuppetNoPlan" | "ai.puppet.PuppetNoPlan" => Ok(Box::new(PuppetNoPlan::new(utt))),
        "PuppetSearchAB" | "ai.puppet.PuppetSearchAB" => Ok(Box::new(PuppetSearchAB::new(utt))),
        "PuppetSearchMCTS" | "ai.puppet.PuppetSearchMCTS" => {
            // The Java constructor takes the table; `new(iterations)` would
            // silently fall back to `UnitTypeTable::default()`.
            Ok(Box::new(PuppetSearchMCTS::with_utt(utt, 100)))
        }
        "PuppetNoPlanFixed" | "ai.fixed.puppet.PuppetNoPlanFixed" => {
            Ok(Box::new(PuppetNoPlanFixed::new(utt)))
        }
        "PuppetSearchABFixed" | "ai.fixed.puppet.PuppetSearchABFixed" => {
            Ok(Box::new(PuppetSearchABFixed::new(utt)))
        }
        "PuppetSearchMCTSFixed" | "ai.fixed.puppet.PuppetSearchMCTSFixed" => {
            Ok(Box::new(PuppetSearchMCTSFixed::with_utt(utt, 100)))
        }
        "MonteCarlo" | "ai.montecarlo.MonteCarlo" => {
            Ok(Box::new(MonteCarlo::java_default_with_seed(seed)))
        }
        "LSI" | "ai.montecarlo.lsi.LSI" => Ok(Box::new(LSI::with_seed(seed))),
        "PortfolioAI" | "ai.portfolio.PortfolioAI" => Ok(Box::new(
            PortfolioAI::default_portfolio_with_seed(utt, seed),
        )),
        "PGSAI" | "ai.portfolio.portfoliogreedysearch.PGSAI" => {
            Ok(Box::new(PGSAI::new(utt.clone())))
        }
        "UnitActionProbabilityDistributionAI"
        | "ai.stochastic.UnitActionProbabilityDistributionAI" => Ok(Box::new(
            UnitActionProbabilityDistributionAI::uniform_with_seed(utt.clone(), seed),
        )),
        "Tiamat" | "ai.competition.tiamat.Tiamat" => Ok(Box::new(Tiamat::with_config(
            utt.clone(),
            TiamatConfig {
                seed,
                ..TiamatConfig::default()
            },
        ))),
        "TiamatFixed" | "ai.fixed.tiamat.Tiamat" | "ai.fixed.tiamat.TiamatFixed" => {
            Ok(Box::new(TiamatFixed::with_config(
                utt.clone(),
                TiamatConfig {
                    seed,
                    ..TiamatConfig::default()
                },
            )))
        }
        "Droplet" | "GNS.Droplet" => Ok(Box::new(Droplet::with_seed(utt.clone(), seed))),
        "DropletFixed" | "ai.fixed.droplet.DropletFixed" => {
            Ok(Box::new(DropletFixed::with_seed(utt.clone(), seed)))
        }
        "Izanagi" | "ai.competition.IzanagiBot.Izanagi" => {
            Ok(Box::new(Izanagi::with_seed(utt.clone(), seed)))
        }
        "IzanagiFixed" | "ai.fixed.izanagi.Izanagi" | "ai.fixed.izanagi.IzanagiFixed" => {
            Ok(Box::new(IzanagiFixed::with_seed(utt.clone(), seed)))
        }
        other => Err(Error::Unsupported(format!("unknown AI '{other}'"))),
    }
}
