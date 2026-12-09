//! Rust side of the AI equivalence harness. Mirrors `rust/tools/java/AiDump.java`.

use microrts::ai::ahtn::{AHTNAIFixed, AHTNAI};
use microrts::ai::bots::droplet::{Droplet, DropletFixed};
use microrts::ai::bots::grojoa3n::{GuidedRojoA3N, GuidedRojoA3NFixed};
use microrts::ai::bots::izanagi::{Izanagi, IzanagiFixed};
use microrts::ai::bots::mixedbot::{MixedBot, MixedBotFixed};
use microrts::ai::bots::tiamat::{Tiamat, TiamatConfig, TiamatFixed};
use microrts::ai::mcts::{
    BS1_NaiveMCTS, BS1_NaiveMCTSFixed, BS2_NaiveMCTS, BS2_NaiveMCTSFixed, BS3_NaiveMCTS,
    BS3_NaiveMCTSFixed, DownsamplingUCT, InformedNaiveMCTS, MLPSMCTSFixed, NaiveMCTS,
    TwoPhaseNaiveMCTS, TwoPhaseNaiveMCTSPerNode, UCTFirstPlayUrgency, UCTFixed, UCTUnitActions,
    UCTUnitActionsFixed, MLPSMCTS, UCT,
};
use microrts::ai::minimax::{
    ABCDFixed, IDABCDFixed, IDRTMinimax, IDRTMinimaxRandomized, IDRTMinimaxRandomizedFixed,
    RTMinimax, ABCD, IDABCD,
};
use microrts::ai::montecarlo::MonteCarlo;
use microrts::ai::portfolio::portfoliogreedysearch::PGSAI;
use microrts::ai::portfolio::PortfolioAI;
use microrts::ai::puppet::{
    PuppetNoPlan, PuppetNoPlanFixed, PuppetSearchAB, PuppetSearchABFixed, PuppetSearchMCTS,
    PuppetSearchMCTSFixed,
};
use microrts::ai::{make_ai_with_utt, AIWithComputationBudget, AI};
use microrts::observation::PartiallyObservableGameState;
use microrts::rng;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState, PlayerAction};
use std::sync::Arc;

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

struct Hasher(u64);

impl Hasher {
    fn new() -> Self {
        Self(FNV_OFFSET)
    }
    fn feed(&mut self, value: u64) {
        for i in 0..8 {
            self.0 ^= (value >> (8 * i)) & 0xff;
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }
    fn feed_str(&mut self, value: &str) {
        self.feed(value.len() as u64);
        for byte in value.bytes() {
            self.0 ^= byte as u64;
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }
}

fn action_hash(action: &microrts::PlayerAction, utt: &UnitTypeTable) -> u64 {
    let mut hash = Hasher::new();
    for (unit, unit_action) in &action.actions {
        hash.feed(unit.id);
        hash.feed(unit_action.action_type as i64 as u64);
        hash.feed(unit_action.parameter as i64 as u64);
        hash.feed(unit_action.x as i64 as u64);
        hash.feed(unit_action.y as i64 as u64);
        hash.feed_str(
            &unit_action
                .unit_type
                .and_then(|id| utt.get_unit_type(id))
                .map(|t| t.name.clone())
                .unwrap_or_default(),
        );
    }
    hash.0
}

fn state_hash(gs: &GameState) -> u64 {
    let mut hash = Hasher::new();
    hash.feed(gs.get_time() as i64 as u64);
    hash.feed(gs.winner() as i64 as u64);
    hash.feed(gs.get_player(0).map(|p| p.resources).unwrap_or(0) as i64 as u64);
    hash.feed(gs.get_player(1).map(|p| p.resources).unwrap_or(0) as i64 as u64);
    hash.feed(gs.get_units().len() as u64);
    for unit in gs.get_units() {
        hash.feed(unit.id);
        hash.feed(unit.player as i64 as u64);
        hash.feed_str(
            &gs.utt()
                .get_unit_type(unit.type_id)
                .map(|t| t.name.clone())
                .unwrap_or_default(),
        );
        hash.feed(unit.x as i64 as u64);
        hash.feed(unit.y as i64 as u64);
        hash.feed(unit.hitpoints as i64 as u64);
        hash.feed(unit.resources as i64 as u64);
    }
    hash.feed(gs.unit_actions.len() as u64);
    for assignment in &gs.unit_actions {
        let id = gs
            .pgs()
            .get_unit_by_slot(assignment.slot)
            .map(|unit| unit.id)
            .unwrap_or(u64::MAX);
        hash.feed(id);
        hash.feed(assignment.time as i64 as u64);
        hash.feed(assignment.action.action_type as i64 as u64);
        hash.feed(assignment.action.parameter as i64 as u64);
        hash.feed(assignment.action.x as i64 as u64);
        hash.feed(assignment.action.y as i64 as u64);
        hash.feed_str(
            &assignment
                .action
                .unit_type
                .and_then(|id| gs.utt().get_unit_type(id))
                .map(|t| t.name.clone())
                .unwrap_or_default(),
        );
    }
    hash.0
}

/// Fixed-horizon `IDRTMinimax` harness wrapper. When
/// `AI_IDRTMINIMAX_HORIZON` is set, each decision is one complete search to
/// that many game cycles ahead instead of the stock wall-clock iterative
/// deepening loop. Normal AI runtime behavior is unchanged when unset.
struct FixedHorizonIdrtMinimax {
    inner: IDRTMinimax,
    horizon: i32,
}

impl AI for FixedHorizonIdrtMinimax {
    fn reset(&mut self) {
        self.inner.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> microrts::Result<PlayerAction> {
        self.inner
            .get_action_fixed_horizon(player, gs, self.horizon)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        let mut inner = IDRTMinimax::with_evaluation(
            self.inner.time_budget,
            Arc::clone(&self.inner.evaluation),
        );
        inner.set_iterations_budget(self.inner.iterations_budget);
        Box::new(Self {
            inner,
            horizon: self.horizon,
        })
    }

    fn name(&self) -> &'static str {
        "IDRTMinimax"
    }

    fn get_parameters(&self) -> Vec<microrts::ai::ParameterSpecification> {
        self.inner.get_parameters()
    }

    fn statistics_string(&self) -> Option<String> {
        self.inner.statistics_string()
    }
}

/// Constructs an AI for the harness. AHTN uses a wall-clock budget by default,
/// which makes its global simulated-unit counter (and therefore the IDs of
/// newly created units) run-dependent. Setting `AI_AHTN_ITERATIONS` switches
/// both drivers to a fixed playout budget so the whole search, including unit
/// allocation, is deterministic and exactly comparable.
fn apply_time_budget<T: AIWithComputationBudget + 'static>(mut ai: T, ms: i32) -> Box<dyn AI> {
    ai.set_time_budget(ms);
    ai.set_iterations_budget(-1);
    Box::new(ai)
}

fn apply_iterations<T: AIWithComputationBudget + 'static>(
    mut ai: T,
    iterations: i32,
) -> Box<dyn AI> {
    // -1 means "no wall-clock limit" for every ported budget loop. Using 0
    // here would make the controllers that test `time_budget >= 0` stop after
    // a single playout, turning an iteration benchmark into a one-playout one.
    ai.set_time_budget(-1);
    ai.set_iterations_budget(iterations);
    Box::new(ai)
}

/// Benchmark-only fixed-iteration construction for native stochastic AIs.
/// Used by `AI_ITERATIONS_BUDGET`; this is not part of normal controller
/// behavior.
fn make_fixed_iteration_ai(
    name: &str,
    seed: i64,
    utt: &UnitTypeTable,
    iterations: i32,
) -> Option<microrts::Result<Box<dyn AI>>> {
    match name {
        "ai.mcts.uct.UCT" => Some(Ok(apply_iterations(
            UCT::java_default_with_seed(seed),
            iterations,
        ))),
        "ai.mcts.uct.UCTFirstPlayUrgency" => Some(Ok(apply_iterations(
            UCTFirstPlayUrgency::java_default_with_seed(seed),
            iterations,
        ))),
        "ai.mcts.uct.DownsamplingUCT" => Some(Ok(apply_iterations(
            DownsamplingUCT::java_default_with_seed(seed),
            iterations,
        ))),
        "ai.mcts.uct.UCTUnitActions" => Some(Ok(apply_iterations(
            UCTUnitActions::java_default_with_seed(seed),
            iterations,
        ))),
        "ai.mcts.naivemcts.NaiveMCTS" => Some(Ok(apply_iterations(
            NaiveMCTS::java_default_with_seed(seed),
            iterations,
        ))),
        "ai.mcts.naivemcts.TwoPhaseNaiveMCTS" => Some(Ok(apply_iterations(
            TwoPhaseNaiveMCTS::java_default_with_seed(seed),
            iterations,
        ))),
        "ai.mcts.naivemcts.TwoPhaseNaiveMCTSPerNode" => Some(Ok(apply_iterations(
            TwoPhaseNaiveMCTSPerNode::java_default_with_seed(seed),
            iterations,
        ))),
        "ai.mcts.informedmcts.InformedNaiveMCTS" => Some(Ok(apply_iterations(
            InformedNaiveMCTS::java_default_with_seed(seed),
            iterations,
        ))),
        "ai.mcts.believestatemcts.BS1_NaiveMCTS" => Some(Ok(apply_iterations(
            BS1_NaiveMCTS::java_default_with_seed(seed),
            iterations,
        ))),
        "ai.mcts.believestatemcts.BS2_NaiveMCTS" => Some(Ok(apply_iterations(
            BS2_NaiveMCTS::java_default_with_seed(seed),
            iterations,
        ))),
        "ai.mcts.believestatemcts.BS3_NaiveMCTS" => Some(Ok(apply_iterations(
            BS3_NaiveMCTS::java_default_with_seed(seed),
            iterations,
        ))),
        "ai.mcts.mlps.MLPSMCTS" => Some(Ok(apply_iterations(
            MLPSMCTS::java_default_with_seed(seed),
            iterations,
        ))),
        "ai.montecarlo.MonteCarlo" => Some(Ok(Box::new(MonteCarlo::with_parameters(
            -1, iterations, 100, -1, seed,
        )))),
        "ai.portfolio.PortfolioAI" => Some(Ok(apply_iterations(
            PortfolioAI::default_portfolio_with_seed(utt, seed),
            iterations,
        ))),
        "UCTFixed" | "ai.fixed.mcts.UCTFixed" => Some(Ok(apply_iterations(
            UCTFixed::java_default_with_seed(seed),
            iterations,
        ))),
        "UCTUnitActionsFixed" | "ai.fixed.mcts.UCTUnitActionsFixed" => Some(Ok(apply_iterations(
            UCTUnitActionsFixed::java_default_with_seed(seed),
            iterations,
        ))),
        "BS1_NaiveMCTSFixed" | "ai.fixed.mcts.BS1_NaiveMCTSFixed" => Some(Ok(apply_iterations(
            BS1_NaiveMCTSFixed::java_default_with_seed(seed),
            iterations,
        ))),
        "BS2_NaiveMCTSFixed" | "ai.fixed.mcts.BS2_NaiveMCTSFixed" => Some(Ok(apply_iterations(
            BS2_NaiveMCTSFixed::java_default_with_seed(seed),
            iterations,
        ))),
        "BS3_NaiveMCTSFixed" | "ai.fixed.mcts.BS3_NaiveMCTSFixed" => Some(Ok(apply_iterations(
            BS3_NaiveMCTSFixed::java_default_with_seed(seed),
            iterations,
        ))),
        "MLPSMCTSFixed" | "ai.fixed.mcts.MLPSMCTSFixed" => Some(Ok(apply_iterations(
            MLPSMCTSFixed::java_default_with_seed(seed),
            iterations,
        ))),
        _ => None,
    }
}

/// Benchmark-only construction path for controllers whose effort scales with a
/// wall-clock budget. Returns `None` for AIs handled by the normal registry.
fn make_time_limited_ai(
    name: &str,
    seed: i64,
    utt: &UnitTypeTable,
    ms: i32,
) -> Option<microrts::Result<Box<dyn AI>>> {
    match name {
        "UCT" | "ai.mcts.uct.UCT" => {
            Some(Ok(apply_time_budget(UCT::java_default_with_seed(seed), ms)))
        }
        "NaiveMCTS" | "ai.mcts.naivemcts.NaiveMCTS" => Some(Ok(apply_time_budget(
            NaiveMCTS::java_default_with_seed(seed),
            ms,
        ))),
        "TwoPhaseNaiveMCTS" | "ai.mcts.naivemcts.TwoPhaseNaiveMCTS" => Some(Ok(apply_time_budget(
            TwoPhaseNaiveMCTS::java_default_with_seed(seed),
            ms,
        ))),
        "TwoPhaseNaiveMCTSPerNode" | "ai.mcts.naivemcts.TwoPhaseNaiveMCTSPerNode" => Some(Ok(
            apply_time_budget(TwoPhaseNaiveMCTSPerNode::java_default_with_seed(seed), ms),
        )),
        "InformedNaiveMCTS" | "ai.mcts.informedmcts.InformedNaiveMCTS" => Some(Ok(
            apply_time_budget(InformedNaiveMCTS::java_default_with_seed(seed), ms),
        )),
        "BS1_NaiveMCTS" | "ai.mcts.believestatemcts.BS1_NaiveMCTS" => Some(Ok(apply_time_budget(
            BS1_NaiveMCTS::java_default_with_seed(seed),
            ms,
        ))),
        "BS2_NaiveMCTS" | "ai.mcts.believestatemcts.BS2_NaiveMCTS" => Some(Ok(apply_time_budget(
            BS2_NaiveMCTS::java_default_with_seed(seed),
            ms,
        ))),
        "BS3_NaiveMCTS" | "ai.mcts.believestatemcts.BS3_NaiveMCTS" => Some(Ok(apply_time_budget(
            BS3_NaiveMCTS::java_default_with_seed(seed),
            ms,
        ))),
        "MLPSMCTS" | "ai.mcts.mlps.MLPSMCTS" => Some(Ok(apply_time_budget(
            MLPSMCTS::java_default_with_seed(seed),
            ms,
        ))),
        "DownsamplingUCT" | "ai.mcts.uct.DownsamplingUCT" => Some(Ok(apply_time_budget(
            DownsamplingUCT::java_default_with_seed(seed),
            ms,
        ))),
        "UCTUnitActions" | "ai.mcts.uct.UCTUnitActions" => Some(Ok(apply_time_budget(
            UCTUnitActions::java_default_with_seed(seed),
            ms,
        ))),
        "UCTFirstPlayUrgency" | "ai.mcts.uct.UCTFirstPlayUrgency" => Some(Ok(apply_time_budget(
            UCTFirstPlayUrgency::java_default_with_seed(seed),
            ms,
        ))),
        "AHTNAI" | "ai.ahtn.AHTNAI" => Some(AHTNAI::new(utt.clone()).map(|mut ai| {
            ai.set_time_budget(ms);
            ai.set_iterations_budget(-1);
            Box::new(ai) as Box<dyn AI>
        })),
        "PuppetNoPlan" | "ai.puppet.PuppetNoPlan" => {
            Some(Ok(apply_time_budget(PuppetNoPlan::new(utt), ms)))
        }
        "IDABCD" | "ai.minimax.ABCD.IDABCD" => {
            Some(Ok(apply_time_budget(IDABCD::with_utt(utt), ms)))
        }
        "MonteCarlo" | "ai.montecarlo.MonteCarlo" => Some(Ok(apply_time_budget(
            MonteCarlo::with_parameters(ms, -1, 100, -1, seed),
            ms,
        ))),
        // Java's `GNS.Droplet` extends `AIWithComputationBudget` and builds its
        // inner `GuidedGreedyNaiveMCTS` with `getTimeBudget()`. The wrapper's
        // `set_time_budget` already propagates to the lazily created search, so
        // route it through the same benchmark hook as the other budgeted AIs.
        "Droplet" | "GNS.Droplet" => Some(Ok(apply_time_budget(
            Droplet::with_seed(utt.clone(), seed),
            ms,
        ))),
        "IDRTMinimaxRandomized" | "ai.minimax.RTMiniMax.IDRTMinimaxRandomized" => Some(Ok(
            apply_time_budget(IDRTMinimaxRandomized::with_utt(utt), ms),
        )),
        "IDRTMinimaxRandomizedFixed" | "ai.fixed.minimax.IDRTMinimaxRandomizedFixed" => Some(Ok(
            apply_time_budget(IDRTMinimaxRandomizedFixed::with_utt(utt), ms),
        )),
        "AHTNAIFixed" | "ai.fixed.ahtn.AHTNAIFixed" => {
            Some(AHTNAIFixed::new(utt.clone()).map(|mut ai| {
                ai.set_time_budget(ms);
                ai.set_iterations_budget(-1);
                Box::new(ai) as Box<dyn AI>
            }))
        }
        "UCTFixed" | "ai.fixed.mcts.UCTFixed" => Some(Ok(apply_time_budget(
            UCTFixed::java_default_with_seed(seed),
            ms,
        ))),
        "UCTUnitActionsFixed" | "ai.fixed.mcts.UCTUnitActionsFixed" => Some(Ok(apply_time_budget(
            UCTUnitActionsFixed::java_default_with_seed(seed),
            ms,
        ))),
        "BS1_NaiveMCTSFixed" | "ai.fixed.mcts.BS1_NaiveMCTSFixed" => Some(Ok(apply_time_budget(
            BS1_NaiveMCTSFixed::java_default_with_seed(seed),
            ms,
        ))),
        "BS2_NaiveMCTSFixed" | "ai.fixed.mcts.BS2_NaiveMCTSFixed" => Some(Ok(apply_time_budget(
            BS2_NaiveMCTSFixed::java_default_with_seed(seed),
            ms,
        ))),
        "BS3_NaiveMCTSFixed" | "ai.fixed.mcts.BS3_NaiveMCTSFixed" => Some(Ok(apply_time_budget(
            BS3_NaiveMCTSFixed::java_default_with_seed(seed),
            ms,
        ))),
        "MLPSMCTSFixed" | "ai.fixed.mcts.MLPSMCTSFixed" => Some(Ok(apply_time_budget(
            MLPSMCTSFixed::java_default_with_seed(seed),
            ms,
        ))),
        "PuppetNoPlanFixed" | "ai.fixed.puppet.PuppetNoPlanFixed" => {
            Some(Ok(apply_time_budget(PuppetNoPlanFixed::new(utt), ms)))
        }
        "PuppetSearchAB" | "ai.puppet.PuppetSearchAB" => {
            let mut ai = PuppetSearchAB::new(utt);
            ai.set_time_budget(ms);
            ai.set_iterations_budget(-1);
            ai.set_plan_time_budget(-1);
            Some(Ok(Box::new(ai)))
        }
        "PuppetSearchABFixed" | "ai.fixed.puppet.PuppetSearchABFixed" => {
            let mut ai = PuppetSearchABFixed::new(utt);
            ai.set_time_budget(ms);
            ai.set_iterations_budget(-1);
            ai.inner_mut().set_plan_time_budget(-1);
            Some(Ok(Box::new(ai)))
        }
        "PuppetSearchMCTS" | "ai.puppet.PuppetSearchMCTS" => Some(Ok(apply_time_budget(
            PuppetSearchMCTS::with_utt(utt, -1),
            ms,
        ))),
        "PuppetSearchMCTSFixed" | "ai.fixed.puppet.PuppetSearchMCTSFixed" => Some(Ok(
            apply_time_budget(PuppetSearchMCTSFixed::with_utt(utt, -1), ms),
        )),
        "IDABCDFixed" | "ai.fixed.minimax.IDABCDFixed" => {
            Some(Ok(apply_time_budget(IDABCDFixed::with_utt(utt), ms)))
        }
        "DropletFixed" | "ai.fixed.droplet.DropletFixed" => Some(Ok(apply_time_budget(
            DropletFixed::with_seed(utt.clone(), seed),
            ms,
        ))),
        "ai.competition.GRojoA3N.GuidedRojoA3N" => {
            let mut ai = GuidedRojoA3N::with_seed(utt, seed);
            ai.set_time_budget(ms);
            ai.set_iterations_budget(-1);
            Some(Ok(Box::new(ai)))
        }
        "GuidedRojoA3NFixed" | "ai.fixed.grojoa3n.GuidedRojoA3NFixed" => {
            let mut ai = GuidedRojoA3NFixed::with_seed(utt, seed);
            ai.set_time_budget(ms);
            ai.set_iterations_budget(-1);
            Some(Ok(Box::new(ai)))
        }
        "ai.competition.IzanagiBot.Izanagi" => Some(Ok(apply_time_budget(
            Izanagi::with_seed(utt.clone(), seed),
            ms,
        ))),
        "IzanagiFixed" | "ai.fixed.izanagi.IzanagiFixed" => Some(Ok(apply_time_budget(
            IzanagiFixed::with_seed(utt.clone(), seed),
            ms,
        ))),
        "MixedBot" | "ai.JZ.MixedBot" => {
            let mut ai = MixedBot::with_seed(utt.clone(), seed);
            ai.set_time_budget(ms);
            ai.set_iterations_budget(-1);
            ai.set_search_budget_override(Some(ms));
            Some(Ok(Box::new(ai)))
        }
        "MixedBotFixed" | "ai.fixed.mixedbot.MixedBotFixed" | "ai.fixed.mixedbot.MixedBot" => {
            let mut ai = MixedBotFixed::with_seed(utt.clone(), seed);
            ai.set_time_budget(ms);
            ai.set_iterations_budget(-1);
            ai.set_search_budget_override(Some(ms));
            Some(Ok(Box::new(ai)))
        }
        "Tiamat" | "ai.competition.tiamat.Tiamat" => Some(Ok(apply_time_budget(
            Tiamat::with_config(
                utt.clone(),
                TiamatConfig {
                    seed,
                    time_budget: ms,
                    iterations_budget: -1,
                    inner_time_budget: ms,
                    lookahead: 200,
                    sum_playouts: 4,
                },
            ),
            ms,
        ))),
        "TiamatFixed" | "ai.fixed.tiamat.TiamatFixed" | "ai.fixed.tiamat.Tiamat" => {
            Some(Ok(apply_time_budget(
                TiamatFixed::with_config(
                    utt.clone(),
                    TiamatConfig {
                        seed,
                        time_budget: ms,
                        iterations_budget: -1,
                        inner_time_budget: ms,
                        lookahead: 200,
                        sum_playouts: 4,
                    },
                ),
                ms,
            )))
        }
        _ => None,
    }
}

/// Benchmark-only fixed-work construction for bots that expose iteration
/// budgets. Used by `AI_BOT_ITERATIONS`; default bot behavior is unchanged.
fn make_fixed_bot_ai(
    name: &str,
    seed: i64,
    utt: &UnitTypeTable,
    iterations: i32,
) -> Option<microrts::Result<Box<dyn AI>>> {
    match name {
        "GNS.Droplet" => Some(Ok(Box::new(Droplet::with_search_budget(
            utt.clone(),
            -1,
            iterations,
            seed,
        )))),
        "DropletFixed" | "ai.fixed.droplet.DropletFixed" => Some(Ok(Box::new(
            DropletFixed::with_search_budget(utt.clone(), -1, iterations, seed),
        ))),
        "ai.competition.GRojoA3N.GuidedRojoA3N" => {
            let mut ai = GuidedRojoA3N::with_seed(utt, seed);
            ai.set_time_budget(-1);
            ai.set_iterations_budget(iterations);
            Some(Ok(Box::new(ai)))
        }
        "GuidedRojoA3NFixed" | "ai.fixed.grojoa3n.GuidedRojoA3NFixed" => {
            let mut ai = GuidedRojoA3NFixed::with_seed(utt, seed);
            ai.set_time_budget(-1);
            ai.set_iterations_budget(iterations);
            Some(Ok(Box::new(ai)))
        }
        "ai.competition.IzanagiBot.Izanagi" => Some(Ok(Box::new(Izanagi::with_search_iterations(
            utt.clone(),
            iterations,
            seed,
        )))),
        "IzanagiFixed" | "ai.fixed.izanagi.IzanagiFixed" => Some(Ok(Box::new(
            IzanagiFixed::with_search_iterations(utt.clone(), iterations, seed),
        ))),
        // MixedBot's override is a per-decision inner search budget in
        // milliseconds; keep the same small bound for both variants.
        "MixedBot" | "ai.JZ.MixedBot" => {
            let mut ai = MixedBot::with_seed(utt.clone(), seed);
            ai.set_search_budget_override(Some(iterations.min(5)));
            Some(Ok(Box::new(ai)))
        }
        "MixedBotFixed" | "ai.fixed.mixedbot.MixedBotFixed" | "ai.fixed.mixedbot.MixedBot" => {
            let mut ai = MixedBotFixed::with_seed(utt.clone(), seed);
            ai.set_search_budget_override(Some(iterations.min(5)));
            Some(Ok(Box::new(ai)))
        }
        // Tiamat's inner SSS gets an explicit small budget for both variants.
        "Tiamat" | "ai.competition.tiamat.Tiamat" | "ai.JZ.Tiamat" => {
            Some(Ok(Box::new(Tiamat::with_config(
                utt.clone(),
                TiamatConfig {
                    seed,
                    time_budget: -1,
                    iterations_budget: -1,
                    inner_time_budget: iterations.min(2),
                    lookahead: 4,
                    sum_playouts: 2,
                },
            ))))
        }
        "TiamatFixed" | "ai.fixed.tiamat.TiamatFixed" | "ai.fixed.tiamat.Tiamat" => {
            Some(Ok(Box::new(TiamatFixed::with_config(
                utt.clone(),
                TiamatConfig {
                    seed,
                    time_budget: -1,
                    iterations_budget: -1,
                    inner_time_budget: iterations.min(2),
                    lookahead: 4,
                    sum_playouts: 2,
                },
            ))))
        }
        _ => None,
    }
}

fn make_dump_ai(name: &str, seed: i64, utt: &UnitTypeTable) -> microrts::Result<Box<dyn AI>> {
    if let Some(iterations) = std::env::var("AI_ITERATIONS_BUDGET")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
    {
        if let Some(result) = make_fixed_iteration_ai(name, seed, utt, iterations) {
            return result;
        }
    }
    if let Some(iterations) = std::env::var("AI_BOT_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
    {
        if let Some(result) = make_fixed_bot_ai(name, seed, utt, iterations) {
            return result;
        }
    }
    if let Some(ms) = std::env::var("AI_TIME_BUDGET_MS")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
    {
        if let Some(result) = make_time_limited_ai(name, seed, utt, ms) {
            return result;
        }
    }
    let ahtn_fixed = name == "AHTNAIFixed" || name == "ai.fixed.ahtn.AHTNAIFixed";
    let is_ahtn = ahtn_fixed || name == "AHTNAI" || name == "ai.ahtn.AHTNAI";
    let iterations = std::env::var("AI_AHTN_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<i32>().ok());
    if is_ahtn {
        if let Some(iterations) = iterations {
            let lookahead = std::env::var("AI_AHTN_PLAYOUT_LOOKAHEAD")
                .ok()
                .and_then(|value| value.parse::<i32>().ok());
            if ahtn_fixed {
                let mut ai = AHTNAIFixed::new(utt.clone())?;
                ai.set_time_budget(0);
                ai.set_iterations_budget(iterations);
                if let Some(lookahead) = lookahead {
                    ai.set_playout_lookahead(lookahead);
                }
                return Ok(Box::new(ai));
            }
            let mut ai = AHTNAI::new(utt.clone())?;
            ai.set_time_budget(0);
            ai.set_iterations_budget(iterations);
            if let Some(lookahead) = lookahead {
                ai.set_playout_lookahead(lookahead);
            }
            return Ok(Box::new(ai));
        }
    }

    let minimax_lookahead = std::env::var("AI_MINIMAX_LOOKAHEAD")
        .ok()
        .and_then(|value| value.parse::<i32>().ok());
    let idrt_horizon = std::env::var("AI_IDRTMINIMAX_HORIZON")
        .ok()
        .and_then(|value| value.parse::<i32>().ok());
    let minimax_iterations = std::env::var("AI_MINIMAX_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<i32>().ok());
    let abcd_depth = std::env::var("AI_MINIMAX_ABCD_DEPTH")
        .ok()
        .and_then(|value| value.parse::<i32>().ok());
    let abcd_playout = std::env::var("AI_MINIMAX_ABCD_PLAYOUT")
        .ok()
        .and_then(|value| value.parse::<i32>().ok());
    let pgs_iterations = std::env::var("AI_PGS_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<i32>().ok());
    let pgs_lookahead = std::env::var("AI_PGS_LOOKAHEAD")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
        .unwrap_or(5);
    let pgs_i = std::env::var("AI_PGS_I")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
        .unwrap_or(1);
    let pgs_r = std::env::var("AI_PGS_R")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
        .unwrap_or(0);
    match name {
        "PGSAI" | "ai.portfolio.portfoliogreedysearch.PGSAI" => {
            if let Some(iterations) = pgs_iterations {
                return Ok(Box::new(PGSAI::with_limits(
                    utt,
                    iterations,
                    pgs_lookahead,
                    pgs_i,
                    pgs_r,
                )));
            }
        }
        "RTMinimax" | "ai.minimax.RTMiniMax.RTMinimax" => {
            if let Some(lookahead) = minimax_lookahead {
                return Ok(Box::new(RTMinimax::new(lookahead)));
            }
        }
        "IDRTMinimax" | "ai.minimax.RTMiniMax.IDRTMinimax" => {
            if let Some(horizon) = idrt_horizon {
                if horizon > 0 {
                    return Ok(Box::new(FixedHorizonIdrtMinimax {
                        inner: IDRTMinimax::new(),
                        horizon,
                    }));
                }
            }
        }
        "ABCD" | "ai.minimax.ABCD.ABCD" => {
            if abcd_depth.is_some() || abcd_playout.is_some() {
                return Ok(Box::new(ABCD::with_limits(
                    utt,
                    abcd_depth.unwrap_or(4),
                    abcd_playout.unwrap_or(100),
                )));
            }
        }
        "ABCDFixed" | "ai.fixed.minimax.ABCDFixed" => {
            if abcd_depth.is_some() || abcd_playout.is_some() {
                return Ok(Box::new(ABCDFixed::with_limits(
                    utt,
                    abcd_depth.unwrap_or(4),
                    abcd_playout.unwrap_or(100),
                )));
            }
        }
        "IDABCD" | "ai.minimax.ABCD.IDABCD" => {
            if let Some(iterations) = minimax_iterations {
                let mut ai = IDABCD::with_utt(utt);
                ai.set_time_budget(0);
                ai.set_iterations_budget(iterations);
                return Ok(Box::new(ai));
            }
        }
        "IDABCDFixed" | "ai.fixed.minimax.IDABCDFixed" => {
            if let Some(iterations) = minimax_iterations {
                let mut ai = IDABCDFixed::with_utt(utt);
                ai.set_time_budget(0);
                ai.set_iterations_budget(iterations);
                return Ok(Box::new(ai));
            }
        }
        "IDRTMinimaxRandomized" | "ai.minimax.RTMiniMax.IDRTMinimaxRandomized" => {
            if let Some(iterations) = minimax_iterations {
                let mut ai = IDRTMinimaxRandomized::with_utt(utt);
                ai.set_time_budget(0);
                ai.set_iterations_budget(iterations);
                return Ok(Box::new(ai));
            }
        }
        "IDRTMinimaxRandomizedFixed" | "ai.fixed.minimax.IDRTMinimaxRandomizedFixed" => {
            if let Some(iterations) = minimax_iterations {
                let mut ai = IDRTMinimaxRandomizedFixed::with_utt(utt);
                ai.set_time_budget(0);
                ai.set_iterations_budget(iterations);
                return Ok(Box::new(ai));
            }
        }
        _ => {}
    }

    let puppet_iterations = std::env::var("AI_PUPPET_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<i32>().ok());
    match name {
        "PuppetNoPlan" | "ai.puppet.PuppetNoPlan" => {
            let mut ai = PuppetNoPlan::new(utt);
            if let Some(iterations) = puppet_iterations {
                ai.set_time_budget(-1);
                ai.set_iterations_budget(iterations);
            }
            return Ok(Box::new(ai));
        }
        "PuppetNoPlanFixed" | "ai.fixed.puppet.PuppetNoPlanFixed" => {
            let mut ai = PuppetNoPlanFixed::new(utt);
            if let Some(iterations) = puppet_iterations {
                ai.set_time_budget(-1);
                ai.set_iterations_budget(iterations);
            }
            return Ok(Box::new(ai));
        }
        "PuppetSearchAB" | "ai.puppet.PuppetSearchAB" => {
            let mut ai = PuppetSearchAB::new(utt);
            if let Some(iterations) = puppet_iterations {
                ai.set_time_budget(-1);
                ai.set_iterations_budget(iterations);
                ai.set_plan_time_budget(-1);
                if let Some(playouts) = std::env::var("AI_PUPPET_PLAN_PLAYOUTS")
                    .ok()
                    .and_then(|value| value.parse::<i32>().ok())
                {
                    ai.set_plan_iterations_budget(playouts);
                }
            }
            return Ok(Box::new(ai));
        }
        "PuppetSearchABFixed" | "ai.fixed.puppet.PuppetSearchABFixed" => {
            let mut ai = PuppetSearchABFixed::new(utt);
            if let Some(iterations) = puppet_iterations {
                ai.set_time_budget(-1);
                ai.set_iterations_budget(iterations);
                ai.inner_mut().set_plan_time_budget(-1);
                if let Some(playouts) = std::env::var("AI_PUPPET_PLAN_PLAYOUTS")
                    .ok()
                    .and_then(|value| value.parse::<i32>().ok())
                {
                    ai.inner_mut().set_plan_iterations_budget(playouts);
                }
            }
            return Ok(Box::new(ai));
        }
        "PuppetSearchMCTS" | "ai.puppet.PuppetSearchMCTS" => {
            if let Some(iterations) = puppet_iterations {
                return Ok(Box::new(PuppetSearchMCTS::with_utt(utt, iterations)));
            }
        }
        "PuppetSearchMCTSFixed" | "ai.fixed.puppet.PuppetSearchMCTSFixed" => {
            if let Some(iterations) = puppet_iterations {
                return Ok(Box::new(PuppetSearchMCTSFixed::with_utt(utt, iterations)));
            }
        }
        _ => {}
    }
    make_ai_with_utt(name, seed, utt)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 9 {
        eprintln!("usage: ai_dump <map> <utt> <policy> <seed> <cycles> <actionInterval> <stateInterval> <ai1> <ai2> [partial]");
        std::process::exit(2);
    }
    let map = &args[0];
    let version: i32 = args[1].parse().unwrap_or(1);
    let policy: i32 = args[2].parse().unwrap_or(1);
    let seed: i64 = args[3].parse().unwrap_or(0);
    let cycles: i32 = args[4].parse().unwrap_or(100);
    let action_interval: i32 = args[5].parse().unwrap_or(1).max(1);
    let state_interval: i32 = args[6].parse().unwrap_or(50).max(1);
    let ai1_name = &args[7];
    let ai2_name = &args[8];
    let partial = args
        .get(9)
        .is_some_and(|value| value.parse().unwrap_or(false));

    rng::reset_next_unit_id(0);
    rng::set_all_seeds(seed);
    let utt = UnitTypeTable::new(version, policy);
    let pgs = PhysicalGameState::load(map, &utt).unwrap_or_else(|error| {
        eprintln!("failed to load map: {error}");
        std::process::exit(3);
    });
    let mut gs = GameState::new(pgs, utt.clone());
    let mut ai1 = make_dump_ai(ai1_name, seed, &utt).unwrap_or_else(|error| {
        println!("ERROR ai-construction {error}");
        std::process::exit(4);
    });
    let mut ai2 = make_dump_ai(ai2_name, seed + 1000, &utt).unwrap_or_else(|error| {
        println!("ERROR ai-construction {error}");
        std::process::exit(4);
    });
    ai1.reset_with_utt(&utt);
    ai2.reset_with_utt(&utt);

    println!(
        "STATE {} {} {} {} {}",
        gs.get_time(),
        state_hash(&gs),
        gs.get_player(0).map(|p| p.resources).unwrap_or(0),
        gs.get_player(1).map(|p| p.resources).unwrap_or(0),
        gs.winner()
    );
    let mut gameover = false;
    let mut total_actions = 0usize;
    while !gameover && gs.get_time() < cycles {
        for player in 0..2 {
            let saved_next_id = rng::current_next_unit_id();
            let action_start = std::time::Instant::now();
            let action = if partial {
                let view = PartiallyObservableGameState::new(&gs, player);
                if player == 0 {
                    ai1.get_action(player, &view)
                } else {
                    ai2.get_action(player, &view)
                }
            } else if player == 0 {
                ai1.get_action(player, &gs)
            } else {
                ai2.get_action(player, &gs)
            };
            let action_ms = action_start.elapsed().as_secs_f64() * 1000.0;
            if std::env::var_os("AI_TIMING").is_some() {
                println!("TIME {} {} {:.3}", gs.get_time(), player, action_ms);
            }
            if std::env::var_os("AI_ISOLATE_UNIT_IDS").is_some() {
                rng::reset_next_unit_id(saved_next_id);
            }
            let mut action = match action {
                Ok(action) => action,
                Err(error) => {
                    println!("ERROR ai-action {} {} {}", gs.get_time(), player, error);
                    std::process::exit(5);
                }
            };
            if gs.get_time() % action_interval == 0 {
                println!(
                    "ACT {} {} {}",
                    gs.get_time(),
                    player,
                    action_hash(&action, &utt)
                );
            }
            if std::env::var_os("AI_DEBUG").is_some() {
                println!(
                    "NEXTID {} {} {}",
                    gs.get_time(),
                    player,
                    rng::current_next_unit_id()
                );
                for (unit, unit_action) in &action.actions {
                    println!(
                        "DEBUG {} {} {} {} {} {} {} {}",
                        gs.get_time(),
                        player,
                        unit.id,
                        unit_action.action_type,
                        unit_action.parameter,
                        unit_action.x,
                        unit_action.y,
                        unit_action
                            .unit_type
                            .and_then(|id| utt.get_unit_type(id))
                            .map(|t| t.name.as_str())
                            .unwrap_or("-")
                    );
                }
            }
            total_actions += action.actions.len();
            if let Err(error) = gs.issue_safe(&mut action) {
                println!("ERROR issue {} {} {}", gs.get_time(), player, error);
                std::process::exit(6);
            }
        }
        gameover = gs.cycle().unwrap_or_else(|error| {
            println!("ERROR cycle {} {}", gs.get_time(), error);
            std::process::exit(7);
        });
        if gameover || gs.get_time() % state_interval == 0 || gs.get_time() >= cycles {
            println!(
                "STATE {} {} {} {} {}",
                gs.get_time(),
                state_hash(&gs),
                gs.get_player(0).map(|p| p.resources).unwrap_or(0),
                gs.get_player(1).map(|p| p.resources).unwrap_or(0),
                gs.winner()
            );
        }
    }
    if std::env::var_os("AI_STATS").is_some() {
        for (player, ai) in [(0, &ai1), (1, &ai2)] {
            let stats = ai
                .statistics_string()
                .unwrap_or_else(|| "null".to_string())
                .replace('\n', " ");
            println!("STATS {} {}", player, stats);
        }
    }
    println!("FINAL {} {} {}", gs.get_time(), gs.winner(), total_actions);
}
