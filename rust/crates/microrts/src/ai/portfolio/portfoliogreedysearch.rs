//! Portfolio Greedy Search (`ai.portfolio.portfoliogreedysearch`).
//!
//! This is a direct port of `PGSAI` and its unit scripts. Java arrays that may
//! contain `null` are represented as `Vec<Option<Box<dyn UnitScript>>>`; this is
//! important because `PGSAI.improve` stores a null when every candidate script
//! fails to instantiate.
//!
//! Quirks preserved from Java:
//! - `improve` keeps the *template* script, not the instantiated one, in the
//!   portfolio.
//! - `UnitScriptsAI` re-instantiates a script on every decision but only writes
//!   the result back into its script map on the fallback path.
//! - `UnitScriptBuild.findBuildingPosition` ignores terrain and only checks
//!   whether a cell currently contains a unit.
//! - `UnitScriptHarvest` and `UnitScriptAttack` break distance ties by physical
//!   game-state order because they use a strict `<` comparison.
//! - The default evaluation is Java's `SimpleSqrtEvaluationFunction3`. Its
//!   hit-point factor is `Math.sqrt(int hitPoints / int maxHitPoints)`, so a
//!   damaged unit contributes zero. The shared Rust evaluation divides in
//!   floating point; PGSAI uses the Java-faithful copy also used by minimax and
//!   AHTN, otherwise playout scores diverge as soon as a unit is damaged.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use crate::action::{ResourceUsage, UnitAction};
use crate::ai::abstraction::{shared_path_finder, AbstractAction, SharedPathFinder};
use crate::ai::evaluation::EvaluationFunction;
use crate::ai::minimax::java_evaluation::SimpleSqrtEvaluationFunction3 as JavaEvaluation3;
use crate::ai::{
    AIWithComputationBudget, ParameterSpecification, ParameterType, ParameterValue, AI,
};
use crate::error::Result;
use crate::pathfinding::AStarPathFinder;
use crate::pgs::PhysicalGameState;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};
use crate::PlayerAction;

/// Java's `UnitScript` abstract class.
pub trait UnitScript {
    /// Returns `null` in Java when the script has completed or cannot act.
    fn get_action(&mut self, unit: &Unit, gs: &GameState) -> Option<UnitAction>;

    /// Returns a fresh instance bound to `unit`, or `null` in Java when the
    /// script has no applicable target.
    fn instantiate(&self, unit: &Unit, gs: &GameState) -> Option<Box<dyn UnitScript>>;

    fn clone_box(&self) -> Box<dyn UnitScript>;

    fn class_name(&self) -> &'static str;
}

impl Clone for Box<dyn UnitScript> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

fn execute_action(action: &mut AbstractAction, gs: &GameState) -> Option<UnitAction> {
    if action.completed(gs) {
        return None;
    }
    let mut resource_usage = ResourceUsage::default();
    action.execute(gs, &mut resource_usage)
}

/// `UnitScriptAttack`.
pub struct UnitScriptAttack {
    pub action: Option<AbstractAction>,
    pub pf: SharedPathFinder,
}

impl UnitScriptAttack {
    pub fn new(pf: SharedPathFinder) -> Self {
        Self { action: None, pf }
    }

    pub fn closest_enemy_unit<'a>(unit: &Unit, gs: &'a GameState) -> Option<&'a Unit> {
        let mut closest = None;
        let mut closest_distance = 0;
        for other in gs.pgs().units.iter() {
            if other.player >= 0 && other.player != unit.player {
                let distance = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                if closest.is_none() || distance < closest_distance {
                    closest = Some(other);
                    closest_distance = distance;
                }
            }
        }
        closest
    }
}

impl UnitScript for UnitScriptAttack {
    fn get_action(&mut self, _unit: &Unit, gs: &GameState) -> Option<UnitAction> {
        execute_action(self.action.as_mut()?, gs)
    }

    fn instantiate(&self, unit: &Unit, gs: &GameState) -> Option<Box<dyn UnitScript>> {
        let target = Self::closest_enemy_unit(unit, gs)?;
        Some(Box::new(Self {
            action: Some(AbstractAction::Attack {
                unit: unit.slot,
                target: target.slot,
                pf: self.pf.clone(),
            }),
            pf: self.pf.clone(),
        }))
    }

    fn clone_box(&self) -> Box<dyn UnitScript> {
        Box::new(Self {
            action: self.action.clone(),
            pf: self.pf.clone(),
        })
    }

    fn class_name(&self) -> &'static str {
        "UnitScriptAttack"
    }
}

/// `UnitScriptHarvest`.
pub struct UnitScriptHarvest {
    pub action: Option<AbstractAction>,
    pub pf: SharedPathFinder,
    pub resource_type: Option<UnitTypeId>,
    pub base_type: Option<UnitTypeId>,
}

impl UnitScriptHarvest {
    pub fn new(pf: SharedPathFinder, utt: &UnitTypeTable) -> Self {
        Self {
            action: None,
            pf,
            resource_type: utt.index_of_name("Resource"),
            base_type: utt.index_of_name("Base"),
        }
    }

    pub fn closest_unit_of_type<'a>(
        unit: &Unit,
        gs: &'a GameState,
        type_id: Option<UnitTypeId>,
        player: Option<i32>,
    ) -> Option<&'a Unit> {
        let type_id = type_id?;
        let mut closest = None;
        let mut closest_distance = 0;
        for other in gs.pgs().units.iter() {
            if other.type_id != type_id {
                continue;
            }
            if player.is_some_and(|player| other.player != player) {
                continue;
            }
            let distance = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            if closest.is_none() || distance < closest_distance {
                closest = Some(other);
                closest_distance = distance;
            }
        }
        closest
    }
}

impl UnitScript for UnitScriptHarvest {
    fn get_action(&mut self, _unit: &Unit, gs: &GameState) -> Option<UnitAction> {
        execute_action(self.action.as_mut()?, gs)
    }

    fn instantiate(&self, unit: &Unit, gs: &GameState) -> Option<Box<dyn UnitScript>> {
        let target = Self::closest_unit_of_type(unit, gs, self.resource_type, None)?;
        let base = Self::closest_unit_of_type(unit, gs, self.base_type, Some(unit.player))?;
        Some(Box::new(Self {
            action: Some(AbstractAction::Harvest {
                unit: unit.slot,
                target: Some(target.slot),
                base: Some(base.slot),
                pf: self.pf.clone(),
            }),
            pf: self.pf.clone(),
            resource_type: self.resource_type,
            base_type: self.base_type,
        }))
    }

    fn clone_box(&self) -> Box<dyn UnitScript> {
        Box::new(Self {
            action: self.action.clone(),
            pf: self.pf.clone(),
            resource_type: self.resource_type,
            base_type: self.base_type,
        })
    }

    fn class_name(&self) -> &'static str {
        "UnitScriptHarvest"
    }
}

/// `UnitScriptBuild`.
pub struct UnitScriptBuild {
    pub action: Option<AbstractAction>,
    pub pf: SharedPathFinder,
    pub unit_type: Option<UnitTypeId>,
}

impl UnitScriptBuild {
    pub fn new(pf: SharedPathFinder, unit_type: Option<UnitTypeId>) -> Self {
        Self {
            action: None,
            pf,
            unit_type,
        }
    }

    /// Java scans x-major and only requires that no unit currently occupies the
    /// cell. Terrain is deliberately not checked.
    pub fn find_building_position(unit: &Unit, pgs: &PhysicalGameState) -> i32 {
        let mut best_pos = -1;
        let mut best_score = 0;
        for x in 0..pgs.width() {
            for y in 0..pgs.height() {
                let pos = x + y * pgs.width();
                if pgs.get_unit_at(x, y).is_none() {
                    let score = -((unit.x - x).abs() + (unit.y - y).abs());
                    if best_pos == -1 || score > best_score {
                        best_pos = pos;
                        best_score = score;
                    }
                }
            }
        }
        best_pos
    }
}

impl UnitScript for UnitScriptBuild {
    fn get_action(&mut self, _unit: &Unit, gs: &GameState) -> Option<UnitAction> {
        execute_action(self.action.as_mut()?, gs)
    }

    fn instantiate(&self, unit: &Unit, gs: &GameState) -> Option<Box<dyn UnitScript>> {
        let unit_type = self.unit_type?;
        let pos = Self::find_building_position(unit, gs.pgs());
        if pos == -1 {
            return None;
        }
        let x = pos % gs.pgs().width();
        let y = pos / gs.pgs().width();
        Some(Box::new(Self {
            action: Some(AbstractAction::Build {
                unit: unit.slot,
                type_id: unit_type,
                x,
                y,
                pf: self.pf.clone(),
            }),
            pf: self.pf.clone(),
            unit_type: self.unit_type,
        }))
    }

    fn clone_box(&self) -> Box<dyn UnitScript> {
        Box::new(Self {
            action: self.action.clone(),
            pf: self.pf.clone(),
            unit_type: self.unit_type,
        })
    }

    fn class_name(&self) -> &'static str {
        "UnitScriptBuild"
    }
}

/// `UnitScriptIdle`.
pub struct UnitScriptIdle {
    pub action: Option<AbstractAction>,
}

impl UnitScriptIdle {
    pub fn new() -> Self {
        Self { action: None }
    }
}

impl Default for UnitScriptIdle {
    fn default() -> Self {
        Self::new()
    }
}

impl UnitScript for UnitScriptIdle {
    fn get_action(&mut self, _unit: &Unit, gs: &GameState) -> Option<UnitAction> {
        execute_action(self.action.as_mut()?, gs)
    }

    fn instantiate(&self, unit: &Unit, _gs: &GameState) -> Option<Box<dyn UnitScript>> {
        Some(Box::new(Self {
            action: Some(AbstractAction::Idle { unit: unit.slot }),
        }))
    }

    fn clone_box(&self) -> Box<dyn UnitScript> {
        Box::new(Self {
            action: self.action.clone(),
        })
    }

    fn class_name(&self) -> &'static str {
        "UnitScriptIdle"
    }
}

/// `UnitScriptTrain`.
pub struct UnitScriptTrain {
    pub action: Option<AbstractAction>,
    pub unit_type: Option<UnitTypeId>,
}

impl UnitScriptTrain {
    pub fn new(unit_type: Option<UnitTypeId>) -> Self {
        Self {
            action: None,
            unit_type,
        }
    }
}

impl UnitScript for UnitScriptTrain {
    fn get_action(&mut self, _unit: &Unit, gs: &GameState) -> Option<UnitAction> {
        execute_action(self.action.as_mut()?, gs)
    }

    fn instantiate(&self, unit: &Unit, _gs: &GameState) -> Option<Box<dyn UnitScript>> {
        let unit_type = self.unit_type?;
        Some(Box::new(Self {
            action: Some(AbstractAction::Train {
                unit: unit.slot,
                type_id: unit_type,
                completed: false,
            }),
            unit_type: self.unit_type,
        }))
    }

    fn clone_box(&self) -> Box<dyn UnitScript> {
        Box::new(Self {
            action: self.action.clone(),
            unit_type: self.unit_type,
        })
    }

    fn class_name(&self) -> &'static str {
        "UnitScriptTrain"
    }
}

fn clone_script_map(
    scripts: &HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>>,
) -> HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>> {
    scripts
        .iter()
        .map(|(type_id, list)| {
            (
                *type_id,
                list.iter().map(|script| script.clone_box()).collect(),
            )
        })
        .collect()
}

/// `UnitScriptsAI`, used as the playout policy inside PGSAI.
pub struct UnitScriptsAI {
    pub scripts_input: Vec<Option<Box<dyn UnitScript>>>,
    pub units_input: Vec<Unit>,
    /// Java's `HashMap<Long, UnitScript>`, in insertion order. The value is
    /// optional because Java permits a null script in this map.
    pub scripts: Vec<(u64, Option<Box<dyn UnitScript>>)>,
    pub all_scripts: HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>>,
    pub default_script: Box<dyn UnitScript>,
}

impl UnitScriptsAI {
    pub fn new(
        scripts_input: Vec<Option<Box<dyn UnitScript>>>,
        units_input: Vec<Unit>,
        all_scripts: HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>>,
        default_script: Box<dyn UnitScript>,
    ) -> Self {
        let scripts = scripts_input
            .iter()
            .enumerate()
            .map(|(index, script)| {
                (
                    units_input
                        .get(index)
                        .map(|unit| unit.id)
                        .unwrap_or(u64::MAX),
                    script.as_ref().map(|script| script.clone_box()),
                )
            })
            .collect();
        Self {
            scripts_input,
            units_input,
            scripts,
            all_scripts,
            default_script,
        }
    }

    fn put_script(&mut self, id: u64, script: Option<Box<dyn UnitScript>>) {
        if let Some((_, existing)) = self.scripts.iter_mut().find(|(key, _)| *key == id) {
            *existing = script;
        } else {
            self.scripts.push((id, script));
        }
    }

    fn script_for(&self, id: u64) -> Option<&dyn UnitScript> {
        self.scripts
            .iter()
            .find(|(key, _)| *key == id)
            .and_then(|(_, script)| script.as_deref())
    }

    /// Java's `resetScripts`. It re-instantiates every map entry; a null entry
    /// would throw in Java, so it is left alone here.
    pub fn reset_scripts(&mut self, gs: &GameState) {
        for (id, script) in &mut self.scripts {
            let Some(existing) = script.as_ref() else {
                continue;
            };
            let Some(unit) = gs.get_unit(*id) else {
                continue;
            };
            *script = existing.instantiate(unit, gs);
        }
    }
}

impl AI for UnitScriptsAI {
    fn reset(&mut self) {}

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let mut player_action = PlayerAction::new();
        let mut resource_usage = gs.get_resource_usage();
        for unit in gs.get_units() {
            if unit.player != player || gs.get_action_assignment(unit).is_some() {
                continue;
            }

            let mut script = self
                .script_for(unit.id)
                .and_then(|script| script.instantiate(unit, gs));
            if script.is_none() {
                // New unit, or the stored script could not be re-instantiated.
                script = self
                    .all_scripts
                    .get(&unit.type_id)
                    .and_then(|scripts| scripts.first())
                    .and_then(|template| template.instantiate(unit, gs));
                if script.is_none() {
                    script = self.default_script.instantiate(unit, gs);
                }
                self.put_script(unit.id, script.as_ref().map(|script| script.clone_box()));
            }

            let Some(script) = script.as_mut() else {
                continue;
            };
            let Some(action) = script.get_action(unit, gs) else {
                continue;
            };
            let action_usage = action.resource_usage(unit, gs.pgs(), gs.utt());
            if resource_usage.consistent_with(&action_usage, gs.pgs()) {
                resource_usage.merge(&action_usage);
                player_action.add_unit_action(unit.clone(), action);
            }
        }
        player_action.fill_with_nones(gs, player, 10);
        Ok(player_action)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self::new(
            self.scripts_input.clone(),
            self.units_input.clone(),
            clone_script_map(&self.all_scripts),
            self.default_script.clone_box(),
        ))
    }

    fn name(&self) -> &'static str {
        "UnitScriptsAI"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new(
                "Scripts",
                ParameterType::Custom("List"),
                ParameterValue::None,
            ),
            ParameterSpecification::new(
                "Units",
                ParameterType::Custom("List"),
                ParameterValue::None,
            ),
            ParameterSpecification::new(
                "AllScripts",
                ParameterType::Custom("HashMap"),
                ParameterValue::None,
            ),
            ParameterSpecification::new(
                "DefaultScript",
                ParameterType::Custom("UnitScript"),
                ParameterValue::None,
            ),
        ]
    }
}

/// `PGSAI`.
pub struct PGSAI {
    pub time_budget_ms: i32,
    pub iterations: i32,
    pub lookahead: i32,
    /// Java's `I`: number of improvement iterations for a given player.
    pub i: i32,
    /// Java's `R`: number of rounds against the opponent's response.
    pub r: i32,
    pub evaluation: Arc<dyn EvaluationFunction>,
    pub scripts: HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>>,
    pub utt: UnitTypeTable,
    pub pf: SharedPathFinder,
    pub default_script: Box<dyn UnitScript>,
    start_time: Option<Instant>,
    pub nplayouts: i32,
}

impl PGSAI {
    pub fn new(utt: UnitTypeTable) -> Self {
        Self::with_params(
            100,
            -1,
            100,
            1,
            1,
            Arc::new(JavaEvaluation3::new()),
            utt,
            shared_path_finder(AStarPathFinder::default()),
        )
    }

    /// Deterministic equivalence configuration: no wall-clock budget, fixed
    /// playouts and the harness lookahead/I/R values.
    pub fn with_limits(
        utt: &UnitTypeTable,
        iterations: i32,
        lookahead: i32,
        i: i32,
        r: i32,
    ) -> Self {
        Self::with_params(
            0,
            iterations,
            lookahead,
            i,
            r,
            Arc::new(JavaEvaluation3::new()),
            utt.clone(),
            shared_path_finder(AStarPathFinder::default()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_params(
        time: i32,
        max_playouts: i32,
        lookahead: i32,
        i: i32,
        r: i32,
        evaluation: Arc<dyn EvaluationFunction>,
        utt: UnitTypeTable,
        pf: SharedPathFinder,
    ) -> Self {
        let mut scripts: HashMap<UnitTypeId, Vec<Box<dyn UnitScript>>> = HashMap::new();
        let worker = utt.index_of_name("Worker");
        let base = utt.index_of_name("Base");
        let barracks = utt.index_of_name("Barracks");
        let light = utt.index_of_name("Light");
        let heavy = utt.index_of_name("Heavy");
        let ranged = utt.index_of_name("Ranged");

        if let Some(worker) = worker {
            let mut list: Vec<Box<dyn UnitScript>> = Vec::new();
            list.push(Box::new(UnitScriptHarvest::new(pf.clone(), &utt)));
            if let Some(barracks) = barracks {
                list.push(Box::new(UnitScriptBuild::new(pf.clone(), Some(barracks))));
            }
            if let Some(base) = base {
                list.push(Box::new(UnitScriptBuild::new(pf.clone(), Some(base))));
            }
            list.push(Box::new(UnitScriptAttack::new(pf.clone())));
            list.push(Box::new(UnitScriptIdle::new()));
            scripts.insert(worker, list);
        }
        if let Some(base) = base {
            scripts.insert(
                base,
                vec![
                    Box::new(UnitScriptTrain::new(worker)),
                    Box::new(UnitScriptIdle::new()),
                ],
            );
        }
        if let Some(barracks) = barracks {
            scripts.insert(
                barracks,
                vec![
                    Box::new(UnitScriptTrain::new(light)),
                    Box::new(UnitScriptTrain::new(heavy)),
                    Box::new(UnitScriptTrain::new(ranged)),
                    Box::new(UnitScriptIdle::new()),
                ],
            );
        }
        for combat in [light, heavy, ranged].into_iter().flatten() {
            scripts.insert(
                combat,
                vec![
                    Box::new(UnitScriptAttack::new(pf.clone())),
                    Box::new(UnitScriptIdle::new()),
                ],
            );
        }

        Self {
            time_budget_ms: time,
            iterations: max_playouts,
            lookahead,
            i,
            r,
            evaluation,
            scripts,
            utt,
            pf,
            default_script: Box::new(UnitScriptIdle::new()),
            start_time: None,
            nplayouts: 0,
        }
    }

    pub fn default_script_for(&self, unit: &Unit, gs: &GameState) -> Option<Box<dyn UnitScript>> {
        self.scripts
            .get(&unit.type_id)
            .and_then(|scripts| scripts.first())
            .and_then(|template| template.instantiate(unit, gs))
    }

    fn budget_exhausted(&self) -> bool {
        if self.iterations > 0 && self.nplayouts >= self.iterations {
            return true;
        }
        if self.time_budget_ms > 0 {
            if let Some(start_time) = self.start_time {
                return start_time.elapsed().as_millis() >= self.time_budget_ms as u128;
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn improve(
        &mut self,
        player: i32,
        scripts_to_improve: &mut [Option<Box<dyn UnitScript>>],
        units: &[Unit],
        other_scripts: &[Option<Box<dyn UnitScript>>],
        other_units: &[Unit],
        gs: &GameState,
    ) -> Result<()> {
        for _ in 0..self.i {
            for unit_index in 0..scripts_to_improve.len() {
                if self.budget_exhausted() {
                    return Ok(());
                }

                let unit = &units[unit_index];
                let mut best_evaluation = 0.0f64;
                let mut best_script: Option<Box<dyn UnitScript>> = None;
                let candidates: Vec<Box<dyn UnitScript>> = self
                    .scripts
                    .get(&unit.type_id)
                    .map(|scripts| scripts.iter().map(|script| script.clone_box()).collect())
                    .unwrap_or_default();
                for candidate in candidates {
                    if let Some(instance) = candidate.instantiate(unit, gs) {
                        scripts_to_improve[unit_index] = Some(instance);
                        let evaluation = self.playout(
                            player,
                            scripts_to_improve,
                            units,
                            other_scripts,
                            other_units,
                            gs,
                        )?;
                        if best_script.is_none() || evaluation > best_evaluation {
                            best_script = Some(candidate);
                            best_evaluation = evaluation;
                        }
                    }
                }
                scripts_to_improve[unit_index] = best_script;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn playout(
        &mut self,
        player: i32,
        scripts1: &[Option<Box<dyn UnitScript>>],
        units1: &[Unit],
        scripts2: &[Option<Box<dyn UnitScript>>],
        units2: &[Unit],
        gs: &GameState,
    ) -> Result<f64> {
        self.nplayouts += 1;
        let scripts_map = clone_script_map(&self.scripts);
        let mut ai1 = UnitScriptsAI::new(
            scripts1.to_vec(),
            units1.to_vec(),
            scripts_map.clone(),
            self.default_script.clone_box(),
        );
        let mut ai2 = UnitScriptsAI::new(
            scripts2.to_vec(),
            units2.to_vec(),
            scripts_map,
            self.default_script.clone_box(),
        );
        let mut state = gs.clone();
        ai1.reset();
        ai2.reset();
        let time_limit = state.get_time() + self.lookahead;
        let mut gameover = false;
        while !gameover && state.get_time() < time_limit {
            if state.is_complete() {
                gameover = state.cycle()?;
            } else {
                let mut action1 = ai1.get_action(player, &state)?;
                state.issue(&mut action1);
                let mut action2 = ai2.get_action(1 - player, &state)?;
                state.issue(&mut action2);
            }
        }
        Ok(self.evaluation.evaluate(player, 1 - player, &state) as f64)
    }
}

impl AI for PGSAI {
    fn reset(&mut self) {}

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if gs.winner() != -1 {
            return Ok(PlayerAction::new());
        }
        if !gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }

        let player_units: Vec<Unit> = gs
            .get_units()
            .iter()
            .filter(|unit| unit.player == player)
            .cloned()
            .collect();
        let enemy_units: Vec<Unit> = gs
            .get_units()
            .iter()
            .filter(|unit| unit.player >= 0 && unit.player != player)
            .cloned()
            .collect();
        let mut player_scripts: Vec<Option<Box<dyn UnitScript>>> = player_units
            .iter()
            .map(|unit| self.default_script_for(unit, gs))
            .collect();
        let mut enemy_scripts: Vec<Option<Box<dyn UnitScript>>> = enemy_units
            .iter()
            .map(|unit| self.default_script_for(unit, gs))
            .collect();

        self.start_time = Some(Instant::now());
        self.nplayouts = 0;
        self.improve(
            player,
            &mut player_scripts,
            &player_units,
            &enemy_scripts,
            &enemy_units,
            gs,
        )?;
        for _ in 0..self.r {
            self.improve(
                1 - player,
                &mut enemy_scripts,
                &enemy_units,
                &player_scripts,
                &player_units,
                gs,
            )?;
            self.improve(
                player,
                &mut player_scripts,
                &player_units,
                &enemy_scripts,
                &enemy_units,
                gs,
            )?;
        }

        let mut player_action = PlayerAction::new();
        let mut resource_usage = gs.get_resource_usage();
        for (index, unit) in player_units.iter().enumerate() {
            if gs.get_action_assignment(unit).is_some() {
                continue;
            }
            let Some(script) = player_scripts[index].as_ref() else {
                continue;
            };
            let Some(mut instance) = script.instantiate(unit, gs) else {
                continue;
            };
            let Some(action) = instance.get_action(unit, gs) else {
                continue;
            };
            let action_usage = action.resource_usage(unit, gs.pgs(), gs.utt());
            if resource_usage.consistent_with(&action_usage, gs.pgs()) {
                player_action.add_unit_action(unit.clone(), action);
                resource_usage.merge(&action_usage);
            }
        }
        player_action.fill_with_nones(gs, player, 10);
        Ok(player_action)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self::with_params(
            self.time_budget_ms,
            self.iterations,
            self.lookahead,
            self.i,
            self.r,
            Arc::clone(&self.evaluation),
            self.utt.clone(),
            self.pf.clone(),
        ))
    }

    fn name(&self) -> &'static str {
        "PGSAI"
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
            ParameterSpecification::new("I", ParameterType::Int, ParameterValue::Int(1)),
            ParameterSpecification::new("R", ParameterType::Int, ParameterValue::Int(1)),
            ParameterSpecification::new(
                "EvaluationFunction",
                ParameterType::Custom("EvaluationFunction"),
                ParameterValue::String(self.evaluation.name().to_string()),
            ),
            ParameterSpecification::new(
                "PathFinding",
                ParameterType::Custom("PathFinding"),
                ParameterValue::String("AStarPathFinding".to_string()),
            ),
        ]
    }
}

impl AIWithComputationBudget for PGSAI {
    fn time_budget(&self) -> i32 {
        self.time_budget_ms
    }

    fn set_time_budget(&mut self, milliseconds: i32) {
        self.time_budget_ms = milliseconds;
    }

    fn iterations_budget(&self) -> i32 {
        self.iterations
    }

    fn set_iterations_budget(&mut self, iterations: i32) {
        self.iterations = iterations;
    }

    fn clone_budgeted(&self) -> Box<dyn AIWithComputationBudget> {
        Box::new(Self::with_params(
            self.time_budget_ms,
            self.iterations,
            self.lookahead,
            self.i,
            self.r,
            Arc::clone(&self.evaluation),
            self.utt.clone(),
            self.pf.clone(),
        ))
    }
}

impl fmt::Display for PGSAI {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PGSAI({}, {}, {}, {}, {}, {}, AStarPathFinding)",
            self.time_budget_ms,
            self.iterations,
            self.lookahead,
            self.i,
            self.r,
            self.evaluation.name()
        )
    }
}
