//! Stochastic action distributions (`ai.stochastic`).

use crate::action::{PlayerAction, UnitAction, TYPE_NONE};
use crate::ai::{ParameterSpecification, ParameterType, ParameterValue, AI};
use crate::error::{Error, Result};
use crate::rng::JavaRandom;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeTable};

pub trait UnitActionProbabilityDistribution {
    fn predict_distribution(
        &self,
        unit: &Unit,
        gs: &GameState,
        actions: &[UnitAction],
    ) -> Result<Vec<f64>>;
    fn clone_box(&self) -> Box<dyn UnitActionProbabilityDistribution>;
    fn name(&self) -> &'static str;
}

#[derive(Clone, Debug)]
pub struct UnitActionUniformDistribution;

impl UnitActionProbabilityDistribution for UnitActionUniformDistribution {
    fn predict_distribution(
        &self,
        _unit: &Unit,
        _gs: &GameState,
        actions: &[UnitAction],
    ) -> Result<Vec<f64>> {
        if actions.is_empty() {
            return Err(Error::Invalid("no actions to distribute".to_string()));
        }
        Ok(vec![1.0 / actions.len() as f64; actions.len()])
    }
    fn clone_box(&self) -> Box<dyn UnitActionProbabilityDistribution> {
        Box::new(Self)
    }
    fn name(&self) -> &'static str {
        "UnitActionUniformDistribution"
    }
}

#[derive(Clone, Debug)]
pub struct UnitActionTypeConstantDistribution {
    pub distribution: [f64; 6],
    pub utt: UnitTypeTable,
}

impl UnitActionTypeConstantDistribution {
    pub fn new(utt: UnitTypeTable, distribution: [f64; 6]) -> Self {
        Self { distribution, utt }
    }
}

impl UnitActionProbabilityDistribution for UnitActionTypeConstantDistribution {
    fn predict_distribution(
        &self,
        _unit: &Unit,
        _gs: &GameState,
        actions: &[UnitAction],
    ) -> Result<Vec<f64>> {
        let mut result: Vec<f64> = actions
            .iter()
            .map(|a| {
                let index = a.action_type.clamp(0, 5) as usize;
                self.distribution[index]
            })
            .collect();
        let accum: f64 = result.iter().sum();
        if accum <= 0.0 {
            result.fill(1.0 / actions.len().max(1) as f64);
        } else {
            for value in &mut result {
                *value /= accum;
            }
        }
        Ok(result)
    }
    fn clone_box(&self) -> Box<dyn UnitActionProbabilityDistribution> {
        Box::new(self.clone())
    }
    fn name(&self) -> &'static str {
        "UnitActionTypeConstantDistribution"
    }
}

pub struct UnitActionProbabilityDistributionAI {
    model: Box<dyn UnitActionProbabilityDistribution>,
    model_name: String,
    utt: UnitTypeTable,
    rng: JavaRandom,
}

impl UnitActionProbabilityDistributionAI {
    pub fn new(model: Box<dyn UnitActionProbabilityDistribution>, utt: UnitTypeTable) -> Self {
        Self::with_seed(model, utt, 0)
    }

    pub fn with_seed(
        model: Box<dyn UnitActionProbabilityDistribution>,
        utt: UnitTypeTable,
        seed: i64,
    ) -> Self {
        let model_name = model.name().to_string();
        Self {
            model,
            model_name,
            utt,
            rng: JavaRandom::new(seed),
        }
    }

    pub fn uniform(utt: UnitTypeTable) -> Self {
        Self::new(Box::new(UnitActionUniformDistribution), utt)
    }

    pub fn uniform_with_seed(utt: UnitTypeTable, seed: i64) -> Self {
        Self::with_seed(Box::new(UnitActionUniformDistribution), utt, seed)
    }

    pub fn constant(utt: UnitTypeTable, distribution: [f64; 6]) -> Self {
        Self::new(
            Box::new(UnitActionTypeConstantDistribution::new(
                utt.clone(),
                distribution,
            )),
            utt,
        )
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }
}

fn weighted(rng: &mut JavaRandom, distribution: &[f64]) -> usize {
    let total: f64 = distribution.iter().sum();
    if total <= 0.0 {
        return rng.next_int(distribution.len().max(1) as i32) as usize;
    }
    let target = rng.next_double() * total;
    let mut accum = 0.0;
    for (index, value) in distribution.iter().enumerate() {
        accum += value;
        if accum >= target {
            return index;
        }
    }
    distribution.len() - 1
}

impl AI for UnitActionProbabilityDistributionAI {
    fn reset(&mut self) {}

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.utt = utt.clone();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        if !gs.can_execute_any_action(player) {
            return Ok(PlayerAction::new());
        }
        let pgs = gs.pgs();
        let mut player_action = PlayerAction::new();
        for unit in &pgs.units {
            if let Some(assignment) = gs.get_action_assignment(unit) {
                player_action
                    .r
                    .merge(&assignment.action.resource_usage(unit, pgs, gs.utt()));
            }
        }
        for unit in &pgs.units {
            if unit.player != player || gs.get_action_assignment(unit).is_some() {
                continue;
            }
            let actions = gs.get_unit_actions(unit);
            let none = actions
                .iter()
                .find(|a| a.action_type == TYPE_NONE)
                .cloned()
                .unwrap_or_else(|| UnitAction::none(10));
            let distribution = self.model.predict_distribution(unit, gs, &actions)?;
            let chosen = actions[weighted(&mut self.rng, &distribution)].clone();
            let usage = chosen.resource_usage(unit, pgs, gs.utt());
            if usage.consistent_with(player_action.resource_usage(), pgs) {
                player_action.r.merge(&usage);
                player_action.add_unit_action(unit.clone(), chosen);
            } else {
                player_action.add_unit_action(unit.clone(), none);
            }
        }
        Ok(player_action)
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            model: self.model.clone_box(),
            model_name: self.model_name.clone(),
            utt: self.utt.clone(),
            rng: self.rng.clone(),
        })
    }

    fn name(&self) -> &'static str {
        "UnitActionProbabilityDistributionAI"
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![
            ParameterSpecification::new(
                "Model",
                ParameterType::String,
                ParameterValue::String(self.model_name.clone()),
            ),
            ParameterSpecification::new(
                "ModelName",
                ParameterType::String,
                ParameterValue::String(self.model_name.clone()),
            ),
        ]
    }
}
