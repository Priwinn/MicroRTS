//! Machine-learning primitives (`ai.machinelearning.bayes`).
//!
//! This ports the parts needed to train and query a discrete naive-Bayes model
//! over unit-action features. The Java classes are mostly self-contained and do
//! not depend on Weka.

use crate::action::UnitAction;
use crate::state::GameState;
use crate::units::Unit;

/// `TrainingInstance`: a unit, its state and the observed action.
#[derive(Clone)]
pub struct TrainingInstance {
    pub gs: GameState,
    pub unit_slot: u64,
    pub action: Option<UnitAction>,
}

impl TrainingInstance {
    pub fn new(gs: GameState, unit_slot: u64, action: Option<UnitAction>) -> Self {
        Self {
            gs,
            unit_slot,
            action,
        }
    }

    pub fn unit(&self) -> Option<&Unit> {
        self.gs.pgs().get_unit_by_slot(self.unit_slot)
    }

    pub fn possible_actions(&self) -> Vec<UnitAction> {
        self.unit()
            .map(|unit| unit.get_unit_actions(self.gs.pgs(), self.gs.utt(), 10))
            .unwrap_or_default()
    }
}

pub trait FeatureGenerator {
    fn generate_features(&self, instance: &TrainingInstance) -> Vec<i32>;
    fn name(&self) -> &'static str;
}

#[derive(Default)]
pub struct FeatureGeneratorEmpty;

impl FeatureGenerator for FeatureGeneratorEmpty {
    fn generate_features(&self, _instance: &TrainingInstance) -> Vec<i32> {
        Vec::new()
    }
    fn name(&self) -> &'static str {
        "FeatureGeneratorEmpty"
    }
}

/// Port of the Java `FeatureGeneratorSimple` shape: carried resources, friendly
/// and enemy direction buckets, barracks presence, and four neighbor cells.
#[derive(Default)]
pub struct FeatureGeneratorSimple;

impl FeatureGenerator for FeatureGeneratorSimple {
    fn generate_features(&self, instance: &TrainingInstance) -> Vec<i32> {
        let Some(unit) = instance.unit() else {
            return Vec::new();
        };
        let gs = &instance.gs;
        let player = unit.player;
        let mut friendly = (0.0, 0.0);
        let mut friendly_count = 0.0;
        let mut enemy = (0.0, 0.0);
        let mut enemy_count = 0.0;
        let mut has_barracks = 0;
        for other in &gs.pgs().units {
            if other.player == -1 {
                continue;
            }
            if other.player == player {
                friendly.0 += other.x as f64;
                friendly.1 += other.y as f64;
                friendly_count += 1.0;
                if gs
                    .utt()
                    .get_unit_type(other.type_id)
                    .is_some_and(|t| t.name == "Barracks")
                {
                    has_barracks = 1;
                }
            } else {
                enemy.0 += other.x as f64;
                enemy.1 += other.y as f64;
                enemy_count += 1.0;
            }
        }
        if friendly_count > 0.0 {
            friendly.0 /= friendly_count;
            friendly.1 /= friendly_count;
        }
        if enemy_count > 0.0 {
            enemy.0 /= enemy_count;
            enemy.1 /= enemy_count;
        }
        let direction = |dx: f64, dy: f64| {
            let angle = dx.atan2(dy) + std::f64::consts::PI / 8.0;
            let angle = if angle < 0.0 {
                angle + std::f64::consts::TAU
            } else {
                angle
            };
            (angle / (std::f64::consts::PI / 4.0)) as i32
        };
        let mut features = vec![
            unit.resources,
            direction(friendly.0 - unit.x as f64, friendly.1 - unit.y as f64),
            direction(enemy.0 - unit.x as f64, enemy.1 - unit.y as f64),
            has_barracks,
        ];
        let width = gs.pgs().width();
        let height = gs.pgs().height();
        for (dx, dy) in [(-2, 0), (0, -2), (2, 0), (0, 2)] {
            let x = unit.x + dx;
            let y = unit.y + dy;
            if x < 0 || y < 0 || x >= width || y >= height {
                features.push(2);
            } else if let Some(other) = gs.pgs().get_unit_at(x, y) {
                if other.player == player {
                    features.push(3 + other.type_id as i32);
                } else {
                    features.push(3 + gs.utt().unit_types.len() as i32 + other.type_id as i32);
                }
            } else if gs.pgs().get_terrain(x, y) == crate::pgs::TERRAIN_NONE {
                features.push(if gs.free(x, y) { 0 } else { 1 });
            } else {
                features.push(2);
            }
        }
        features
    }
    fn name(&self) -> &'static str {
        "FeatureGeneratorSimple"
    }
}

/// `DiscreteCPD`: P(Y | X) counts.
#[derive(Clone, Debug)]
pub struct DiscreteCPD {
    pub x_values: usize,
    pub y_values: usize,
    pub counts: Vec<Vec<u32>>,
}

impl DiscreteCPD {
    pub fn new(x_values: usize, y_values: usize) -> Self {
        Self {
            x_values,
            y_values,
            counts: vec![vec![0; y_values]; x_values],
        }
    }

    pub fn add_observation(&mut self, x: usize, y: usize) {
        if x < self.x_values && y < self.y_values {
            self.counts[x][y] += 1;
        }
    }

    pub fn distribution(&self, x: usize) -> Vec<f64> {
        let mut result = vec![0.0; self.y_values];
        if x >= self.x_values {
            result.fill(1.0 / self.y_values.max(1) as f64);
            return result;
        }
        let total: u32 = self.counts[x].iter().sum();
        if total == 0 {
            result.fill(1.0 / self.y_values.max(1) as f64);
        } else {
            for (index, count) in self.counts[x].iter().enumerate() {
                result[index] = *count as f64 / total as f64;
            }
        }
        result
    }

    pub fn distribution_laplace(&self, x: usize, beta: f64) -> Vec<f64> {
        let mut result = vec![0.0; self.y_values];
        if x >= self.x_values {
            result.fill(1.0 / self.y_values.max(1) as f64);
            return result;
        }
        let total: u32 = self.counts[x].iter().sum();
        let denominator = total as f64 + beta * self.y_values as f64;
        for (index, count) in self.counts[x].iter().enumerate() {
            result[index] = (*count as f64 + beta) / denominator.max(1.0);
        }
        result
    }
}

/// Discrete naive-Bayes model (`CalibratedNaiveBayes` core).
pub struct NaiveBayes {
    pub x_sizes: Vec<usize>,
    pub y_size: usize,
    pub prior: Vec<f64>,
    pub distributions: Vec<DiscreteCPD>,
    pub selected_features: Vec<bool>,
    pub laplace_beta: f64,
    pub name: String,
}

impl NaiveBayes {
    pub fn new(x_sizes: Vec<usize>, y_size: usize) -> Self {
        let distributions = x_sizes
            .iter()
            .map(|size| DiscreteCPD::new(y_size, *size))
            .collect();
        Self {
            selected_features: vec![true; x_sizes.len()],
            x_sizes,
            y_size,
            prior: vec![0.0; y_size],
            distributions,
            laplace_beta: 1.0,
            name: "CalibratedNaiveBayes".to_string(),
        }
    }

    pub fn train(&mut self, x: &[Vec<i32>], y: &[usize]) {
        self.prior.fill(0.0);
        for distribution in &mut self.distributions {
            distribution.counts = vec![vec![0; distribution.y_values]; distribution.x_values];
        }
        for (features, label) in x.iter().zip(y) {
            if *label >= self.y_size {
                continue;
            }
            self.prior[*label] += 1.0;
            for (index, value) in features.iter().enumerate().take(self.x_sizes.len()) {
                let value = (*value).max(0) as usize;
                self.distributions[index].add_observation(*label, value);
            }
        }
        let total: f64 = self.prior.iter().sum();
        if total > 0.0 {
            for value in &mut self.prior {
                *value /= total;
            }
        }
    }

    pub fn predict(&self, features: &[i32]) -> Vec<f64> {
        let mut result = self.prior.clone();
        if result.iter().all(|value| *value == 0.0) {
            result.fill(1.0 / self.y_size.max(1) as f64);
        }
        let mut used = 0.0;
        for (index, value) in features.iter().enumerate().take(self.x_sizes.len()) {
            if !self.selected_features.get(index).copied().unwrap_or(true) {
                continue;
            }
            used += 1.0;
            let value = (*value).max(0) as usize;
            for (label, slot) in result.iter_mut().enumerate() {
                let distribution =
                    self.distributions[index].distribution_laplace(label, self.laplace_beta);
                if let Some(probability) =
                    distribution.get(value.min(self.x_sizes[index].saturating_sub(1)))
                {
                    *slot *= probability;
                }
            }
        }
        let total: f64 = result.iter().sum();
        if total > 0.0 {
            for value in &mut result {
                *value /= total;
            }
        } else {
            result.fill(1.0 / self.y_size.max(1) as f64);
        }
        let _ = used;
        result
    }

    pub fn predict_max(&self, features: &[i32]) -> usize {
        self.predict(features)
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(index, _)| index)
            .unwrap_or(0)
    }

    pub fn feature_gain_ratio(&self, x: &[Vec<i32>], y: &[usize], feature: usize) -> f64 {
        let mut x_values = 0usize;
        let mut y_values = 0usize;
        for (features, label) in x.iter().zip(y) {
            x_values = x_values.max(features.get(feature).copied().unwrap_or(0) as usize + 1);
            y_values = y_values.max(*label + 1);
        }
        let mut x_distribution = vec![0usize; x_values];
        let mut y_by_x = vec![vec![0usize; y_values]; x_values];
        for (features, label) in x.iter().zip(y) {
            let value = features.get(feature).copied().unwrap_or(0) as usize;
            x_distribution[value] += 1;
            y_by_x[value][*label] += 1;
        }
        let entropy = |histogram: &[usize]| {
            let total: usize = histogram.iter().sum();
            if total == 0 {
                return 0.0;
            }
            histogram
                .iter()
                .filter(|count| **count > 0)
                .map(|count| {
                    let p = *count as f64 / total as f64;
                    -p * p.log2()
                })
                .sum::<f64>()
        };
        let h = entropy(&{
            let mut histogram = vec![0usize; y_values];
            for label in y {
                histogram[*label] += 1;
            }
            histogram
        });
        let mut information_gain = h;
        let mut intrinsic = 0.0;
        for (index, count) in x_distribution.iter().enumerate() {
            if *count == 0 {
                continue;
            }
            let ratio = *count as f64 / x.len() as f64;
            information_gain -= ratio * entropy(&y_by_x[index]);
            intrinsic -= ratio * ratio.log2();
        }
        if intrinsic > 0.0 {
            information_gain / intrinsic
        } else {
            0.0
        }
    }
}
