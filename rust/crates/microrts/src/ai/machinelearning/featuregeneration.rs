//! Feature generators (`ai.machinelearning.bayes.featuregeneration`).

use crate::action::{UnitAction, TYPE_ATTACK_LOCATION};
use crate::error::{Error, Result};
use crate::pgs::TERRAIN_NONE;
use crate::state::GameState;
use crate::units::Unit;

/// `TrainingInstance`: a unit, its state and the observed action.
///
/// Java stores the `Unit` object and converts attack-location actions to
/// coordinates relative to the unit. Rust keeps the unit's stable slot and does
/// the same conversion.
#[derive(Clone)]
pub struct TrainingInstance {
    pub gs: GameState,
    pub unit_slot: u64,
    pub action: Option<UnitAction>,
}

impl TrainingInstance {
    pub fn new(gs: GameState, unit_slot: u64, action: Option<UnitAction>) -> Self {
        let action = action.map(|action| {
            gs.pgs()
                .get_unit_by_slot(unit_slot)
                .map_or(action.clone(), |unit| relative_action(unit, &action))
        });
        Self {
            gs,
            unit_slot,
            action,
        }
    }

    pub fn unit(&self) -> Option<&Unit> {
        self.gs.pgs().get_unit_by_slot(self.unit_slot)
    }

    /// Legal actions, exactly like `Unit.getUnitActions(GameState)`.
    pub fn possible_actions(&self) -> Vec<UnitAction> {
        self.unit()
            .map(|unit| unit.get_unit_actions(self.gs.pgs(), self.gs.utt(), 10))
            .unwrap_or_default()
    }

    /// Equivalent to `TrainingInstance.getPossibleActions`: each legal action
    /// is translated to the relative-action list before looking up its index.
    ///
    /// Java silently adds `-1` when the action is not in `all_possible_actions`
    /// and crashes later; Rust reports the problem immediately.
    pub fn possible_action_indexes(
        &self,
        all_possible_actions: &[UnitAction],
    ) -> Result<Vec<usize>> {
        let Some(unit) = self.unit() else {
            return Err(Error::invalid(format!(
                "TrainingInstance: unit slot {} not found",
                self.unit_slot
            )));
        };
        let mut indexes = Vec::new();
        for action in unit.get_unit_actions(self.gs.pgs(), self.gs.utt(), 10) {
            let relative = relative_action(unit, &action);
            let index = all_possible_actions
                .iter()
                .position(|candidate| candidate == &relative)
                .ok_or_else(|| Error::invalid(format!("unknown action: {relative}")))?;
            indexes.push(index);
        }
        Ok(indexes)
    }
}

/// Translate an attack-location action to coordinates relative to `unit`.
///
/// Java does this both in `TrainingInstance` and whenever actions are mapped to
/// the fixed action list. Other action types are returned unchanged.
pub(crate) fn relative_action(unit: &Unit, action: &UnitAction) -> UnitAction {
    if action.get_type() == TYPE_ATTACK_LOCATION {
        UnitAction::attack_location(action.x - unit.x, action.y - unit.y)
    } else {
        action.clone()
    }
}

pub trait FeatureGenerator {
    fn generate_features(&self, instance: &TrainingInstance) -> Vec<i32>;
    fn name(&self) -> &'static str;

    /// Equivalent to `FeatureGenerator.generateFeaturesAsArray`.
    fn generate_features_as_array(&self, instance: &TrainingInstance) -> Vec<i32> {
        self.generate_features(instance)
    }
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

/// Java `FeatureGeneratorSimple`: carried resources, friendly and enemy
/// direction buckets, barracks presence, and four cells at distance two.
#[derive(Default)]
pub struct FeatureGeneratorSimple;

impl FeatureGenerator for FeatureGeneratorSimple {
    fn generate_features(&self, instance: &TrainingInstance) -> Vec<i32> {
        let Some(unit) = instance.unit() else {
            return Vec::new();
        };
        let (friendly_direction, enemy_direction, has_barracks) =
            position_summary(&instance.gs, unit);
        let mut features = vec![
            unit.resources,
            friendly_direction,
            enemy_direction,
            has_barracks,
        ];
        // Java: xo = {-2, 0, 2, 0}, yo = {0, -2, 0, 2}; x2 = x - xo,
        // y2 = y - yo. Do not "simplify" the signs: the earlier Rust port had
        // them reversed, which changes the pretrained-model feature vector.
        for (xo, yo) in [(-2, 0), (0, -2), (2, 0), (0, 2)] {
            features.push(cell_feature(
                &instance.gs,
                unit.player,
                unit.x - xo,
                unit.y - yo,
            ));
        }
        features
    }
    fn name(&self) -> &'static str {
        "FeatureGeneratorSimple"
    }
}

/// Java `FeatureGeneratorComplex`.
///
/// Seven summary features plus the 28-cell neighborhood (radius 3 with the
/// corners trimmed) plus ten pairwise combinations of the center cells and the
/// carried-resource feature. The pairwise combinations use the Java constant
/// `unitTypes * 2 + 3` as their radix.
#[derive(Default)]
pub struct FeatureGeneratorComplex;

impl FeatureGenerator for FeatureGeneratorComplex {
    fn generate_features(&self, instance: &TrainingInstance) -> Vec<i32> {
        let Some(unit) = instance.unit() else {
            return Vec::new();
        };
        let gs = &instance.gs;
        let player = unit.player;
        let unit_types = gs.utt().unit_types.len() as i32;

        let mut features = Vec::with_capacity(45);
        // player resources:
        features.push(gs.get_player(player).map_or(0, |p| p.resources));
        // unit resources, hit points, attack range:
        features.push(unit.resources);
        features.push(unit.hitpoints);
        features.push(gs.utt().unit_types[unit.type_id].attack_range);

        // average coordinates of friendly and enemy units:
        let (friendly_direction, enemy_direction, has_barracks) = position_summary(gs, unit);
        features.push(friendly_direction);
        features.push(enemy_direction);
        features.push(has_barracks);

        // surrounding area (Java xo/yo arrays; x2 = x - xo, y2 = y - yo):
        const XO: [i32; 28] = [
            0, -2, -1, 0, 1, 2, -2, -1, 0, 1, 2, -3, -2, -1, 1, 2, 3, -2, -1, 0, 1, 2, -2, -1, 0,
            1, 2, 0,
        ];
        const YO: [i32; 28] = [
            -3, -2, -2, -2, -2, -2, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2,
            2, 2, 3,
        ];
        let surround_feature_start = features.len();
        for (xo, yo) in XO.iter().zip(YO.iter()) {
            features.push(cell_feature(gs, player, unit.x - xo, unit.y - yo));
        }

        // combined features:
        let radix = unit_types * 2 + 3;
        let unit_resources = features[1];
        let s8 = features[surround_feature_start + 8];
        let s13 = features[surround_feature_start + 13];
        let s14 = features[surround_feature_start + 14];
        let s19 = features[surround_feature_start + 19];
        features.push(s8 * radix + s19);
        features.push(s13 * radix + s14);
        features.push(s8 * radix + s14);
        features.push(s14 * radix + s19);
        features.push(s19 * radix + s13);
        features.push(s13 * radix + s8);
        features.push(unit_resources * radix + s8);
        features.push(unit_resources * radix + s13);
        features.push(unit_resources * radix + s14);
        features.push(unit_resources * radix + s19);

        features
    }
    fn name(&self) -> &'static str {
        "FeatureGeneratorComplex"
    }
}

fn position_summary(gs: &GameState, unit: &Unit) -> (i32, i32, i32) {
    let player = unit.player;
    let mut total_friendly = 0.0;
    let mut x_friendly = 0.0;
    let mut y_friendly = 0.0;
    let mut total_enemy = 0.0;
    let mut x_enemy = 0.0;
    let mut y_enemy = 0.0;
    let mut have_barracks = 0;
    for other in &gs.pgs().units {
        if other.player == -1 {
            // neutral units
        } else if other.player == player {
            x_friendly += other.x as f64;
            y_friendly += other.y as f64;
            total_friendly += 1.0;
            if gs.utt().unit_types[other.type_id].name == "Barracks" {
                have_barracks = 1;
            }
        } else {
            x_enemy += other.x as f64;
            y_enemy += other.y as f64;
            total_enemy += 1.0;
        }
    }
    // Java divides unconditionally. A missing side yields NaN, and `(int)NaN`
    // is 0 in both Java and Rust's saturating float-to-int cast.
    x_friendly /= total_friendly;
    y_friendly /= total_friendly;
    x_enemy /= total_enemy;
    y_enemy /= total_enemy;

    let dx_friendly = x_friendly - unit.x as f64;
    let dy_friendly = y_friendly - unit.y as f64;
    let dx_enemy = x_enemy - unit.x as f64;
    let dy_enemy = y_enemy - unit.y as f64;

    (
        direction_bucket(dx_friendly, dy_friendly),
        direction_bucket(dx_enemy, dy_enemy),
        have_barracks,
    )
}

fn direction_bucket(dx: f64, dy: f64) -> i32 {
    // Java uses Math.atan2(x, y), i.e. x is the first (y-like) argument.
    let resolution = std::f64::consts::PI / 4.0;
    let mut angle = dx.atan2(dy);
    angle += resolution / 2.0;
    if angle < 0.0 {
        angle += std::f64::consts::TAU;
    }
    (angle / resolution) as i32
}

fn cell_feature(gs: &GameState, player: i32, x: i32, y: i32) -> i32 {
    let pgs = gs.pgs();
    if let Some(unit) = pgs.get_unit_at(x, y) {
        if unit.player == player {
            3 + unit.type_id as i32
        } else {
            3 + gs.utt().unit_types.len() as i32 + unit.type_id as i32
        }
    } else if x < 0 || y < 0 || x >= pgs.width() || y >= pgs.height() {
        2
    } else if pgs.get_terrain(x, y) == TERRAIN_NONE {
        if gs.free(x, y) {
            0
        } else {
            1
        }
    } else {
        2
    }
}
