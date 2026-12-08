use std::path::Path;

use microrts::ai::machinelearning::{
    FeatureGenerator, FeatureGeneratorSimple, NaiveBayes, TrainingInstance,
};
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

fn state() -> GameState {
    let utt = UnitTypeTable::new(1, 1);
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    GameState::new(pgs, utt)
}

#[test]
fn simple_feature_generator_produces_features() {
    let gs = state();
    let unit = gs
        .get_units()
        .iter()
        .find(|u| u.player == 0)
        .unwrap()
        .clone();
    let instance = TrainingInstance::new(gs, unit.slot, None);
    let generator = FeatureGeneratorSimple;
    let features = generator.generate_features(&instance);
    assert_eq!(features.len(), 8);
}

#[test]
fn naive_bayes_training_and_prediction() {
    let mut model = NaiveBayes::new(vec![10, 4, 4, 2, 5, 5, 5, 5], 6);
    let x = vec![
        vec![0, 1, 2, 0, 0, 0, 0, 0],
        vec![1, 1, 2, 0, 0, 0, 0, 0],
        vec![0, 2, 3, 1, 4, 4, 4, 4],
        vec![2, 2, 3, 1, 4, 4, 4, 4],
    ];
    let y = vec![1, 1, 4, 4];
    model.train(&x, &y);
    let prediction = model.predict(&x[0]);
    assert_eq!(prediction.len(), 6);
    let total: f64 = prediction.iter().sum();
    assert!((total - 1.0).abs() < 1e-9);
    assert_eq!(model.predict_max(&x[0]), 1);
    let gain = model.feature_gain_ratio(&x, &y, 0);
    assert!(gain.is_finite());
}
