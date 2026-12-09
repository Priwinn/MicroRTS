use std::collections::HashSet;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use microrts::ai::evaluation::SimpleSqrtEvaluationFunction;
use microrts::ai::machinelearning::{
    assign_folds, choose_best_index, cross_validation_fixed,
    feature_set_cross_validation_accuracy, feature_set_cross_validation_accuracy_reduced,
    filter_by_possible_action_indexes, filter_by_possible_action_indexes_fixed,
    generate_all_possible_unit_actions, shuffle_indexes, ActionInterdependenceModel,
    ActionInterdependenceModelFixed, BayesianModel, BayesianModelByUnitTypeWithDefaultModel,
    BayesianModelByUnitTypeWithDefaultModelFixed, BayesianModelDistribution,
    CalibratedNaiveBayes, CalibratedNaiveBayesFixed, DiscreteCPD, FeatureGenerator,
    FeatureGeneratorSimple, TrainingInstance, ESTIMATION_LAPLACE,
};
use microrts::ai::mcts::InformedNaiveMCTS;
use microrts::ai::stochastic::UnitActionProbabilityDistribution;
use microrts::ai::{make_ai_with_utt, AI};
use microrts::rng::JavaRandom;
use microrts::units::{Unit, UnitTypeTable};
use microrts::{GameState, PhysicalGameState};

fn utt() -> UnitTypeTable {
    UnitTypeTable::new(1, 1)
}

fn load_state(map: &str) -> GameState {
    let utt = utt();
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(map);
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    GameState::new(pgs, utt)
}

fn state() -> GameState {
    load_state("maps/8x8/basesWorkers8x8.xml")
}

fn unit_with_id(gs: &GameState, id: u64) -> &Unit {
    gs.get_units()
        .iter()
        .find(|unit| unit.id == id)
        .unwrap_or_else(|| panic!("unit {id} not found"))
}

fn worker_instance(gs: &GameState) -> TrainingInstance {
    let worker = gs
        .get_units()
        .iter()
        .find(|unit| unit.player == 0 && gs.utt().unit_types[unit.type_id].name == "Worker")
        .unwrap();
    TrainingInstance::new(gs.clone(), worker.slot, None)
}

fn simple_fg() -> Rc<dyn FeatureGenerator> {
    Rc::new(FeatureGeneratorSimple)
}

fn cnb_fixed(
    x_sizes: Vec<usize>,
    y_size: usize,
    estimation: i32,
    correction: f64,
) -> CalibratedNaiveBayesFixed {
    CalibratedNaiveBayesFixed::new(
        x_sizes,
        y_size,
        estimation,
        correction,
        utt(),
        simple_fg(),
        "CNB-fixed",
    )
}

fn aim_fixed(
    x_sizes: Vec<usize>,
    y_size: usize,
    estimation: i32,
    correction: f64,
) -> ActionInterdependenceModelFixed {
    ActionInterdependenceModelFixed::new(
        Some(x_sizes),
        y_size,
        estimation,
        correction,
        utt(),
        simple_fg(),
        "AIM-fixed",
    )
}

fn probe_dataset(gs: &GameState) -> (TrainingInstance, Vec<Vec<i32>>, Vec<usize>) {
    let instance = worker_instance(gs);
    (
        instance,
        vec![vec![0, 0, 0], vec![0, 1, 2], vec![1, 0, 1], vec![1, 1, 0]],
        vec![14, 26, 14, 32],
    )
}

fn repeat_labels() -> (Vec<Vec<i32>>, Vec<usize>) {
    let labels = [
        14, 26, 32, 1, 3, 4, 0, 14, 26, 32, 1, 3, 4, 0, 14, 26, 32, 1, 3, 4,
    ];
    let x_values = [
        [0, 0, 0],
        [0, 1, 2],
        [1, 0, 1],
        [1, 1, 0],
        [0, 1, 1],
        [1, 0, 0],
        [1, 1, 1],
        [0, 0, 1],
        [0, 1, 0],
        [1, 1, 2],
        [0, 1, 1],
        [1, 0, 0],
        [1, 1, 1],
        [0, 0, 1],
        [0, 1, 0],
        [1, 1, 2],
        [0, 1, 1],
        [1, 0, 0],
        [1, 1, 1],
        [0, 0, 1],
    ];
    (
        x_values.iter().map(|row| row.to_vec()).collect(),
        labels.to_vec(),
    )
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn discrete_cpd_fixed_orientation_api_and_fallible_observation() {
    let mut cpd = DiscreteCPD::new_label_feature(3, 2);
    assert_eq!(cpd.label_count(), 3);
    assert_eq!(cpd.feature_value_count(), 2);
    cpd.try_add_labeled_observation(2, 1).unwrap();
    cpd.try_add_labeled_observation(2, 1).unwrap();
    cpd.try_add_labeled_observation(2, 0).unwrap();
    assert_eq!(cpd.label_distribution(2), vec![1.0 / 3.0, 2.0 / 3.0]);
    cpd.validate_orientation(3, 2).unwrap();
    assert!(cpd.validate_orientation(2, 3).is_err());
    assert!(cpd.try_add_labeled_observation(3, 0).is_err());
    assert!(cpd.try_add_labeled_observation(0, 2).is_err());

    let mut writer = microrts::xml::XmlWriter::new();
    cpd.save(&mut writer);
    let text = writer.into_string();
    let document = microrts::xml::parse(&text).unwrap();
    let loaded = DiscreteCPD::from_xml(microrts::xml::root(&document)).unwrap();
    assert_eq!(loaded, cpd);
    loaded.validate_orientation(3, 2).unwrap();
}

#[test]
fn calibrated_naive_bayes_fixed_xml_is_well_formed_and_round_trips() {
    let gs = state();
    let (instance, x, y) = probe_dataset(&gs);
    let mut faithful = CalibratedNaiveBayes::new(
        vec![2, 2, 3],
        65,
        ESTIMATION_LAPLACE,
        0.3,
        utt(),
        simple_fg(),
        "faithful",
    );
    let mut fixed = cnb_fixed(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.3);
    faithful
        .train(&x, &y, std::slice::from_ref(&instance))
        .unwrap();
    fixed
        .train(&x, &y, std::slice::from_ref(&instance))
        .unwrap();
    let factor = 9.815836215761428e-4;
    faithful.calibration_factor = factor;
    fixed.inner.calibration_factor = factor;

    let faithful_text = faithful.to_xml_string().unwrap();
    let fixed_text = fixed.to_xml_string().unwrap();
    assert!(fixed_text.starts_with("<CalibratedNaiveBayes "));
    assert!(fixed_text.ends_with("</CalibratedNaiveBayes>\n"));
    assert!(microrts::xml::parse(&fixed_text).is_ok());
    assert_eq!(
        fixed_text,
        faithful_text.replace("</SimpleNaiveBayes>", "</CalibratedNaiveBayes>")
    );
    assert!(microrts::xml::parse(&faithful_text).is_err());

    let document = microrts::xml::parse(&fixed_text).unwrap();
    let loaded =
        CalibratedNaiveBayesFixed::from_xml(microrts::xml::root(&document), utt(), "loaded")
            .unwrap();
    assert_eq!(loaded.inner.prior_distribution, fixed.inner.prior_distribution);
    assert_eq!(loaded.inner.distributions, fixed.inner.distributions);
    assert_eq!(loaded.inner.x_sizes, fixed.inner.x_sizes);
    assert_eq!(loaded.inner.calibration_factor, fixed.inner.calibration_factor);
    let before = fixed
        .predict_distribution(&[1, 1, 2], &instance)
        .unwrap();
    let after = loaded.predict_distribution(&[1, 1, 2], &instance).unwrap();
    for (left, right) in before.iter().zip(after.iter()) {
        assert_close(*left, *right, 1e-15);
    }

    let untrained = cnb_fixed(vec![2], 65, ESTIMATION_LAPLACE, 0.0);
    assert!(untrained.to_xml_string().is_err());
}

#[test]
fn fixed_models_reject_swapped_cpd_dimensions() {
    let gs = state();
    let (instance, x, y) = probe_dataset(&gs);
    let mut fixed = cnb_fixed(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.3);
    fixed
        .train(&x, &y, std::slice::from_ref(&instance))
        .unwrap();
    let text = fixed.to_xml_string().unwrap();
    let swapped = text.replacen(
        "<DiscreteCPD Xvalues=\"65\" Yvalues=\"2\">",
        "<DiscreteCPD Xvalues=\"2\" Yvalues=\"65\">",
        1,
    );
    assert_ne!(swapped, text);
    let document = microrts::xml::parse(&swapped).unwrap();
    // Java and the faithful port load the swapped table and silently use the
    // wrong axis.
    assert!(CalibratedNaiveBayes::from_xml(microrts::xml::root(&document), utt(), "faithful")
        .is_ok());
    let error =
        CalibratedNaiveBayesFixed::from_xml(microrts::xml::root(&document), utt(), "fixed")
            .err()
            .expect("swapped CPD dimensions should be rejected");
    assert!(
        error.to_string().contains("swapped")
            || error.to_string().contains("dimensions are"),
        "{error}"
    );

    let instances = vec![instance.clone(); x.len()];
    let mut aim = aim_fixed(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.25);
    aim.train(&x, &y, &instances).unwrap();
    let text = aim.to_xml_string().unwrap();
    let swapped = text.replacen(
        "<DiscreteCPD Xvalues=\"65\" Yvalues=\"2\">",
        "<DiscreteCPD Xvalues=\"2\" Yvalues=\"65\">",
        1,
    );
    assert_ne!(swapped, text);
    let document = microrts::xml::parse(&swapped).unwrap();
    assert!(ActionInterdependenceModel::from_xml(
        microrts::xml::root(&document),
        utt(),
        "faithful"
    )
    .is_ok());
    assert!(
        ActionInterdependenceModelFixed::from_xml(
            microrts::xml::root(&document),
            utt(),
            "fixed"
        )
        .is_err()
    );
}

#[test]
fn fixed_clear_training_also_clears_the_stale_prior() {
    let gs = state();
    let (instance, x, y) = probe_dataset(&gs);
    let instances = vec![instance.clone(); x.len()];

    let mut fixed = cnb_fixed(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.0);
    fixed
        .train(&x, &y, std::slice::from_ref(&instance))
        .unwrap();
    assert!(fixed.inner.prior_distribution.is_some());
    fixed.clear_training().unwrap();
    assert!(fixed.inner.prior_distribution.is_none());
    let prediction = fixed
        .predict_distribution(&[1, 1, 2], &instance)
        .unwrap();
    for value in prediction {
        assert_close(value, 1.0 / 65.0, 1e-15);
    }

    let mut aim = aim_fixed(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.25);
    aim.train(&x, &y, &instances).unwrap();
    assert!(aim.inner.prior_distribution.is_some());
    aim.clear_training().unwrap();
    assert!(aim.inner.prior_distribution.is_none());
    assert!(aim.inner.action_allowed_counts_prior.is_none());
    assert!(aim.inner.selected_allowed_action_prior.is_none());
    assert!(aim.inner.actiontypes_allowed_counts_prior.is_none());
    assert!(aim.inner.selected_allowed_actiontype_prior.is_none());

    // The faithful model intentionally keeps the stale prior.
    let mut faithful = CalibratedNaiveBayes::new(
        vec![2, 2, 3],
        65,
        ESTIMATION_LAPLACE,
        0.0,
        utt(),
        simple_fg(),
        "faithful",
    );
    faithful
        .train(&x, &y, std::slice::from_ref(&instance))
        .unwrap();
    faithful.clear_training().unwrap();
    assert!(faithful.prior_distribution.is_some());
}

#[test]
fn fixed_clear_training_on_a_fresh_wrapper_succeeds() {
    let template = || {
        Box::new(cnb_fixed(vec![2, 2], 65, ESTIMATION_LAPLACE, 0.0)) as Box<dyn BayesianModel>
    };
    let mut fixed =
        BayesianModelByUnitTypeWithDefaultModelFixed::new(utt(), template(), "fresh-fixed");
    fixed.clear_training().unwrap();
    assert!(fixed.inner.default_model.is_some());
    fixed.clear_training().unwrap();

    let faithful_template = || {
        Box::new(CalibratedNaiveBayes::new(
            vec![2, 2],
            65,
            ESTIMATION_LAPLACE,
            0.0,
            utt(),
            simple_fg(),
            "template",
        )) as Box<dyn BayesianModel>
    };
    let mut faithful = BayesianModelByUnitTypeWithDefaultModel::new(
        utt(),
        faithful_template(),
        "fresh-faithful",
    );
    assert!(faithful.clear_training().is_err());
}

#[test]
fn assign_folds_is_balanced_and_seeded() {
    let folds = assign_folds(20, 5, 7).unwrap();
    assert_eq!(folds.len(), 5);
    assert!(folds.iter().all(|fold| fold.len() == 4));
    let mut all: Vec<usize> = folds.iter().flatten().copied().collect();
    all.sort_unstable();
    assert_eq!(all, (0..20).collect::<Vec<_>>());
    assert_eq!(assign_folds(20, 5, 7).unwrap(), folds);
    assert_ne!(assign_folds(20, 5, 8).unwrap(), folds);
    assert!(assign_folds(3, 5, 0).is_err());
    assert!(assign_folds(20, 1, 0).is_err());

    let uneven = assign_folds(7, 5, 3).unwrap();
    let mut sizes: Vec<usize> = uneven.iter().map(Vec::len).collect();
    sizes.sort_unstable();
    assert_eq!(sizes, vec![1, 1, 1, 2, 2]);

    let mut indexes: Vec<usize> = (0..10).collect();
    let mut first = indexes.clone();
    let mut second = indexes.clone();
    let mut rng = JavaRandom::new(0);
    shuffle_indexes(&mut rng, &mut first).unwrap();
    let mut rng = JavaRandom::new(0);
    shuffle_indexes(&mut rng, &mut second).unwrap();
    assert_eq!(first, second);
    indexes.sort_unstable();
    first.sort_unstable();
    assert_eq!(first, indexes);
}

#[test]
fn fixed_tie_break_shuffles_the_index_list() {
    let distribution = vec![1.0; 5];
    let indexes = [1, 2, 3, 4];
    let mut chosen = HashSet::new();
    for seed in 0..64 {
        let mut rng = JavaRandom::new(seed);
        let index = choose_best_index(&distribution, &indexes, &mut rng).unwrap();
        assert!(indexes.contains(&index));
        chosen.insert(index);
    }
    assert!(
        chosen.len() > 1,
        "shuffled tie-breaking should not always pick the first index"
    );

    let mut unique = vec![0.0; 5];
    unique[3] = 2.0;
    for seed in 0..64 {
        let mut rng = JavaRandom::new(seed);
        assert_eq!(
            choose_best_index(&unique, &indexes, &mut rng).unwrap(),
            3
        );
    }
}

#[test]
fn fixed_filter_uses_uniform_fallback_on_zero_mass() {
    let distribution = vec![0.0; 5];
    let filtered = filter_by_possible_action_indexes_fixed(&distribution, &[1, 3]).unwrap();
    assert_eq!(filtered, vec![0.0, 0.5, 0.0, 0.5, 0.0]);
    let faithful = filter_by_possible_action_indexes(&distribution, &[1, 3]);
    assert!(faithful[1].is_nan());
    assert!(faithful[3].is_nan());
    assert!(filter_by_possible_action_indexes_fixed(&distribution, &[]).is_err());
    assert!(filter_by_possible_action_indexes_fixed(&distribution, &[5]).is_err());
}

#[test]
fn fixed_cross_validation_is_seeded_and_does_not_train_the_caller() {
    let gs = state();
    let instance = worker_instance(&gs);
    let (x, y) = repeat_labels();
    let instances = vec![instance; 20];
    let all_possible_actions = generate_all_possible_unit_actions(gs.utt());

    let first_model = cnb_fixed(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.0);
    let first = cross_validation_fixed(
        &first_model,
        &x,
        &y,
        &instances,
        &all_possible_actions,
        5,
        0,
    )
    .unwrap();
    assert!(first_model.inner.prior_distribution.is_none());

    let second_model = cnb_fixed(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.0);
    let second = cross_validation_fixed(
        &second_model,
        &x,
        &y,
        &instances,
        &all_possible_actions,
        5,
        0,
    )
    .unwrap();
    assert_eq!(first, second);
    assert!((0.0..=1.0).contains(&first.0));
    assert!(first.1.is_finite());
    assert!(second_model.inner.prior_distribution.is_none());
}

#[test]
fn fixed_feature_selection_is_deterministic_and_leaves_training_untouched() {
    let gs = state();
    let instance = worker_instance(&gs);
    let (x, y) = repeat_labels();
    let instances = vec![instance.clone(); 20];

    let mut first = cnb_fixed(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.0);
    first
        .feature_selection_by_cross_validation_seeded(&x, &y, &instances, 5, 3)
        .unwrap();
    let selection = first.inner.selected_features.clone().unwrap();
    assert_eq!(selection.len(), 3);
    assert!(first.inner.prior_distribution.is_none());

    let mut second = cnb_fixed(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.0);
    second
        .feature_selection_by_cross_validation_seeded(&x, &y, &instances, 5, 3)
        .unwrap();
    assert_eq!(
        second.inner.selected_features,
        first.inner.selected_features
    );

    let mut trained = cnb_fixed(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.0);
    trained
        .train(&x, &y, std::slice::from_ref(&instance))
        .unwrap();
    let prior_before = trained.inner.prior_distribution.clone();
    let distributions_before = trained.inner.distributions.clone();
    trained
        .feature_selection_by_cross_validation_seeded(&x, &y, &instances, 5, 4)
        .unwrap();
    assert_eq!(trained.inner.prior_distribution, prior_before);
    assert_eq!(trained.inner.distributions, distributions_before);
}

#[test]
fn fixed_action_interdependence_feature_selection_is_deterministic() {
    let gs = state();
    let instance = worker_instance(&gs);
    let mut x = Vec::new();
    let mut y = Vec::new();
    for index in 0..8 {
        let label = if index % 2 == 0 { 14 } else { 26 };
        let feature0 = if label == 14 { 0 } else { 1 };
        x.push(vec![feature0, 0]);
        y.push(label);
    }
    let instances = vec![instance; x.len()];

    let mut first = aim_fixed(vec![2, 2], 65, ESTIMATION_LAPLACE, 0.0);
    first
        .feature_selection_by_cross_validation_seeded(&x, &y, &instances, 4, 5)
        .unwrap();
    assert_eq!(first.inner.selected_features.as_ref().unwrap().len(), 2);
    assert!(first.inner.prior_distribution.is_none());
    assert!(first.inner.action_allowed_counts_prior.is_none());

    let mut second = aim_fixed(vec![2, 2], 65, ESTIMATION_LAPLACE, 0.0);
    second
        .feature_selection_by_cross_validation_seeded(&x, &y, &instances, 4, 5)
        .unwrap();
    assert_eq!(
        second.inner.selected_features,
        first.inner.selected_features
    );
}

#[test]
fn fixed_reduced_feature_cross_validation_actually_uses_the_reduced_matrix() {
    let gs = state();
    let instance = worker_instance(&gs);
    // Feature 1 perfectly predicts the label; feature 0 is constant and
    // carries no information. The full model therefore scores 1.0, while a
    // model reduced to feature 0 is at chance.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for index in 0..40 {
        let label = if index % 2 == 0 { 14 } else { 26 };
        let feature1 = if label == 14 { 0 } else { 1 };
        x.push(vec![0, feature1, 0]);
        y.push(label);
    }
    let instances = vec![instance; x.len()];
    let all_possible_actions = generate_all_possible_unit_actions(gs.utt());

    let mut full_a = CalibratedNaiveBayes::new(
        vec![1, 2, 1],
        65,
        ESTIMATION_LAPLACE,
        0.0,
        utt(),
        simple_fg(),
        "full-a",
    );
    let mut full_b = CalibratedNaiveBayes::new(
        vec![1, 2, 1],
        65,
        ESTIMATION_LAPLACE,
        0.0,
        utt(),
        simple_fg(),
        "full-b",
    );
    let full_with_feature_0 = feature_set_cross_validation_accuracy(
        &mut full_a,
        &x,
        &y,
        &instances,
        &all_possible_actions,
        &[0],
    )
    .unwrap();
    let full_with_feature_1 = feature_set_cross_validation_accuracy(
        &mut full_b,
        &x,
        &y,
        &instances,
        &all_possible_actions,
        &[1],
    )
    .unwrap();
    // The Java helper ignores `features` and evaluates the full matrix.
    assert_eq!(full_with_feature_0, full_with_feature_1);
    assert_close(full_with_feature_0, 1.0, 1e-12);

    let reduced_feature_1 = cnb_fixed(vec![2], 65, ESTIMATION_LAPLACE, 0.0);
    let feature_1_accuracy = feature_set_cross_validation_accuracy_reduced(
        &reduced_feature_1,
        &x,
        &y,
        &instances,
        &all_possible_actions,
        &[1],
        5,
        9,
    )
    .unwrap();
    let reduced_feature_0 = cnb_fixed(vec![1], 65, ESTIMATION_LAPLACE, 0.0);
    let feature_0_accuracy = feature_set_cross_validation_accuracy_reduced(
        &reduced_feature_0,
        &x,
        &y,
        &instances,
        &all_possible_actions,
        &[0],
        5,
        9,
    )
    .unwrap();
    assert_close(feature_1_accuracy, 1.0, 1e-12);
    assert!(
        feature_0_accuracy < 0.75,
        "uninformative feature accuracy was {feature_0_accuracy}"
    );
    assert!(feature_1_accuracy > feature_0_accuracy + 0.2);
    assert!(reduced_feature_1.inner.prior_distribution.is_none());
    assert!(reduced_feature_0.inner.prior_distribution.is_none());
}

#[test]
fn fixed_action_interdependence_xml_round_trip() {
    let gs = state();
    let (instance, x, y) = probe_dataset(&gs);
    let instances = vec![instance.clone(); x.len()];
    let mut model = aim_fixed(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.25);
    model.train(&x, &y, &instances).unwrap();
    model.validate_dimensions().unwrap();
    let text = model.to_xml_string().unwrap();
    assert!(text.starts_with(
        "<ActionInterdependenceModel estimationMethod=\"2\" Ysize=\"65\" calibrationFactor=\"0.25\" nfeatures=\"3\" featureGenerationClass=\"FeatureGeneratorSimple\">"
    ));
    let document = microrts::xml::parse(&text).unwrap();
    let loaded =
        ActionInterdependenceModelFixed::from_xml(microrts::xml::root(&document), utt(), "loaded")
            .unwrap();
    loaded.validate_dimensions().unwrap();
    assert_eq!(loaded.inner.prior_distribution, model.inner.prior_distribution);
    assert_eq!(
        loaded.inner.action_allowed_counts_prior,
        model.inner.action_allowed_counts_prior
    );
    assert_eq!(loaded.inner.distributions, model.inner.distributions);
    let before = model
        .predict_distribution(&[1, 1, 2], &instance)
        .unwrap();
    let after = loaded.predict_distribution(&[1, 1, 2], &instance).unwrap();
    for (left, right) in before.iter().zip(after.iter()) {
        assert_close(*left, *right, 1e-15);
    }
}

#[test]
fn fixed_pretrained_wrapper_round_trips_and_backs_an_ai_game() {
    let utt = utt();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("data/bayesianmodels/pretrained/ActionInterdependenceModel-WR.xml");
    let text = std::fs::read_to_string(path).unwrap();
    let document = microrts::xml::parse(&text).unwrap();
    let template = || {
        Box::new(ActionInterdependenceModelFixed::new(
            None,
            0,
            0,
            0.0,
            utt.clone(),
            simple_fg(),
            "",
        )) as Box<dyn BayesianModel>
    };
    let wrapper = BayesianModelByUnitTypeWithDefaultModelFixed::from_xml(
        microrts::xml::root(&document),
        utt.clone(),
        template(),
        "AIM-WR-fixed",
    )
    .unwrap();
    assert_eq!(wrapper.inner.unit_models.len(), 2);
    assert!(wrapper.inner.unit_models.contains_key("Base"));
    assert!(wrapper.inner.unit_models.contains_key("Worker"));
    assert!(wrapper.inner.default_model.is_some());

    let gs = state();
    let worker = unit_with_id(&gs, 8).clone();
    let instance = TrainingInstance::new(gs.clone(), worker.slot, None);
    let x = FeatureGeneratorSimple.generate_features(&instance);
    let prediction = wrapper.predict_distribution(&x, &instance).unwrap();
    assert_close(prediction.iter().sum::<f64>(), 1.0, 1e-12);
    assert_eq!(wrapper.predict_max(&x, &instance).unwrap(), 3);

    let saved = wrapper.to_xml_string().unwrap();
    let saved_document = microrts::xml::parse(&saved).unwrap();
    let reloaded = BayesianModelByUnitTypeWithDefaultModelFixed::from_xml(
        microrts::xml::root(&saved_document),
        utt.clone(),
        template(),
        "AIM-WR-fixed-reloaded",
    )
    .unwrap();
    let reloaded_prediction = reloaded.predict_distribution(&x, &instance).unwrap();
    for (left, right) in prediction.iter().zip(reloaded_prediction.iter()) {
        assert_close(*left, *right, 1e-15);
    }

    let bias = BayesianModelDistribution::new(Box::new(wrapper));
    let worker_unit = unit_with_id(&gs, 8).clone();
    let actions = worker_unit.get_unit_actions(gs.pgs(), gs.utt(), 10);
    let direct = bias.predict_distribution(&worker_unit, &gs, &actions).unwrap();
    assert_eq!(direct.len(), actions.len());
    assert_close(direct.iter().sum::<f64>(), 1.0, 1e-12);

    let mut ai = InformedNaiveMCTS::with_parameters(
        -1,
        3,
        10,
        2,
        0.3,
        1.0,
        0.0,
        1.0,
        0.4,
        1.0,
        Box::new(microrts::ai::RandomBiasedAI::new(11)),
        Box::new(bias),
        Arc::new(SimpleSqrtEvaluationFunction::number3()),
        11,
    );
    let mut passive = make_ai_with_utt("PassiveAI", 0, &utt).unwrap();
    let mut game = state();
    let mut saw_action = false;
    let mut gameover = false;
    while !gameover && game.get_time() < 12 {
        for player in 0..2 {
            let action = if player == 0 {
                ai.get_action(0, &game)
            } else {
                passive.get_action(1, &game)
            };
            let mut action = action.unwrap();
            if player == 0 && !action.actions.is_empty() {
                saw_action = true;
            }
            game.issue_safe(&mut action).unwrap();
        }
        gameover = game.cycle().unwrap();
    }
    assert!(saw_action, "the model-backed AI issued no actions");
    assert!(game.get_time() > 0 && game.get_time() <= 12);
}
