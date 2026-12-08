use std::path::Path;
use std::rc::Rc;

use microrts::ai::machinelearning::{
    cross_validation_seeded, entropy, feature_gain_ratio, generate_all_possible_unit_actions,
    ActionInterdependenceModel, BayesianModel, BayesianModelByUnitTypeWithDefaultModel,
    CalibratedNaiveBayes, DiscreteCPD, FeatureGenerator, FeatureGeneratorComplex,
    FeatureGeneratorEmpty, FeatureGeneratorSimple, TrainingInstance, ESTIMATION_COUNTS,
    ESTIMATION_LAPLACE,
};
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

fn mixed_state() -> GameState {
    load_state("maps/8x8/melee8x8Mixed6.xml")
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

fn cnb(
    x_sizes: Vec<usize>,
    y_size: usize,
    estimation: i32,
    correction: f64,
) -> CalibratedNaiveBayes {
    CalibratedNaiveBayes::new(
        x_sizes,
        y_size,
        estimation,
        correction,
        utt(),
        simple_fg(),
        "CNB",
    )
}

fn aim(
    x_sizes: Vec<usize>,
    y_size: usize,
    estimation: i32,
    correction: f64,
) -> ActionInterdependenceModel {
    ActionInterdependenceModel::new(
        Some(x_sizes),
        y_size,
        estimation,
        correction,
        utt(),
        simple_fg(),
        "AIM",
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

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn simple_and_complex_features_match_java() {
    let gs = state();
    let worker = unit_with_id(&gs, 8).clone();
    let instance = TrainingInstance::new(gs.clone(), worker.slot, None);

    let simple = FeatureGeneratorSimple.generate_features(&instance);
    assert_eq!(simple, vec![0, 2, 1, 0, 0, 0, 2, 2]);

    let complex = FeatureGeneratorComplex.generate_features(&instance);
    assert_eq!(
        complex,
        vec![
            5, 0, 1, 1, 2, 1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 4, 0, 2, 2, 0, 0, 0, 10, 2,
            2, 2, 2, 2, 2, 2, 0, 68, 0, 0, 4, 68, 0, 4, 0, 0,
        ]
    );
    assert_eq!(complex.len(), 45);

    let empty = FeatureGeneratorEmpty.generate_features(&instance);
    assert!(empty.is_empty());
}

#[test]
fn all_possible_actions_match_java() {
    let utt = utt();
    let actions = generate_all_possible_unit_actions(&utt);
    assert_eq!(actions.len(), 65);
    assert_eq!(actions[0], microrts::action::UnitAction::none(10));
    assert_eq!(
        actions[1],
        microrts::action::UnitAction::with_parameter(
            microrts::action::TYPE_MOVE,
            microrts::action::DIRECTION_UP
        )
    );
    assert_eq!(
        actions[13],
        microrts::action::UnitAction::with_unit_type(
            microrts::action::TYPE_PRODUCE,
            microrts::action::DIRECTION_UP,
            utt.get_unit_type_id("Base").unwrap()
        )
    );
    assert_eq!(
        actions[36],
        microrts::action::UnitAction::with_unit_type(
            microrts::action::TYPE_PRODUCE,
            microrts::action::DIRECTION_LEFT,
            utt.get_unit_type_id("Ranged").unwrap()
        )
    );
    assert_eq!(
        actions[37],
        microrts::action::UnitAction::attack_location(-3, 0)
    );
    assert_eq!(
        actions[64],
        microrts::action::UnitAction::attack_location(3, 0)
    );
}

#[test]
fn discrete_cpd_counts_laplace_and_xml_round_trip() {
    let mut cpd = DiscreteCPD::new(2, 3);
    cpd.add_observation(0, 0);
    cpd.add_observation(0, 0);
    cpd.add_observation(0, 1);
    assert_eq!(cpd.marginalized_counts(), vec![2, 1, 0]);
    assert_eq!(cpd.distribution(0), vec![2.0 / 3.0, 1.0 / 3.0, 0.0]);
    assert!(cpd.distribution(1).iter().all(|value| value.is_nan()));
    assert_eq!(cpd.distribution(5), vec![1.0 / 3.0; 3]);
    assert_eq!(cpd.distribution_laplace(1, 1.0), vec![1.0 / 3.0; 3]);
    assert_eq!(
        cpd.marginalized_distribution(),
        vec![2.0 / 3.0, 1.0 / 3.0, 0.0]
    );
    assert_eq!(
        cpd.marginalized_distribution_laplace(1.0),
        vec![0.5, 1.0 / 3.0, 1.0 / 6.0]
    );

    let mut writer = microrts::xml::XmlWriter::new();
    cpd.save(&mut writer);
    let text = writer.into_string();
    assert!(text.starts_with("<DiscreteCPD Xvalues=\"2\" Yvalues=\"3\">"));
    let document = microrts::xml::parse(&text).unwrap();
    let loaded = DiscreteCPD::from_xml(microrts::xml::root(&document)).unwrap();
    assert_eq!(loaded, cpd);
    assert_eq!(loaded.distribution(0), cpd.distribution(0));
}

#[test]
#[should_panic(expected = "out of bounds")]
fn discrete_cpd_rejects_out_of_range_observation() {
    let mut cpd = DiscreteCPD::new(1, 1);
    cpd.add_observation(1, 0);
}

#[test]
fn calibrated_naive_bayes_matches_java_counts_and_laplace() {
    let gs = state();
    let (instance, x, y) = probe_dataset(&gs);

    let mut counts = cnb(vec![2, 2, 3], 65, ESTIMATION_COUNTS, 0.0);
    counts
        .train(&x, &y, std::slice::from_ref(&instance))
        .unwrap();
    let prior = counts.prior_distribution.as_ref().unwrap();
    assert_close(prior[14], 0.5, 1e-15);
    assert_close(prior[26], 0.25, 1e-15);
    assert_close(prior[32], 0.25, 1e-15);
    assert_eq!(counts.distributions[0].distribution(14), vec![0.5, 0.5]);
    assert_eq!(counts.distributions[0].distribution(26), vec![1.0, 0.0]);
    assert_eq!(counts.distributions[0].distribution(32), vec![0.0, 1.0]);

    // Java's counts-mode prediction gives 0 * NaN for unseen conditional
    // rows, so the whole distribution becomes NaN.
    let prediction = counts.predict_distribution(&[0, 0, 0], &instance).unwrap();
    assert!(prediction.iter().all(|value| value.is_nan()));
    assert_eq!(counts.predict_max(&[0, 0, 0], &instance).unwrap(), 0);

    let mut laplace = cnb(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.3);
    laplace
        .train(&x, &y, std::slice::from_ref(&instance))
        .unwrap();
    let prediction = laplace.predict_distribution(&[1, 1, 2], &instance).unwrap();
    assert_close(prediction[0], 0.01508353876120657, 1e-15);
    assert_close(prediction[14], 0.014269881080680495, 1e-15);
    assert_close(prediction[26], 0.025275357862255547, 1e-15);
    assert_close(prediction[32], 0.025275357862255547, 1e-15);
    let total: f64 = prediction.iter().sum();
    assert_close(total, 1.0, 1e-12);
}

#[test]
fn calibration_flattens_overconfident_evidence() {
    let gs = state();
    let instance = worker_instance(&gs);
    let mut model = CalibratedNaiveBayes::new(
        vec![2],
        65,
        ESTIMATION_LAPLACE,
        0.0,
        utt(),
        Rc::new(FeatureGeneratorEmpty),
        "calibration",
    );
    for _ in 0..90 {
        model.distributions[0].add_observation(14, 0);
        model.distributions[0].add_observation(26, 1);
    }
    for _ in 0..10 {
        model.distributions[0].add_observation(14, 1);
        model.distributions[0].add_observation(26, 0);
    }
    let mut prior = vec![0.0; 65];
    prior[14] = 0.5;
    prior[26] = 0.5;
    model.prior_distribution = Some(prior);

    let x = vec![vec![0], vec![0]];
    let y = vec![14, 26];
    model
        .calibrate_probabilities(&x, &y, &[instance.clone(), instance.clone()])
        .unwrap();
    // Java Probe5 (same constructed model and data) selects 1.0000000000000002.
    assert_close(model.calibration_factor, 1.0000000000000002, 1e-15);
    let prediction = model.predict_distribution(&[0], &instance).unwrap();
    assert_close(prediction.iter().sum::<f64>(), 1.0, 1e-12);
    assert_close(prediction[14], 0.7420176995110906, 1e-15);
    assert_close(prediction[26], 0.25798230048890936, 1e-15);
}

#[test]
fn feature_gain_ratio_and_entropy_match_java() {
    let gs = state();
    let (_, x, y) = probe_dataset(&gs);
    assert_close(entropy(&y, 65).unwrap(), 1.5, 1e-15);
    assert_close(feature_gain_ratio(&x, &y, 0).unwrap(), 0.5, 1e-15);
    assert_close(feature_gain_ratio(&x, &y, 1).unwrap(), 1.0, 1e-15);
    assert_close(feature_gain_ratio(&x, &y, 2).unwrap(), 2.0 / 3.0, 1e-15);

    let mut model = cnb(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.0);
    model.feature_selection_by_gain_ratio(&x, &y, 0.34).unwrap();
    assert_eq!(model.selected_features, Some(vec![false, true, true]));

    model.feature_selection_by_gain_ratio(&x, &y, 0.1).unwrap();
    assert_eq!(model.selected_features, Some(vec![false, true, false]));
}

#[test]
fn action_interdependence_matches_java() {
    let gs = state();
    let (instance, x, y) = probe_dataset(&gs);
    let instances = vec![instance.clone(); x.len()];
    let mut model = aim(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.25);
    model.train(&x, &y, &instances).unwrap();

    let prior = model.prior_distribution.as_ref().unwrap();
    assert_close(prior[14], 3.0 / 69.0, 1e-15);
    assert_close(prior[26], 2.0 / 69.0, 1e-15);
    assert_close(prior[32], 2.0 / 69.0, 1e-15);
    let allowed = model.action_allowed_counts_prior.as_ref().unwrap();
    assert_eq!(allowed[0], 4);
    assert_eq!(allowed[1], 4);
    assert_eq!(allowed[3], 4);
    assert_eq!(allowed[4], 4);
    assert_eq!(allowed[14], 4);
    assert_eq!(allowed[26], 4);
    assert_eq!(allowed[32], 4);
    assert_eq!(allowed.iter().sum::<i32>(), 28);
    assert_eq!(
        model.actiontypes_allowed_counts_prior.as_ref().unwrap(),
        &vec![4, 4, 0, 0, 4, 0]
    );
    let type_matrix = model.selected_allowed_actiontype_prior.as_ref().unwrap();
    assert_eq!(type_matrix[4], vec![4, 4, 0, 0, 4, 0]);
    assert_eq!(type_matrix[0], vec![0; 6]);

    let prediction = model.predict_distribution(&[0, 0, 0], &instance).unwrap();
    assert_close(prediction[14], 0.3958477257460084, 1e-15);
    assert_close(prediction[26], 0.21259260022169857, 1e-15);
    assert_close(prediction[32], 0.21259260022169857, 1e-15);
    assert_close(prediction[0], 0.0447417684526486, 1e-15);
    assert_close(prediction.iter().sum::<f64>(), 1.0, 1e-12);
    assert_eq!(prediction[2], 0.0);

    let unseen = model.predict_distribution(&[1, 1, 2], &instance).unwrap();
    assert_close(unseen[14], 0.19070992289774283, 1e-15);
    assert_close(unseen[26], 0.30905045662729325, 1e-15);
    assert_close(unseen[32], 0.30905045662729325, 1e-15);
    assert_close(unseen[0], 0.04779729096191765, 1e-15);
    assert_eq!(model.predict_max(&[1, 1, 2], &instance).unwrap(), 26);
}

#[test]
fn filter_by_possible_actions_matches_index_filter() {
    let gs = state();
    let (instance, x, y) = probe_dataset(&gs);
    let instances = vec![instance.clone(); x.len()];
    let mut model = aim(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.25);
    model.train(&x, &y, &instances).unwrap();
    let unit = instance.unit().unwrap().clone();
    let distribution = model.predict_distribution(&[1, 1, 2], &instance).unwrap();
    let possible_indexes = instance
        .possible_action_indexes(model.all_possible_actions())
        .unwrap();
    let filtered_by_index =
        model.filter_by_possible_action_indexes(&distribution, &possible_indexes);
    let actions = unit.get_unit_actions(gs.pgs(), gs.utt(), 10);
    let filtered_by_action = model
        .filter_by_possible_actions(&distribution, &unit, &actions)
        .unwrap();
    assert_eq!(actions.len(), possible_indexes.len());
    for (action_index, value) in filtered_by_action.iter().enumerate() {
        assert_close(
            *value,
            filtered_by_index[possible_indexes[action_index]],
            1e-15,
        );
    }
}

#[test]
fn action_interdependence_xml_round_trip() {
    let gs = state();
    let (instance, x, y) = probe_dataset(&gs);
    let instances = vec![instance.clone(); x.len()];
    let mut model = aim(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.25);
    model.train(&x, &y, &instances).unwrap();
    let text = model.to_xml_string().unwrap();
    assert!(text.starts_with(
        "<ActionInterdependenceModel estimationMethod=\"2\" Ysize=\"65\" calibrationFactor=\"0.25\" nfeatures=\"3\" featureGenerationClass=\"FeatureGeneratorSimple\">"
    ));
    let document = microrts::xml::parse(&text).unwrap();
    let loaded =
        ActionInterdependenceModel::from_xml(microrts::xml::root(&document), utt(), "loaded")
            .unwrap();
    assert_eq!(loaded.prior_distribution, model.prior_distribution);
    assert_eq!(loaded.selected_features, model.selected_features);
    assert_eq!(loaded.x_sizes, model.x_sizes);
    assert_eq!(
        loaded.action_allowed_counts_prior,
        model.action_allowed_counts_prior
    );
    assert_eq!(
        loaded.selected_allowed_action_prior,
        model.selected_allowed_action_prior
    );
    assert_eq!(
        loaded.actiontypes_allowed_counts_prior,
        model.actiontypes_allowed_counts_prior
    );
    assert_eq!(
        loaded.selected_allowed_actiontype_prior,
        model.selected_allowed_actiontype_prior
    );
    assert_eq!(loaded.distributions, model.distributions);
    let before = model.predict_distribution(&[1, 1, 2], &instance).unwrap();
    let after = loaded.predict_distribution(&[1, 1, 2], &instance).unwrap();
    for (left, right) in before.iter().zip(after.iter()) {
        assert_close(*left, *right, 1e-15);
    }
}

#[test]
fn calibrated_naive_bayes_xml_quirk_and_round_trip() {
    let gs = state();
    let (instance, x, y) = probe_dataset(&gs);
    let mut model = cnb(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.3);
    model
        .train(&x, &y, std::slice::from_ref(&instance))
        .unwrap();
    // Java Double.toString uses scientific notation below 1e-3.
    model.calibration_factor = 9.815836215761428e-4;
    let text = model.to_xml_string().unwrap();
    assert!(text.starts_with("<CalibratedNaiveBayes "));
    assert!(text.contains("calibrationFactor=\"9.815836215761428E-4\""));
    assert!(text.ends_with("</SimpleNaiveBayes>\n"));
    assert!(microrts::xml::parse(&text).is_err());

    let repaired = text.replace("</SimpleNaiveBayes>", "</CalibratedNaiveBayes>");
    let document = microrts::xml::parse(&repaired).unwrap();
    let loaded =
        CalibratedNaiveBayes::from_xml(microrts::xml::root(&document), utt(), "loaded").unwrap();
    assert_eq!(loaded.prior_distribution, model.prior_distribution);
    assert_eq!(loaded.distributions, model.distributions);
    assert_eq!(loaded.calibration_factor, model.calibration_factor);
    let before = model.predict_distribution(&[1, 1, 2], &instance).unwrap();
    let after = loaded.predict_distribution(&[1, 1, 2], &instance).unwrap();
    for (left, right) in before.iter().zip(after.iter()) {
        assert_close(*left, *right, 1e-15);
    }

    let untrained = cnb(vec![2], 65, ESTIMATION_LAPLACE, 0.0);
    assert!(untrained.to_xml_string().is_err());
}

#[test]
fn by_unit_type_wrapper_trains_predicts_and_round_trips() {
    let gs = mixed_state();
    let all_possible_actions = generate_all_possible_unit_actions(gs.utt());
    let mut instances = Vec::new();
    let mut x = Vec::new();
    let mut y = Vec::new();
    for (id, features) in [
        (52u64, vec![0, 0]),
        (55u64, vec![0, 1]),
        (57u64, vec![1, 2]),
    ] {
        let unit = unit_with_id(&gs, id).clone();
        let instance = TrainingInstance::new(gs.clone(), unit.slot, None);
        let possible = instance
            .possible_action_indexes(&all_possible_actions)
            .unwrap();
        assert!(possible.len() > 1);
        instances.push(instance);
        x.push(features);
        y.push(possible[0]);
    }

    let template = || {
        Box::new(ActionInterdependenceModel::new(
            Some(vec![2, 3]),
            65,
            ESTIMATION_LAPLACE,
            0.0,
            utt(),
            simple_fg(),
            "template",
        )) as Box<dyn BayesianModel>
    };
    let mut wrapper =
        BayesianModelByUnitTypeWithDefaultModel::new(utt(), template(), "by-unit-type");
    wrapper.train(&x, &y, &instances).unwrap();
    assert_eq!(wrapper.unit_models.len(), 3);
    assert!(wrapper.unit_models.contains_key("Light"));
    assert!(wrapper.unit_models.contains_key("Heavy"));
    assert!(wrapper.unit_models.contains_key("Ranged"));
    assert!(wrapper.default_model.is_some());

    wrapper.calibrate_probabilities(&x, &y, &instances).unwrap();
    wrapper
        .feature_selection_by_gain_ratio(&x, &y, 0.5)
        .unwrap();

    let predictions: Vec<Vec<f64>> = instances
        .iter()
        .enumerate()
        .map(|(index, instance)| {
            let prediction = wrapper.predict_distribution(&x[index], instance).unwrap();
            assert_close(prediction.iter().sum::<f64>(), 1.0, 1e-12);
            prediction
        })
        .collect();

    let text = wrapper.to_xml_string().unwrap();
    let document = microrts::xml::parse(&text).unwrap();
    let loaded = BayesianModelByUnitTypeWithDefaultModel::from_xml(
        microrts::xml::root(&document),
        utt(),
        template(),
        "loaded",
    )
    .unwrap();
    assert_eq!(loaded.unit_models.len(), 3);
    assert!(loaded.default_model.is_some());
    for (index, instance) in instances.iter().enumerate() {
        let prediction = loaded.predict_distribution(&x[index], instance).unwrap();
        for (left, right) in predictions[index].iter().zip(prediction.iter()) {
            assert_close(*left, *right, 1e-15);
        }
    }
}

#[test]
fn wrapper_clear_training_and_clone_match_java_quirks() {
    let template = || {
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
    let mut wrapper = BayesianModelByUnitTypeWithDefaultModel::new(utt(), template(), "fresh");
    assert!(wrapper.clear_training().is_err());

    let gs = mixed_state();
    let unit = unit_with_id(&gs, 52).clone();
    let instance = TrainingInstance::new(gs.clone(), unit.slot, None);
    let all_possible_actions = generate_all_possible_unit_actions(gs.utt());
    let possible = instance
        .possible_action_indexes(&all_possible_actions)
        .unwrap();
    wrapper
        .train(&[vec![0, 0]], &[possible[0]], &[instance])
        .unwrap();
    let cloned = wrapper.clone_box();
    // Java's clone returns a fresh wrapper with no default model; saving it
    // therefore raises a NullPointerException.
    assert!(cloned.to_xml_string().is_err());
}

#[test]
fn load_pretrained_action_interdependence_wrapper() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("data/bayesianmodels/pretrained/ActionInterdependenceModel-WR.xml");
    let text = std::fs::read_to_string(path).unwrap();
    let document = microrts::xml::parse(&text).unwrap();
    let template = Box::new(ActionInterdependenceModel::new(
        None,
        0,
        0,
        0.0,
        utt(),
        simple_fg(),
        "",
    )) as Box<dyn BayesianModel>;
    let wrapper = BayesianModelByUnitTypeWithDefaultModel::from_xml(
        microrts::xml::root(&document),
        utt(),
        template,
        "AIM-WR",
    )
    .unwrap();
    assert_eq!(wrapper.unit_models.len(), 2);
    assert!(wrapper.unit_models.contains_key("Base"));
    assert!(wrapper.unit_models.contains_key("Worker"));
    assert!(wrapper.default_model.is_some());

    let gs = state();
    let worker = unit_with_id(&gs, 8).clone();
    let instance = TrainingInstance::new(gs.clone(), worker.slot, None);
    let x = FeatureGeneratorSimple.generate_features(&instance);
    assert_eq!(x, vec![0, 2, 1, 0, 0, 0, 2, 2]);
    let prediction = wrapper.predict_distribution(&x, &instance).unwrap();
    assert_close(prediction[0], 0.06587761961938925, 1e-15);
    assert_close(prediction[1], 0.018260006630409734, 1e-15);
    assert_close(prediction[14], 1.778451343149966e-7, 1e-18);
    assert_close(prediction[26], 1.778451343149966e-7, 1e-18);
    assert_close(prediction[32], 1.778451343149966e-7, 1e-18);
    assert_close(prediction[3], 0.8902053195223042, 1e-15);
    assert_close(prediction[4], 0.025656520692494, 1e-15);
    assert_close(prediction.iter().sum::<f64>(), 1.0, 1e-12);
    assert_eq!(wrapper.predict_max(&x, &instance).unwrap(), 3);

    // Saving a loaded 69-label Java model exercises the large matrices and
    // nested model XML.
    let saved = wrapper.to_xml_string().unwrap();
    let saved_document = microrts::xml::parse(&saved).unwrap();
    let template = Box::new(ActionInterdependenceModel::new(
        None,
        0,
        0,
        0.0,
        utt(),
        simple_fg(),
        "",
    )) as Box<dyn BayesianModel>;
    let reloaded = BayesianModelByUnitTypeWithDefaultModel::from_xml(
        microrts::xml::root(&saved_document),
        utt(),
        template,
        "AIM-WR-reloaded",
    )
    .unwrap();
    let reloaded_prediction = reloaded.predict_distribution(&x, &instance).unwrap();
    for (left, right) in prediction.iter().zip(reloaded_prediction.iter()) {
        assert_close(*left, *right, 1e-15);
    }
}

#[test]
fn cross_validation_is_deterministic_and_reports_accuracy() {
    let gs = state();
    let instance = worker_instance(&gs);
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
    let x: Vec<Vec<i32>> = x_values.iter().map(|row| row.to_vec()).collect();
    let y = labels.to_vec();
    let instances = vec![instance; 20];
    let all_possible_actions = generate_all_possible_unit_actions(gs.utt());

    let mut first = cnb(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.0);
    let first_result =
        cross_validation_seeded(&mut first, &x, &y, &instances, &all_possible_actions, 5, 0)
            .unwrap();
    let mut second = cnb(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.0);
    let second_result =
        cross_validation_seeded(&mut second, &x, &y, &instances, &all_possible_actions, 5, 0)
            .unwrap();
    assert_eq!(first_result, second_result);
    assert!((0.0..=1.0).contains(&first_result.0));
    assert!(first_result.1.is_finite());
    // Java leaves the model trained on the last fold.
    assert!(first.prior_distribution.is_some());

    first
        .feature_selection_by_cross_validation(&x, &y, &instances)
        .unwrap();
    assert_eq!(first.selected_features.as_ref().unwrap().len(), 3);
}

#[test]
fn trained_model_clone_is_untrained() {
    let gs = state();
    let (instance, x, y) = probe_dataset(&gs);
    let mut model = cnb(vec![2, 2, 3], 65, ESTIMATION_LAPLACE, 0.0);
    model.train(&x, &y, &[instance]).unwrap();
    let clone = model.clone_box();
    // Java's clone constructor builds a fresh model with a null prior.
    assert!(clone.to_xml_string().is_err());
}
