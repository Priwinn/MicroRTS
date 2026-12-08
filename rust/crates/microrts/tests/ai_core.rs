use microrts::ai::core::{ParameterSpecification, ParameterType, ParameterValue};
use microrts::ai::make_ai;

#[test]
fn parameter_specification_supports_values_and_ranges() {
    let mut spec =
        ParameterSpecification::new("lookahead", ParameterType::Int, ParameterValue::Int(100));
    spec.add_possible_value(ParameterValue::Int(50));
    spec.add_possible_value(ParameterValue::Int(100));
    spec.set_range(1.0, 1000.0);
    assert_eq!(spec.name, "lookahead");
    assert_eq!(spec.possible_values.len(), 2);
    assert_eq!(spec.min_value, Some(1.0));
    assert_eq!(spec.max_value, Some(1000.0));
}

#[test]
fn registry_exposes_baseline_controllers_and_clone() {
    for name in [
        "RandomAI",
        "RandomBiasedAI",
        "RandomBiasedSingleUnitAI",
        "PassiveAI",
    ] {
        let ai = make_ai(name, 7).unwrap();
        assert_eq!(ai.name(), name);
        let cloned = ai.clone_box();
        assert_eq!(cloned.name(), name);
    }
    assert!(make_ai("not-an-ai", 0).is_err());
}

#[test]
fn baseline_controllers_have_empty_parameters() {
    let ai = make_ai("RandomAI", 0).unwrap();
    assert!(ai.get_parameters().is_empty());
    assert!(ai.statistics_string().is_none());
}
