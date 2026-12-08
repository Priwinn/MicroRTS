use microrts::ai::mcts::{
    BS1_NaiveMCTS, BS2_NaiveMCTS, BS3_NaiveMCTS, DownsamplingUCT, InformedNaiveMCTS, MLPSMCTS,
    TwoPhaseNaiveMCTS, UCTFirstPlayUrgency, UCTUnitActions,
};
use microrts::ai::minimax::{ABCD, IDRTMinimax, IDABCD, RTMinimaxRandomized};
use microrts::ai::AI;

#[test]
fn search_variant_names_are_stable() {
    assert_eq!(TwoPhaseNaiveMCTS::new(2).name(), "TwoPhaseNaiveMCTS");
    assert_eq!(InformedNaiveMCTS::new(2).name(), "InformedNaiveMCTS");
    assert_eq!(BS1_NaiveMCTS::new(2).name(), "BS1_NaiveMCTS");
    assert_eq!(BS2_NaiveMCTS::new(2).name(), "BS2_NaiveMCTS");
    assert_eq!(BS3_NaiveMCTS::new(2).name(), "BS3_NaiveMCTS");
    assert_eq!(MLPSMCTS::new(2).name(), "MLPSMCTS");
    assert_eq!(DownsamplingUCT::new(2).name(), "DownsamplingUCT");
    assert_eq!(UCTUnitActions::new(2).name(), "UCTUnitActions");
    assert_eq!(
        UCTFirstPlayUrgency::new(2).name(),
        "UCTFirstPlayUrgency"
    );
    assert_eq!(IDRTMinimax::new().name(), "IDRTMinimax");
    assert_eq!(ABCD::new().name(), "ABCD");
    assert_eq!(IDABCD::new().name(), "IDABCD");
    assert_eq!(RTMinimaxRandomized::new().name(), "RTMinimaxRandomized");
}
