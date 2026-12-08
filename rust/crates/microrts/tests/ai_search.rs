use std::path::Path;

use microrts::ai::montecarlo::MonteCarlo;
use microrts::ai::portfolio::PortfolioAI;
use microrts::ai::stochastic::UnitActionProbabilityDistributionAI;
use microrts::ai::{AIWithComputationBudget, AI};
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
fn monte_carlo_returns_an_action() {
    let gs = state();
    let mut ai = MonteCarlo::new(2, 5);
    ai.set_iterations_budget(2);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert_eq!(ai.clone_box().name(), "MonteCarlo");
}

#[test]
fn portfolio_returns_an_action() {
    let gs = state();
    let utt = UnitTypeTable::new(1, 1);
    let mut ai = PortfolioAI::default_portfolio(&utt);
    ai.lookahead = 10;
    ai.set_time_budget(5);
    ai.set_iterations_budget(1);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert_eq!(ai.clone_box().name(), "PortfolioAI");
}

#[test]
fn stochastic_distribution_ai_returns_an_action() {
    let gs = state();
    let utt = UnitTypeTable::new(1, 1);
    let mut ai = UnitActionProbabilityDistributionAI::uniform(utt);
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert_eq!(ai.clone_box().name(), "UnitActionProbabilityDistributionAI");
}
