use std::path::Path;

use microrts::ai::abstraction::{
    EMRDeterministico, EconomyMilitaryRush, EconomyRush, EconomyRushBurster, HeavyDefense,
    HeavyRush, LightDefense, LightRush, RangedDefense, RangedRush, SimpleEconomyRush,
    WorkerDefense, WorkerRush,
};
use microrts::ai::AI;
use microrts::units::UnitTypeTable;
use microrts::{Game, GameSettings, GameState, PhysicalGameState};

fn state() -> GameState {
    let utt = UnitTypeTable::new(1, 1);
    let map = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps/8x8/basesWorkers8x8.xml");
    let pgs = PhysicalGameState::load(map.to_str().unwrap(), &utt).unwrap();
    GameState::new(pgs, utt)
}

#[test]
fn every_standard_strategy_returns_a_legal_player_action() {
    let gs = state();
    let utt = UnitTypeTable::new(1, 1);
    let mut ais: Vec<Box<dyn AI>> = vec![
        Box::new(WorkerRush::new(utt.clone())),
        Box::new(LightRush::new(utt.clone())),
        Box::new(HeavyRush::new(utt.clone())),
        Box::new(RangedRush::new(utt.clone())),
        Box::new(WorkerDefense::new(utt.clone())),
        Box::new(LightDefense::new(utt.clone())),
        Box::new(HeavyDefense::new(utt.clone())),
        Box::new(RangedDefense::new(utt.clone())),
        Box::new(EconomyRush::new(utt.clone())),
        Box::new(SimpleEconomyRush::new(utt.clone())),
        Box::new(EconomyMilitaryRush::new(utt.clone())),
        Box::new(EconomyRushBurster::new(utt.clone())),
        Box::new(EMRDeterministico::new(utt)),
    ];
    for ai in &mut ais {
        let action = ai.get_action(0, &gs).unwrap();
        assert!(
            !action.is_empty() || ai.name() == "WorkerRush",
            "{} returned no action",
            ai.name()
        );
        assert_eq!(ai.clone_box().name(), ai.name());
    }
}

#[test]
fn worker_rush_runs_a_headless_match() {
    let settings = GameSettings {
        map: Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .join("maps/8x8/basesWorkers8x8.xml")
            .to_string_lossy()
            .to_string(),
        max_cycles: 30,
        ai1: "WorkerRush".to_string(),
        ai2: "passive".to_string(),
        ..Default::default()
    };
    let mut game = Game::new(settings).unwrap();
    let result = game.run().unwrap();
    assert_eq!(result.time, 30);
}

#[test]
fn worker_rush_trains_from_the_initial_base() {
    let gs = state();
    let mut ai = WorkerRush::new(UnitTypeTable::new(1, 1));
    let action = ai.get_action(0, &gs).unwrap();
    assert!(!action.is_empty());
    assert!(action.actions.iter().any(|(_, a)| a.action_type == 4));
}
