use microrts::action::TYPE_NONE;
use microrts::ai::{PassiveAI, RandomAI, RandomBiasedAI, AI};
use microrts::units::UnitTypeTable;
use microrts::{Game, GameSettings, PhysicalGameState, Trace};
use std::path::Path;

fn map(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(name)
        .to_string_lossy()
        .to_string()
}

fn settings() -> GameSettings {
    GameSettings {
        map: map("maps/8x8/basesWorkers8x8.xml"),
        utt_version: 1,
        conflict_policy: 1,
        max_cycles: 120,
        partially_observable: false,
        seed: 42,
        ai1: "random".to_string(),
        ai2: "passive".to_string(),
        record_trace: true,
    }
}

#[test]
fn random_ai_returns_legal_actions() {
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(&map("maps/8x8/basesWorkers8x8.xml"), &utt).unwrap();
    let gs = microrts::GameState::new(pgs, utt);
    let mut ai1 = RandomAI::new(7);
    let mut ai2 = RandomAI::new(7);
    let a1 = ai1.get_action(0, &gs).unwrap();
    let a2 = ai2.get_action(0, &gs).unwrap();
    assert!(!a1.is_empty());
    assert_eq!(a1.actions.len(), a2.actions.len());
    for (u, ua) in &a1.actions {
        assert!(u.can_execute_action(ua, gs.pgs(), gs.utt()));
    }

    let mut biased = RandomBiasedAI::new(7);
    let pa = biased.get_action(0, &gs).unwrap();
    assert!(!pa.is_empty());
    for (u, ua) in &pa.actions {
        assert!(u.can_execute_action(ua, gs.pgs(), gs.utt()));
    }

    // Java's PassiveAI calls `fillWithNones(gs, player, 10)`, so it is not
    // empty: every idle unit receives a 10-cycle NONE action.
    let mut passive = PassiveAI;
    let passive_action = passive.get_action(0, &gs).unwrap();
    assert!(!passive_action.is_empty());
    assert!(passive_action
        .actions
        .iter()
        .all(|(_, ua)| ua.action_type == TYPE_NONE && ua.parameter == 10));
}

#[test]
fn headless_game_and_trace_replay_agree() {
    let mut game = Game::new(settings()).unwrap();
    let result = game.run().unwrap();
    assert_eq!(result.time, game.state().time);
    assert_eq!(result.winner, game.state().winner());
    let trace = game.trace.as_ref().expect("trace recorded");
    assert!(trace.entries.len() >= 2);

    let mut replay = trace.clone();
    let replayed = replay.final_game_state().unwrap();
    assert_eq!(replayed.time, game.state().time);
    assert_eq!(replayed.winner(), game.state().winner());
    assert!(replayed.equals(game.state()));
}

#[test]
fn trace_xml_round_trip_preserves_replay() {
    let mut game = Game::new(settings()).unwrap();
    game.run().unwrap();
    let trace = game.trace.as_ref().unwrap();
    let xml = trace.to_xml_string();
    let mut parsed = Trace::from_xml_str(&xml).unwrap();
    let original = trace.clone().final_game_state().unwrap();
    let replayed = parsed.final_game_state().unwrap();
    assert!(original.equals(&replayed));
}

#[test]
fn partial_observable_game_runs() {
    let mut s = settings();
    s.partially_observable = true;
    s.record_trace = false;
    s.max_cycles = 50;
    let mut game = Game::new(s).unwrap();
    let result = game.run().unwrap();
    assert!(result.time <= 50);
}
