use std::path::Path;

use microrts::action::{
    PlayerAction, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_UP, TYPE_HARVEST, TYPE_MOVE,
    TYPE_PRODUCE,
};
use microrts::ai::make_ai_with_utt;
use microrts::units::UnitTypeTable;
use microrts::{GameState, PhysicalGameState};

fn map(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("maps")
        .join(name)
        .to_string_lossy()
        .to_string()
}

fn state_for(name: &str) -> (UnitTypeTable, GameState) {
    let utt = UnitTypeTable::new(1, 1);
    let pgs = PhysicalGameState::load(&map(name), &utt).unwrap();
    let gs = GameState::new(pgs, utt.clone());
    (utt, gs)
}

fn unit_action(action: &PlayerAction, unit_id: u64) -> &microrts::UnitAction {
    &action
        .actions
        .iter()
        .find(|(unit, _)| unit.id == unit_id)
        .unwrap_or_else(|| panic!("no action for unit {unit_id}"))
        .1
}

#[test]
fn registry_exposes_both_java_and_short_names() {
    let utt = UnitTypeTable::new(1, 1);
    for name in ["CoacAI", "ai.coac.CoacAI"] {
        let ai = make_ai_with_utt(name, 7, &utt).expect("CoacAI constructs");
        assert_eq!(ai.name(), "CoacAI");
    }
    for name in ["CoacAI", "CoacAIJava"] {
        let ai = make_ai_with_utt(name, None, &utt).expect("unseeded CoacAI constructs");
        assert_eq!(ai.name(), "CoacAI");
    }
    assert!(make_ai_with_utt("CoacAIFixed", 7, &utt).is_err());
}

#[test]
fn clone_is_a_fresh_coac() {
    let (utt, gs) = state_for("8x8/basesWorkers8x8.xml");
    let mut original = make_ai_with_utt("ai.coac.CoacAI", 1, &utt).unwrap();
    // Advance the source instance well past the opening, then clone it.
    let mut advanced = gs.clone();
    let mut passive = make_ai_with_utt("ai.PassiveAI", 0, &utt).unwrap();
    while advanced.get_time() < 40 {
        for player in 0..2 {
            let mut action = if player == 0 {
                original.get_action(player, &advanced)
            } else {
                passive.get_action(player, &advanced)
            }
            .unwrap();
            advanced.issue_safe(&mut action).unwrap();
        }
        advanced.cycle().unwrap();
    }
    let mut clone = original.clone_box();

    let mut fresh = make_ai_with_utt("ai.coac.CoacAI", 1, &utt).unwrap();
    let expected = fresh.get_action(0, &gs).unwrap();
    let actual = clone.get_action(0, &gs).unwrap();
    assert_eq!(
        signature(&expected),
        signature(&actual),
        "clone must start from the same fresh state as Java's new CoacAI(...)"
    );
}

#[test]
fn first_actions_match_the_java_jar_on_8x8() {
    let (utt, gs) = state_for("8x8/basesWorkers8x8.xml");
    let mut ai = make_ai_with_utt("CoacAIJava", 12345, &utt).unwrap();
    let action = ai.get_action(0, &gs).unwrap();

    let worker = unit_action(&action, 8);
    assert_eq!(worker.action_type, TYPE_MOVE);
    assert_eq!(worker.parameter, DIRECTION_LEFT);
    let base = unit_action(&action, 6);
    assert_eq!(base.action_type, TYPE_PRODUCE);
    assert_eq!(base.parameter, DIRECTION_DOWN);
    assert_eq!(
        base.unit_type,
        utt.index_of_name("Worker"),
        "Java trains a Worker"
    );
    assert_eq!(action.actions.len(), 2);
}

#[test]
fn first_actions_match_the_java_jar_as_player_one() {
    let (utt, gs) = state_for("8x8/basesWorkers8x8.xml");
    let mut ai = make_ai_with_utt("CoacAIJava", 12345, &utt).unwrap();
    let action = ai.get_action(1, &gs).unwrap();

    let worker = unit_action(&action, 9);
    assert_eq!(worker.action_type, TYPE_MOVE);
    assert_eq!(worker.parameter, DIRECTION_DOWN);
    let base = unit_action(&action, 7);
    assert_eq!(base.action_type, TYPE_PRODUCE);
    assert_eq!(base.parameter, DIRECTION_UP);
    assert_eq!(base.unit_type, utt.index_of_name("Worker"));
    assert_eq!(action.actions.len(), 2);
}

#[test]
fn first_actions_match_the_java_jar_on_16x16a() {
    let (utt, gs) = state_for("16x16/basesWorkers16x16A.xml");
    let mut ai = make_ai_with_utt("CoacAIJava", 12345, &utt).unwrap();
    let action = ai.get_action(0, &gs).unwrap();

    let worker = unit_action(&action, 22);
    assert_eq!(worker.action_type, TYPE_HARVEST);
    assert_eq!(worker.parameter, DIRECTION_LEFT);
    let base = unit_action(&action, 20);
    assert_eq!(base.action_type, TYPE_PRODUCE);
    assert_eq!(base.parameter, DIRECTION_DOWN);
    assert_eq!(base.unit_type, utt.index_of_name("Worker"));
    assert_eq!(action.actions.len(), 2);
}

#[test]
fn emitted_actions_are_legal_and_the_game_finishes_like_java() {
    let (utt, gs) = state_for("8x8/basesWorkers8x8.xml");
    let mut coac = make_ai_with_utt("ai.coac.CoacAI", 12345, &utt).unwrap();
    let mut passive = make_ai_with_utt("ai.PassiveAI", 0, &utt).unwrap();
    let mut gs = gs;

    let mut gameover = false;
    while !gameover && gs.get_time() < 3000 {
        for player in 0..2 {
            let action = if player == 0 {
                coac.get_action(player, &gs)
            } else {
                passive.get_action(player, &gs)
            }
            .unwrap();
            assert!(action.integrity_check());
            for (unit, unit_action) in &action.actions {
                if unit_action.action_type != microrts::action::TYPE_NONE {
                    assert!(
                        gs.is_unit_action_allowed(unit, unit_action),
                        "illegal action {unit_action:?} for unit {} at t={}",
                        unit.id,
                        gs.get_time()
                    );
                }
            }
            let mut action = action;
            gs.issue_safe(&mut action).unwrap();
        }
        gameover = gs.cycle().unwrap();
    }

    // The jar finishes this exact game at cycle 225 with player 0 winning.
    assert_eq!(gs.get_time(), 225);
    assert_eq!(gs.winner(), 0);
    assert_eq!(gs.get_player(0).unwrap().resources, 5);
    assert_eq!(gs.get_player(1).unwrap().resources, 5);
}

#[test]
fn game_16x16a_finishes_like_java() {
    let (utt, gs) = state_for("16x16/basesWorkers16x16A.xml");
    let mut coac = make_ai_with_utt("ai.coac.CoacAI", 12345, &utt).unwrap();
    let mut passive = make_ai_with_utt("ai.PassiveAI", 0, &utt).unwrap();
    let mut gs = gs;
    let mut gameover = false;
    while !gameover && gs.get_time() < 2000 {
        for player in 0..2 {
            let mut action = if player == 0 {
                coac.get_action(player, &gs)
            } else {
                passive.get_action(player, &gs)
            }
            .unwrap();
            gs.issue_safe(&mut action).unwrap();
        }
        gameover = gs.cycle().unwrap();
    }
    // The jar finishes this exact game at cycle 735 with player 0 winning.
    assert_eq!(gs.get_time(), 735);
    assert_eq!(gs.winner(), 0);
    assert_eq!(gs.get_player(0).unwrap().resources, 12);
    assert_eq!(gs.get_player(1).unwrap().resources, 5);
}

#[test]
fn gameplay_is_deterministic_across_fresh_instances() {
    fn play() -> (i32, i32, Vec<(i32, usize)>) {
        let (utt, gs) = state_for("8x8/basesWorkers8x8.xml");
        let mut coac = make_ai_with_utt("CoacAIJava", 12345, &utt).unwrap();
        let mut passive = make_ai_with_utt("PassiveAI", 0, &utt).unwrap();
        let mut gs = gs;
        let mut trace = Vec::new();
        while gs.get_time() < 120 {
            for player in 0..2 {
                let action = if player == 0 {
                    coac.get_action(player, &gs)
                } else {
                    passive.get_action(player, &gs)
                }
                .unwrap();
                trace.push((gs.get_time(), action.actions.len()));
                let mut action = action;
                gs.issue_safe(&mut action).unwrap();
            }
            gs.cycle().unwrap();
        }
        (gs.get_time(), gs.winner(), trace)
    }

    let first = play();
    let second = play();
    assert_eq!(first, second);
}

fn signature(action: &PlayerAction) -> Vec<(u64, i32, i32, i32, i32, Option<String>)> {
    action
        .actions
        .iter()
        .map(|(unit, action)| {
            (
                unit.id,
                action.action_type,
                action.parameter,
                action.x,
                action.y,
                action.unit_type.map(|id| id.to_string()),
            )
        })
        .collect()
}
