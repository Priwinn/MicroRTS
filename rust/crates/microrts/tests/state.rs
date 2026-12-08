use microrts::action::{PlayerAction, UnitAction, TYPE_ATTACK_LOCATION, TYPE_MOVE, TYPE_NONE};
use microrts::units::{
    Unit, UnitTypeTable, MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING,
    MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH, VERSION_ORIGINAL,
};
use microrts::{GameState, PhysicalGameState, Player};

fn state() -> (GameState, UnitTypeTable) {
    let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
    let mut pgs = PhysicalGameState::new(6, 6);
    pgs.add_player(Player::new(0, 5)).unwrap();
    pgs.add_player(Player::new(1, 5)).unwrap();
    (GameState::new(pgs, utt.clone()), utt)
}

fn worker(player: i32, x: i32, y: i32) -> Unit {
    Unit::new(player, 3, 1, x, y, 0)
}

fn pa(u: &Unit, a: UnitAction) -> PlayerAction {
    let mut p = PlayerAction::new();
    p.add_unit_action(u.clone(), a);
    p
}

#[test]
fn move_conflict_cancels_both() {
    let (mut gs, _) = state();
    let a = worker(0, 2, 2);
    let b = worker(1, 3, 3);
    gs.pgs_mut().add_unit(a.clone()).unwrap();
    gs.pgs_mut().add_unit(b.clone()).unwrap();

    let mut p0 = pa(&a, UnitAction::with_parameter(TYPE_MOVE, 2)); // down to (2,3)
    let mut p1 = pa(&b, UnitAction::with_parameter(TYPE_MOVE, 3)); // left to (2,3)
    assert!(gs.issue_safe(&mut p0).unwrap());
    // The second action is cancelled, so issueSafe reports false.
    assert!(!gs.issue_safe(&mut p1).unwrap());

    let aa = gs.get_action_assignment(&a).unwrap();
    let ab = gs.get_action_assignment(&b).unwrap();
    assert_eq!(aa.action.action_type, TYPE_NONE);
    assert_eq!(aa.action.parameter, 10);
    assert_eq!(ab.action.action_type, TYPE_NONE);
    assert_eq!(ab.action.parameter, 10);
    assert_eq!(aa.time, 0);
    assert_eq!(ab.time, 0);
}

#[test]
fn alternating_conflict_only_cancels_new() {
    let utt = UnitTypeTable::new(
        VERSION_ORIGINAL,
        MOVE_CONFLICT_RESOLUTION_CANCEL_ALTERNATING,
    );
    let mut pgs = PhysicalGameState::new(6, 6);
    pgs.add_player(Player::new(0, 5)).unwrap();
    pgs.add_player(Player::new(1, 5)).unwrap();
    let mut gs = GameState::new(pgs, utt);

    let a = worker(0, 2, 2);
    let b = worker(1, 3, 3);
    gs.pgs_mut().add_unit(a.clone()).unwrap();
    gs.pgs_mut().add_unit(b.clone()).unwrap();
    let mut p0 = pa(&a, UnitAction::with_parameter(TYPE_MOVE, 2));
    let mut p1 = pa(&b, UnitAction::with_parameter(TYPE_MOVE, 3));
    gs.issue_safe(&mut p0).unwrap();
    gs.issue_safe(&mut p1).unwrap();

    assert_eq!(
        gs.get_action_assignment(&a).unwrap().action.action_type,
        TYPE_MOVE
    );
    assert_eq!(
        gs.get_action_assignment(&b).unwrap().action.action_type,
        TYPE_NONE
    );
    assert_eq!(gs.unit_cancellation_counter, 1);
}

#[test]
fn both_units_die_but_both_collected_actions_execute() {
    let (mut gs, _) = state();
    let a = worker(0, 2, 2);
    let b = worker(1, 2, 3);
    gs.pgs_mut().add_unit(a.clone()).unwrap();
    gs.pgs_mut().add_unit(b.clone()).unwrap();
    let mut p0 = pa(&a, UnitAction::attack_location(2, 3));
    let mut p1 = pa(&b, UnitAction::attack_location(2, 2));
    gs.issue_safe(&mut p0).unwrap();
    gs.issue_safe(&mut p1).unwrap();
    // attackTime is 5 for workers.
    while gs.get_time() < 5 {
        gs.cycle().unwrap();
    }
    assert!(gs.get_units().is_empty(), "both units should be dead");
    assert!(gs.gameover());
}

#[test]
fn clone_is_independent_and_equivalent() {
    let (mut gs, _) = state();
    let a = worker(0, 2, 2);
    gs.pgs_mut().add_unit(a.clone()).unwrap();
    let mut p = pa(&a, UnitAction::with_parameter(TYPE_MOVE, 0));
    gs.issue_safe(&mut p).unwrap();

    let mut clone = gs.clone();
    assert!(gs.equals(&clone));
    assert_eq!(
        clone.get_action_assignment(&a).unwrap().action.action_type,
        TYPE_MOVE
    );

    for _ in 0..10 {
        clone.cycle().unwrap();
    }
    assert_eq!(clone.get_time(), 10);
    assert_eq!(gs.get_time(), 0);
    assert_eq!(gs.pgs().get_unit(a.id).unwrap().y, 2);
    assert_eq!(clone.pgs().get_unit(a.id).unwrap().y, 1);
}

#[test]
fn clone_issue_shares_state_until_mutated() {
    let (mut gs, _) = state();
    let a = worker(0, 2, 2);
    gs.pgs_mut().add_unit(a.clone()).unwrap();
    let mut p = pa(&a, UnitAction::with_parameter(TYPE_MOVE, 0));
    let mut clone = gs.clone_issue(&mut p);
    assert!(clone.get_action_assignment(&a).is_some());
    assert!(gs.get_action_assignment(&a).is_none());
    // Mutating the clone must not mutate the source (copy-on-write).
    for _ in 0..10 {
        clone.cycle().unwrap();
    }
    assert_eq!(gs.pgs().get_unit(a.id).unwrap().y, 2);
    assert_eq!(clone.pgs().get_unit(a.id).unwrap().y, 1);
}

#[test]
fn next_change_time() {
    let (mut gs, _) = state();
    let a = worker(0, 2, 2);
    gs.pgs_mut().add_unit(a.clone()).unwrap();
    let mut p = pa(&a, UnitAction::none(7));
    gs.issue_safe(&mut p).unwrap();
    assert_eq!(gs.get_next_change_time(), 7);
    for _ in 0..7 {
        gs.cycle().unwrap();
    }
    assert!(gs.get_action_assignment(&a).is_none());
}

#[test]
fn illegal_action_is_replaced_by_wait() {
    let (mut gs, _) = state();
    let a = worker(0, 2, 2);
    gs.pgs_mut().add_unit(a.clone()).unwrap();
    gs.pgs_mut().set_terrain(2, 1, 1);
    let mut p = pa(&a, UnitAction::with_parameter(TYPE_MOVE, 0));
    gs.issue_safe(&mut p).unwrap();
    let aa = gs.get_action_assignment(&a).unwrap();
    assert_eq!(aa.action.action_type, TYPE_NONE);
    assert_eq!(aa.action.parameter, 10);
}

#[test]
fn force_execute_all_actions_ignores_eta() {
    let (mut gs, _) = state();
    let a = worker(0, 2, 2);
    gs.pgs_mut().add_unit(a.clone()).unwrap();
    let mut p = pa(&a, UnitAction::with_parameter(TYPE_MOVE, 1));
    gs.issue_safe(&mut p).unwrap();
    gs.force_execute_all_actions().unwrap();
    assert_eq!(gs.pgs().get_unit(a.id).unwrap().x, 3);
    assert!(gs.get_action_assignment(&a).is_none());
}

// Keep the conflict constants imported so the test reads like the Java rules.
#[test]
fn conflict_constants() {
    assert_eq!(MOVE_CONFLICT_RESOLUTION_CANCEL_BOTH, 1);
    let _ = TYPE_ATTACK_LOCATION;
}
