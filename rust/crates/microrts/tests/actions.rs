use microrts::action::{
    DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_RIGHT, DIRECTION_UP, TYPE_ATTACK_LOCATION,
    TYPE_HARVEST, TYPE_MOVE, TYPE_NONE, TYPE_PRODUCE, TYPE_RETURN,
};
use microrts::action::PlayerActionGenerator;
use microrts::units::{Unit, UnitTypeTable, VERSION_ORIGINAL};
use microrts::{GameState, PhysicalGameState, Player, UnitAction};
use std::path::Path;

fn repo(path: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join(path)
        .to_string_lossy()
        .to_string()
}

fn load_bases_workers() -> (PhysicalGameState, UnitTypeTable) {
    let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
    let pgs = PhysicalGameState::load(&repo("maps/8x8/basesWorkers8x8.xml"), &utt).unwrap();
    (pgs, utt)
}

#[test]
fn legal_actions_match_java_order() {
    let (pgs, utt) = load_bases_workers();
    let base0 = pgs.get_unit(6).unwrap();
    let actions = base0.get_unit_actions(&pgs, &utt, 10);
    let summary: Vec<(i32, i32, Option<usize>)> = actions
        .iter()
        .map(|a| (a.action_type, a.parameter, a.unit_type))
        .collect();
    assert_eq!(
        summary,
        vec![
            (TYPE_PRODUCE, DIRECTION_UP, Some(3)),
            (TYPE_PRODUCE, DIRECTION_RIGHT, Some(3)),
            (TYPE_PRODUCE, DIRECTION_DOWN, Some(3)),
            (TYPE_NONE, 10, None),
        ]
    );

    let worker0 = pgs.get_unit(8).unwrap();
    let actions = worker0.get_unit_actions(&pgs, &utt, 10);
    let summary: Vec<(i32, i32, Option<usize>)> = actions
        .iter()
        .map(|a| (a.action_type, a.parameter, a.unit_type))
        .collect();
    assert_eq!(
        summary,
        vec![
            (TYPE_PRODUCE, DIRECTION_UP, Some(2)),
            (TYPE_PRODUCE, DIRECTION_DOWN, Some(2)),
            (TYPE_PRODUCE, DIRECTION_LEFT, Some(2)),
            (TYPE_MOVE, DIRECTION_UP, None),
            (TYPE_MOVE, DIRECTION_DOWN, None),
            (TYPE_MOVE, DIRECTION_LEFT, None),
            (TYPE_NONE, 10, None),
        ]
    );
}

#[test]
fn player_action_generator_matches_java_order() {
    let (pgs, utt) = load_bases_workers();
    let gs = GameState::new(pgs, utt);
    let mut pag = PlayerActionGenerator::new(&gs, 0, 10).expect("generator");
    assert_eq!(pag.get_size(), 28);
    let first = pag.get_next_action(None).expect("first action");
    assert_eq!(first.actions.len(), 2);
    let (u0, a0) = &first.actions[0];
    let (u1, a1) = &first.actions[1];
    assert_eq!(u0.id, 8);
    assert_eq!(a0.action_type, TYPE_PRODUCE);
    assert_eq!(a0.parameter, DIRECTION_UP);
    assert_eq!(
        first.actions[0].0.type_id,
        3,
        "worker unit type in the first pair"
    );
    assert_eq!(a0.unit_type, Some(2));
    assert_eq!(u1.id, 6);
    assert_eq!(a1.action_type, TYPE_NONE);
    assert_eq!(first.r.resources_used[0], 5);
}

#[test]
fn eta_matches_java_quirks() {
    let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
    let worker = Unit::new(0, 3, 1, 0, 0, 0);
    assert_eq!(UnitAction::none(7).eta(&worker, &utt), 7);
    assert_eq!(
        UnitAction::with_parameter(TYPE_MOVE, DIRECTION_UP).eta(&worker, &utt),
        10
    );
    assert_eq!(
        UnitAction::with_parameter(TYPE_HARVEST, DIRECTION_UP).eta(&worker, &utt),
        20
    );
    // Java uses moveTime for return actions, not returnTime.
    assert_eq!(
        UnitAction::with_parameter(TYPE_RETURN, DIRECTION_UP).eta(&worker, &utt),
        10
    );
    assert_eq!(
        UnitAction::with_unit_type(TYPE_PRODUCE, DIRECTION_UP, 1).eta(&worker, &utt),
        250
    );
}

fn simple_state() -> (PhysicalGameState, UnitTypeTable) {
    let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
    let mut pgs = PhysicalGameState::new(5, 5);
    pgs.add_player(Player::new(0, 5)).unwrap();
    pgs.add_player(Player::new(1, 5)).unwrap();
    (pgs, utt)
}

fn worker(player: i32, x: i32, y: i32) -> Unit {
    Unit::new(player, 3, 1, x, y, 0)
}

#[test]
fn execute_move_harvest_return_produce_attack() {
    let (mut pgs, utt) = simple_state();

    // Move
    let mut u = worker(0, 2, 2);
    UnitAction::with_parameter(TYPE_MOVE, DIRECTION_UP)
        .execute_on(&mut u, &mut pgs, &utt)
        .unwrap();
    assert_eq!((u.x, u.y), (2, 1));

    // Harvest
    let resource_slot;
    {
        let resource = Unit::new(-1, 0, 1, 1, 0, 20);
        resource_slot = resource.slot;
        pgs.add_unit(resource).unwrap();
    }
    let mut harvester = worker(0, 1, 1);
    UnitAction::with_parameter(TYPE_HARVEST, DIRECTION_UP)
        .execute_on(&mut harvester, &mut pgs, &utt)
        .unwrap();
    assert_eq!(harvester.resources, 1);
    assert_eq!(pgs.get_unit_by_slot(resource_slot).unwrap().resources, 19);

    // Return
    let base_slot;
    {
        let base = Unit::new(0, 1, 10, 2, 1, 0);
        base_slot = base.slot;
        pgs.add_unit(base).unwrap();
    }
    harvester.x = 2;
    harvester.y = 2;
    UnitAction::with_parameter(TYPE_RETURN, DIRECTION_UP)
        .execute_on(&mut harvester, &mut pgs, &utt)
        .unwrap();
    assert_eq!(harvester.resources, 0);
    assert_eq!(pgs.get_player(0).unwrap().resources, 6);

    // Produce
    let mut base = pgs.get_unit_by_slot(base_slot).unwrap().clone();
    let before_units = pgs.units.len();
    let before_resources = pgs.get_player(0).unwrap().resources;
    UnitAction::with_unit_type(TYPE_PRODUCE, DIRECTION_UP, 3)
        .execute_on(&mut base, &mut pgs, &utt)
        .unwrap();
    assert_eq!(pgs.units.len(), before_units + 1);
    assert_eq!(pgs.get_player(0).unwrap().resources, before_resources - 1);
    let produced = pgs.get_unit_at(2, 0).unwrap();
    assert_eq!(produced.player, 0);
    assert_eq!(produced.type_id, 3);
    assert_eq!(produced.hitpoints, 1);

    // Attack
    let target_slot;
    {
        let target = Unit::new(1, 3, 1, 1, 1, 0);
        target_slot = target.slot;
        pgs.add_unit(target).unwrap();
    }
    let mut attacker = worker(0, 0, 1);
    UnitAction::attack_location(1, 1)
        .execute_on(&mut attacker, &mut pgs, &utt)
        .unwrap();
    assert!(pgs.get_unit_by_slot(target_slot).is_none());
    assert_eq!(pgs.get_unit(attacker.id).is_some(), false); // attacker was detached
}

#[test]
fn resource_usage_matches_java() {
    let (pgs, utt) = simple_state();
    let u = worker(0, 2, 2);
    let move_up = UnitAction::with_parameter(TYPE_MOVE, DIRECTION_UP);
    let ru = move_up.resource_usage(&u, &pgs, &utt);
    assert_eq!(ru.positions_used, vec![2 + 1 * 5]);

    let produce = UnitAction::with_unit_type(TYPE_PRODUCE, DIRECTION_RIGHT, 3);
    let ru = produce.resource_usage(&u, &pgs, &utt);
    assert_eq!(ru.positions_used, vec![3 + 2 * 5]);
    assert_eq!(ru.resources_used[0], 1);
    assert_eq!(ru.resources_used[1], 0);
}

#[test]
fn player_action_from_vector_action() {
    let (mut pgs, utt) = simple_state();
    let u = worker(0, 2, 2);
    pgs.add_unit(u.clone()).unwrap();
    let gs = GameState::new(pgs, utt.clone());
    let vector = vec![vec![12, TYPE_MOVE, DIRECTION_UP, 0, 0, 0, 0, 0]];
    let pa = microrts::PlayerAction::from_vector_action(&vector, &gs, &utt, 0, 3);
    assert_eq!(pa.actions.len(), 1);
    assert_eq!(pa.actions[0].0.slot, u.slot);
    assert_eq!(pa.actions[0].1.action_type, TYPE_MOVE);
    assert_eq!(pa.actions[0].1.parameter, DIRECTION_UP);
}

#[test]
fn vector_action_decoding_matches_java() {
    let utt = UnitTypeTable::new(VERSION_ORIGINAL, 1);
    let u = worker(0, 3, 4);
    let attack = UnitAction::from_vector_action(&[0, TYPE_ATTACK_LOCATION, 0, 0, 0, 0, 0, 9], &utt, &u, 3);
    // center=1; 9%3=0 -> -1, 9/3=3 -> +2
    assert_eq!((attack.x, attack.y), (2, 6));
    let produce = UnitAction::from_vector_action(&[0, TYPE_PRODUCE, 0, 0, 0, 2, 3, 0], &utt, &u, 3);
    assert_eq!(produce.parameter, 2);
    assert_eq!(produce.unit_type, Some(3));
}
