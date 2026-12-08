use microrts_core::{
    Direction, GameState, PhysicalGameState, Player, Unit, UnitAction, UnitTypeTable,
};

#[test]
fn legal_unit_actions_match_java_types_parameters_and_order() {
    let unit_types = UnitTypeTable::new();
    let mut pgs = PhysicalGameState::new(6, 6).unwrap();
    pgs.add_player(Player::new(0, 10)).unwrap();
    pgs.add_player(Player::new(1, 0)).unwrap();
    pgs.add_unit(Unit::new(0, -1, unit_types.unit_type(0).unwrap(), 2, 1, 20))
        .unwrap();
    pgs.add_unit(Unit::new(1, 0, unit_types.unit_type(1).unwrap(), 0, 1, 0))
        .unwrap();
    pgs.add_unit(Unit::new(2, 0, unit_types.unit_type(3).unwrap(), 1, 1, 0))
        .unwrap();
    pgs.add_unit(Unit::new(3, 1, unit_types.unit_type(3).unwrap(), 1, 2, 0))
        .unwrap();
    pgs.add_unit(Unit::new(4, 0, unit_types.unit_type(6).unwrap(), 4, 4, 0))
        .unwrap();
    pgs.add_unit(Unit::new(5, 1, unit_types.unit_type(3).unwrap(), 4, 1, 0))
        .unwrap();
    let mut state = GameState::new(pgs, unit_types);

    for row in include_str!("fixtures/java_unit_actions.csv").lines() {
        let (name, expected) = row.split_once('|').unwrap();
        let (unit_id, carrying) = match name {
            "worker-empty" => (2, 0),
            "ranged" => (4, 0),
            "worker-carrying" => (2, 1),
            _ => panic!("unknown fixture action set {name}"),
        };
        if unit_id == 2 {
            state
                .physical_game_state_mut()
                .unit_mut(unit_id)
                .unwrap()
                .resources = carrying;
        }
        let actual = state
            .legal_unit_actions(unit_id, 10)
            .unwrap()
            .iter()
            .map(action_signature)
            .collect::<Vec<_>>()
            .join(";");
        assert_eq!(actual, expected, "action list {name}");
    }
}

fn action_signature(action: &UnitAction) -> String {
    let (arg1, arg2, unit_type) = match action {
        UnitAction::None { duration } => (*duration, -1, -1),
        UnitAction::Move { direction }
        | UnitAction::Harvest { direction }
        | UnitAction::Return { direction } => (direction.java_value(), -1, -1),
        UnitAction::Produce {
            direction,
            unit_type,
        } => (direction.java_value(), -1, *unit_type as i32),
        UnitAction::AttackLocation { x, y } => (*x as i32, *y as i32, -1),
    };
    format!("{},{},{},{}", action.action_type(), arg1, arg2, unit_type)
}

#[test]
fn direction_ids_remain_the_java_cardinal_order() {
    assert_eq!(
        [
            Direction::Up.java_value(),
            Direction::Right.java_value(),
            Direction::Down.java_value(),
            Direction::Left.java_value(),
        ],
        [0, 1, 2, 3]
    );
}
