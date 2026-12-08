use microrts_core::{
    Direction, GameState, PhysicalGameState, Player, PlayerAction, Unit, UnitAction, UnitTypeTable,
};

fn issue(state: &mut GameState, unit_id: u64, action: UnitAction, snapshots: &mut Vec<String>) {
    let mut player_action = PlayerAction::new();
    player_action.add_unit_action(unit_id, action);
    state.issue_safe(&mut player_action).unwrap();
    snapshots.push(state.canonical_snapshot());
}

fn cycle_to(state: &mut GameState, target_time: i32, snapshots: &mut Vec<String>) {
    while state.time() < target_time {
        state.cycle().unwrap();
        snapshots.push(state.canonical_snapshot());
    }
}

#[test]
fn deterministic_rules_match_java_frame_by_frame() {
    let unit_types = UnitTypeTable::new();
    let mut physical_state = PhysicalGameState::new(4, 3).unwrap();
    physical_state.add_player(Player::new(0, 10)).unwrap();
    physical_state.add_player(Player::new(1, 0)).unwrap();

    let resource_type = unit_types.unit_type_by_name("Resource").unwrap();
    let base_type = unit_types.unit_type_by_name("Base").unwrap();
    let worker_type = unit_types.unit_type_by_name("Worker").unwrap();
    physical_state
        .add_unit(Unit::new(0, -1, resource_type, 2, 1, 2))
        .unwrap();
    physical_state
        .add_unit(Unit::new(1, 0, base_type, 0, 1, 0))
        .unwrap();
    physical_state
        .add_unit(Unit::new(2, 0, worker_type, 1, 1, 0))
        .unwrap();
    physical_state
        .add_unit(Unit::new(3, 1, worker_type, 3, 1, 0))
        .unwrap();

    let mut state = GameState::new(physical_state, unit_types);
    let mut snapshots = vec![state.canonical_snapshot()];

    issue(
        &mut state,
        2,
        UnitAction::Harvest {
            direction: Direction::Right,
        },
        &mut snapshots,
    );
    cycle_to(&mut state, 20, &mut snapshots);
    issue(
        &mut state,
        2,
        UnitAction::Return {
            direction: Direction::Left,
        },
        &mut snapshots,
    );
    cycle_to(&mut state, 30, &mut snapshots);
    issue(
        &mut state,
        2,
        UnitAction::Produce {
            direction: Direction::Up,
            unit_type: 1,
        },
        &mut snapshots,
    );
    cycle_to(&mut state, 280, &mut snapshots);
    issue(
        &mut state,
        2,
        UnitAction::Harvest {
            direction: Direction::Right,
        },
        &mut snapshots,
    );
    cycle_to(&mut state, 300, &mut snapshots);
    issue(
        &mut state,
        2,
        UnitAction::Return {
            direction: Direction::Left,
        },
        &mut snapshots,
    );
    cycle_to(&mut state, 310, &mut snapshots);
    issue(
        &mut state,
        3,
        UnitAction::Move {
            direction: Direction::Left,
        },
        &mut snapshots,
    );
    cycle_to(&mut state, 320, &mut snapshots);
    issue(
        &mut state,
        2,
        UnitAction::AttackLocation { x: 2, y: 1 },
        &mut snapshots,
    );
    cycle_to(&mut state, 325, &mut snapshots);

    let expected: Vec<_> = include_str!("fixtures/java_v1_replay.snap")
        .lines()
        .collect();
    assert_eq!(snapshots.len(), expected.len());
    for (index, (actual, expected)) in snapshots.iter().zip(expected).enumerate() {
        assert_eq!(actual, expected, "state diverged at snapshot {index}");
    }
}
