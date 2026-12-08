use microrts_core::{
    AStarPathFinder, Direction, GameState, PathFinder, PhysicalGameState, Player, ResourceUsage,
    Unit, UnitTypeTable, TERRAIN_WALL,
};

#[test]
fn astar_distances_and_first_actions_match_old_java_tie_breaks() {
    let unit_types = UnitTypeTable::new();
    let worker = unit_types.unit_type_by_name("Worker").unwrap();
    let mut pgs = PhysicalGameState::new(5, 5).unwrap();
    pgs.add_player(Player::new(0, 0)).unwrap();
    pgs.add_player(Player::new(1, 0)).unwrap();
    for y in 0..5 {
        if y != 1 {
            pgs.set_terrain(2, y, TERRAIN_WALL).unwrap();
        }
    }
    pgs.add_unit(Unit::new(0, 0, worker, 0, 2, 0)).unwrap();
    let mut state = GameState::new(pgs, unit_types);
    let mut finder = AStarPathFinder::default();

    for (line_number, line) in include_str!("fixtures/java_astar_paths.csv")
        .lines()
        .enumerate()
    {
        let fields: Vec<_> = line.split(',').collect();
        assert_eq!(fields.len(), 7, "invalid reference row {}", line_number + 1);
        let start_x = fields[0].parse::<usize>().unwrap();
        let start_y = fields[1].parse::<usize>().unwrap();
        let target = fields[2].parse::<usize>().unwrap();
        let range = fields[3].parse::<i32>().unwrap();
        let reserved = fields[4].parse::<i32>().unwrap() == 1;
        let expected_distance = fields[5].parse::<i32>().unwrap();
        let expected_direction = fields[6].parse::<i32>().unwrap();

        let start = state.physical_game_state_mut().unit_mut(0).unwrap();
        start.x = start_x;
        start.y = start_y;
        let mut usage = ResourceUsage::default();
        if reserved {
            usage.positions_used.push(7);
        }
        let usage = reserved.then_some(&usage);

        let distance = finder.find_distance_to_position_in_range(0, target, range, &state, usage);
        let actual_distance = distance.map(|distance| distance as i32).unwrap_or(-1);
        assert_eq!(
            actual_distance,
            expected_distance,
            "distance row {}",
            line_number + 1
        );

        let action = finder.find_path_to_position_in_range(0, target, range, &state, usage);
        let actual_direction = action
            .and_then(|action| action.direction())
            .map(Direction::java_value)
            .unwrap_or(-1);
        assert_eq!(
            actual_direction,
            expected_direction,
            "first action row {}",
            line_number + 1
        );
    }
}
