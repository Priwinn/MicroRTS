use microrts::action::ResourceUsage;
use microrts::pathfinding::{
    AStarPathFinder, BfsPathFinder, FloodFillPathFinder, GreedyPathFinder, OldAStarPathFinder,
    PathFinder,
};
use microrts::pgs::TERRAIN_WALL;
use microrts::units::{Unit, UnitTypeTable};
use microrts::{GameState, PhysicalGameState, Player};

fn path_state() -> GameState {
    let utt = UnitTypeTable::new(1, 1);
    let worker = utt.get_unit_type_by_name("Worker").unwrap();
    let mut pgs = PhysicalGameState::new(5, 5);
    pgs.add_player(Player::new(0, 0)).unwrap();
    pgs.add_player(Player::new(1, 0)).unwrap();
    for y in 0..5 {
        if y != 1 {
            pgs.set_terrain(2, y, TERRAIN_WALL);
        }
    }
    pgs.add_unit(Unit::with_id(0, 0, worker.id as usize, worker.hp, 0, 2, 0))
        .unwrap();
    GameState::new(pgs, utt)
}

#[test]
fn astar_distances_and_first_actions_match_java_tie_breaks() {
    let mut state = path_state();
    let mut finder = AStarPathFinder::default();

    for (line_number, line) in include_str!("fixtures/java_astar_paths.csv")
        .lines()
        .enumerate()
    {
        let fields: Vec<_> = line.split(',').collect();
        assert_eq!(fields.len(), 7, "invalid reference row {}", line_number + 1);
        let start_x = fields[0].parse::<i32>().unwrap();
        let start_y = fields[1].parse::<i32>().unwrap();
        let target = fields[2].parse::<usize>().unwrap();
        let range = fields[3].parse::<i32>().unwrap();
        let reserved = fields[4].parse::<i32>().unwrap() == 1;
        let expected_distance = fields[5].parse::<i32>().unwrap();
        let expected_direction = fields[6].parse::<i32>().unwrap();

        {
            let unit = &mut state.pgs_mut().units[0];
            unit.x = start_x;
            unit.y = start_y;
        }
        let mut usage = ResourceUsage::default();
        if reserved {
            usage.positions_used.push(7);
        }
        let usage = reserved.then_some(&usage);
        let unit = state.pgs().units[0].clone();

        let distance =
            finder.find_distance_to_position_in_range(&unit, target, range, &state, usage);
        let actual_distance = distance.map(|d| d as i32).unwrap_or(-1);
        assert_eq!(
            actual_distance,
            expected_distance,
            "distance row {}",
            line_number + 1
        );

        let action = finder.find_path_to_position_in_range(&unit, target, range, &state, usage);
        let actual_direction = action.map(|a| a.parameter).unwrap_or(-1);
        assert_eq!(
            actual_direction,
            expected_direction,
            "first action row {}",
            line_number + 1
        );
    }
}

#[test]
fn bfs_and_astar_agree_on_a_corridor() {
    let state = path_state();
    let unit = state.pgs().units[0].clone();
    let target = 4 + 2 * state.pgs().width() as usize;
    let mut astar = AStarPathFinder::default();
    let mut bfs = BfsPathFinder::default();
    assert_eq!(
        astar.find_distance_to_position_in_range(&unit, target, 0, &state, None),
        Some(6)
    );
    assert!(astar.find_path(&unit, target, &state, None).is_some());
    assert!(bfs.find_path(&unit, target, &state, None).is_some());
}

#[test]
fn all_pathfinder_variants_find_the_corridor() {
    let state = path_state();
    let unit = state.pgs().units[0].clone();
    let target = 4 + 2 * state.pgs().width() as usize;
    let mut greedy = GreedyPathFinder;
    let mut flood = FloodFillPathFinder::default();
    let mut old_astar = OldAStarPathFinder::default();
    assert!(greedy.find_path(&unit, target, &state, None).is_some());
    assert!(flood.find_path(&unit, target, &state, None).is_some());
    assert!(old_astar.find_path(&unit, target, &state, None).is_some());
}

#[test]
fn resource_usage_blocks_reserved_cells() {
    let state = path_state();
    let unit = state.pgs().units[0].clone();
    let target = 4 + 2 * state.pgs().width() as usize;
    let mut usage = ResourceUsage::default();
    usage
        .positions_used
        .push((2 + state.pgs().width()) as usize);
    let mut finder = AStarPathFinder::default();
    assert_eq!(finder.find_path(&unit, target, &state, Some(&usage)), None);
}
