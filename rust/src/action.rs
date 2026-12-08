use crate::{EngineError, PhysicalGameState, Result, Unit, UnitTypeId, UnitTypeTable};

pub const TYPE_NONE: i32 = 0;
pub const TYPE_MOVE: i32 = 1;
pub const TYPE_HARVEST: i32 = 2;
pub const TYPE_RETURN: i32 = 3;
pub const TYPE_PRODUCE: i32 = 4;
pub const TYPE_ATTACK_LOCATION: i32 = 5;

/// Cardinal movement directions, in Java's stable action order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Direction {
    Up = 0,
    Right = 1,
    Down = 2,
    Left = 3,
}

impl Direction {
    pub const ALL: [Self; 4] = [Self::Up, Self::Right, Self::Down, Self::Left];

    pub fn from_java(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Up),
            1 => Some(Self::Right),
            2 => Some(Self::Down),
            3 => Some(Self::Left),
            _ => None,
        }
    }

    pub fn java_value(self) -> i32 {
        self as i32
    }

    pub fn offset(self) -> (isize, isize) {
        match self {
            Self::Up => (0, -1),
            Self::Right => (1, 0),
            Self::Down => (0, 1),
            Self::Left => (-1, 0),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Up => "up",
            Self::Right => "right",
            Self::Down => "down",
            Self::Left => "left",
        }
    }
}

/// An action issued to one unit. The enum prevents invalid action/direction pairs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum UnitAction {
    None {
        duration: i32,
    },
    Move {
        direction: Direction,
    },
    Harvest {
        direction: Direction,
    },
    Return {
        direction: Direction,
    },
    Produce {
        direction: Direction,
        unit_type: UnitTypeId,
    },
    AttackLocation {
        x: usize,
        y: usize,
    },
}

impl UnitAction {
    pub fn action_type(&self) -> i32 {
        match self {
            Self::None { .. } => TYPE_NONE,
            Self::Move { .. } => TYPE_MOVE,
            Self::Harvest { .. } => TYPE_HARVEST,
            Self::Return { .. } => TYPE_RETURN,
            Self::Produce { .. } => TYPE_PRODUCE,
            Self::AttackLocation { .. } => TYPE_ATTACK_LOCATION,
        }
    }

    pub fn direction(&self) -> Option<Direction> {
        match self {
            Self::Move { direction }
            | Self::Harvest { direction }
            | Self::Return { direction }
            | Self::Produce { direction, .. } => Some(*direction),
            Self::None { .. } | Self::AttackLocation { .. } => None,
        }
    }

    pub fn eta(&self, unit: &Unit, unit_types: &UnitTypeTable) -> Result<i32> {
        if let Self::None { duration } = self {
            return Ok(*duration);
        }
        let unit_type = unit_types
            .unit_type(unit.unit_type)
            .ok_or_else(|| EngineError::new(format!("unknown unit type id {}", unit.unit_type)))?;
        Ok(match self {
            Self::None { .. } => unreachable!("NONE ETA returns before looking up a unit type"),
            Self::Move { .. } | Self::Return { .. } => unit_type.move_time,
            Self::Harvest { .. } => unit_type.harvest_time,
            Self::AttackLocation { .. } => unit_type.attack_time,
            Self::Produce { unit_type, .. } => {
                unit_types
                    .unit_type(*unit_type)
                    .ok_or_else(|| EngineError::new(format!("unknown unit type id {unit_type}")))?
                    .produce_time
            }
        })
    }

    pub fn resource_usage(
        &self,
        unit: &Unit,
        physical_state: &PhysicalGameState,
        unit_types: &UnitTypeTable,
    ) -> Result<crate::ResourceUsage> {
        use crate::ResourceUsage;

        let mut usage = ResourceUsage::default();
        if let Self::Move { direction } | Self::Produce { direction, .. } = self {
            let position = destination_position(unit, *direction, physical_state.width())?;
            usage.positions_used.push(position);
        }
        if let Self::Produce { unit_type, .. } = self {
            let player = usize::try_from(unit.player)
                .map_err(|_| EngineError::new("neutral units cannot produce units"))?;
            let cost = unit_types
                .unit_type(*unit_type)
                .ok_or_else(|| EngineError::new(format!("unknown unit type id {unit_type}")))?
                .cost;
            let used = usage.resources_used.get_mut(player).ok_or_else(|| {
                EngineError::new(format!(
                    "player {player} is outside the two-player rules table"
                ))
            })?;
            *used = cost;
        }
        Ok(usage)
    }

    pub(crate) fn destination(
        unit: &Unit,
        direction: Direction,
        width: usize,
        height: usize,
    ) -> Option<(usize, usize)> {
        let (dx, dy) = direction.offset();
        let x = (unit.x as isize).checked_add(dx)?;
        let y = (unit.y as isize).checked_add(dy)?;
        if x < 0 || y < 0 || x >= width as isize || y >= height as isize {
            return None;
        }
        Some((x as usize, y as usize))
    }
}

fn destination_position(unit: &Unit, direction: Direction, width: usize) -> Result<i32> {
    let (dx, dy) = direction.offset();
    let x = unit.x as i64 + dx as i64;
    let y = unit.y as i64 + dy as i64;
    let position = x + y * width as i64;
    i32::try_from(position)
        .map_err(|_| EngineError::new("action destination does not fit the Java position range"))
}
