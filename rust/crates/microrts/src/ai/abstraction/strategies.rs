//! Standard abstraction strategies (`WorkerRush`, `LightRush`, defenses, ...).
//!
//! These are strategic ports: they follow the Java decision logic, but use the
//! Rust stable-slot action layer and seeded randomness. They are not intended to
//! reproduce Java's unseeded RNG stream bit-for-bit.

use crate::ai::abstraction::AbstractionLayerAI;
use crate::ai::{ParameterSpecification, AI};
use crate::error::Result;
use crate::pathfinding::PathFinderKind;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};
use crate::PlayerAction;

#[derive(Clone, Copy, Debug)]
struct RushConfig {
    combat_type: Option<&'static str>,
    worker_limit: Option<usize>,
    train_workers_forever: bool,
    build_barracks: bool,
    harvest_workers: Option<usize>,
    extra_workers_attack: bool,
    defend: bool,
}

impl RushConfig {
    const WORKER_RUSH: Self = Self {
        combat_type: None,
        worker_limit: None,
        train_workers_forever: true,
        build_barracks: false,
        harvest_workers: Some(1),
        extra_workers_attack: true,
        defend: false,
    };
    const LIGHT_RUSH: Self = Self {
        combat_type: Some("Light"),
        worker_limit: Some(1),
        train_workers_forever: false,
        build_barracks: true,
        harvest_workers: None,
        extra_workers_attack: false,
        defend: false,
    };
    const HEAVY_RUSH: Self = Self {
        combat_type: Some("Heavy"),
        ..Self::LIGHT_RUSH
    };
    const RANGED_RUSH: Self = Self {
        combat_type: Some("Ranged"),
        ..Self::LIGHT_RUSH
    };
    const WORKER_DEFENSE: Self = Self {
        combat_type: None,
        worker_limit: None,
        train_workers_forever: true,
        build_barracks: false,
        harvest_workers: Some(1),
        extra_workers_attack: true,
        defend: true,
    };
    const LIGHT_DEFENSE: Self = Self {
        combat_type: Some("Light"),
        worker_limit: Some(1),
        train_workers_forever: false,
        build_barracks: true,
        harvest_workers: None,
        extra_workers_attack: false,
        defend: true,
    };
    const HEAVY_DEFENSE: Self = Self {
        combat_type: Some("Heavy"),
        ..Self::LIGHT_DEFENSE
    };
    const RANGED_DEFENSE: Self = Self {
        combat_type: Some("Ranged"),
        ..Self::LIGHT_DEFENSE
    };
}

pub struct RushAI {
    layer: AbstractionLayerAI,
    utt: UnitTypeTable,
    kind: PathFinderKind,
    worker_type: UnitTypeId,
    base_type: UnitTypeId,
    barracks_type: UnitTypeId,
    combat_type: Option<UnitTypeId>,
    config: RushConfig,
    name: &'static str,
}

impl RushAI {
    fn new(
        utt: UnitTypeTable,
        kind: PathFinderKind,
        config: RushConfig,
        name: &'static str,
    ) -> Self {
        let worker_type = utt.index_of_name("Worker").unwrap_or(0);
        let base_type = utt.index_of_name("Base").unwrap_or(0);
        let barracks_type = utt.index_of_name("Barracks").unwrap_or(0);
        let combat_type = config.combat_type.and_then(|name| utt.index_of_name(name));
        Self {
            layer: AbstractionLayerAI::from_boxed(kind.make()),
            utt,
            kind,
            worker_type,
            base_type,
            barracks_type,
            combat_type,
            config,
            name,
        }
    }

    pub fn worker_rush(utt: UnitTypeTable) -> Self {
        Self::new(
            utt,
            PathFinderKind::AStar,
            RushConfig::WORKER_RUSH,
            "WorkerRush",
        )
    }
    pub fn light_rush(utt: UnitTypeTable) -> Self {
        Self::new(
            utt,
            PathFinderKind::AStar,
            RushConfig::LIGHT_RUSH,
            "LightRush",
        )
    }
    pub fn heavy_rush(utt: UnitTypeTable) -> Self {
        Self::new(
            utt,
            PathFinderKind::AStar,
            RushConfig::HEAVY_RUSH,
            "HeavyRush",
        )
    }
    pub fn ranged_rush(utt: UnitTypeTable) -> Self {
        Self::new(
            utt,
            PathFinderKind::AStar,
            RushConfig::RANGED_RUSH,
            "RangedRush",
        )
    }
    pub fn worker_defense(utt: UnitTypeTable) -> Self {
        Self::new(
            utt,
            PathFinderKind::AStar,
            RushConfig::WORKER_DEFENSE,
            "WorkerDefense",
        )
    }
    pub fn light_defense(utt: UnitTypeTable) -> Self {
        Self::new(
            utt,
            PathFinderKind::AStar,
            RushConfig::LIGHT_DEFENSE,
            "LightDefense",
        )
    }
    pub fn heavy_defense(utt: UnitTypeTable) -> Self {
        Self::new(
            utt,
            PathFinderKind::AStar,
            RushConfig::HEAVY_DEFENSE,
            "HeavyDefense",
        )
    }
    pub fn ranged_defense(utt: UnitTypeTable) -> Self {
        Self::new(
            utt,
            PathFinderKind::AStar,
            RushConfig::RANGED_DEFENSE,
            "RangedDefense",
        )
    }

    fn count_type(&self, gs: &GameState, player: i32, type_id: UnitTypeId) -> usize {
        gs.pgs()
            .units
            .iter()
            .filter(|u| u.player == player && u.type_id == type_id)
            .count()
    }

    fn closest_enemy<'a>(&self, gs: &'a GameState, unit: &Unit, player: i32) -> Option<&'a Unit> {
        let mut closest = None;
        let mut distance = 0;
        for other in &gs.pgs().units {
            if other.player < 0 || other.player == player {
                continue;
            }
            let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            if closest.is_none() || d < distance {
                closest = Some(other);
                distance = d;
            }
        }
        closest
    }

    fn closest_resource<'a>(&self, gs: &'a GameState, unit: &Unit) -> Option<&'a Unit> {
        let mut closest = None;
        let mut distance = 0;
        for other in &gs.pgs().units {
            if !self
                .utt
                .get_unit_type(other.type_id)
                .is_some_and(|t| t.is_resource)
            {
                continue;
            }
            let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            if closest.is_none() || d < distance {
                closest = Some(other);
                distance = d;
            }
        }
        closest
    }

    fn closest_base<'a>(&self, gs: &'a GameState, unit: &Unit, player: i32) -> Option<&'a Unit> {
        let mut closest = None;
        let mut distance = 0;
        for other in &gs.pgs().units {
            if other.player != player {
                continue;
            }
            let is_stockpile = self
                .utt
                .get_unit_type(other.type_id)
                .is_some_and(|t| t.is_stockpile);
            if !is_stockpile {
                continue;
            }
            let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            if closest.is_none() || d < distance {
                closest = Some(other);
                distance = d;
            }
        }
        closest
    }

    fn base_behavior(&mut self, gs: &GameState, player: i32, unit: &Unit) {
        let workers = self.count_type(gs, player, self.worker_type);
        let should_train = if self.config.train_workers_forever {
            true
        } else {
            workers < self.config.worker_limit.unwrap_or(1)
        };
        if should_train
            && gs
                .get_player(player)
                .is_some_and(|p| p.resources >= self.worker_cost())
        {
            self.layer.train(unit, self.worker_type);
        }
    }

    fn barracks_behavior(&mut self, gs: &GameState, player: i32, unit: &Unit) {
        let Some(combat_type) = self.combat_type else {
            return;
        };
        let cost = self
            .utt
            .get_unit_type(combat_type)
            .map(|t| t.cost)
            .unwrap_or(i32::MAX);
        if gs.get_player(player).is_some_and(|p| p.resources >= cost) {
            self.layer.train(unit, combat_type);
        }
    }

    fn combat_behavior(&mut self, gs: &GameState, player: i32, unit: &Unit) {
        let Some(enemy) = self.closest_enemy(gs, unit, player) else {
            self.layer.idle(unit);
            return;
        };
        if !self.config.defend {
            self.layer.attack(unit, enemy.slot);
            return;
        }
        let distance = (enemy.x - unit.x).abs() + (enemy.y - unit.y).abs();
        // Java initializes `mybase` to 0, so a unit with no owned base treats
        // itself as being at the base (and therefore in defensive range).
        let base_distance = gs
            .pgs()
            .units
            .iter()
            .filter(|u| u.player == player && u.type_id == self.base_type)
            .map(|base| (base.x - unit.x).abs() + (base.y - unit.y).abs())
            .min()
            .unwrap_or(0);
        if distance < gs.pgs().height() / 2 || base_distance < gs.pgs().height() / 2 {
            self.layer.attack(unit, enemy.slot);
        } else {
            self.layer.idle(unit);
        }
    }

    fn workers_behavior(&mut self, gs: &GameState, player: i32, workers: &[Unit]) {
        if workers.is_empty() {
            return;
        }
        let nbases = self.count_type(gs, player, self.base_type);
        let nbarracks = self.count_type(gs, player, self.barracks_type);
        let mut free: Vec<Unit> = workers.to_vec();
        let mut reserved = Vec::new();
        let mut resources_used = 0;
        let resources = gs.get_player(player).map(|p| p.resources).unwrap_or(0);
        let base_cost = self
            .utt
            .get_unit_type(self.base_type)
            .map(|t| t.cost)
            .unwrap_or(i32::MAX);
        let barracks_cost = self
            .utt
            .get_unit_type(self.barracks_type)
            .map(|t| t.cost)
            .unwrap_or(i32::MAX);

        if nbases == 0 && !free.is_empty() && resources >= base_cost + resources_used {
            let unit = free.remove(0);
            self.layer.build_if_not_already_building(
                &unit,
                self.base_type,
                unit.x,
                unit.y,
                &mut reserved,
                gs.pgs(),
            );
            resources_used += base_cost;
        }
        if self.config.build_barracks
            && nbarracks == 0
            && !free.is_empty()
            && resources >= barracks_cost + resources_used
        {
            let unit = free.remove(0);
            self.layer.build_if_not_already_building(
                &unit,
                self.barracks_type,
                unit.x,
                unit.y,
                &mut reserved,
                gs.pgs(),
            );
        }

        let harvest_limit = self
            .config
            .harvest_workers
            .unwrap_or(free.len())
            .min(free.len());
        for unit in free.iter().take(harvest_limit) {
            let base = self.closest_base(gs, unit, player);
            let resource = self.closest_resource(gs, unit);
            if unit.resources > 0 {
                if let Some(base) = base {
                    self.layer.harvest(unit, None, Some(base.slot));
                }
            } else if let (Some(resource), Some(base)) = (resource, base) {
                self.layer
                    .harvest(unit, Some(resource.slot), Some(base.slot));
            }
        }
        if self.config.extra_workers_attack {
            for unit in free.iter().skip(harvest_limit) {
                self.combat_behavior(gs, player, unit);
            }
        }
    }

    fn worker_cost(&self) -> i32 {
        self.utt
            .get_unit_type(self.worker_type)
            .map(|t| t.cost)
            .unwrap_or(i32::MAX)
    }
}

impl AI for RushAI {
    fn reset(&mut self) {
        self.layer.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.utt = utt.clone();
        self.worker_type = self.utt.index_of_name("Worker").unwrap_or(0);
        self.base_type = self.utt.index_of_name("Base").unwrap_or(0);
        self.barracks_type = self.utt.index_of_name("Barracks").unwrap_or(0);
        self.combat_type = self
            .config
            .combat_type
            .and_then(|name| self.utt.index_of_name(name));
        self.layer.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let units = gs.pgs().units.clone();
        for unit in &units {
            if unit.player != player || gs.get_action_assignment(unit).is_some() {
                continue;
            }
            if unit.type_id == self.base_type {
                self.base_behavior(gs, player, unit);
            } else if unit.type_id == self.barracks_type {
                self.barracks_behavior(gs, player, unit);
            }
        }
        for unit in &units {
            if unit.player != player || gs.get_action_assignment(unit).is_some() {
                continue;
            }
            if unit.type_id == self.worker_type {
                continue;
            }
            let is_combat = self
                .utt
                .get_unit_type(unit.type_id)
                .is_some_and(|t| t.can_attack && !t.can_harvest);
            if is_combat {
                self.combat_behavior(gs, player, unit);
            }
        }
        let workers: Vec<Unit> = units
            .iter()
            .filter(|u| u.player == player && u.type_id == self.worker_type)
            .cloned()
            .collect();
        self.workers_behavior(gs, player, &workers);
        Ok(self.layer.translate_actions(player, gs))
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            layer: AbstractionLayerAI::from_boxed(self.kind.make()),
            utt: self.utt.clone(),
            kind: self.kind,
            worker_type: self.worker_type,
            base_type: self.base_type,
            barracks_type: self.barracks_type,
            combat_type: self.combat_type,
            config: self.config,
            name: self.name,
        })
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![ParameterSpecification::new(
            "PathFinding",
            crate::ai::ParameterType::String,
            crate::ai::ParameterValue::String(format!("{:?}", self.kind)),
        )]
    }
}

macro_rules! rush_wrapper {
    ($name:ident, $factory:ident) => {
        pub struct $name {
            inner: RushAI,
        }

        impl $name {
            pub fn new(utt: UnitTypeTable) -> Self {
                Self {
                    inner: RushAI::$factory(utt),
                }
            }
        }

        impl AI for $name {
            fn reset(&mut self) {
                self.inner.reset();
            }
            fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
                self.inner.reset_with_utt(utt);
            }
            fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
                self.inner.get_action(player, gs)
            }
            fn clone_box(&self) -> Box<dyn AI> {
                Box::new(Self {
                    inner: self.inner.clone_ai(),
                })
            }
            fn name(&self) -> &'static str {
                self.inner.name()
            }
            fn get_parameters(&self) -> Vec<ParameterSpecification> {
                self.inner.get_parameters()
            }
        }
    };
}

rush_wrapper!(WorkerRush, worker_rush);
rush_wrapper!(LightRush, light_rush);
rush_wrapper!(HeavyRush, heavy_rush);
rush_wrapper!(RangedRush, ranged_rush);
rush_wrapper!(WorkerDefense, worker_defense);
rush_wrapper!(LightDefense, light_defense);
rush_wrapper!(HeavyDefense, heavy_defense);
rush_wrapper!(RangedDefense, ranged_defense);

#[derive(Clone, Copy, Debug)]
enum EconomyKind {
    EconomyRush,
    Simple,
    Military,
    Burster,
    Deterministic,
}

impl EconomyKind {
    fn worker_limit(self, bases: usize, barracks: usize) -> usize {
        match self {
            EconomyKind::EconomyRush => 4 + bases,
            EconomyKind::Simple => 3 * bases.max(1),
            EconomyKind::Military => {
                if barracks == 0 {
                    4
                } else {
                    8 * bases.max(1)
                }
            }
            EconomyKind::Burster => 6 * bases.max(1),
            EconomyKind::Deterministic => {
                if barracks == 0 {
                    4
                } else {
                    6 * bases.max(1)
                }
            }
        }
    }

    fn deterministic(self) -> bool {
        matches!(self, EconomyKind::Deterministic)
    }
}

pub struct EconomyAI {
    layer: AbstractionLayerAI,
    utt: UnitTypeTable,
    kind: PathFinderKind,
    economy: EconomyKind,
    worker_type: UnitTypeId,
    base_type: UnitTypeId,
    barracks_type: UnitTypeId,
    light_type: Option<UnitTypeId>,
    ranged_type: Option<UnitTypeId>,
    heavy_type: Option<UnitTypeId>,
    rng: crate::rng::JavaRandom,
    name: &'static str,
}

impl EconomyAI {
    fn new(utt: UnitTypeTable, kind: EconomyKind, name: &'static str) -> Self {
        let worker_type = utt.index_of_name("Worker").unwrap_or(0);
        let base_type = utt.index_of_name("Base").unwrap_or(0);
        let barracks_type = utt.index_of_name("Barracks").unwrap_or(0);
        let light_type = utt.index_of_name("Light");
        let ranged_type = utt.index_of_name("Ranged");
        let heavy_type = utt.index_of_name("Heavy");
        Self {
            layer: AbstractionLayerAI::from_boxed(PathFinderKind::AStar.make()),
            utt,
            kind: PathFinderKind::AStar,
            economy: kind,
            worker_type,
            base_type,
            barracks_type,
            light_type,
            ranged_type,
            heavy_type,
            rng: crate::rng::JavaRandom::new(0),
            name,
        }
    }

    pub fn economy_rush(utt: UnitTypeTable) -> Self {
        Self::new(utt, EconomyKind::EconomyRush, "EconomyRush")
    }
    pub fn simple_economy_rush(utt: UnitTypeTable) -> Self {
        Self::new(utt, EconomyKind::Simple, "SimpleEconomyRush")
    }
    pub fn economy_military_rush(utt: UnitTypeTable) -> Self {
        Self::new(utt, EconomyKind::Military, "EconomyMilitaryRush")
    }
    pub fn economy_rush_burster(utt: UnitTypeTable) -> Self {
        Self::new(utt, EconomyKind::Burster, "EconomyRushBurster")
    }
    pub fn emr_deterministico(utt: UnitTypeTable) -> Self {
        Self::new(utt, EconomyKind::Deterministic, "EMRDeterministico")
    }

    fn count(&self, gs: &GameState, player: i32, type_id: UnitTypeId) -> usize {
        gs.pgs()
            .units
            .iter()
            .filter(|u| u.player == player && u.type_id == type_id)
            .count()
    }

    fn cost(&self, type_id: UnitTypeId) -> i32 {
        self.utt
            .get_unit_type(type_id)
            .map(|t| t.cost)
            .unwrap_or(i32::MAX)
    }

    fn base_behavior(&mut self, gs: &GameState, player: i32, unit: &Unit) {
        let bases = self.count(gs, player, self.base_type).max(1);
        let barracks = self.count(gs, player, self.barracks_type);
        let limit = self.economy.worker_limit(bases, barracks);
        let workers = self.count(gs, player, self.worker_type);
        if workers < limit
            && gs
                .get_player(player)
                .is_some_and(|p| p.resources >= self.cost(self.worker_type))
        {
            self.layer.train(unit, self.worker_type);
        }
    }

    fn barracks_behavior(&mut self, gs: &GameState, player: i32, unit: &Unit) {
        let Some(light) = self.light_type else {
            return;
        };
        let Some(ranged) = self.ranged_type else {
            return;
        };
        let Some(heavy) = self.heavy_type else {
            return;
        };
        let n_light = self.count(gs, player, light);
        let n_ranged = self.count(gs, player, ranged);
        let n_heavy = self.count(gs, player, heavy);
        let resources = gs.get_player(player).map(|p| p.resources).unwrap_or(0);
        let choice = if n_light == 0 {
            light
        } else if n_ranged == 0 {
            ranged
        } else if n_heavy == 0 {
            heavy
        } else if self.economy.deterministic() {
            [light, ranged, heavy][(n_light + n_ranged + n_heavy) % 3]
        } else {
            [light, ranged, heavy][self.rng.next_int(3) as usize]
        };
        if resources >= self.cost(choice) {
            self.layer.train(unit, choice);
        }
    }

    fn combat_behavior(&mut self, gs: &GameState, player: i32, unit: &Unit) {
        let mut closest = None;
        let mut distance = 0;
        for other in &gs.pgs().units {
            if other.player < 0 || other.player == player {
                continue;
            }
            let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
            if closest.is_none() || d < distance {
                closest = Some(other);
                distance = d;
            }
        }
        if let Some(enemy) = closest {
            self.layer.attack(unit, enemy.slot);
        }
    }

    fn workers_behavior(&mut self, gs: &GameState, player: i32, workers: &[Unit]) {
        if workers.is_empty() {
            return;
        }
        let bases = self.count(gs, player, self.base_type);
        let barracks = self.count(gs, player, self.barracks_type);
        let mut free = workers.to_vec();
        let mut reserved = Vec::new();
        let resources = gs.get_player(player).map(|p| p.resources).unwrap_or(0);
        let base_cost = self.cost(self.base_type);
        let barracks_cost = self.cost(self.barracks_type);

        if bases == 0 && !free.is_empty() && resources >= base_cost {
            let unit = free.remove(0);
            self.layer.build_if_not_already_building(
                &unit,
                self.base_type,
                unit.x,
                unit.y,
                &mut reserved,
                gs.pgs(),
            );
        }
        if barracks == 0 && !free.is_empty() && resources >= barracks_cost {
            let unit = free.remove(0);
            self.layer.build_if_not_already_building(
                &unit,
                self.barracks_type,
                unit.x,
                unit.y,
                &mut reserved,
                gs.pgs(),
            );
        }

        for unit in &free {
            let mut closest_base = None;
            let mut base_distance = 0;
            let mut closest_resource = None;
            let mut resource_distance = 0;
            for other in &gs.pgs().units {
                if other.player == player
                    && self
                        .utt
                        .get_unit_type(other.type_id)
                        .is_some_and(|t| t.is_stockpile)
                {
                    let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                    if closest_base.is_none() || d < base_distance {
                        closest_base = Some(other);
                        base_distance = d;
                    }
                }
                if self
                    .utt
                    .get_unit_type(other.type_id)
                    .is_some_and(|t| t.is_resource)
                {
                    let d = (other.x - unit.x).abs() + (other.y - unit.y).abs();
                    if closest_resource.is_none() || d < resource_distance {
                        closest_resource = Some(other);
                        resource_distance = d;
                    }
                }
            }
            if unit.resources > 0 {
                if let Some(base) = closest_base {
                    self.layer.harvest(unit, None, Some(base.slot));
                }
            } else if let (Some(resource), Some(base)) = (closest_resource, closest_base) {
                self.layer
                    .harvest(unit, Some(resource.slot), Some(base.slot));
            } else {
                self.combat_behavior(gs, player, unit);
            }
        }
    }
}

impl AI for EconomyAI {
    fn reset(&mut self) {
        self.layer.reset();
    }

    fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
        self.utt = utt.clone();
        self.worker_type = self.utt.index_of_name("Worker").unwrap_or(0);
        self.base_type = self.utt.index_of_name("Base").unwrap_or(0);
        self.barracks_type = self.utt.index_of_name("Barracks").unwrap_or(0);
        self.light_type = self.utt.index_of_name("Light");
        self.ranged_type = self.utt.index_of_name("Ranged");
        self.heavy_type = self.utt.index_of_name("Heavy");
        self.layer.reset();
    }

    fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
        let units = gs.pgs().units.clone();
        for unit in &units {
            if unit.player != player || gs.get_action_assignment(unit).is_some() {
                continue;
            }
            if unit.type_id == self.base_type {
                self.base_behavior(gs, player, unit);
            } else if unit.type_id == self.barracks_type {
                self.barracks_behavior(gs, player, unit);
            }
        }
        for unit in &units {
            if unit.player != player || gs.get_action_assignment(unit).is_some() {
                continue;
            }
            if unit.type_id == self.worker_type || unit.type_id == self.base_type {
                continue;
            }
            if self
                .utt
                .get_unit_type(unit.type_id)
                .is_some_and(|t| t.can_attack && !t.can_harvest)
            {
                self.combat_behavior(gs, player, unit);
            }
        }
        let workers: Vec<Unit> = units
            .iter()
            .filter(|u| u.player == player && u.type_id == self.worker_type)
            .cloned()
            .collect();
        self.workers_behavior(gs, player, &workers);
        Ok(self.layer.translate_actions(player, gs))
    }

    fn clone_box(&self) -> Box<dyn AI> {
        Box::new(Self {
            layer: AbstractionLayerAI::from_boxed(self.kind.make()),
            utt: self.utt.clone(),
            kind: self.kind,
            economy: self.economy,
            worker_type: self.worker_type,
            base_type: self.base_type,
            barracks_type: self.barracks_type,
            light_type: self.light_type,
            ranged_type: self.ranged_type,
            heavy_type: self.heavy_type,
            rng: self.rng.clone(),
            name: self.name,
        })
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn get_parameters(&self) -> Vec<ParameterSpecification> {
        vec![ParameterSpecification::new(
            "PathFinding",
            crate::ai::ParameterType::String,
            crate::ai::ParameterValue::String("AStar".to_string()),
        )]
    }
}

macro_rules! economy_wrapper {
    ($name:ident, $factory:ident) => {
        pub struct $name {
            inner: EconomyAI,
        }

        impl $name {
            pub fn new(utt: UnitTypeTable) -> Self {
                Self {
                    inner: EconomyAI::$factory(utt),
                }
            }
        }

        impl AI for $name {
            fn reset(&mut self) {
                self.inner.reset();
            }
            fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
                self.inner.reset_with_utt(utt);
            }
            fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
                self.inner.get_action(player, gs)
            }
            fn clone_box(&self) -> Box<dyn AI> {
                Box::new(Self {
                    inner: self.inner.clone_ai(),
                })
            }
            fn name(&self) -> &'static str {
                self.inner.name()
            }
            fn get_parameters(&self) -> Vec<ParameterSpecification> {
                self.inner.get_parameters()
            }
        }
    };
}

economy_wrapper!(EconomyRush, economy_rush);
economy_wrapper!(SimpleEconomyRush, simple_economy_rush);
economy_wrapper!(EconomyMilitaryRush, economy_military_rush);
economy_wrapper!(EconomyRushBurster, economy_rush_burster);
economy_wrapper!(EMRDeterministico, emr_deterministico);

impl EconomyAI {
    fn clone_ai(&self) -> EconomyAI {
        EconomyAI {
            layer: AbstractionLayerAI::from_boxed(self.kind.make()),
            utt: self.utt.clone(),
            kind: self.kind,
            economy: self.economy,
            worker_type: self.worker_type,
            base_type: self.base_type,
            barracks_type: self.barracks_type,
            light_type: self.light_type,
            ranged_type: self.ranged_type,
            heavy_type: self.heavy_type,
            rng: self.rng.clone(),
            name: self.name,
        }
    }
}

impl RushAI {
    fn clone_ai(&self) -> RushAI {
        RushAI {
            layer: AbstractionLayerAI::from_boxed(self.kind.make()),
            utt: self.utt.clone(),
            kind: self.kind,
            worker_type: self.worker_type,
            base_type: self.base_type,
            barracks_type: self.barracks_type,
            combat_type: self.combat_type,
            config: self.config,
            name: self.name,
        }
    }
}
