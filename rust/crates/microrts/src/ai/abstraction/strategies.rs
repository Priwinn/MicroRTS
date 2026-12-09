//! Standard abstraction strategies (`WorkerRush`, `LightRush`, defenses, ...).
//!
//! All eight standard controllers now use verbatim Java base behavior: the four
//! rushes use `rush_base` (shared with the PO subclasses), and the four defense
//! classes use `defense_base`.

use crate::ai::abstraction::defense_base::{DefenseBase, DefenseKind};
use crate::ai::abstraction::rush_base::{RushBase, RushKind};
use crate::ai::abstraction::AbstractionLayerAI;
use crate::ai::{ParameterSpecification, AI};
use crate::error::Result;
use crate::pathfinding::PathFinderKind;
use crate::state::GameState;
use crate::units::{Unit, UnitTypeId, UnitTypeTable};
use crate::PlayerAction;

macro_rules! exact_rush_wrapper {
    ($name:ident, $kind:expr, $label:expr) => {
        pub struct $name {
            base: RushBase,
        }

        impl $name {
            pub fn new(utt: UnitTypeTable) -> Self {
                Self {
                    base: RushBase::new(utt, $kind),
                }
            }
        }

        impl AI for $name {
            fn reset(&mut self) {
                self.base.reset();
            }
            fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
                self.base.reset_with_utt(utt);
            }
            fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
                self.base.get_action(player, gs, false)
            }
            fn clone_box(&self) -> Box<dyn AI> {
                Box::new(Self {
                    base: self.base.clone_base(),
                })
            }
            fn name(&self) -> &'static str {
                $label
            }
            fn get_parameters(&self) -> Vec<ParameterSpecification> {
                self.base.get_parameters()
            }
        }
    };
}

macro_rules! defense_wrapper {
    ($name:ident, $kind:expr, $label:expr) => {
        pub struct $name {
            base: DefenseBase,
        }

        impl $name {
            pub fn new(utt: UnitTypeTable) -> Self {
                Self {
                    base: DefenseBase::new(utt, $kind),
                }
            }
        }

        impl AI for $name {
            fn reset(&mut self) {
                self.base.reset();
            }
            fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
                self.base.reset_with_utt(utt);
            }
            fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
                self.base.get_action(player, gs)
            }
            fn clone_box(&self) -> Box<dyn AI> {
                Box::new(Self {
                    base: self.base.clone_base(),
                })
            }
            fn name(&self) -> &'static str {
                $label
            }
            fn get_parameters(&self) -> Vec<ParameterSpecification> {
                self.base.get_parameters()
            }
        }
    };
}

exact_rush_wrapper!(WorkerRush, RushKind::Worker, "WorkerRush");
exact_rush_wrapper!(LightRush, RushKind::Light, "LightRush");
exact_rush_wrapper!(HeavyRush, RushKind::Heavy, "HeavyRush");
exact_rush_wrapper!(RangedRush, RushKind::Ranged, "RangedRush");
defense_wrapper!(WorkerDefense, DefenseKind::Worker, "WorkerDefense");
defense_wrapper!(LightDefense, DefenseKind::Light, "LightDefense");
defense_wrapper!(HeavyDefense, DefenseKind::Heavy, "HeavyDefense");
defense_wrapper!(RangedDefense, DefenseKind::Ranged, "RangedDefense");

/// `*Fixed` rush wrappers. The only behavioral change is the corrected
/// building-position search (pending move/produce reservations count, and a
/// failed search no longer queues a Build at `(-1, 0)`).
macro_rules! fixed_rush_wrapper {
    ($name:ident, $kind:expr, $label:expr) => {
        pub struct $name {
            base: RushBase,
        }

        impl $name {
            pub fn new(utt: UnitTypeTable) -> Self {
                Self {
                    base: RushBase::new_fixed(utt, $kind),
                }
            }
        }

        impl AI for $name {
            fn reset(&mut self) {
                self.base.reset();
            }
            fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
                self.base.reset_with_utt(utt);
            }
            fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
                self.base.get_action(player, gs, false)
            }
            fn clone_box(&self) -> Box<dyn AI> {
                Box::new(Self {
                    base: self.base.clone_base(),
                })
            }
            fn name(&self) -> &'static str {
                $label
            }
            fn get_parameters(&self) -> Vec<ParameterSpecification> {
                self.base.get_parameters()
            }
        }
    };
}

/// `*Fixed` defense wrappers (same corrected building-position search).
macro_rules! fixed_defense_wrapper {
    ($name:ident, $kind:expr, $label:expr) => {
        pub struct $name {
            base: DefenseBase,
        }

        impl $name {
            pub fn new(utt: UnitTypeTable) -> Self {
                Self {
                    base: DefenseBase::new_fixed(utt, $kind),
                }
            }
        }

        impl AI for $name {
            fn reset(&mut self) {
                self.base.reset();
            }
            fn reset_with_utt(&mut self, utt: &UnitTypeTable) {
                self.base.reset_with_utt(utt);
            }
            fn get_action(&mut self, player: i32, gs: &GameState) -> Result<PlayerAction> {
                self.base.get_action(player, gs)
            }
            fn clone_box(&self) -> Box<dyn AI> {
                Box::new(Self {
                    base: self.base.clone_base(),
                })
            }
            fn name(&self) -> &'static str {
                $label
            }
            fn get_parameters(&self) -> Vec<ParameterSpecification> {
                self.base.get_parameters()
            }
        }
    };
}

fixed_rush_wrapper!(WorkerRushFixed, RushKind::Worker, "WorkerRushFixed");
fixed_rush_wrapper!(LightRushFixed, RushKind::Light, "LightRushFixed");
fixed_rush_wrapper!(HeavyRushFixed, RushKind::Heavy, "HeavyRushFixed");
fixed_rush_wrapper!(RangedRushFixed, RushKind::Ranged, "RangedRushFixed");
fixed_defense_wrapper!(
    WorkerDefenseFixed,
    DefenseKind::Worker,
    "WorkerDefenseFixed"
);
fixed_defense_wrapper!(
    LightDefenseFixed,
    DefenseKind::Light,
    "LightDefenseFixed"
);
fixed_defense_wrapper!(
    HeavyDefenseFixed,
    DefenseKind::Heavy,
    "HeavyDefenseFixed"
);
fixed_defense_wrapper!(
    RangedDefenseFixed,
    DefenseKind::Ranged,
    "RangedDefenseFixed"
);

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

    /// Java's `EconomyRush` keeps a single `resourcesUsed` field spanning the
    /// base, barracks and worker behaviors; the other four variants only use a
    /// function-local reservation inside `workersBehavior`.
    fn tracks_resources(self) -> bool {
        matches!(self, EconomyKind::EconomyRush)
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
    resources_used: i32,
    name: &'static str,
}

impl EconomyAI {
    fn new(utt: UnitTypeTable, kind: EconomyKind, name: &'static str) -> Self {
        Self::with_seed(utt, kind, name, 0)
    }

    fn with_seed(utt: UnitTypeTable, kind: EconomyKind, name: &'static str, seed: i64) -> Self {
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
            rng: crate::rng::JavaRandom::new(seed),
            resources_used: 0,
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

    fn economy_rush_with_seed(utt: UnitTypeTable, seed: i64) -> Self {
        Self::with_seed(utt, EconomyKind::EconomyRush, "EconomyRush", seed)
    }
    fn simple_economy_rush_with_seed(utt: UnitTypeTable, seed: i64) -> Self {
        Self::with_seed(utt, EconomyKind::Simple, "SimpleEconomyRush", seed)
    }
    fn economy_military_rush_with_seed(utt: UnitTypeTable, seed: i64) -> Self {
        Self::with_seed(utt, EconomyKind::Military, "EconomyMilitaryRush", seed)
    }
    fn economy_rush_burster_with_seed(utt: UnitTypeTable, seed: i64) -> Self {
        Self::with_seed(utt, EconomyKind::Burster, "EconomyRushBurster", seed)
    }
    fn emr_deterministico_with_seed(utt: UnitTypeTable, seed: i64) -> Self {
        Self::with_seed(utt, EconomyKind::Deterministic, "EMRDeterministico", seed)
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
        let reserved = self
            .economy
            .tracks_resources()
            .then_some(self.resources_used);
        let worker_cost = self.cost(self.worker_type);
        if workers < limit
            && gs
                .get_player(player)
                .is_some_and(|p| p.resources >= worker_cost + reserved.unwrap_or(0))
        {
            self.layer.train(unit, self.worker_type);
            if reserved.is_some() {
                self.resources_used += worker_cost;
            }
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
        let reserved = self
            .economy
            .tracks_resources()
            .then_some(self.resources_used);

        // Java's `EconomyRush` checks its field-level reservation while the
        // other economy variants only check the raw player resources.
        let affordable = |cost: i32| resources >= cost + reserved.unwrap_or(0);

        if self.economy.deterministic() {
            // `EMRDeterministico` replaces the "first missing type" branches
            // with a strict round-robin over the total army size.
            let choice = [light, ranged, heavy][(n_light + n_ranged + n_heavy) % 3];
            if affordable(self.cost(choice)) {
                self.layer.train(unit, choice);
            }
            return;
        }

        if n_light == 0 {
            if affordable(self.cost(light)) {
                self.layer.train(unit, light);
                if reserved.is_some() {
                    self.resources_used += self.cost(light);
                }
            }
        } else if n_ranged == 0 {
            if affordable(self.cost(ranged)) {
                self.layer.train(unit, ranged);
                if reserved.is_some() {
                    self.resources_used += self.cost(ranged);
                }
            }
        } else if n_heavy == 0 && affordable(self.cost(heavy)) {
            self.layer.train(unit, heavy);
            if reserved.is_some() {
                self.resources_used += self.cost(heavy);
            }
        }

        if n_light != 0 && n_ranged != 0 && n_heavy != 0 {
            let choice = [light, ranged, heavy][self.rng.next_int(3) as usize];
            // `EconomyRush` additionally gates the re-training branch on the
            // price of a base; this is a Java quirk.
            let base_cost = if reserved.is_some() {
                self.cost(self.base_type)
            } else {
                0
            };
            if resources >= base_cost && resources >= base_cost + self.cost(choice) {
                self.layer.train(unit, choice);
                if reserved.is_some() {
                    self.resources_used += self.cost(choice);
                }
            }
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
        let mut used = if self.economy.tracks_resources() {
            self.resources_used
        } else {
            0
        };

        if bases == 0 && !free.is_empty() && resources >= base_cost + used {
            let unit = free.remove(0);
            self.layer.build_if_not_already_building(
                &unit,
                self.base_type,
                unit.x,
                unit.y,
                &mut reserved,
                gs.pgs(),
            );
            used += base_cost;
        }
        if barracks == 0 && !free.is_empty() && resources >= barracks_cost + used {
            let unit = free.remove(0);
            self.layer.build_if_not_already_building(
                &unit,
                self.barracks_type,
                unit.x,
                unit.y,
                &mut reserved,
                gs.pgs(),
            );
            used += barracks_cost;
        }
        if self.economy.tracks_resources() {
            self.resources_used = used;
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
        // Java's `EconomyRush` starts each frame with the resources already
        // reserved by assignments in the game state, then keeps adding to that
        // reservation as it schedules new trains/builds. The other economy
        // variants only use a function-local reservation in `workersBehavior`.
        self.resources_used = if self.economy.tracks_resources() {
            gs.get_resource_usage()
                .get_resources_used(player.max(0) as usize)
        } else {
            0
        };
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
            resources_used: self.resources_used,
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
    ($name:ident, $factory:ident, $factory_with_seed:ident) => {
        pub struct $name {
            inner: EconomyAI,
        }

        impl $name {
            pub fn new(utt: UnitTypeTable) -> Self {
                Self {
                    inner: EconomyAI::$factory(utt),
                }
            }

            /// Java's economy AIs keep an unseeded `Random` field. Threading the
            /// harness seed through makes barracks unit selection reproducible.
            pub fn with_seed(utt: UnitTypeTable, seed: i64) -> Self {
                Self {
                    inner: EconomyAI::$factory_with_seed(utt, seed),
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

economy_wrapper!(EconomyRush, economy_rush, economy_rush_with_seed);
economy_wrapper!(
    SimpleEconomyRush,
    simple_economy_rush,
    simple_economy_rush_with_seed
);
economy_wrapper!(
    EconomyMilitaryRush,
    economy_military_rush,
    economy_military_rush_with_seed
);
economy_wrapper!(
    EconomyRushBurster,
    economy_rush_burster,
    economy_rush_burster_with_seed
);
economy_wrapper!(
    EMRDeterministico,
    emr_deterministico,
    emr_deterministico_with_seed
);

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
            resources_used: self.resources_used,
            name: self.name,
        }
    }
}
