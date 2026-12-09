//! `ai.abstraction.partialobservability`: `POWorkerRush`, `POLightRush`,
//! `POHeavyRush`, `PORangedRush`.
//!
//! Each class is the Java base rush class with `meleeUnitBehavior` overridden:
//! when no enemy is visible and the state is a `PartiallyObservableGameState`,
//! the unit moves to the closest cell it cannot observe. The shared verbatim
//! base behavior lives in `rush_base` and is also used by the plain rush
//! classes, so the only difference here is the `explore` flag.
//!
//! `GameState` carries a `partial_observer` marker because Rust's
//! `PartiallyObservableGameState` dereferences to `GameState`, so a `get_action`
//! implementation cannot otherwise perform Java's
//! `gs instanceof PartiallyObservableGameState` test.

use crate::ai::abstraction::rush_base::{RushBase, RushKind};
use crate::ai::{ParameterSpecification, AI};
use crate::error::Result;
use crate::state::GameState;
use crate::units::UnitTypeTable;
use crate::PlayerAction;

macro_rules! po_wrapper {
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
                self.base.get_action(player, gs, true)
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

po_wrapper!(POWorkerRush, RushKind::Worker, "POWorkerRush");
po_wrapper!(POLightRush, RushKind::Light, "POLightRush");
po_wrapper!(POHeavyRush, RushKind::Heavy, "POHeavyRush");
po_wrapper!(PORangedRush, RushKind::Ranged, "PORangedRush");

/// Partial-observability rush with the corrected building-position search.
macro_rules! po_fixed_wrapper {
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
                self.base.get_action(player, gs, true)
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

po_fixed_wrapper!(POWorkerRushFixed, RushKind::Worker, "POWorkerRushFixed");
po_fixed_wrapper!(POLightRushFixed, RushKind::Light, "POLightRushFixed");
po_fixed_wrapper!(POHeavyRushFixed, RushKind::Heavy, "POHeavyRushFixed");
po_fixed_wrapper!(PORangedRushFixed, RushKind::Ranged, "PORangedRushFixed");
