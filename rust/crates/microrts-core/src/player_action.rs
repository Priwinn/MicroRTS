//! Collections of unit actions assigned by a player.

use crate::action::{get_unit_actions, UnitAction, TYPE_NONE};
use crate::error::{Error, Result};
use crate::game_state::GameState;
use crate::resource_usage::ResourceUsage;
use crate::unit::Unit;
use crate::unit_type::UnitTypeTable;
use crate::xml::{XmlNode, XmlOut};
use serde_json::{json, Value};

#[derive(Clone, Debug)]
pub struct ActionEntry {
    /// Java stores a `Unit` reference here. A snapshot preserves the fields
    /// needed by `issueSafe` when the state has been cloned or synchronized.
    pub unit: Unit,
    pub action: UnitAction,
}

#[derive(Clone, Debug, Default)]
pub struct PlayerAction {
    pub actions: Vec<ActionEntry>,
    pub r: ResourceUsage,
}

impl PlayerAction {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.actions.is_empty()
    }

    pub fn has_non_none_actions(&self) -> bool {
        self.actions
            .iter()
            .any(|entry| entry.action.action_type != TYPE_NONE)
    }

    /// The Java method is misspelled `hasNamNoneActions`; kept for parity.
    pub fn has_nam_none_actions(&self) -> usize {
        self.actions
            .iter()
            .filter(|entry| entry.action.action_type != TYPE_NONE)
            .count()
    }

    pub fn get_resource_usage(&self) -> &ResourceUsage {
        &self.r
    }

    pub fn get_resource_usage_mut(&mut self) -> &mut ResourceUsage {
        &mut self.r
    }

    pub fn set_resource_usage(&mut self, resource_usage: ResourceUsage) {
        self.r = resource_usage;
    }

    pub fn add_unit_action(&mut self, unit: &Unit, action: UnitAction) {
        self.actions.push(ActionEntry {
            unit: unit.clone(),
            action,
        });
    }

    pub fn remove_unit_action(&mut self, unit: &Unit, action: &UnitAction) {
        if let Some(index) = self
            .actions
            .iter()
            .position(|entry| entry.unit.id == unit.id && &entry.action == action)
        {
            self.actions.remove(index);
        }
    }

    pub fn merge(&self, other: &PlayerAction) -> PlayerAction {
        let mut merged = PlayerAction::new();
        merged.actions.extend(self.actions.iter().cloned());
        merged.actions.extend(other.actions.iter().cloned());
        merged.r = self.r.merge_into_new(&other.r);
        merged
    }

    pub fn get_actions(&self) -> &[ActionEntry] {
        &self.actions
    }

    pub fn get_action(&self, unit: &Unit) -> Option<&UnitAction> {
        self.actions
            .iter()
            .find(|entry| entry.unit.id == unit.id)
            .map(|entry| &entry.action)
    }

    pub fn cartesian_product(
        &self,
        unit_actions: &[UnitAction],
        unit: &Unit,
        gs: &GameState,
    ) -> Vec<PlayerAction> {
        let mut result = Vec::new();
        for action in unit_actions {
            let r2 =
                action.resource_usage(unit, gs.get_physical_game_state(), gs.get_unit_type_table());
            if self.r.consistent_with(&r2, gs) {
                let mut candidate = PlayerAction::new();
                candidate.r = self.r.merge_into_new(&r2);
                candidate.actions.extend(self.actions.iter().cloned());
                candidate.add_unit_action(unit, action.clone());
                result.push(candidate);
            }
        }
        result
    }

    pub fn consistent_with(&self, usage: &ResourceUsage, gs: &GameState) -> bool {
        self.r.consistent_with(usage, gs)
    }

    /// Assign `NONE` to all of a player's units that need an action and do not
    /// have one, for the given duration.
    pub fn fill_with_nones(&mut self, gs: &GameState, player_id: i32, duration: i32) {
        for unit in gs.get_physical_game_state().get_units() {
            if unit.player == player_id && !gs.has_assignment(unit.id) {
                let found = self.actions.iter().any(|entry| entry.unit.id == unit.id);
                if !found {
                    self.actions.push(ActionEntry {
                        unit: unit.clone(),
                        action: UnitAction::with_parameter(TYPE_NONE, duration),
                    });
                }
            }
        }
    }

    pub fn integrity_check(&self) -> bool {
        let mut player = -1;
        for entry in &self.actions {
            if player == -1 {
                player = entry.unit.player;
            } else if player != entry.unit.player {
                eprintln!("integrityCheck: units from more than one player!");
                return false;
            }
        }
        true
    }

    pub fn clear(&mut self) {
        self.actions.clear();
        self.r = ResourceUsage::new();
    }

    pub fn to_xml(&self, out: &mut XmlOut, utt: &UnitTypeTable) {
        out.tag_with_attrs("PlayerAction", &[]);
        for entry in &self.actions {
            out.tag_with_attrs("action", &[("unitID", entry.unit.id.to_string())]);
            entry.action.to_xml(out, utt);
            out.close("action");
        }
        out.close("PlayerAction");
    }

    pub fn to_json_value(&self, utt: &UnitTypeTable) -> Value {
        Value::Array(
            self.actions
                .iter()
                .map(|entry| {
                    json!({
                        "unitID": entry.unit.id,
                        "unitAction": entry.action.to_json_value(utt),
                    })
                })
                .collect(),
        )
    }

    /// Build a full player action from the RL vector-action layout.
    ///
    /// Mirrors `PlayerAction.fromVectorAction`: the `[0]` slot identifies the
    /// unit by flat cell index, busy units and units of other players are
    /// silently skipped, and resource-inconsistent actions are dropped.
    pub fn from_vector_actions(
        actions: &[[i32; 9]],
        gs: &GameState,
        utt: &UnitTypeTable,
        current_player: i32,
        max_attack_radius: i32,
    ) -> Self {
        let pgs = gs.get_physical_game_state();
        let mut base_ru = ResourceUsage::new();
        for unit in pgs.get_units() {
            if let Some(assignment) = gs.get_action_assignment(unit.id) {
                let usage = assignment.action.resource_usage(unit, pgs, utt);
                base_ru.merge(&usage);
            }
        }

        let mut player_action = PlayerAction::new();
        player_action.set_resource_usage(base_ru);

        for action in actions {
            let x = action[0] % pgs.get_width();
            let y = action[0] / pgs.get_width();
            let Some(unit) = pgs.get_unit_at(x, y) else {
                continue;
            };
            if unit.player != current_player || gs.has_assignment(unit.id) {
                continue;
            }
            let unit_action =
                UnitAction::from_vector_action(action, utt, gs, unit, max_attack_radius);
            let usage = unit_action.resource_usage(unit, pgs, utt);
            if usage.consistent_with(player_action.get_resource_usage(), gs) {
                player_action.get_resource_usage_mut().merge(&usage);
                player_action.add_unit_action(unit, unit_action);
            }
        }
        player_action
    }

    pub fn from_xml_node(node: &XmlNode, gs: &GameState, utt: &UnitTypeTable) -> Result<Self> {
        let mut player_action = PlayerAction::new();
        for action_node in node.children_named("action") {
            let id = action_node
                .required_attr("unitID")?
                .trim()
                .parse::<i64>()
                .map_err(|_| Error::Xml("invalid action unitID".to_string()))?;
            let unit = gs
                .get_unit(id)
                .ok_or_else(|| Error::Invalid(format!("unknown unit ID {id} in action")))?;
            let action_node = action_node.required_child("UnitAction")?;
            let action = UnitAction::from_xml_node(action_node, utt)?;
            player_action.add_unit_action(unit, action);
        }
        Ok(player_action)
    }

    pub fn from_json_value(value: &Value, gs: &GameState, utt: &UnitTypeTable) -> Result<Self> {
        let mut player_action = PlayerAction::new();
        let array = value
            .as_array()
            .ok_or_else(|| Error::Json("PlayerAction must be an array".to_string()))?;
        for value in array {
            let object = value
                .as_object()
                .ok_or_else(|| Error::Json("action entry must be an object".to_string()))?;
            let id = object.get("unitID").and_then(Value::as_i64).unwrap_or(-1);
            let unit = gs
                .get_unit(id)
                .ok_or_else(|| Error::Invalid(format!("unknown unit ID {id} in action")))?;
            let action = UnitAction::from_json_value(
                object
                    .get("unitAction")
                    .ok_or_else(|| Error::Json("action entry missing unitAction".to_string()))?,
                utt,
            )?;
            player_action.add_unit_action(unit, action);
        }
        Ok(player_action)
    }
}

impl PartialEq for PlayerAction {
    fn eq(&self, other: &Self) -> bool {
        for entry in &self.actions {
            if let Some(other_entry) = other
                .actions
                .iter()
                .find(|candidate| candidate.unit.id == entry.unit.id)
            {
                if entry.action != other_entry.action {
                    return false;
                }
            }
        }
        true
    }
}

impl Eq for PlayerAction {}

/// Convenience used by action generators.
pub fn actions_for_unit(unit: &Unit, gs: &GameState, duration: i32) -> Vec<UnitAction> {
    get_unit_actions(unit, gs, duration)
}
