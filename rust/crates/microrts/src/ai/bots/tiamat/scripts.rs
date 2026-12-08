//! `ai.configurablescript.ScriptsCreator`.
//!
//! Tiamat constructs `ScriptsCreator(utt, 300)` and indexes the first 300
//! entries of `getScriptsMixReducedSet()`.  The loop order and the reduced-set
//! size tests are part of the bot's behavior: the map-dependent script IDs in
//! `Tiamat.inicializeIA` refer to exact positions in this list.

use std::sync::Arc;

use crate::ai::abstraction::shared_path_finder;
use crate::error::Result;
use crate::pathfinding::AStarPathFinder;
use crate::units::UnitTypeTable;

use super::parameters::Parameters;
use super::script::BasicExpandedConfigurableScript;

pub struct ScriptsCreator {
    pub(crate) scripts_complete_set: Vec<BasicExpandedConfigurableScript>,
    pub(crate) scripts_mix_reduced_set: Vec<BasicExpandedConfigurableScript>,
    pub(crate) tam_mix_set: usize,
}

impl ScriptsCreator {
    pub fn new(utt: &UnitTypeTable, tam_mix_set: usize) -> Result<Self> {
        let utt = Arc::new(utt.clone());
        let parameters = Parameters::new(&utt)?;

        let unit_type = vec![
            parameters.worker as i32,
            parameters.light as i32,
            parameters.heavy as i32,
            parameters.ranged as i32,
            parameters.light_heavy,
            parameters.light_ranged,
            parameters.heavy_ranged,
            parameters.light_heavy_ranged,
        ];

        let mut creator = ScriptsCreator {
            scripts_complete_set: Vec::new(),
            scripts_mix_reduced_set: Vec::new(),
            tam_mix_set,
        };

        rushes_initializator(&mut creator, &utt, &parameters, &unit_type)?;
        defense_initializator(&mut creator, &utt, &parameters, &unit_type)?;
        economy_initializator(&mut creator, &utt, &parameters, &unit_type)?;
        Ok(creator)
    }

    pub fn scripts_complete_set(&self) -> &[BasicExpandedConfigurableScript] {
        &self.scripts_complete_set
    }

    pub fn scripts_mix_reduced_set(&self) -> &[BasicExpandedConfigurableScript] {
        &self.scripts_mix_reduced_set
    }

    pub fn tam_mix_set(&self) -> usize {
        self.tam_mix_set
    }

    fn push_config(&mut self, reduced: bool, script: BasicExpandedConfigurableScript) {
        if reduced {
            self.scripts_mix_reduced_set.push(script.clone());
        }
        self.scripts_complete_set.push(script);
    }
}

#[allow(clippy::too_many_arguments)]
fn make_script(
    utt: &Arc<UnitTypeTable>,
    strategy: i32,
    n_bases_expand: i32,
    n_barracks_expand: i32,
    n_units_attack: i32,
    formation_radius: i32,
    defense_radius: i32,
    reactive_radius: i32,
    n_units_harvest: i32,
    unit_type: i32,
) -> Result<BasicExpandedConfigurableScript> {
    BasicExpandedConfigurableScript::with_config(
        Arc::clone(utt),
        shared_path_finder(AStarPathFinder::default()),
        strategy,
        n_bases_expand,
        n_barracks_expand,
        n_units_attack,
        formation_radius,
        defense_radius,
        reactive_radius,
        n_units_harvest,
        unit_type,
    )
}

fn rushes_initializator(
    creator: &mut ScriptsCreator,
    utt: &Arc<UnitTypeTable>,
    parameters: &Parameters,
    unit_types: &[i32],
) -> Result<()> {
    let n_bases_expand = [0];
    let n_barracks_expand = [0, 1];
    let n_units_attack = [1, 5, 7];
    let formation_radius = [2, 4];
    let reactive_radius = [2, 4];
    let defense_radius = [-1];
    let n_units_harvest = [-1];
    let strategy = parameters.rush_strategy;
    let reduced_limit = creator.tam_mix_set / 3;

    for defense in defense_radius {
        for harvest in n_units_harvest {
            for reactive in reactive_radius {
                for formation in formation_radius {
                    for barracks in n_barracks_expand {
                        for bases in n_bases_expand {
                            for attack in n_units_attack {
                                for unit_type in unit_types {
                                    let script = make_script(
                                        utt, strategy, bases, barracks, attack, formation, defense,
                                        reactive, harvest, *unit_type,
                                    )?;
                                    let reduced =
                                        creator.scripts_mix_reduced_set.len() < reduced_limit;
                                    creator.push_config(reduced, script);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn defense_initializator(
    creator: &mut ScriptsCreator,
    utt: &Arc<UnitTypeTable>,
    parameters: &Parameters,
    unit_types: &[i32],
) -> Result<()> {
    let n_bases_expand = [0, 1];
    let n_barracks_expand = [0, 1];
    let n_units_attack = [-1];
    let formation_radius = [-1];
    let reactive_radius = [2, 4];
    let defense_radius = [2, 4];
    let n_units_harvest = [-1];
    let strategy = parameters.defense_strategy;
    let reduced_limit = (creator.tam_mix_set / 3) * 2;

    for harvest in n_units_harvest {
        for formation in formation_radius {
            for attack in n_units_attack {
                for reactive in reactive_radius {
                    for barracks in n_barracks_expand {
                        for bases in n_bases_expand {
                            for defense in defense_radius {
                                for unit_type in unit_types {
                                    let script = make_script(
                                        utt, strategy, bases, barracks, attack, formation, defense,
                                        reactive, harvest, *unit_type,
                                    )?;
                                    let reduced =
                                        creator.scripts_mix_reduced_set.len() < reduced_limit;
                                    creator.push_config(reduced, script);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn economy_initializator(
    creator: &mut ScriptsCreator,
    utt: &Arc<UnitTypeTable>,
    parameters: &Parameters,
    unit_types: &[i32],
) -> Result<()> {
    let n_bases_expand = [0];
    let n_barracks_expand = [0, 1];
    let n_units_attack = [1, 5];
    let formation_radius = [4];
    let reactive_radius = [4];
    let defense_radius = [-1];
    let n_units_harvest = [2, 3, 4, 5];
    let strategy = parameters.economy_rush_simple_strategy;
    let last_index = creator.tam_mix_set.saturating_sub(1);

    for defense in defense_radius {
        for reactive in reactive_radius {
            for formation in formation_radius {
                for barracks in n_barracks_expand {
                    for bases in n_bases_expand {
                        for attack in n_units_attack {
                            for harvest in n_units_harvest {
                                for unit_type in unit_types {
                                    let normal = make_script(
                                        utt, strategy, bases, barracks, attack, formation, defense,
                                        reactive, harvest, *unit_type,
                                    )?;
                                    // The full set always receives the normal
                                    // configuration, even when the reduced set
                                    // substitutes the special last entry.
                                    creator.scripts_complete_set.push(normal.clone());
                                    let size = creator.scripts_mix_reduced_set.len();
                                    if size < creator.tam_mix_set {
                                        if size < last_index {
                                            creator.scripts_mix_reduced_set.push(normal);
                                        } else {
                                            // Java replaces the last reduced-set entry with a
                                            // hard-coded configuration (bases=2, barracks=2,
                                            // attack=1, formation=4, defense=-1, reactive=4,
                                            // harvest=4, current unit type).
                                            let special = make_script(
                                                utt, strategy, 2, 2, 1, 4, -1, 4, 4, *unit_type,
                                            )?;
                                            creator.scripts_mix_reduced_set.push(special);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
