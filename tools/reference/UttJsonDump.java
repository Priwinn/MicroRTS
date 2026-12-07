import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.List;

import rts.units.UnitType;
import rts.units.UnitTypeTable;

/**
 * Dumps a JSON unit type table as loaded by the Java reference implementation,
 * including the `updateFromJSON` quirks.
 *
 * Usage: java UttJsonDump <utt.json>
 */
public class UttJsonDump {

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            System.err.println("usage: UttJsonDump <utt.json>");
            System.exit(2);
        }
        String json = new String(Files.readAllBytes(Paths.get(args[0])));
        UnitTypeTable utt = UnitTypeTable.fromJSON(json);
        System.out.println("CONFLICT " + utt.getMoveConflictResolutionStrategy());
        List<UnitType> types = utt.getUnitTypes();
        for (int i = 0; i < types.size(); i++) {
            UnitType type = types.get(i);
            StringBuilder produces = new StringBuilder();
            for (UnitType produced : type.produces) {
                if (produces.length() > 0) {
                    produces.append(',');
                }
                produces.append(types.indexOf(produced));
            }
            StringBuilder producedBy = new StringBuilder();
            for (UnitType producer : type.producedBy) {
                if (producedBy.length() > 0) {
                    producedBy.append(',');
                }
                producedBy.append(types.indexOf(producer));
            }
            System.out.println("TYPE " + i + " " + type.ID + " " + type.name + " " + type.cost
                    + " " + type.hp + " " + type.minDamage + " " + type.maxDamage + " "
                    + type.attackRange + " " + type.produceTime + " " + type.moveTime + " "
                    + type.attackTime + " " + type.harvestTime + " " + type.returnTime + " "
                    + type.harvestAmount + " " + type.sightRadius + " " + type.isResource + " "
                    + type.isStockpile + " " + type.canHarvest + " " + type.canMove + " "
                    + type.canAttack + " [" + produces + "] [" + producedBy + "]");
        }
        System.out.println("END");
    }
}
