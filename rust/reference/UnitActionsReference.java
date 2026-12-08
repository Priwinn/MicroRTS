package microrts.migration;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.util.List;

import rts.GameState;
import rts.PhysicalGameState;
import rts.Player;
import rts.UnitAction;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/** Emits Java unit-action lists to verify Rust generation order and contents. */
public final class UnitActionsReference {
    private UnitActionsReference() { }

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            throw new IllegalArgumentException("Usage: UnitActionsReference <output-file>");
        }
        UnitTypeTable utt = new UnitTypeTable();
        PhysicalGameState pgs = new PhysicalGameState(6, 6);
        pgs.addPlayer(new Player(0, 10));
        pgs.addPlayer(new Player(1, 0));
        pgs.addUnit(new Unit(0, -1, utt.getUnitType("Resource"), 2, 1, 20));
        pgs.addUnit(new Unit(1, 0, utt.getUnitType("Base"), 0, 1, 0));
        Unit worker = new Unit(2, 0, utt.getUnitType("Worker"), 1, 1, 0);
        pgs.addUnit(worker);
        pgs.addUnit(new Unit(3, 1, utt.getUnitType("Worker"), 1, 2, 0));
        pgs.addUnit(new Unit(4, 0, utt.getUnitType("Ranged"), 4, 4, 0));
        pgs.addUnit(new Unit(5, 1, utt.getUnitType("Worker"), 4, 1, 0));
        GameState gs = new GameState(pgs, utt);

        try (BufferedWriter output = new BufferedWriter(new FileWriter(args[0]))) {
            record(output, "worker-empty", worker.getUnitActions(gs, 10), utt);
            record(output, "ranged", gs.getUnit(4).getUnitActions(gs, 10), utt);
            worker.setResources(1);
            record(output, "worker-carrying", worker.getUnitActions(gs, 10), utt);
        }
    }

    private static void record(BufferedWriter output, String name, List<UnitAction> actions,
            UnitTypeTable utt) throws Exception {
        output.write(name + "|");
        for (int i = 0; i < actions.size(); i++) {
            if (i > 0) output.write(';');
            UnitAction action = actions.get(i);
            int arg1 = action.getDirection();
            int arg2 = -1;
            int typeID = -1;
            if (action.getType() == UnitAction.TYPE_ATTACK_LOCATION) {
                arg1 = action.getLocationX();
                arg2 = action.getLocationY();
            } else if (action.getType() == UnitAction.TYPE_PRODUCE) {
                typeID = action.getUnitType().ID;
            }
            output.write(action.getType() + "," + arg1 + "," + arg2 + "," + typeID);
        }
        output.newLine();
    }
}
