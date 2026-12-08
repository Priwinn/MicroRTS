package microrts.migration;

import java.io.BufferedWriter;
import java.io.FileWriter;

import rts.GameState;
import rts.PartiallyObservableGameState;
import rts.PhysicalGameState;
import rts.Player;
import rts.PlayerAction;
import rts.UnitAction;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/** Emits full and partial vector observations from the Java engine. */
public final class ObservationReference {
    private ObservationReference() { }

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            throw new IllegalArgumentException("Usage: ObservationReference <output-file>");
        }
        UnitTypeTable utt = new UnitTypeTable();
        PhysicalGameState pgs = new PhysicalGameState(8, 8);
        pgs.setTerrain(5, 5, PhysicalGameState.TERRAIN_WALL);
        pgs.addPlayer(new Player(0, 0));
        pgs.addPlayer(new Player(1, 0));
        Unit worker = new Unit(0, 0, utt.getUnitType("Worker"), 1, 1, 0);
        pgs.addUnit(worker);
        pgs.addUnit(new Unit(1, 1, utt.getUnitType("Worker"), 3, 1, 0));
        pgs.addUnit(new Unit(2, 1, utt.getUnitType("Worker"), 7, 7, 0));
        pgs.addUnit(new Unit(3, -1, utt.getUnitType("Resource"), 2, 2, 10));
        GameState gs = new GameState(pgs, utt);
        PlayerAction action = new PlayerAction();
        action.addUnitAction(worker, new UnitAction(UnitAction.TYPE_MOVE, UnitAction.DIRECTION_RIGHT));
        gs.issueSafe(action);

        PartiallyObservableGameState partial = new PartiallyObservableGameState(gs, 0);
        try (BufferedWriter output = new BufferedWriter(new FileWriter(args[0]))) {
            output.write("full=" + flatten(gs.getVectorObservation(0)));
            output.newLine();
            output.write("partial=" + flatten(partial.getVectorObservation(0)));
            output.newLine();
        }
    }

    private static String flatten(int[][][] observation) {
        StringBuilder result = new StringBuilder();
        for (int[][] feature : observation) {
            for (int[] row : feature) {
                for (int value : row) {
                    if (result.length() > 0) result.append(',');
                    result.append(value);
                }
            }
        }
        return result.toString();
    }
}
