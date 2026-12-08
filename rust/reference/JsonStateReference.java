package microrts.migration;

import java.io.FileWriter;
import java.io.StringWriter;

import rts.GameState;
import rts.PhysicalGameState;
import rts.Player;
import rts.PlayerAction;
import rts.UnitAction;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/** Writes a JSON state using the unmodified Java serializer for Rust import tests. */
public final class JsonStateReference {
    private JsonStateReference() { }

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            throw new IllegalArgumentException("Usage: JsonStateReference <output-file>");
        }
        UnitTypeTable utt = new UnitTypeTable();
        PhysicalGameState pgs = new PhysicalGameState(4, 3);
        pgs.setTerrain(3, 0, PhysicalGameState.TERRAIN_WALL);
        pgs.addPlayer(new Player(0, 7));
        pgs.addPlayer(new Player(1, 2));
        Unit worker = new Unit(10, 0, utt.getUnitType("Worker"), 1, 1, 0);
        pgs.addUnit(worker);
        GameState gs = new GameState(pgs, utt);
        PlayerAction action = new PlayerAction();
        action.addUnitAction(worker, new UnitAction(UnitAction.TYPE_MOVE, UnitAction.DIRECTION_RIGHT));
        gs.issueSafe(action);
        gs.cycle();

        StringWriter serialized = new StringWriter();
        gs.toJSON(serialized, true, true);
        try (FileWriter output = new FileWriter(args[0])) {
            output.write(serialized.toString());
            output.write(System.lineSeparator());
        }
    }
}
