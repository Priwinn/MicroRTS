package microrts.migration;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;

import rts.GameState;
import rts.PhysicalGameState;
import rts.Player;
import rts.PlayerAction;
import rts.UnitAction;
import rts.UnitActionAssignment;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/** Emits deterministic snapshots from the unmodified Java engine for parity tests. */
public final class RustMigrationReference {
    private RustMigrationReference() { }

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            throw new IllegalArgumentException("Usage: RustMigrationReference <output-file>");
        }

        UnitTypeTable utt = new UnitTypeTable();
        PhysicalGameState pgs = new PhysicalGameState(4, 3);
        pgs.addPlayer(new Player(0, 10));
        pgs.addPlayer(new Player(1, 0));
        pgs.addUnit(new Unit(0, -1, utt.getUnitType("Resource"), 2, 1, 2));
        pgs.addUnit(new Unit(1, 0, utt.getUnitType("Base"), 0, 1, 0));
        pgs.addUnit(new Unit(2, 0, utt.getUnitType("Worker"), 1, 1, 0));
        pgs.addUnit(new Unit(3, 1, utt.getUnitType("Worker"), 3, 1, 0));
        GameState gs = new GameState(pgs, utt);

        try (BufferedWriter output = new BufferedWriter(new FileWriter(args[0]))) {
            record(output, gs);
            issue(output, gs, 2, new UnitAction(UnitAction.TYPE_HARVEST, UnitAction.DIRECTION_RIGHT));
            cycleTo(output, gs, 20);
            issue(output, gs, 2, new UnitAction(UnitAction.TYPE_RETURN, UnitAction.DIRECTION_LEFT));
            cycleTo(output, gs, 30);
            issue(output, gs, 2,
                    new UnitAction(UnitAction.TYPE_PRODUCE, UnitAction.DIRECTION_UP, utt.getUnitType("Base")));
            cycleTo(output, gs, 280);
            issue(output, gs, 2, new UnitAction(UnitAction.TYPE_HARVEST, UnitAction.DIRECTION_RIGHT));
            cycleTo(output, gs, 300);
            issue(output, gs, 2, new UnitAction(UnitAction.TYPE_RETURN, UnitAction.DIRECTION_LEFT));
            cycleTo(output, gs, 310);
            issue(output, gs, 3, new UnitAction(UnitAction.TYPE_MOVE, UnitAction.DIRECTION_LEFT));
            cycleTo(output, gs, 320);
            issue(output, gs, 2, new UnitAction(UnitAction.TYPE_ATTACK_LOCATION, 2, 1));
            cycleTo(output, gs, 325);
        }
    }

    private static void issue(BufferedWriter output, GameState gs, long unitID, UnitAction action)
            throws Exception {
        PlayerAction playerAction = new PlayerAction();
        playerAction.addUnitAction(gs.getUnit(unitID), action);
        gs.issueSafe(playerAction);
        record(output, gs);
    }

    private static void cycleTo(BufferedWriter output, GameState gs, int targetTime) throws Exception {
        while (gs.getTime() < targetTime) {
            gs.cycle();
            record(output, gs);
        }
    }

    private static void record(BufferedWriter output, GameState gs) throws IOException {
        output.write(snapshot(gs));
        output.newLine();
    }

    private static String snapshot(GameState gs) {
        StringBuilder snapshot = new StringBuilder();
        snapshot.append(gs.getTime()).append("|P=");
        for (int i = 0; i < gs.getPhysicalGameState().getPlayers().size(); i++) {
            if (i > 0) snapshot.append(',');
            Player player = gs.getPlayer(i);
            snapshot.append(player.getID()).append(':').append(player.getResources());
        }

        snapshot.append("|T=");
        PhysicalGameState pgs = gs.getPhysicalGameState();
        for (int y = 0; y < pgs.getHeight(); y++) {
            for (int x = 0; x < pgs.getWidth(); x++) {
                snapshot.append(pgs.getTerrain(x, y));
            }
        }

        snapshot.append("|U=");
        for (int i = 0; i < pgs.getUnits().size(); i++) {
            if (i > 0) snapshot.append(',');
            Unit unit = pgs.getUnits().get(i);
            snapshot.append(unit.getID()).append(':').append(unit.getPlayer()).append(':')
                    .append(unit.getType().name).append(':').append(unit.getX()).append(':')
                    .append(unit.getY()).append(':').append(unit.getResources()).append(':')
                    .append(unit.getHitPoints());
        }

        snapshot.append("|A=");
        boolean firstAction = true;
        for (Unit unit : pgs.getUnits()) {
            UnitActionAssignment assignment = gs.getActionAssignment(unit);
            if (assignment == null) continue;
            if (!firstAction) snapshot.append(',');
            firstAction = false;
            UnitAction action = assignment.action;
            int arg1 = -1;
            int arg2 = -1;
            if (action.getType() == UnitAction.TYPE_NONE
                    || action.getType() == UnitAction.TYPE_MOVE
                    || action.getType() == UnitAction.TYPE_HARVEST
                    || action.getType() == UnitAction.TYPE_RETURN) {
                arg1 = action.getDirection();
            } else if (action.getType() == UnitAction.TYPE_PRODUCE) {
                arg1 = action.getDirection();
                arg2 = action.getUnitType().ID;
            } else if (action.getType() == UnitAction.TYPE_ATTACK_LOCATION) {
                arg1 = action.getLocationX();
                arg2 = action.getLocationY();
            }
            snapshot.append(unit.getID()).append(':').append(action.getType()).append(':')
                    .append(arg1).append(':').append(arg2).append(':').append(assignment.time);
        }
        return snapshot.append("|W=").append(gs.winner()).append("|O=")
                .append(gs.gameover() ? 1 : 0).toString();
    }
}
