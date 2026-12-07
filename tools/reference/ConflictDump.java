import java.util.List;

import rts.GameState;
import rts.PhysicalGameState;
import rts.PlayerAction;
import rts.UnitAction;
import rts.UnitActionAssignment;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/**
 * Exercises move-conflict resolution for all three policies and prints a
 * deterministic digest for the Rust differential test.
 *
 * Usage: java ConflictDump
 */
public class ConflictDump {

    public static void main(String[] args) throws Exception {
        for (int policy = 1; policy <= 3; policy++) {
            for (long seed : new long[] {0, 1000, 12345, 999999}) {
                run(policy, seed);
            }
        }
    }

    private static void run(int policy, long seed) throws Exception {
        UnitTypeTable utt = new UnitTypeTable(UnitTypeTable.VERSION_ORIGINAL, policy);
        PhysicalGameState pgs = PhysicalGameState.load("maps/8x8/basesWorkers8x8.xml", utt);
        Unit worker0 = findWorker(pgs, 0);
        Unit worker1 = findWorker(pgs, 1);
        worker0.setX(1);
        worker0.setY(1);
        worker1.setX(1);
        worker1.setY(3);

        // Java's conflict RNG is a package-private static; set the seed by reflection.
        java.lang.reflect.Field rngField = GameState.class.getDeclaredField("r");
        rngField.setAccessible(true);
        ((java.util.Random) rngField.get(null)).setSeed(seed);
        GameState gs = new GameState(pgs, utt);

        PlayerAction pa0 = new PlayerAction();
        pa0.addUnitAction(worker0, new UnitAction(UnitAction.TYPE_MOVE, UnitAction.DIRECTION_DOWN));
        PlayerAction pa1 = new PlayerAction();
        pa1.addUnitAction(worker1, new UnitAction(UnitAction.TYPE_MOVE, UnitAction.DIRECTION_UP));
        gs.issue(pa0);
        gs.issue(pa1);

        System.out.println("POLICY " + policy + " SEED " + seed);
        System.out.println("ISSUE " + assignments(gs));
        gs.cycle();
        System.out.println("CYCLE " + gs.getTime() + " " + counter(gs) + " " + assignments(gs));
        for (int i = 0; i < 12; i++) {
            gs.cycle();
        }
        System.out.println("FINAL " + gs.getTime() + " " + positions(gs));
        System.out.println("END");
    }

    private static Unit findWorker(PhysicalGameState pgs, int player) {
        for (Unit unit : pgs.getUnits()) {
            if (unit.getPlayer() == player && unit.getType().name.equals("Worker")) {
                return unit;
            }
        }
        throw new IllegalStateException("worker not found for player " + player);
    }

    private static int counter(GameState gs) throws Exception {
        java.lang.reflect.Field field = GameState.class.getDeclaredField("unitCancelationCounter");
        field.setAccessible(true);
        return field.getInt(gs);
    }

    private static String assignments(GameState gs) {
        StringBuilder out = new StringBuilder();
        for (UnitActionAssignment assignment : gs.getUnitActions().values()) {
            if (out.length() > 0) {
                out.append(' ');
            }
            out.append(assignment.unit.getID()).append(':')
                    .append(assignment.action.getType()).append(':')
                    .append(assignment.action.getDirection()).append(':')
                    .append(assignment.time);
        }
        return out.toString();
    }

    private static String positions(GameState gs) {
        StringBuilder out = new StringBuilder();
        for (Unit unit : gs.getPhysicalGameState().getUnits()) {
            if (out.length() > 0) {
                out.append(' ');
            }
            out.append(unit.getID()).append(':').append(unit.getX()).append(':').append(unit.getY());
        }
        return out.toString();
    }
}
