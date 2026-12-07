import java.util.List;

import rts.GameState;
import rts.PartiallyObservableGameState;
import rts.PhysicalGameState;
import rts.PlayerAction;
import rts.UnitAction;
import rts.units.Unit;
import rts.units.UnitTypeTable;
import util.Pair;

/**
 * Dumps full/partial vector observations, action masks and a vector-action
 * decode for golden differential tests.
 *
 * Usage: java StateDump <map.xml>
 */
public class StateDump {

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            System.err.println("usage: StateDump <map.xml>");
            System.exit(2);
        }
        String mapPath = args[0];
        UnitTypeTable utt = new UnitTypeTable();
        PhysicalGameState pgs = PhysicalGameState.load(mapPath, utt);
        GameState gs = new GameState(pgs, utt);
        int maxAttackRange = 2 * utt.getMaxAttackRange() + 1;

        System.out.println("MAP " + mapPath);
        System.out.println("MAXATTACK " + maxAttackRange);
        for (int player = 0; player < 2; player++) {
            dumpObservation("FULL", player, gs.getVectorObservation(player));

            PartiallyObservableGameState po = new PartiallyObservableGameState(gs, player);
            System.out.print("POUNDITS " + player);
            for (Unit unit : po.getPhysicalGameState().getUnits()) {
                System.out.print(" " + unit.getID());
            }
            System.out.println();
            System.out.print("POOBSERVABLE " + player);
            for (int y = 0; y < po.getPhysicalGameState().getHeight(); y++) {
                for (int x = 0; x < po.getPhysicalGameState().getWidth(); x++) {
                    System.out.print(" " + (po.observable(x, y) ? 1 : 0));
                }
            }
            System.out.println();
            dumpObservation("PARTIAL", player, po.getVectorObservation(player));

            System.out.println("MASKS " + player);
            for (Unit unit : pgs.getUnits()) {
                if (unit.getPlayer() != player) {
                    continue;
                }
                int[] mask = new int[1 + UnitAction.NUMBER_OF_ACTION_TYPES + 4 + 4 + 4 + 4
                        + utt.getUnitTypes().size() + maxAttackRange * maxAttackRange];
                UnitAction.getValidActionArray(unit, gs, utt, mask, maxAttackRange, 0);
                System.out.print("MASK " + unit.getID() + " ");
                for (int value : mask) {
                    System.out.print(value);
                }
                System.out.println();
            }
        }

        // Vector-action decode: ask every idle unit of both players to wait.
        for (int player = 0; player < 2; player++) {
            java.util.ArrayList<int[]> vectors = new java.util.ArrayList<>();
            for (Unit unit : pgs.getUnits()) {
                if (unit.getPlayer() == player && gs.getUnitAction(unit) == null) {
                    int location = unit.getY() * pgs.getWidth() + unit.getX();
                    vectors.add(new int[]{location, UnitAction.TYPE_NONE, -1, -1, -1, -1, -1, 0,
                            0});
                }
            }
            PlayerAction pa = PlayerAction.fromVectorAction(
                    vectors.toArray(new int[0][]), gs, utt, player, maxAttackRange);
            System.out.print("VECPA " + player);
            for (Pair<Unit, UnitAction> pair : pa.getActions()) {
                System.out.print(" " + pair.m_a.getID() + ":" + pair.m_b.getType());
            }
            System.out.println();
        }
        System.out.println("END");
    }

    private static void dumpObservation(String tag, int player, int[][][] observation) {
        System.out.println(tag + " " + player + " " + observation.length + " "
                + observation[0].length + " " + observation[0][0].length);
        for (int feature = 0; feature < observation.length; feature++) {
            for (int y = 0; y < observation[feature].length; y++) {
                System.out.print(tag.charAt(0));
                for (int x = 0; x < observation[feature][y].length; x++) {
                    System.out.print(" " + observation[feature][y][x]);
                }
                System.out.println();
            }
        }
    }
}
