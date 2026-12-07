package rts;

import java.util.List;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/** Dumps fully/partially observable tensors for differential testing. */
public class ObsDump {
    static long mix(long h) {
        h ^= h >>> 30;
        h *= 0xBF58476D1CE4E5B9L;
        h ^= h >>> 27;
        h *= 0x94D049BB133111EBL;
        h ^= h >>> 31;
        return h;
    }

    static int chooseIndex(long seed, int time, int player, long unitID, int n) {
        long h = seed
            ^ ((long) time * 0x9E3779B97F4A7C15L)
            ^ ((long) player * 0xBF58476D1CE4E5B9L)
            ^ (unitID * 0x94D049BB133111EBL);
        return (int) Long.remainderUnsigned(mix(h), n);
    }

    static void printObs(String label, int[][][] obs) {
        System.out.println(label);
        for (int f = 0; f < obs.length; f++) {
            StringBuilder sb = new StringBuilder("LAYER " + f);
            for (int y = 0; y < obs[f].length; y++) {
                for (int x = 0; x < obs[f][y].length; x++) {
                    sb.append(' ').append(obs[f][y][x]);
                }
            }
            System.out.println(sb);
        }
    }

    public static void main(String[] args) throws Exception {
        String map = args[0];
        int version = args.length > 1 ? Integer.parseInt(args[1]) : 1;
        int crs = args.length > 2 ? Integer.parseInt(args[2]) : 1;
        long seed = args.length > 3 ? Long.parseLong(args[3]) : 12345;
        int cycles = args.length > 4 ? Integer.parseInt(args[4]) : 50;

        Unit.next_ID = 0;
        UnitAction.r.setSeed(seed);
        GameState.r.setSeed(seed);

        UnitTypeTable utt = new UnitTypeTable(version, crs);
        PhysicalGameState pgs = PhysicalGameState.load(map, utt);
        GameState gs = new GameState(pgs, utt);
        boolean gameover = false;
        while (!gameover && gs.getTime() < cycles) {
            for (int player = 0; player < 2; player++) {
                PlayerAction pa = new PlayerAction();
                for (Unit u : gs.getUnits()) {
                    if (u.getPlayer() == player && gs.getActionAssignment(u) == null) {
                        List<UnitAction> actions = u.getUnitActions(gs);
                        int idx = chooseIndex(seed, gs.getTime(), player, u.getID(), actions.size());
                        pa.addUnitAction(u, actions.get(idx));
                    }
                }
                gs.issueSafe(pa);
            }
            gameover = gs.cycle();
        }
        System.out.println("TIME " + gs.getTime() + " WINNER " + gs.winner());
        printObs("FULL 0", gs.getVectorObservation(0));
        printObs("FULL 1", gs.getVectorObservation(1));
        for (int p = 0; p < 2; p++) {
            PartiallyObservableGameState po = new PartiallyObservableGameState(gs, p);
            printObs("PO " + p, po.getVectorObservation(p));
        }
    }
}
