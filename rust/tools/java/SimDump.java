package rts;

import java.util.List;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/**
 * Deterministic simulation driver used for Java/Rust differential testing.
 * The policy is independent of engine RNG: it hashes (seed, time, player, unit
 * ID) to pick an index from the legal action list. This tests action generation,
 * issueSafe, conflict resolution, cycle and unit ID allocation together.
 */
public class SimDump {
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

    static void dump(GameState gs, int cycle) {
        System.out.println("STATE " + cycle + " time " + gs.getTime()
            + " res " + gs.getPlayer(0).getResources() + "," + gs.getPlayer(1).getResources()
            + " winner " + gs.winner() + " over " + gs.gameover());
        for (Unit u : gs.getUnits()) {
            System.out.println("U " + u.getID() + " " + u.getPlayer() + " "
                + u.getType().name + " " + u.getX() + " " + u.getY() + " "
                + u.getResources() + " " + u.getHitPoints());
        }
        for (UnitActionAssignment a : gs.unitActions.values()) {
            System.out.println("A " + a.unit.getID() + " " + a.time + " " + a.action.getType()
                + " " + a.action.getDirection() + " " + a.action.getLocationX() + " "
                + a.action.getLocationY() + " "
                + (a.action.getUnitType() == null ? "-" : a.action.getUnitType().name));
        }
        System.out.println("END");
    }

    public static void main(String[] args) throws Exception {
        String map = args[0];
        int version = args.length > 1 ? Integer.parseInt(args[1]) : 1;
        int crs = args.length > 2 ? Integer.parseInt(args[2]) : 1;
        long seed = args.length > 3 ? Long.parseLong(args[3]) : 12345;
        int maxCycles = args.length > 4 ? Integer.parseInt(args[4]) : 1000;
        int interval = args.length > 5 ? Integer.parseInt(args[5]) : 50;

        Unit.next_ID = 0;
        UnitAction.r.setSeed(seed);
        GameState.r.setSeed(seed);

        UnitTypeTable utt = new UnitTypeTable(version, crs);
        PhysicalGameState pgs = PhysicalGameState.load(map, utt);
        GameState gs = new GameState(pgs, utt);
        dump(gs, 0);

        boolean gameover = false;
        while (!gameover && gs.getTime() < maxCycles) {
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
            if (gameover || gs.getTime() % interval == 0 || gs.getTime() >= maxCycles) {
                dump(gs, gs.getTime());
            }
        }
        System.out.println("FINAL " + gs.getTime() + " " + gs.winner());
    }
}
