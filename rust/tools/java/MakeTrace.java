package rts;

import java.io.FileWriter;
import java.io.Writer;
import java.util.List;
import rts.units.Unit;
import rts.units.UnitTypeTable;
import util.XMLWriter;

/** Produces a Java-authored trace with the deterministic differential policy. */
public class MakeTrace {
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

    public static void main(String[] args) throws Exception {
        String map = args[0];
        String tracePath = args[1];
        String statePath = args[2];
        int version = args.length > 3 ? Integer.parseInt(args[3]) : 1;
        int crs = args.length > 4 ? Integer.parseInt(args[4]) : 1;
        long seed = args.length > 5 ? Long.parseLong(args[5]) : 12345;
        int maxCycles = args.length > 6 ? Integer.parseInt(args[6]) : 500;

        Unit.next_ID = 0;
        UnitAction.r.setSeed(seed);
        GameState.r.setSeed(seed);

        UnitTypeTable utt = new UnitTypeTable(version, crs);
        PhysicalGameState pgs = PhysicalGameState.load(map, utt);
        GameState gs = new GameState(pgs, utt);
        Trace trace = new Trace(utt);
        trace.addEntry(new TraceEntry(gs.getPhysicalGameState().clone(), gs.getTime()));

        boolean gameover = false;
        while (!gameover && gs.getTime() < maxCycles) {
            PlayerAction pa1 = new PlayerAction();
            PlayerAction pa2 = new PlayerAction();
            for (int player = 0; player < 2; player++) {
                PlayerAction pa = player == 0 ? pa1 : pa2;
                for (Unit u : gs.getUnits()) {
                    if (u.getPlayer() == player && gs.getActionAssignment(u) == null) {
                        List<UnitAction> actions = u.getUnitActions(gs);
                        int idx = chooseIndex(seed, gs.getTime(), player, u.getID(), actions.size());
                        pa.addUnitAction(u, actions.get(idx));
                    }
                }
            }
            if (!pa1.isEmpty() || !pa2.isEmpty()) {
                TraceEntry te = new TraceEntry(gs.getPhysicalGameState().clone(), gs.getTime());
                te.addPlayerAction(pa1.clone());
                te.addPlayerAction(pa2.clone());
                trace.addEntry(te);
            }
            gs.issueSafe(pa1);
            gs.issueSafe(pa2);
            gameover = gs.cycle();
        }
        trace.addEntry(new TraceEntry(gs.getPhysicalGameState().clone(), gs.getTime()));

        XMLWriter xml = new XMLWriter(new FileWriter(tracePath));
        trace.toxml(xml);
        xml.flush();
        xml.close();

        Writer w = new FileWriter(statePath);
        gs.toJSON(w);
        w.flush();
        w.close();
        System.out.println("trace=" + tracePath + " state=" + statePath
            + " time=" + gs.getTime() + " winner=" + gs.winner());
    }
}
