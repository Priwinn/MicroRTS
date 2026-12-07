package rts;

import java.util.List;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/** Java side of the engine benchmark, matching rust benchmark.rs workloads. */
public class Bench {
    static volatile Object blackhole;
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

    static GameState load(String map) throws Exception {
        UnitTypeTable utt = new UnitTypeTable(1, 1);
        return new GameState(PhysicalGameState.load(map, utt), utt);
    }

    static int advance(GameState gs, int cycles, long seed) throws Exception {
        int done = 0;
        while (done < cycles && !gs.gameover()) {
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
            gs.cycle();
            done++;
        }
        return done;
    }

    static GameState prepare(String map, int cycles, long seed) throws Exception {
        Unit.next_ID = 0;
        UnitAction.r.setSeed(seed);
        GameState.r.setSeed(seed);
        GameState gs = load(map);
        advance(gs, cycles, seed);
        return gs;
    }

    static double measure(Runnable f, int iterations) {
        for (int i = 0; i < Math.max(1, iterations / 10); i++) f.run();
        double best = Double.MAX_VALUE;
        for (int r = 0; r < 3; r++) {
            long start = System.nanoTime();
            for (int i = 0; i < iterations; i++) f.run();
            double secs = (System.nanoTime() - start) / 1e9 / iterations;
            if (secs < best) best = secs;
        }
        return best;
    }

    static void report(String name, double seconds) {
        System.out.printf("RESULT %s %.12f %.3f%n", name, seconds, 1.0 / seconds);
    }

    public static void main(String[] args) throws Exception {
        String map32 = "maps/BWDistantResources32x32.xml";
        String map8 = "maps/8x8/basesWorkers8x8.xml";
        String map64 = "maps/GardenOfWar64x64.xml";
        UnitTypeTable utt = new UnitTypeTable(1, 1);
        report("map_load_32x32", measure(() -> {
            try { blackhole = PhysicalGameState.load(map32, utt); } catch (Exception e) { throw new RuntimeException(e); }
        }, 300));

        GameState mid = prepare(map32, 300, 12345);
        report("clone", measure(() -> { blackhole = mid.clone(); }, 50000));
        report("unit_actions", measure(() -> {
            for (Unit u : mid.getUnits()) {
                if (u.getPlayer() >= 0) blackhole = u.getUnitActions(mid);
            }
        }, 20000));
        report("observation_full", measure(() -> {
            blackhole = mid.getVectorObservation(0);
            blackhole = mid.getVectorObservation(1);
        }, 5000));
        PartiallyObservableGameState po = new PartiallyObservableGameState(mid, 0);
        report("observation_partial", measure(() -> {
            blackhole = po.getVectorObservation(0);
            blackhole = po.getVectorObservation(1);
        }, 2000));

        final GameState[] holder = new GameState[1];
        Unit.next_ID = 0;
        UnitAction.r.setSeed(12345);
        GameState.r.setSeed(12345);
        holder[0] = load(map32);
        long start = System.nanoTime();
        int done = advance(holder[0], 20000, 12345);
        report("step", (System.nanoTime() - start) / 1e9 / done);

        for (String[] c : new String[][]{{"match_8x8", map8, "2000"}, {"match_32x32", map32, "3000"},
                {"match_64x64", map64, "3000"}}) {
            int games = c[1].equals(map64) ? 3 : 5;
            int maxCycles = Integer.parseInt(c[2]);
            long totalCycles = 0;
            long t0 = System.nanoTime();
            for (int g = 0; g < games; g++) {
                Unit.next_ID = 0;
                UnitAction.r.setSeed(12345 + g);
                GameState.r.setSeed(12345 + g);
                GameState gs = load(c[1]);
                totalCycles += Math.max(1, advance(gs, maxCycles, 12345));
            }
            report(c[0], (System.nanoTime() - t0) / 1e9 / totalCycles);
        }
    }
}
