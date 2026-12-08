import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import rts.GameState;
import rts.PartiallyObservableGameState;
import rts.PhysicalGameState;
import rts.PlayerAction;
import rts.UnitAction;
import rts.UnitActionAssignment;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/**
 * Common cross-branch benchmark. The same deterministic per-unit action policy is
 * implemented in each Rust branch (common_bench.rs) so the numbers are comparable.
 */
public class CommonBench {
    static final long FNV_OFFSET = 0xcbf29ce484222325L;
    static final long FNV_PRIME = 0x100000001b3L;

    static long hash;
    static long sink;
    static GameState keep;
    static long statFrames;
    static long statActionCalls;
    static long statActionsEnumerated;

    static void initHash() {
        hash = FNV_OFFSET;
    }

    static void feed(long v) {
        for (int i = 0; i < 8; i++) {
            hash ^= (v >>> (8 * i)) & 0xff;
            hash *= FNV_PRIME;
        }
    }

    static void feedStr(String s) {
        feed(s.length());
        for (int i = 0; i < s.length(); i++) {
            hash ^= s.charAt(i) & 0xff;
            hash *= FNV_PRIME;
        }
    }

    static long digest(GameState gs, boolean withAssignments) {
        initHash();
        feed(gs.getTime());
        feed(gs.winner());
        PhysicalGameState pgs = gs.getPhysicalGameState();
        List<rts.Player> players = pgs.getPlayers();
        feed(players.size());
        for (rts.Player p : players) {
            feed(p.getID());
            feed(p.getResources());
        }
        List<Unit> units = pgs.getUnits();
        feed(units.size());
        for (Unit u : units) {
            feed(u.getID());
            feed(u.getPlayer());
            feedStr(u.getType().name);
            feed(u.getX());
            feed(u.getY());
            feed(u.getHitPoints());
            feed(u.getResources());
            if (!withAssignments) continue;
            UnitActionAssignment a = gs.getActionAssignment(u);
            feed(a == null ? 0 : 1);
            if (a != null) {
                feed(a.time);
                UnitAction ua = a.action;
                feed(ua.getType());
                feed(ua.getDirection());
                feed(ua.getLocationX());
                feed(ua.getLocationY());
                feedStr(ua.getUnitType() == null ? "" : ua.getUnitType().name);
            }
        }
        return hash;
    }

    static void dump(GameState gs) {
        if (System.getenv("DUMP") == null) return;
        PhysicalGameState pgs = gs.getPhysicalGameState();
        System.out.printf("STATE time=%d winner=%d%n", gs.getTime(), gs.winner());
        for (rts.Player p : pgs.getPlayers()) {
            System.out.printf("PLAYER id=%d res=%d%n", p.getID(), p.getResources());
        }
        for (Unit u : pgs.getUnits()) {
            System.out.printf("UNIT id=%d player=%d type=%s x=%d y=%d hp=%d res=%d%n",
                    u.getID(), u.getPlayer(), u.getType().name, u.getX(), u.getY(),
                    u.getHitPoints(), u.getResources());
            UnitActionAssignment a = gs.getActionAssignment(u);
            if (a != null) {
                UnitAction ua = a.action;
                System.out.printf("ASG id=%d type=%d param=%d x=%d y=%d ut=%s time=%d%n",
                        u.getID(), ua.getType(), ua.getDirection(), ua.getLocationX(),
                        ua.getLocationY(), ua.getUnitType() == null ? "" : ua.getUnitType().name,
                        a.time);
            }
        }
    }

    static long mix(long h) {
        h ^= h >>> 30;
        h *= 0xbf58476d1ce4e5b9L;
        h ^= h >>> 27;
        h *= 0x94d049bb133111ebL;
        h ^= h >>> 31;
        return h;
    }

    static int chooseIndex(long seed, int time, int player, long unitID, int n) {
        long h = seed
                ^ ((long) time * 0x9e3779b97f4a7c15L)
                ^ ((long) player * 0xbf58476d1ce4e5b9L)
                ^ (unitID * 0x94d049bb133111ebL);
        return (int) Long.remainderUnsigned(mix(h), n);
    }

    static GameState load(String map, UnitTypeTable utt) throws Exception {
        Unit.next_ID = 0;
        return new GameState(PhysicalGameState.load(map, utt), utt);
    }

    static long cellKey(int x, int y) {
        return ((long) x << 32) ^ (y & 0xffffffffL);
    }

    static long actionTarget(Unit u, UnitAction a, int width, int height) {
        int type = a.getType();
        if (type != UnitAction.TYPE_MOVE && type != UnitAction.TYPE_PRODUCE) return -1;
        int dir = a.getDirection();
        if (dir < 0 || dir > 3) return -1;
        int nx = u.getX() + UnitAction.DIRECTION_OFFSET_X[dir];
        int ny = u.getY() + UnitAction.DIRECTION_OFFSET_Y[dir];
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) return -1;
        return cellKey(nx, ny);
    }

    static int advance(GameState gs, int cycles, long seed, boolean noop) {
        int done = 0;
        List<Unit> units = gs.getPhysicalGameState().getUnits();
        int width = gs.getPhysicalGameState().getWidth();
        int height = gs.getPhysicalGameState().getHeight();
        while (done < cycles && !gs.gameover()) {
            statFrames++;
            java.util.HashSet<Long> targets = new java.util.HashSet<>();
            if (!noop) {
                for (UnitActionAssignment a : gs.getUnitActions().values()) {
                    long key = actionTarget(a.unit, a.action, width, height);
                    if (key >= 0) targets.add(key);
                }
            }
            for (int player = 0; player < 2; player++) {
                PlayerAction pa = new PlayerAction();
                for (Unit u : units) {
                    if (u.getPlayer() == player && gs.getUnitAction(u) == null) {
                        if (noop) {
                            pa.addUnitAction(u, new UnitAction(UnitAction.TYPE_NONE, 1));
                        } else {
                            statActionCalls++;
                            List<UnitAction> actions = u.getUnitActions(gs, 10);
                            statActionsEnumerated += actions.size();
                            List<UnitAction> candidates = new ArrayList<>(actions.size());
                            for (UnitAction a : actions) {
                                if (a.getType() == UnitAction.TYPE_PRODUCE) continue;
                                if (a.getType() == UnitAction.TYPE_MOVE) {
                                    long key = actionTarget(u, a, width, height);
                                    if (key >= 0 && targets.contains(key)) continue;
                                }
                                candidates.add(a);
                            }
                            int idx = chooseIndex(seed, gs.getTime(), player, u.getID(), candidates.size());
                            UnitAction chosen = candidates.get(idx);
                            long key = actionTarget(u, chosen, width, height);
                            if (key >= 0) targets.add(key);
                            pa.addUnitAction(u, chosen);
                        }
                    }
                }
                gs.issueSafe(pa);
            }
            gs.cycle();
            done++;
        }
        return done;
    }

    static double median(double[] values) {
        java.util.Arrays.sort(values);
        int n = values.length;
        return (n % 2 == 1) ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2.0;
    }

    static double bestOf(String name, long iterations, Runnable operation) {
        int warmup = (int) Math.max(1, iterations / 10);
        for (int i = 0; i < warmup; i++) operation.run();
        double best = Double.MAX_VALUE;
        for (int r = 0; r < 3; r++) {
            long start = System.nanoTime();
            for (long i = 0; i < iterations; i++) operation.run();
            double per = (System.nanoTime() - start) / (double) iterations;
            best = Math.min(best, per);
        }
        return best;
    }

    static void report(String name, String map, double ns, long sinkValue) {
        System.out.printf(Locale.ROOT, "RESULT %s %s %.3f sink=%d%n", name, map, ns, sinkValue);
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("usage: CommonBench <mode> <map> [frames] [warmup] [repeats] [seed]");
            System.exit(2);
        }
        String mode = args[0];
        String map = args[1];
        int frames = args.length > 2 ? Integer.parseInt(args[2]) : 10000;
        int warmup = args.length > 3 ? Integer.parseInt(args[3]) : 2000;
        int repeats = args.length > 4 ? Integer.parseInt(args[4]) : 5;
        long seed = args.length > 5 ? Long.parseLong(args[5]) : 12345L;

        UnitTypeTable utt = new UnitTypeTable(1, 1);

        if (mode.equals("step") || mode.equals("noop")) {
            boolean noop = mode.equals("noop");
            GameState initial = load(map, utt);
            GameState warm = initial.clone();
            advance(warm, warmup, seed, noop);
            double[] ns = new double[repeats];
            long digest = 0;
            long stateDigest = 0;
            statFrames = statActionCalls = statActionsEnumerated = 0;
            for (int r = 0; r < repeats; r++) {
                GameState gs = initial.clone();
                long start = System.nanoTime();
                int done = advance(gs, frames, seed, noop);
                double per = (System.nanoTime() - start) / (double) done;
                ns[r] = per;
                digest = digest(gs, true);
                stateDigest = digest(gs, false);
                dump(gs);
            }
            System.out.printf(Locale.ROOT,
                    "RESULT %s %s median_ns_per_frame=%.3f min=%.3f max=%.3f digest=%d state_digest=%d units=%d samples=%s%n",
                    mode, map, median(ns), min(ns), max(ns), digest, stateDigest,
                    initial.getPhysicalGameState().getUnits().size(),
                    java.util.Arrays.toString(ns));
            System.out.printf(Locale.ROOT,
                    "POLICY frames=%d action_calls_per_frame=%.3f actions_enumerated_per_frame=%.2f%n",
                    statFrames,
                    statActionCalls / (double) Math.max(1, statFrames),
                    statActionsEnumerated / (double) Math.max(1, statFrames));
            return;
        }

        GameState initial = load(map, utt);
        GameState mid = initial.clone();
        advance(mid, 300, seed, false);

        if (mode.equals("map_load")) {
            long iterations = 2000;
            double ns = bestOf(mode, iterations, () -> {
                try {
                    sink += PhysicalGameState.load(map, utt).getUnits().size();
                } catch (Exception e) {
                    throw new RuntimeException(e);
                }
            });
            report(mode, map, ns, sink);
        } else if (mode.equals("clone")) {
            long iterations = 100000;
            double ns = bestOf(mode, iterations, () -> {
                keep = mid.clone();
                sink += keep.getTime();
            });
            report(mode, map, ns, sink);
        } else if (mode.equals("unit_actions")) {
            long iterations = 50000;
            double ns = bestOf(mode, iterations, () -> {
                long count = 0;
                for (Unit u : mid.getPhysicalGameState().getUnits()) {
                    if (u.getPlayer() >= 0) count += u.getUnitActions(mid, 10).size();
                }
                sink += count;
            });
            report(mode, map, ns, sink);
        } else if (mode.equals("observation_full")) {
            long iterations = 50000;
            double ns = bestOf(mode, iterations, () -> {
                sink += mid.getVectorObservation(0)[0][0][0];
                sink += mid.getVectorObservation(1)[0][0][0];
            });
            report(mode, map, ns, sink);
        } else if (mode.equals("observation_partial")) {
            PartiallyObservableGameState po = new PartiallyObservableGameState(mid, 0);
            long iterations = 10000;
            double ns = bestOf(mode, iterations, () -> {
                sink += po.getVectorObservation(0)[0][0][0];
            });
            report(mode, map, ns, sink);
        } else {
            System.err.println("unknown mode: " + mode);
            System.exit(2);
        }
    }

    static double min(double[] values) {
        double v = Double.MAX_VALUE;
        for (double x : values) v = Math.min(v, x);
        return v;
    }

    static double max(double[] values) {
        double v = -Double.MAX_VALUE;
        for (double x : values) v = Math.max(v, x);
        return v;
    }
}
