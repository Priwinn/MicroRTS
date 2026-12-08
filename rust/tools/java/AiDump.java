import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Random;
import java.util.Set;

import ai.core.AI;
import rts.GameState;
import rts.PartiallyObservableGameState;
import rts.PhysicalGameState;
import rts.PlayerAction;
import rts.UnitAction;
import rts.UnitActionAssignment;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/**
 * Java side of the AI equivalence harness.
 *
 * Usage:
 *   AiDump <map> <utt> <policy> <seed> <cycles> <actionInterval> <stateInterval> <ai1> <ai2> [partial]
 *
 * Prints one ACT line per player per cycle (FNV-1a of the ordered actions) and
 * one STATE line every stateInterval cycles (FNV-1a of the canonical state).
 * The Rust example ai_dump mirrors the same encoding.
 */
public final class AiDump {
    static final long FNV_OFFSET = 0xcbf29ce484222325L;
    static final long FNV_PRIME = 0x100000001b3L;

    private static final class Hasher {
        long value = FNV_OFFSET;
        void feed(long v) {
            for (int i = 0; i < 8; i++) {
                value ^= (v >>> (8 * i)) & 0xff;
                value *= FNV_PRIME;
            }
        }
        void feedStr(String s) {
            feed(s.length());
            for (int i = 0; i < s.length(); i++) {
                value ^= s.charAt(i) & 0xff;
                value *= FNV_PRIME;
            }
        }
        long get() { return value; }
    }

    private AiDump() { }

    private static void seedRandomFields(Object object, long seed, Set<Object> seen, int[] counter)
            throws Exception {
        if (object == null || seen.contains(object)) return;
        seen.add(object);
        for (Class<?> c = object.getClass(); c != null && c != Object.class; c = c.getSuperclass()) {
            for (Field field : c.getDeclaredFields()) {
                if (field.getType() == Random.class) {
                    field.setAccessible(true);
                    field.set(object, new Random(seed + counter[0]++));
                } else if (AI.class.isAssignableFrom(field.getType())) {
                    field.setAccessible(true);
                    seedRandomFields(field.get(object), seed, seen, counter);
                }
            }
        }
    }

    private static void seedStatics(long seed) throws Exception {
        for (String name : new String[] {
                "util.Sampler",
                "rts.PlayerActionGenerator",
                "rts.UnitAction",
                "rts.GameState"
        }) {
            try {
                Class<?> c = Class.forName(name);
                for (Field field : c.getDeclaredFields()) {
                    if (field.getType() == Random.class) {
                        field.setAccessible(true);
                        field.set(null, new Random(seed));
                    }
                }
            } catch (ClassNotFoundException ignored) {
                // The Java core always ships these classes; tolerate optional ones.
            }
        }
    }

    private static AI makeAI(String name, UnitTypeTable utt) throws Exception {
        Class<?> c = Class.forName(name);
        try {
            Constructor<?> ctor = c.getConstructor(UnitTypeTable.class);
            return (AI) ctor.newInstance(utt);
        } catch (NoSuchMethodException ignored) {
            Constructor<?> ctor = c.getConstructor();
            return (AI) ctor.newInstance();
        }
    }

    private static long actionHash(PlayerAction pa, UnitTypeTable utt) {
        Hasher h = new Hasher();
        for (Object object : pa.getActions()) {
            @SuppressWarnings("unchecked")
            util.Pair<Unit, UnitAction> pair = (util.Pair<Unit, UnitAction>) object;
            Unit u = pair.m_a;
            UnitAction a = pair.m_b;
            h.feed(u.getID());
            h.feed(a.getType());
            h.feed(a.getDirection());
            h.feed(a.getLocationX());
            h.feed(a.getLocationY());
            h.feedStr(a.getUnitType() == null ? "" : a.getUnitType().name);
        }
        return h.get();
    }

    private static long stateHash(GameState gs) {
        Hasher h = new Hasher();
        h.feed(gs.getTime());
        h.feed(gs.winner());
        h.feed(gs.getPlayer(0).getResources());
        h.feed(gs.getPlayer(1).getResources());
        h.feed(gs.getUnits().size());
        for (Unit u : gs.getUnits()) {
            h.feed(u.getID());
            h.feed(u.getPlayer());
            h.feedStr(u.getType().name);
            h.feed(u.getX());
            h.feed(u.getY());
            h.feed(u.getHitPoints());
            h.feed(u.getResources());
        }
        h.feed(gs.getUnitActions().size());
        for (UnitActionAssignment assignment : gs.getUnitActions().values()) {
            h.feed(assignment.unit.getID());
            h.feed(assignment.time);
            h.feed(assignment.action.getType());
            h.feed(assignment.action.getDirection());
            h.feed(assignment.action.getLocationX());
            h.feed(assignment.action.getLocationY());
            h.feedStr(assignment.action.getUnitType() == null
                    ? "" : assignment.action.getUnitType().name);
        }
        return h.get();
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 9) {
            System.err.println(
                    "usage: AiDump <map> <utt> <policy> <seed> <cycles> <actionInterval> <stateInterval> <ai1> <ai2> [partial]");
            System.exit(2);
        }
        String map = args[0];
        int version = Integer.parseInt(args[1]);
        int policy = Integer.parseInt(args[2]);
        long seed = Long.parseLong(args[3]);
        int cycles = Integer.parseInt(args[4]);
        int actionInterval = Math.max(1, Integer.parseInt(args[5]));
        int stateInterval = Math.max(1, Integer.parseInt(args[6]));
        String ai1Name = args[7];
        String ai2Name = args[8];
        boolean partial = args.length > 9 && Boolean.parseBoolean(args[9]);

        Unit.next_ID = 0;
        seedStatics(seed);
        UnitTypeTable utt = new UnitTypeTable(version, policy);
        PhysicalGameState pgs = PhysicalGameState.load(map, utt);
        GameState gs = new GameState(pgs, utt);

        AI ai1;
        AI ai2;
        try {
            ai1 = makeAI(ai1Name, utt);
            ai2 = makeAI(ai2Name, utt);
        } catch (Exception e) {
            System.out.println("ERROR ai-construction " + e);
            System.exit(3);
            return;
        }
        seedRandomFields(ai1, seed, Collections.newSetFromMap(new IdentityHashMap<>()), new int[] {0});
        seedRandomFields(ai2, seed + 1000, Collections.newSetFromMap(new IdentityHashMap<>()), new int[] {0});
        ai1.reset();
        ai2.reset();

        System.out.println("STATE " + gs.getTime() + " " + Long.toUnsignedString(stateHash(gs)) + " "
                + gs.getPlayer(0).getResources() + " " + gs.getPlayer(1).getResources()
                + " " + gs.winner());
        boolean gameover = false;
        int totalActions = 0;
        while (!gameover && gs.getTime() < cycles) {
            for (int player = 0; player < 2; player++) {
                GameState view = gs;
                if (partial) view = new PartiallyObservableGameState(gs, player);
                PlayerAction pa = player == 0 ? ai1.getAction(player, view) : ai2.getAction(player, view);
                if (pa == null) {
                    System.out.println("ERROR null-action " + gs.getTime() + " " + player);
                    System.exit(4);
                }
                if (gs.getTime() % actionInterval == 0) {
                    System.out.println("ACT " + gs.getTime() + " " + player + " " + Long.toUnsignedString(actionHash(pa, utt)));
                }
                if (System.getenv("AI_DEBUG") != null) {
                    for (Object object : pa.getActions()) {
                        @SuppressWarnings("unchecked")
                        util.Pair<Unit, UnitAction> pair = (util.Pair<Unit, UnitAction>) object;
                        UnitAction a = pair.m_b;
                        System.out.println("DEBUG " + gs.getTime() + " " + player + " "
                                + pair.m_a.getID() + " " + a.getType() + " " + a.getDirection()
                                + " " + a.getLocationX() + " " + a.getLocationY() + " "
                                + (a.getUnitType() == null ? "-" : a.getUnitType().name));
                    }
                }
                totalActions += pa.getActions().size();
                gs.issueSafe(pa);
            }
            gameover = gs.cycle();
            if (gameover || gs.getTime() % stateInterval == 0 || gs.getTime() >= cycles) {
                System.out.println("STATE " + gs.getTime() + " " + Long.toUnsignedString(stateHash(gs)) + " "
                        + gs.getPlayer(0).getResources() + " " + gs.getPlayer(1).getResources()
                        + " " + gs.winner());
            }
        }
        System.out.println("FINAL " + gs.getTime() + " " + gs.winner() + " " + totalActions);
    }
}

