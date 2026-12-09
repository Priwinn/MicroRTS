import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Random;
import java.util.Set;

import ai.core.AI;
import ai.core.AIWithComputationBudget;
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
        if (c.getSimpleName().equals("AHTNAI")) {
            return makeAhtn(utt);
        }
        try {
            Constructor<?> ctor = c.getConstructor(UnitTypeTable.class);
            return configureIterationsBudget(configureTimeBudget(configurePortfolio(configureMinimax(configurePuppet((AI) ctor.newInstance(utt))))));
        } catch (NoSuchMethodException ignored) {
            Constructor<?> ctor = c.getConstructor();
            return configureIterationsBudget(configureTimeBudget(configurePortfolio(configureMinimax(configurePuppet((AI) ctor.newInstance())))));
        }
    }

    /**
     * Minimax lookahead is an absolute game-time horizon in Java. Bound it so
     * melee-map and long-game comparisons finish in both implementations, and
     * give IDABCD a deterministic iteration budget instead of wall-clock time.
     */
    private static AI configureMinimax(AI ai) throws Exception {
        String name = ai.getClass().getSimpleName();
        if (name.equals("RTMinimax")) {
            String lookahead = System.getenv("AI_MINIMAX_LOOKAHEAD");
            if (lookahead != null) {
                Method setter = ai.getClass().getMethod("setLookAhead", int.class);
                setter.invoke(ai, Integer.parseInt(lookahead));
            }
        }
        if (name.equals("ABCD")) {
            String depth = System.getenv("AI_MINIMAX_ABCD_DEPTH");
            if (depth != null) {
                Method setter = ai.getClass().getMethod("setMaxDepth", int.class);
                setter.invoke(ai, Integer.parseInt(depth));
            }
            String playout = System.getenv("AI_MINIMAX_ABCD_PLAYOUT");
            if (playout != null) {
                Method setter = ai.getClass().getMethod("setPlayoutLookahead", int.class);
                setter.invoke(ai, Integer.parseInt(playout));
            }
        }
        if (name.equals("IDABCD") && ai instanceof AIWithComputationBudget) {
            String iterations = System.getenv("AI_MINIMAX_ITERATIONS");
            if (iterations != null) {
                AIWithComputationBudget budgeted = (AIWithComputationBudget) ai;
                budgeted.setTimeBudget(0);
                budgeted.setIterationsBudget(Integer.parseInt(iterations));
            }
        }
        return ai;
    }

    /**
     * Benchmark hook: force a wall-clock budget on any controller that
     * supports one, disabling its iteration budget. Used only when
     * `AI_TIME_BUDGET_MS` is set.
     */
    private static AI configureTimeBudget(AI ai) {
        String value = System.getenv("AI_TIME_BUDGET_MS");
        if (value != null && ai instanceof AIWithComputationBudget) {
            AIWithComputationBudget budgeted = (AIWithComputationBudget) ai;
            budgeted.setTimeBudget(Integer.parseInt(value));
            budgeted.setIterationsBudget(-1);
        }
        return ai;
    }

    /**
     * Benchmark-only fixed-work override for deterministic stochastic-AI
     * comparisons. Disables the wall-clock budget and uses a fixed iteration
     * count. Used only when AI_ITERATIONS_BUDGET is set.
     */
    private static AI configureIterationsBudget(AI ai) {
        String value = System.getenv("AI_ITERATIONS_BUDGET");
        if (value != null && ai instanceof AIWithComputationBudget) {
            AIWithComputationBudget budgeted = (AIWithComputationBudget) ai;
            budgeted.setTimeBudget(0);
            budgeted.setIterationsBudget(Integer.parseInt(value));
        }
        return ai;
    }

    /**
     * Puppet searches also default to wall-clock budgets. Switch them to a
     * fixed leaf budget so Java and Rust explore the same number of nodes.
     */
    private static AI configurePuppet(AI ai) throws Exception {
        String value = System.getenv("AI_PUPPET_ITERATIONS");
        if (value == null
                || !ai.getClass().getSimpleName().startsWith("Puppet")
                || !(ai instanceof AIWithComputationBudget)) {
            return ai;
        }
        AIWithComputationBudget budgeted = (AIWithComputationBudget) ai;
        // Puppet treats a zero time budget as "expired immediately"; -1
        // disables the time check.
        budgeted.setTimeBudget(-1);
        budgeted.setIterationsBudget(Integer.parseInt(value));
        try {
            Method planTime = ai.getClass().getMethod("setPlanTimeBudget", int.class);
            planTime.invoke(ai, -1);
        } catch (NoSuchMethodException ignored) {
            // PuppetNoPlan has no plan budget.
        }
        String plan = System.getenv("AI_PUPPET_PLAN_PLAYOUTS");
        if (plan != null) {
            try {
                Method planPlayouts =
                        ai.getClass().getMethod("setPlanIterationsBudget", int.class);
                planPlayouts.invoke(ai, Integer.parseInt(plan));
            } catch (NoSuchMethodException ignored) {
                // PuppetNoPlan has no plan budget.
            }
        }
        return ai;
    }

    /**
     * PGSAI defaults to a 100 ms search. A fixed playout budget and reduced
     * lookahead make its action stream deterministic and comparable.
     */
    private static AI configurePortfolio(AI ai) throws Exception {
        if (!ai.getClass().getSimpleName().equals("PGSAI")) {
            return ai;
        }
        String iterations = System.getenv("AI_PGS_ITERATIONS");
        if (iterations != null && ai instanceof AIWithComputationBudget) {
            AIWithComputationBudget budgeted = (AIWithComputationBudget) ai;
            budgeted.setTimeBudget(0);
            budgeted.setIterationsBudget(Integer.parseInt(iterations));
        }
        String lookahead = System.getenv("AI_PGS_LOOKAHEAD");
        if (lookahead != null) {
            ai.getClass().getMethod("setPlayoutLookahead", int.class)
                    .invoke(ai, Integer.parseInt(lookahead));
        }
        String i = System.getenv("AI_PGS_I");
        if (i != null) {
            ai.getClass().getMethod("setI", int.class).invoke(ai, Integer.parseInt(i));
        }
        String r = System.getenv("AI_PGS_R");
        if (r != null) {
            ai.getClass().getMethod("setR", int.class).invoke(ai, Integer.parseInt(r));
        }
        return ai;
    }

    /**
     * Deterministic fixed-horizon mode for `IDRTMinimax`, used only by the
     * equivalence harness. Java's normal `getAction` is wall-clock driven, so
     * exact action-stream comparison needs the public stack search called with
     * an explicit horizon and an effectively infinite cutoff. Unset, AiDump
     * behavior is unchanged.
     */
    private static PlayerAction fixedHorizonAction(
            AI ai, int player, GameState gs, int horizon) throws Exception {
        Method search = ai.getClass().getMethod(
                "getActionFixedHorizon", int.class, GameState.class, int.class);
        return (PlayerAction) search.invoke(ai, player, gs, horizon);
    }

    private static boolean isFixedHorizonMinimax(AI ai) {
        return ai.getClass().getSimpleName().equals("IDRTMinimax");
    }

    /**
     * Java's AHTN tokenizer throws an NPE when a Lisp file ends in whitespace
     * (`LispTokenizer.nextToken` calls `currentToken.toString()` with a null
     * buffer). Every shipped domain file ends in a newline, so the stock
     * AHTNAI constructor cannot load them. Feed it an otherwise identical
     * temporary copy with the trailing whitespace removed.
     */
    private static AI makeAhtn(UnitTypeTable utt) throws Exception {
        Path source = Paths.get(
                "data/ahtn/microrts-ahtn-definition-flexible-single-target-portfolio.lisp");
        String text = new String(Files.readAllBytes(source), StandardCharsets.UTF_8);
        Path sanitized = Files.createTempFile("microrts-ahtn-domain", ".lisp");
        sanitized.toFile().deleteOnExit();
        Files.write(sanitized, text.stripTrailing().getBytes(StandardCharsets.UTF_8));

        Object evaluationFunction = Class
                .forName("ai.evaluation.SimpleSqrtEvaluationFunction3")
                .getConstructor()
                .newInstance();
        AI playout = (AI) Class.forName("ai.abstraction.WorkerRush")
                .getConstructor(UnitTypeTable.class)
                .newInstance(utt);
        Constructor<?> ctor = Class.forName("ai.ahtn.AHTNAI").getConstructor(
                String.class,
                int.class,
                int.class,
                int.class,
                Class.forName("ai.evaluation.EvaluationFunction"),
                AI.class);
        AI ai = (AI) ctor.newInstance(
                sanitized.toString(), 100, -1, 100, evaluationFunction, playout);
        String iterations = System.getenv("AI_AHTN_ITERATIONS");
        if (iterations != null) {
            AIWithComputationBudget budgeted = (AIWithComputationBudget) ai;
            budgeted.setTimeBudget(0);
            budgeted.setIterationsBudget(Integer.parseInt(iterations));
        }
        String playoutLookahead = System.getenv("AI_AHTN_PLAYOUT_LOOKAHEAD");
        if (playoutLookahead != null) {
            ai.getClass().getMethod("setPlayoutLookahead", int.class)
                    .invoke(ai, Integer.parseInt(playoutLookahead));
        }
        return ai;
    }

    private static Object findField(Object object, String name) throws Exception {
        for (Class<?> c = object.getClass(); c != null; c = c.getSuperclass()) {
            try {
                Field field = c.getDeclaredField(name);
                field.setAccessible(true);
                return field.get(object);
            } catch (NoSuchFieldException ignored) {
                // Keep walking up the hierarchy.
            }
        }
        return null;
    }

    private static String puppetChoices(AI ai) {
        try {
            Object search = findField(ai, "currentPlan") != null
                    ? ai : findField(ai, "puppet");
            if (search == null) return "-";
            Object plan = findField(search, "currentPlan");
            if (plan == null) return "-";
            Method method = plan.getClass().getDeclaredMethod("getChoices");
            method.setAccessible(true);
            return String.valueOf(method.invoke(plan));
        } catch (Exception e) {
            return "?" + e;
        }
    }

    private static String safeStatistics(AI ai) {
        try {
            return String.valueOf(ai.statisticsString()).replace('\n', ' ');
        } catch (Throwable error) {
            return "error:" + error.getClass().getSimpleName();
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
        boolean seeded = false;
        try {
            Class<?> seededRng = Class.forName("ai.seeded.Rng");
            seededRng.getMethod("setSeed", long.class).invoke(null, seed);
            String shared = System.getenv("AI_SEEDED_RNG_SHARED");
            if (shared != null) {
                seededRng.getMethod("setShared", boolean.class).invoke(null, Boolean.parseBoolean(shared));
            }
            String same = System.getenv("AI_SEEDED_RNG_SAME");
            if (same != null) {
                seededRng.getMethod("setSame", boolean.class).invoke(null, Boolean.parseBoolean(same));
            }
            seeded = true;
        } catch (ClassNotFoundException ignored) {
            // Normal (non-seeded) classpath: original Java RNG behavior.
        }
        int cycles = Integer.parseInt(args[4]);
        int actionInterval = Math.max(1, Integer.parseInt(args[5]));
        int stateInterval = Math.max(1, Integer.parseInt(args[6]));
        String ai1Name = args[7];
        String ai2Name = args[8];
        boolean partial = args.length > 9 && Boolean.parseBoolean(args[9]);
        int idrtMinimaxHorizon = 0;
        String idrtHorizonText = System.getenv("AI_IDRTMINIMAX_HORIZON");
        if (idrtHorizonText != null && !idrtHorizonText.isEmpty()) {
            idrtMinimaxHorizon = Integer.parseInt(idrtHorizonText);
        }

        Unit.next_ID = 0;
        if (!seeded) {
            seedStatics(seed);
        }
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
            if (System.getenv("AI_DEBUG") != null) {
                e.printStackTrace();
            }
            System.exit(3);
            return;
        }
        if (!seeded) {
            seedRandomFields(ai1, seed, Collections.newSetFromMap(new IdentityHashMap<>()), new int[] {0});
            seedRandomFields(ai2, seed + 1000, Collections.newSetFromMap(new IdentityHashMap<>()), new int[] {0});
        }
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
                long savedNextId = Unit.next_ID;
                long actionStart = System.nanoTime();
                AI current = player == 0 ? ai1 : ai2;
                PlayerAction pa;
                if (idrtMinimaxHorizon > 0 && isFixedHorizonMinimax(current)) {
                    pa = fixedHorizonAction(current, player, view, idrtMinimaxHorizon);
                } else {
                    pa = current.getAction(player, view);
                }
                long actionNanos = System.nanoTime() - actionStart;
                if (System.getenv("AI_TIMING") != null) {
                    System.out.println("TIME " + gs.getTime() + " " + player + " "
                            + String.format(java.util.Locale.ROOT, "%.3f", actionNanos / 1_000_000.0));
                }
                if (System.getenv("AI_ISOLATE_UNIT_IDS") != null) {
                    // Search AIs create units in simulated states, advancing the
                    // JVM-global counter by an amount that depends on their
                    // search. That leaks into the IDs of units produced by the
                    // real game and makes otherwise identical games diverge.
                    // Restore it so equivalence compares AI decisions, not the
                    // implementation's simulation bookkeeping.
                    Unit.next_ID = savedNextId;
                }
                if (pa == null) {
                    System.out.println("ERROR null-action " + gs.getTime() + " " + player);
                    System.exit(4);
                }
                if (gs.getTime() % actionInterval == 0) {
                    System.out.println("ACT " + gs.getTime() + " " + player + " " + Long.toUnsignedString(actionHash(pa, utt)));
                }
                if (System.getenv("AI_DEBUG") != null) {
                    System.out.println("NEXTID " + gs.getTime() + " " + player + " " + Unit.next_ID);
                    if (ai1.getClass().getSimpleName().startsWith("Puppet")) {
                        System.out.println("PUPPET_CHOICES " + gs.getTime() + " " + player + " "
                                + puppetChoices(player == 0 ? ai1 : ai2));
                    }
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
        if (System.getenv("AI_STATS") != null) {
            System.out.println("STATS 0 " + safeStatistics(ai1));
            System.out.println("STATS 1 " + safeStatistics(ai2));
        }
        System.out.println("FINAL " + gs.getTime() + " " + gs.winner() + " " + totalActions);
    }
}

