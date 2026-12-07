import java.util.List;

import ai.RandomAI;
import rts.GameState;
import rts.PhysicalGameState;
import rts.PlayerAction;
import rts.PlayerActionGenerator;
import rts.UnitAction;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/**
 * Mirrors `microrts bench` for the Java reference implementation.
 *
 * Usage: java BenchmarkJava <map.xml> <cycles> <warmup> <passive|greedy|random>
 *        <seed> <iterations> <maxActions>
 */
public class BenchmarkJava {

    private static RandomAI randomAI;
    private static volatile long sink;

    public static void main(String[] args) throws Exception {
        if (args.length != 7) {
            System.err.println(
                    "usage: BenchmarkJava <map.xml> <cycles> <warmup> <passive|greedy|random> <seed> <iterations> <maxActions>");
            System.exit(2);
        }
        String mapPath = args[0];
        int cycles = Integer.parseInt(args[1]);
        int warmup = Integer.parseInt(args[2]);
        String policy = args[3];
        long seed = Long.parseLong(args[4]);
        int iterations = Integer.parseInt(args[5]);
        long maxActions = Long.parseLong(args[6]);
        if (seed != 0) {
            System.err.println("warning: the Java scripted policies ignore the seed");
        }

        UnitTypeTable utt = new UnitTypeTable();
        randomAI = new RandomAI(utt);
        PhysicalGameState pgs = PhysicalGameState.load(mapPath, utt);
        GameState gs = new GameState(pgs, utt);
        boolean gameover = false;

        for (int i = 0; i < warmup; i++) {
            gameover = step(gs, policy, gameover);
        }

        long started = System.nanoTime();
        for (int i = 0; i < cycles; i++) {
            gameover = step(gs, policy, gameover);
        }
        double elapsed = (System.nanoTime() - started) / 1e9;
        double cyclesPerSec = elapsed > 0 ? cycles / elapsed : Double.POSITIVE_INFINITY;

        // Clone (warm up first to give the JIT a chance).
        for (int i = 0; i < Math.min(iterations, 200); i++) {
            sink += gs.clone().getTime();
        }
        started = System.nanoTime();
        for (int i = 0; i < iterations; i++) {
            sink += gs.clone().getTime();
        }
        double cloneOps = iterations / ((System.nanoTime() - started) / 1e9);

        // Full observation.
        for (int i = 0; i < Math.min(iterations, 200); i++) {
            sink += gs.getVectorObservation(0)[0][0][0];
        }
        started = System.nanoTime();
        for (int i = 0; i < iterations; i++) {
            sink += gs.getVectorObservation(0)[0][0][0];
        }
        double observationOps = iterations / ((System.nanoTime() - started) / 1e9);

        // Legal-action masks.
        int maxAttackRange = utt.getMaxAttackRange() * 2 + 1;
        int maskLength = 1 + UnitAction.NUMBER_OF_ACTION_TYPES + 4 + 4 + 4 + 4
                + utt.getUnitTypes().size() + maxAttackRange * maxAttackRange;
        for (int i = 0; i < Math.min(iterations, 200); i++) {
            masks(gs, utt, maskLength, maxAttackRange);
        }
        started = System.nanoTime();
        long masks = 0;
        for (int i = 0; i < iterations; i++) {
            masks += masks(gs, utt, maskLength, maxAttackRange);
        }
        double maskOps = masks / ((System.nanoTime() - started) / 1e9);

        // Action generation on a fresh state.
        GameState fresh = new GameState(PhysicalGameState.load(mapPath, utt), utt);
        long generated = 0;
        long size = 0;
        started = System.nanoTime();
        PlayerActionGenerator generator = new PlayerActionGenerator(fresh, 0);
        size = generator.getSize();
        while (generated < maxActions) {
            PlayerAction action = generator.getNextAction(0);
            if (action == null) {
                break;
            }
            generated++;
        }
        double genElapsed = (System.nanoTime() - started) / 1e9;
        double actionGenOps = genElapsed > 0 ? generated / genElapsed : Double.POSITIVE_INFINITY;

        System.out.println("map: " + mapPath);
        System.out.println("units: " + gs.getPhysicalGameState().getUnits().size());
        System.out.println("cycles_per_sec: " + cyclesPerSec);
        System.out.println("clone_ops_per_sec: " + cloneOps);
        System.out.println("observation_ops_per_sec: " + observationOps);
        System.out.println("mask_ops_per_sec: " + maskOps);
        System.out.println("action_gen_ops_per_sec: " + actionGenOps);
        System.out.println("generator_size: " + size);
        System.out.println("actions_generated: " + generated);
    }

    private static boolean step(GameState gs, String policy, boolean gameover) {
        if (gameover) {
            return true;
        }
        PlayerAction pa0 = policy(policy, gs, 0);
        PlayerAction pa1 = policy(policy, gs, 1);
        gs.issueSafe(pa0);
        gs.issueSafe(pa1);
        return gs.cycle();
    }

    private static PlayerAction policy(String policy, GameState gs, int player) {
        if (policy.equals("random")) {
            return randomAI.getAction(player, gs);
        }
        PlayerAction pa = new PlayerAction();
        if (policy.equals("passive")) {
            return pa;
        }
        if (policy.equals("first")) {
            if (!gs.canExecuteAnyAction(player)) {
                return pa;
            }
            try {
                PlayerAction first = new PlayerActionGenerator(gs, player).getNextAction(-1);
                return first == null ? pa : first;
            } catch (Exception e) {
                return pa;
            }
        }
        if (!policy.equals("greedy")) {
            throw new IllegalArgumentException("unknown policy " + policy);
        }
        for (Unit unit : gs.getPhysicalGameState().getUnits()) {
            if (unit.getPlayer() != player || gs.getUnitAction(unit) != null) {
                continue;
            }
            List<UnitAction> actions = unit.getUnitActions(gs);
            if (!actions.isEmpty()) {
                pa.addUnitAction(unit, actions.get(0));
            }
        }
        return pa;
    }

    private static int masks(GameState gs, UnitTypeTable utt, int maskLength, int maxAttackRange) {
        int count = 0;
        for (Unit unit : gs.getPhysicalGameState().getUnits()) {
            if (unit.getPlayer() < 0) {
                continue;
            }
            int[] mask = new int[maskLength];
            UnitAction.getValidActionArray(unit, gs, utt, mask, maxAttackRange, 0);
            sink += mask[0];
            count++;
        }
        return count;
    }
}
