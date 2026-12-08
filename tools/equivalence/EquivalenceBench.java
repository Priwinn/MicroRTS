import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import rts.GameState;
import rts.PhysicalGameState;
import rts.PlayerAction;
import rts.PlayerActionGenerator;
import rts.UnitAction;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/**
 * Java side of the speed benchmark. It runs the same seeded game as
 * `rust/src/bin/bench.rs` and prints the final fingerprint so the workloads can
 * be verified as identical before comparing throughput.
 *
 * Compile:  javac -cp "lib/*;src" -d /tmp/equiv tools/equivalence/*.java
 * Run:      java -cp "lib/*;src;/tmp/equiv" EquivalenceBench <map> <version> <policy> <frames> <choiceSeed> <damageSeed> <conflictSeed>
 */
public class EquivalenceBench {

    private static final int MAX_ACTIONS = 20_000;

    private static final class SeededAi {
        private final Random random;

        SeededAi(long seed) {
            random = new Random(seed);
        }

        PlayerAction getAction(GameState gs, int player) throws Exception {
            if (!gs.canExecuteAnyAction(player)) {
                return new PlayerAction();
            }
            PlayerActionGenerator generator = new PlayerActionGenerator(gs, player, 10);
            List<PlayerAction> all = new ArrayList<>();
            PlayerAction action;
            while ((action = generator.getNextAction(0)) != null) {
                all.add(action);
                if (all.size() >= MAX_ACTIONS) {
                    break;
                }
            }
            return all.get(random.nextInt(all.size()));
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 7) {
            System.err.println("usage: EquivalenceBench <map> <version> <policy> <frames> <choiceSeed> <damageSeed> <conflictSeed>");
            System.exit(2);
        }
        String mapPath = args[0];
        int version = Integer.parseInt(args[1]);
        int policy = Integer.parseInt(args[2]);
        int frames = Integer.parseInt(args[3]);
        long choiceSeed = Long.parseLong(args[4]);
        long damageSeed = Long.parseLong(args[5]);
        long conflictSeed = Long.parseLong(args[6]);

        Unit.next_ID = 0;
        UnitAction.r.setSeed(damageSeed);
        Field gameStateRandom = GameState.class.getDeclaredField("r");
        gameStateRandom.setAccessible(true);
        ((Random) gameStateRandom.get(null)).setSeed(conflictSeed);

        UnitTypeTable utt = new UnitTypeTable(version, policy);
        GameState gs = new GameState(PhysicalGameState.load(mapPath, utt), utt);
        SeededAi ai0 = new SeededAi(choiceSeed);
        SeededAi ai1 = new SeededAi(choiceSeed + 1);

        long start = System.nanoTime();
        int simulatedFrames = 0;
        while (!gs.gameover() && gs.getTime() < frames) {
            PlayerAction pa0 = ai0.getAction(gs, 0);
            PlayerAction pa1 = ai1.getAction(gs, 1);
            gs.issueSafe(pa0);
            gs.issueSafe(pa1);
            gs.cycle();
            simulatedFrames = gs.getTime();
        }
        long elapsedNanos = System.nanoTime() - start;

        System.out.println("engine java");
        System.out.println("frames " + simulatedFrames);
        System.out.println("winner " + gs.winner());
        System.out.println("fingerprint " + EquivalenceGolden.fingerprint(gs));
        System.out.printf("wall_ms %.3f%n", elapsedNanos / 1_000_000.0);
        System.out.printf("ns_per_frame %.1f%n", elapsedNanos / (double) Math.max(1, simulatedFrames));
    }
}
