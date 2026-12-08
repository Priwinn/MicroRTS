package microrts.migration;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import ai.abstraction.pathfinding.AStarPathFinding;
import ai.abstraction.pathfinding.PathFinding;
import rts.GameState;
import rts.PhysicalGameState;
import rts.Player;
import rts.PlayerAction;
import rts.UnitAction;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/** Same headless simulation and path-query workloads used by the Rust CLI. */
public final class EngineBenchmark {
    private static volatile int sink;

    private EngineBenchmark() { }

    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            throw new IllegalArgumentException(
                    "Usage: EngineBenchmark <simulation|pathfinding> <map.xml> <iterations> [warmup] [repeats]");
        }
        final String workload = args[0];
        final String map = args[1];
        final int iterations = Integer.parseInt(args[2]);
        final int warmup = args.length > 3
                ? Integer.parseInt(args[3]) : Math.max(iterations, 10000) / 5;
        final int repeats = args.length > 4 ? Integer.parseInt(args[4]) : 5;
        if (iterations <= 0 || warmup < 0 || repeats <= 0) {
            throw new IllegalArgumentException("iterations/repeats must be positive; warmup cannot be negative");
        }

        if ("simulation".equals(workload) || "simulation-safe".equals(workload)) {
            benchmarkSimulation(map, iterations, warmup, repeats, "simulation-safe".equals(workload));
        } else if ("pathfinding".equals(workload)) {
            benchmarkPathfinding(map, iterations, warmup, repeats);
        } else {
            throw new IllegalArgumentException("Unknown workload: " + workload);
        }
    }

    private static void benchmarkSimulation(String map, int frames, int warmup, int repeats,
            boolean validate)
            throws Exception {
        final GameState initialState = load(map);
        simulate(initialState.clone(), warmup, validate);
        final List<Double> rates = new ArrayList<>();
        for (int repeat = 0; repeat < repeats; ++repeat) {
            final GameState gameState = initialState.clone();
            final long start = System.nanoTime();
            simulate(gameState, frames, validate);
            final double elapsedSeconds = (System.nanoTime() - start) / 1_000_000_000.0;
            rates.add(gameState.getTime() / elapsedSeconds);
        }
        printRates(validate ? "simulation-safe" : "simulation", frames, warmup, repeats,
                initialState.getUnits().size(), rates);
    }

    private static void simulate(GameState gameState, int frames, boolean validate) throws Exception {
        final PhysicalGameState pgs = gameState.getPhysicalGameState();
        boolean gameover = false;
        for (int frame = 0; frame < frames && !gameover; ++frame) {
            for (Player player : pgs.getPlayers()) {
                final PlayerAction playerAction = new PlayerAction();
                for (Unit unit : pgs.getUnits()) {
                    if (unit.getPlayer() == player.getID()
                            && gameState.getActionAssignment(unit) == null) {
                        playerAction.addUnitAction(unit, new UnitAction(UnitAction.TYPE_NONE, 1));
                    }
                }
                if (!playerAction.isEmpty()) {
                    if (validate) gameState.issueSafe(playerAction);
                    else gameState.issue(playerAction);
                }
            }
            gameover = gameState.cycle();
        }
    }

    private static void benchmarkPathfinding(String map, int queries, int warmup, int repeats)
            throws Exception {
        final GameState gameState = load(map);
        final Unit unit = findWorker(gameState);
        final List<Integer> targets = collectFreeTargets(gameState.getPhysicalGameState());
        runPathQueries(gameState, unit, targets, warmup);

        final List<Double> rates = new ArrayList<>();
        for (int repeat = 0; repeat < repeats; ++repeat) {
            final PathFinding pathFinding = new AStarPathFinding();
            final long start = System.nanoTime();
            long checksum = 0;
            for (int index = 0; index < queries; ++index) {
                final int target = targets.get((int) (((long) index * 7919) % targets.size()));
                final UnitAction action = pathFinding.findPath(unit, target, gameState, null);
                if (action != null) checksum += action.getDirection();
            }
            sink += (int) checksum;
            final double elapsedSeconds = (System.nanoTime() - start) / 1_000_000_000.0;
            rates.add(queries / elapsedSeconds);
        }
        printRates("pathfinding", queries, warmup, repeats, targets.size(), rates);
    }

    private static void runPathQueries(GameState gameState, Unit unit, List<Integer> targets, int queries) {
        final PathFinding pathFinding = new AStarPathFinding();
        long checksum = 0;
        for (int index = 0; index < queries; ++index) {
            final int target = targets.get((int) (((long) index * 7919) % targets.size()));
            final UnitAction action = pathFinding.findPath(unit, target, gameState, null);
            if (action != null) checksum += action.getDirection();
        }
        sink += (int) checksum;
    }

    private static List<Integer> collectFreeTargets(PhysicalGameState pgs) {
        final boolean[][] free = pgs.getAllFree();
        final List<Integer> targets = new ArrayList<>();
        for (int y = 0; y < pgs.getHeight(); ++y) {
            for (int x = 0; x < pgs.getWidth(); ++x) {
                if (free[x][y]) targets.add(x + y * pgs.getWidth());
            }
        }
        if (targets.isEmpty()) throw new IllegalArgumentException("map has no free path targets");
        return targets;
    }

    private static Unit findWorker(GameState gameState) {
        for (Unit unit : gameState.getUnits()) {
            if (unit.getPlayer() >= 0 && "Worker".equals(unit.getType().name)) return unit;
        }
        for (Unit unit : gameState.getUnits()) {
            if (unit.getPlayer() >= 0) return unit;
        }
        throw new IllegalArgumentException("map has no player-owned unit for pathfinding");
    }

    private static GameState load(String map) throws Exception {
        final UnitTypeTable unitTypeTable = new UnitTypeTable();
        return new GameState(PhysicalGameState.load(map, unitTypeTable), unitTypeTable);
    }

    private static void printRates(String workload, int iterations, int warmup, int repeats,
            int detail, List<Double> rates) {
        Collections.sort(rates);
        final double median = rates.size() % 2 == 0
                ? (rates.get(rates.size() / 2 - 1) + rates.get(rates.size() / 2)) / 2.0
                : rates.get(rates.size() / 2);
        System.out.printf(
                "workload=%s iterations=%d warmup=%d repeats=%d detail=%d median_per_second=%.2f min=%.2f max=%.2f samples=%s java=%s%n",
                workload, iterations, warmup, repeats, detail, median,
                rates.get(0), rates.get(rates.size() - 1), rates, System.getProperty("java.version"));
    }
}
