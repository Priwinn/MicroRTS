package microrts.migration;

import java.io.BufferedWriter;
import java.io.FileWriter;

import ai.abstraction.pathfinding.OldAStarPathFinding;
import rts.GameState;
import rts.PhysicalGameState;
import rts.Player;
import rts.ResourceUsage;
import rts.UnitAction;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/** Emits old-Java A* distance/action samples for the Rust parity tests. */
public final class PathFindingReference {
    private PathFindingReference() { }

    public static void main(String[] args) throws Exception {
        if (args.length != 1) {
            throw new IllegalArgumentException("Usage: PathFindingReference <output-file>");
        }
        UnitTypeTable utt = new UnitTypeTable();
        PhysicalGameState pgs = new PhysicalGameState(5, 5);
        pgs.addPlayer(new Player(0, 0));
        pgs.addPlayer(new Player(1, 0));
        for (int y = 0; y < 5; y++) {
            if (y != 1) pgs.setTerrain(2, y, PhysicalGameState.TERRAIN_WALL);
        }
        Unit start = new Unit(0, 0, utt.getUnitType("Worker"), 0, 2, 0);
        pgs.addUnit(start);
        GameState gs = new GameState(pgs, utt);
        OldAStarPathFinding astar = new OldAStarPathFinding();

        try (BufferedWriter output = new BufferedWriter(new FileWriter(args[0]))) {
            int[][] starts = {{0, 2}, {1, 4}, {4, 0}, {3, 3}};
            for (int reserved = 0; reserved <= 1; reserved++) {
                ResourceUsage usage = new ResourceUsage();
                if (reserved == 1) usage.getPositionsUsed().add(2 + 5);
                for (int[] source : starts) {
                    start.setX(source[0]);
                    start.setY(source[1]);
                    for (int target = 0; target < 25; target++) {
                        for (int range = 0; range <= 2; range++) {
                            int distance = astar.findDistToPositionInRange(
                                    start, target, range, gs, reserved == 0 ? null : usage);
                            UnitAction action = astar.findPathToPositionInRange(
                                    start, target, range, gs, reserved == 0 ? null : usage);
                            output.write(source[0] + "," + source[1] + "," + target + "," + range + ","
                                    + reserved + "," + distance + ","
                                    + (action == null ? -1 : action.getDirection()));
                            output.newLine();
                        }
                    }
                }
            }
        }
    }
}
