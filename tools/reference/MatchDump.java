import java.util.List;

import rts.GameState;
import rts.PhysicalGameState;
import rts.PlayerAction;
import rts.PlayerActionGenerator;
import rts.UnitAction;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/**
 * Plays a deterministic headless match with scripted policies and prints the
 * same digest line as `microrts run --digest`.
 *
 * Usage: java MatchDump <map.xml> <maxCycles> <passive|greedy>
 */
public class MatchDump {

    public static void main(String[] args) throws Exception {
        if (args.length != 3) {
            System.err.println("usage: MatchDump <map.xml> <maxCycles> <passive|greedy>");
            System.exit(2);
        }
        String mapPath = args[0];
        int maxCycles = Integer.parseInt(args[1]);
        String policy = args[2];

        UnitTypeTable utt = new UnitTypeTable();
        PhysicalGameState pgs = PhysicalGameState.load(mapPath, utt);
        GameState gs = new GameState(pgs, utt);
        boolean gameover = false;
        int cycles = 0;

        while (!gameover && gs.getTime() < maxCycles) {
            PlayerAction pa0 = policy(policy, gs, 0);
            PlayerAction pa1 = policy(policy, gs, 1);
            gs.issueSafe(pa0);
            gs.issueSafe(pa1);
            gameover = gs.cycle();
            cycles++;
        }

        StringBuilder units = new StringBuilder();
        for (Unit unit : gs.getPhysicalGameState().getUnits()) {
            if (units.length() > 0) {
                units.append(',');
            }
            units.append(unit.getID()).append(':').append(unit.getType().name).append(':')
                    .append(unit.getPlayer()).append(':').append(unit.getX()).append(':')
                    .append(unit.getY()).append(':').append(unit.getHitPoints()).append(':')
                    .append(unit.getResources());
        }
        StringBuilder players = new StringBuilder();
        for (rts.Player player : gs.getPhysicalGameState().getPlayers()) {
            if (players.length() > 0) {
                players.append(',');
            }
            players.append(player.getID()).append(':').append(player.getResources());
        }
        System.out.println("DIGEST cycles=" + cycles + " time=" + gs.getTime() + " gameover="
                + gameover + " winner=" + gs.winner() + " players=[" + players + "] units=["
                + units + "]");
    }

    private static PlayerAction policy(String policy, GameState gs, int player) {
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
}
