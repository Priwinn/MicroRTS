import java.io.PrintStream;
import java.util.List;

import rts.GameState;
import rts.PhysicalGameState;
import rts.PlayerAction;
import rts.PlayerActionGenerator;
import rts.UnitAction;
import rts.units.Unit;
import rts.units.UnitTypeTable;
import util.Pair;

/**
 * Dumps PlayerActionGenerator enumeration for golden differential tests.
 *
 * Usage: java ActionGeneratorDump mapPath player noneDuration actionLimit
 */
public class ActionGeneratorDump {

    public static void main(String[] args) throws Exception {
        if (args.length != 4) {
            System.err.println(
                    "usage: ActionGeneratorDump <map.xml> <player> <noneDuration> <actionLimit>");
            System.exit(2);
        }

        String mapPath = args[0];
        int player = Integer.parseInt(args[1]);
        int noneDuration = Integer.parseInt(args[2]);
        int actionLimit = Integer.parseInt(args[3]);

        UnitTypeTable utt = new UnitTypeTable();
        PhysicalGameState pgs = PhysicalGameState.load(mapPath, utt);
        GameState gs = new GameState(pgs, utt);
        PlayerActionGenerator generator = new PlayerActionGenerator(gs, player, noneDuration);

        PrintStream out = System.out;
        out.println("MAP " + mapPath + " PLAYER " + player + " NONE " + noneDuration);
        out.println("SIZE " + generator.getSize());
        out.println("CHOICES " + generator.getChoices().size());
        int choiceIndex = 0;
        for (Pair<Unit, List<UnitAction>> choice : generator.getChoices()) {
            out.println("CHOICE " + choiceIndex + " " + choice.m_a.getID() + " " + choice.m_b.size());
            choiceIndex++;
        }

        int emitted = 0;
        boolean complete = false;
        while (emitted < actionLimit) {
            PlayerAction action = generator.getNextAction(-1);
            if (action == null) {
                complete = true;
                break;
            }
            out.print("ACTION " + emitted);
            for (Pair<Unit, UnitAction> entry : action.getActions()) {
                Unit unit = entry.m_a;
                UnitAction unitAction = entry.m_b;
                int unitTypeIndex =
                        unitAction.getUnitType() == null ? -1 : unitAction.getUnitType().ID;
                out.print(" " + unit.getID() + ":" + unitAction.getType() + ":"
                        + unitAction.getDirection() + ":" + unitAction.getLocationX() + ":"
                        + unitAction.getLocationY() + ":" + unitTypeIndex);
            }
            out.println();
            out.println("INDEX " + emitted + " " + generator.getActionIndex(action));
            emitted++;
        }
        out.println("GENERATED " + generator.getGenerated());
        out.println("COMPLETE " + (complete ? 1 : 0));
        out.println("END");
    }
}
