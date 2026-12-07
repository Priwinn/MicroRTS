import java.util.List;
import rts.*;
import rts.units.Unit;
import rts.units.UnitTypeTable;
import util.Pair;

/** Prints the first N enumerated player actions, for differential testing. */
public class GeneratorDump {
    public static void main(String[] args) throws Exception {
        String map = args[0];
        int version = args.length > 1 ? Integer.parseInt(args[1]) : 1;
        int player = args.length > 2 ? Integer.parseInt(args[2]) : 0;
        int limit = args.length > 3 ? Integer.parseInt(args[3]) : 1000;
        UnitTypeTable utt = new UnitTypeTable(version, 1);
        PhysicalGameState pgs = PhysicalGameState.load(map, utt);
        GameState gs = new GameState(pgs, utt);
        PlayerActionGenerator pag = new PlayerActionGenerator(gs, player, 10);
        System.out.println("SIZE " + pag.getSize());
        PlayerAction pa;
        int n = 0;
        while ((pa = pag.getNextAction(0)) != null && n < limit) {
            System.out.println("ACTION " + n + " " + pa.getActions().size()
                + " res " + pa.getResourceUsage().getResourcesUsed(0)
                + "," + pa.getResourceUsage().getResourcesUsed(1)
                + " pos " + pa.getResourceUsage().getPositionsUsed());
            for (Pair<Unit, UnitAction> p : pa.getActions()) {
                UnitAction a = p.m_b;
                System.out.println("  " + p.m_a.getID() + " " + a.getType() + " "
                    + a.getDirection() + " " + a.getLocationX() + " " + a.getLocationY()
                    + " " + (a.getUnitType() == null ? "-" : a.getUnitType().name));
            }
            n++;
        }
        System.out.println("GENERATED " + pag.getGenerated());
    }
}
