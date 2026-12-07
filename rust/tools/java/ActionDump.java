import java.util.List;
import rts.PhysicalGameState;
import rts.UnitAction;
import rts.units.Unit;
import rts.units.UnitTypeTable;

/** Prints the legal action list for every owned unit, for differential testing. */
public class ActionDump {
    public static void main(String[] args) throws Exception {
        String map = args[0];
        int version = args.length > 1 ? Integer.parseInt(args[1]) : 1;
        int crs = args.length > 2 ? Integer.parseInt(args[2]) : 1;
        UnitTypeTable utt = new UnitTypeTable(version, crs);
        PhysicalGameState pgs = PhysicalGameState.load(map, utt);
        for (Unit u : pgs.getUnits()) {
            if (u.getPlayer() < 0) continue;
            List<UnitAction> actions = u.getUnitActions(
                new rts.GameState(pgs, utt));
            System.out.println("UNIT " + u.getID() + " " + u.getType().name + " " + u.getPlayer()
                + " " + u.getX() + " " + u.getY() + " " + u.getResources());
            for (UnitAction a : actions) {
                System.out.println("  " + a.getType() + " " + a.getDirection() + " "
                    + a.getLocationX() + " " + a.getLocationY() + " "
                    + (a.getUnitType() == null ? "-" : a.getUnitType().name) + " // " + a);
            }
        }
    }
}
