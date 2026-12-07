import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import rts.GameState;
import rts.units.UnitTypeTable;

/** Compares two state JSON files with Java's GameState.equals. */
public class StateCompare {
    public static void main(String[] args) throws Exception {
        int version = args.length > 2 ? Integer.parseInt(args[2]) : 1;
        UnitTypeTable utt = new UnitTypeTable(version, 1);
        GameState a = GameState.fromJSON(new String(Files.readAllBytes(Paths.get(args[0])),
            StandardCharsets.UTF_8), utt);
        GameState b = GameState.fromJSON(new String(Files.readAllBytes(Paths.get(args[1])),
            StandardCharsets.UTF_8), utt);
        System.out.println("A time=" + a.getTime() + " units=" + a.getUnits().size());
        System.out.println("B time=" + b.getTime() + " units=" + b.getUnits().size());
        System.out.println("EQUALS " + a.equals(b));
        System.out.println("PGS_EQUALS " + a.getPhysicalGameState().equivalentsIncludingTerrain(
            b.getPhysicalGameState()));
    }
}
