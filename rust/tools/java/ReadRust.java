package rts;

import com.eclipsesource.json.Json;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import org.jdom.Document;
import org.jdom.Element;
import org.jdom.input.SAXBuilder;
import rts.units.UnitTypeTable;

/** Reads a Rust-authored state JSON and traces, verifying Java interoperability. */
public class ReadRust {
    public static void main(String[] args) throws Exception {
        String statePath = args[0];
        String tracePath = args[1];
        int version = args.length > 2 ? Integer.parseInt(args[2]) : 1;
        String stateXmlPath = args.length > 3 ? args[3] : null;
        UnitTypeTable utt = new UnitTypeTable(version, 1);

        String stateJson = new String(Files.readAllBytes(Paths.get(statePath)),
            StandardCharsets.UTF_8);
        GameState gs = GameState.fromJSON(stateJson, utt);
        System.out.println("STATE time=" + gs.getTime() + " winner=" + gs.winner()
            + " units=" + gs.getUnits().size() + " actions=" + gs.unitActions.size());
        System.out.println("PLAYERS " + gs.getPlayer(0).getResources() + " "
            + gs.getPlayer(1).getResources());
        if (stateXmlPath != null) {
            GameState gsXml = GameState.fromXML(stateXmlPath, utt);
            System.out.println("STATE_XML time=" + gsXml.getTime()
                + " units=" + gsXml.getUnits().size()
                + " equalsJson=" + gs.equals(gsXml));
        }

        Document doc = new SAXBuilder().build(new File(tracePath));
        Element root = doc.getRootElement();
        Trace trace = new Trace(root);
        System.out.println("TRACE entries=" + trace.getEntries().size()
            + " length=" + trace.getLength() + " winner=" + trace.winner());
        GameState replayed = trace.getGameStateAtCycle(trace.getLength());
        System.out.println("REPLAY time=" + replayed.getTime()
            + " winner=" + replayed.winner() + " units=" + replayed.getUnits().size());
        System.out.println("JSON_OK " + Json.parse(stateJson).isObject());
    }
}
