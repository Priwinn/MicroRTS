import java.util.List;

import ai.reward.AttackRewardFunction;
import ai.reward.CloserToEnemyBaseRewardFunction;
import ai.reward.CloserToEnemyUnitRewardFunction;
import ai.reward.ProduceBuildingRewardFunction;
import ai.reward.ProduceCombatUnitRewardFunction;
import ai.reward.ProduceWorkerRewardFunction;
import ai.reward.ResourceGatherRewardFunction;
import ai.reward.RewardFunctionInterface;
import ai.reward.WinLossRewardFunction;
import rts.GameState;
import rts.PhysicalGameState;
import rts.PlayerAction;
import rts.Trace;
import rts.TraceEntry;
import rts.UnitAction;
import rts.units.Unit;
import rts.units.UnitTypeTable;
import util.Pair;

/**
 * Dumps reward-function values for golden differential tests.
 *
 * Replays a trace exactly like TestTracesIntegrity and, after catching up with
 * each following trace entry, evaluates every reward function for the previous
 * entry. Only non-zero rewards and done flags are printed to keep the fixture
 * small.
 *
 * Usage: java RewardDump <trace.zip> <map.xml>
 */
public class RewardDump {

    public static void main(String[] args) throws Exception {
        if (args.length != 2) {
            System.err.println("usage: RewardDump <trace.zip> <map.xml>");
            System.exit(2);
        }
        String tracePath = args[0];
        String mapPath = args[1];

        UnitTypeTable utt = new UnitTypeTable();
        Trace trace = Trace.fromZip(tracePath);
        PhysicalGameState pgs = PhysicalGameState.load(mapPath, utt);
        GameState gs = new GameState(pgs, utt);
        boolean gameOver = false;

        System.out.println("TRACE " + tracePath + " MAP " + mapPath);

        List<TraceEntry> entries = trace.getEntries();
        TraceEntry previous = null;
        int evaluation = 0;
        for (TraceEntry entry : entries) {
            while (gs.getTime() < entry.getTime()) {
                if (gameOver) {
                    break;
                }
                gameOver = gs.cycle();
            }

            if (previous != null) {
                dumpRewards(evaluation, previous, gs);
                evaluation++;
            }

            for (Unit u1 : gs.getUnits()) {
                for (Unit u2 : entry.getPhysicalGameState().getUnits()) {
                    if (u1.getX() == u2.getX() && u1.getY() == u2.getY()
                            && u1.getType() == u2.getType() && u1.getID() != u2.getID()) {
                        u1.setID(u2.getID());
                        break;
                    }
                }
            }

            List<Pair<Unit, UnitAction>> traceActions = entry.getActions();
            if (!traceActions.isEmpty()) {
                PlayerAction p1Action = new PlayerAction();
                PlayerAction p2Action = new PlayerAction();
                for (Pair<Unit, UnitAction> action : traceActions) {
                    if (action.m_a.getPlayer() == 0) {
                        p1Action.addUnitAction(action.m_a, action.m_b);
                    } else {
                        p2Action.addUnitAction(action.m_a, action.m_b);
                    }
                }
                gs.issueSafe(p1Action);
                gs.issueSafe(p2Action);
            }
            previous = entry;
        }
        if (previous != null) {
            gs.cycle();
            dumpRewards(evaluation, previous, gs);
            evaluation++;
        }
        System.out.println("END");
    }

    private static void dumpRewards(int evaluation, TraceEntry te, GameState afterGs) {
        RewardFunctionInterface[] functions = new RewardFunctionInterface[] {
                new WinLossRewardFunction(),
                new AttackRewardFunction(),
                new ProduceBuildingRewardFunction(),
                new ProduceCombatUnitRewardFunction(),
                new ProduceWorkerRewardFunction(),
                new ResourceGatherRewardFunction(),
                new CloserToEnemyBaseRewardFunction(),
                new CloserToEnemyUnitRewardFunction()
        };
        String[] names = new String[] {
                "WINLOSS", "ATTACK", "PRODUCE_BUILDING", "PRODUCE_COMBAT",
                "PRODUCE_WORKER", "RESOURCE_GATHER", "CLOSER_BASE", "CLOSER_UNIT"
        };
        for (int maxplayer = 0; maxplayer < 2; maxplayer++) {
            int minplayer = 1 - maxplayer;
            for (int i = 0; i < functions.length; i++) {
                functions[i].computeReward(maxplayer, minplayer, te, afterGs);
                double reward = functions[i].getReward();
                boolean done = functions[i].isDone();
                if (reward != 0.0 || done) {
                    System.out.println("REWARD " + evaluation + " " + te.getTime() + " " + maxplayer
                            + " " + names[i] + " " + Double.doubleToLongBits(reward) + " "
                            + (done ? 1 : 0));
                }
            }
        }
    }
}
