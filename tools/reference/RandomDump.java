import java.util.Random;

/**
 * Dumps `java.util.Random` sequences for the Rust compatibility tests.
 *
 * Usage: java RandomDump
 */
public class RandomDump {

    public static void main(String[] args) {
        for (long seed : new long[] {0, 42, -1, 123456789, -987654321L}) {
            Random random = new Random(seed);
            System.out.println("SEED " + seed);
            print("INT", random, -1, 10);
            print("BOUND2", random, 2, 10);
            print("BOUND7", random, 7, 10);
            print("BOUND1000", random, 1000, 10);
            System.out.println("END");
        }
    }

    private static void print(String tag, Random random, int bound, int count) {
        StringBuilder line = new StringBuilder(tag);
        for (int i = 0; i < count; i++) {
            line.append(' ').append(bound < 0 ? random.nextInt() : random.nextInt(bound));
        }
        System.out.println(line);
    }
}
