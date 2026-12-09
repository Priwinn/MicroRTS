// NON-ORIGINAL BENCHMARK SHIM.
//
// This class exists only for deterministic Java-vs-Rust equivalence runs. It is
// not part of the original microRTS source tree. The original Java classes use
// unseeded `new Random()` instances; the seeded build copies those classes into
// this tree and routes their RNG construction through this provider.
package ai.seeded;

import java.util.Random;

public final class Rng {
    private static long seed = 12345L;
    private static long counter = 0L;
    private static boolean shared = false;
    private static boolean same = false;
    private static Random sharedRandom = new Random(seed);

    private Rng() {
    }

    public static void setSeed(long value) {
        seed = value;
        counter = 0L;
        sharedRandom = new Random(seed);
    }

    public static void setShared(boolean value) {
        shared = value;
        sharedRandom = new Random(seed + counter++);
    }

    public static void setSame(boolean value) {
        same = value;
    }

    public static Random newRandom() {
        if (shared) {
            return sharedRandom;
        }
        if (same) {
            return new Random(seed);
        }
        return new Random(seed + counter++);
    }
}
