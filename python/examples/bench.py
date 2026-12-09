"""Small Python throughput benchmark for the Rust Gym-RTS bindings.

Usage:
    python python/examples/bench.py [map] [steps] [opponent]
"""

from __future__ import annotations

import sys
import time

import numpy as np

from microrts_gym import MicroRTSEnv


def main() -> None:
    map_path = sys.argv[1] if len(sys.argv) > 1 else "maps/16x16/basesWorkers16x16.xml"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
    opponent = sys.argv[3] if len(sys.argv) > 3 else "Passive"

    env = MicroRTSEnv(map_path, max_steps=1_000_000, opponent=opponent)
    env.reset()
    action = np.zeros(env.height * env.width * 7, dtype=np.int64)

    start = time.perf_counter()
    for _ in range(steps):
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            env.reset()
    elapsed = time.perf_counter() - start
    print(
        f"map={map_path} opponent={opponent} steps={steps} "
        f"elapsed={elapsed:.3f}s steps_per_sec={steps / elapsed:,.0f} "
        f"avg_step_us={elapsed / steps * 1e6:.2f}"
    )


if __name__ == "__main__":
    main()
