# Vendored MicroRTS-Py reference

This directory is a **reference snapshot** of the Python Gym-RTS wrapper:

- Upstream: <https://github.com/Farama-Foundation/MicroRTS-Py>
- Commit: `91ae6f54c92d5f97abb34bcaff3013adc51cb687` (2025-08-11)
- License: MIT (see `LICENSE`)

Included: the `gym_microrts` Python package, `hello_world.py`,
`pyproject.toml`, README and citation. The upstream Java submodule
(`gym_microrts/microrts`) is **not** vendored; the Python env in `vec_env.py`
needs it (via JPype) and will not run from this snapshot alone.

The Rust replacement is the `microrts-gym` crate in
`rust/crates/microrts-gym`. It targets the same observation/action/reward
shapes without JPype or Java. See `docs/ai/gym/GYM_RTS.md`.

This snapshot exists for API reference and provenance. It is not built by the
Rust workspace.
