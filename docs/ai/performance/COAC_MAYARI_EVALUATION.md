# Coac and Mayari evaluation (UTT 2)

Round-robin evaluation of the faithful and corrected Coac/Mayari controllers,
using **UTT version 2** (`VERSION_ORIGINAL_FINETUNED`) and conflict resolution
`CANCEL_BOTH` (1).

## Setup

- Controllers: `CoacAIJava`, `CoacAI`, `MayariJava` (`mayariBot.mayari`),
  `Mayari`.
- Anchors: `WorkerRush`, `LightRush`, `HeavyRush`, `RangedRush`.
- Maps (8): 8x8 bases, 8x8 obstacles, 16x16 bases, 16x16 barracks,
  14x12 melee, 16x16 melee, 24x24 bases, 32x32 bases.
- Pairings per map: all six version-vs-version pairs, plus each version
  against each of the four rush anchors (22 pairs).
- Per pair/map: 2 seeds × both side assignments = **4 games**.
  Total: **704 games**.
- Cycle caps by map size: **4000** for 8x8/14x12, **5000** for 16x16,
  **6000** for 24x24, **7000** for 32x32. No wall-clock budget: Coac and
  Mayari are rule-based and do not implement `AIWithComputationBudget`,
  exactly as in Java.
- The evaluation was first run at a flat 4000-cycle cap and then repeated with
  the size-based caps. All 176 map/pair cells kept the same W-L-D result; only
  the draws extended to the new caps.
- Harness: `rust/scripts/coac_mayari_eval.ps1`.
- Data (size-based caps):
  [`coac_mayari_eval_utt2_extended_games.csv`](data/coac_mayari_eval_utt2_extended_games.csv),
  [`coac_mayari_eval_utt2_extended_games.pairs.csv`](data/coac_mayari_eval_utt2_extended_games.pairs.csv),
  [`coac_mayari_eval_utt2_extended_games.controllers.csv`](data/coac_mayari_eval_utt2_extended_games.controllers.csv).
  Baseline (flat 4000):
  [`coac_mayari_eval_utt2_games.csv`](data/coac_mayari_eval_utt2_games.csv) and its
  `.pairs.csv` / `.controllers.csv` companions.

A draw means the 4000-cycle cap was reached with no winner.

## Direct faithful vs fixed

| Map | CoacAIJava vs CoacAI | MayariJava vs Mayari |
| --- | ---: | ---: |
| 8x8 bases | 2–2–0 | 2–2–0 |
| 8x8 obstacle | 2–2–0 | 2–2–0 |
| 16x16 bases | 2–2–0 | 0–0–4 |
| 16x16 barracks | 2–2–0 | 2–2–0 |
| 14x12 melee | 2–2–0 | 0–0–4 |
| 16x16 melee | 2–2–0 | 2–2–0 |
| 24x24 bases | 2–2–0 | 0–0–4 |
| 32x32 bases | 2–2–0 | 0–0–4 |
| **All maps** | **16–16–0** | **8–8–16** |

Neither corrected variant has a measurable head-to-head advantage:

- **Coac:** every map is an exact 2–2 side split, and the aggregate is 16–16
  with zero draws. The corrected Coac logic and the faithful logic produce
  identical match results on all eight maps.
- **Mayari:** four maps split 2–2, four maps (16x16 bases, 14x12 melee,
  24x24, 32x32) are four draws. The fixed variant does not win a single
  direct game that the faithful variant does not also win.

## Cross-play: Coac family vs Mayari family

Each cell sums the four cross pairs (`CoacAIJava`/`CoacAI` against
`MayariJava`/`Mayari`), so 16 games per map.

| Map | Coac wins | Mayari wins | Draws |
| --- | ---: | ---: | ---: |
| 8x8 bases | 0 | **16** | 0 |
| 8x8 obstacle | 8 | 8 | 0 |
| 16x16 bases | 0 | **16** | 0 |
| 16x16 barracks | **8** | 0 | 8 |
| 14x12 melee | **4** | 0 | 12 |
| 16x16 melee | 0 | **16** | 0 |
| 24x24 bases | 8 | 8 | 0 |
| 32x32 bases | 8 | 8 | 0 |

Version-level aggregates across all maps:

| Pair | A wins | B wins | Draws |
| --- | ---: | ---: | ---: |
| CoacAIJava vs MayariJava | 10 | **18** | 4 |
| CoacAIJava vs Mayari | 8 | **18** | 6 |
| CoacAI vs MayariJava | 10 | **18** | 4 |
| CoacAI vs Mayari | 8 | **18** | 6 |

`CoacAIJava` and `CoacAI` produce identical cross-play records, again indicating
that the Coac corrections do not change behavior in these matchups.

## Overall records

Versions only (each controller plays the other three versions on all maps;
96 games each):

| Controller | W–L–D | Win rate | Decisive win rate |
| --- | ---: | ---: | ---: |
| MayariJava | 44–28–24 | 45.8% | 61.1% |
| Mayari | 44–24–28 | 45.8% | **64.7%** |
| CoacAIJava | 34–52–10 | 35.4% | 39.5% |
| CoacAI | 34–52–10 | 35.4% | 39.5% |

Including the four rush anchors (224 games each): `Mayari` 170–26–28
(75.9%), `MayariJava` 166–34–24 (74.1%), `CoacAIJava` and `CoacAI` both 140–66–18
(62.5%). The anchor games mostly measure that all four versions beat the
standard rushes; the versions-only table is the meaningful strength comparison.

## Interpretation

- **The Coac fixes are invisible in this evaluation.** `CoacAIJava` and `CoacAI`
  have identical direct (16–16) and cross-play records. Either the corrected
  conditions (dead-base harvest, terrain-aware building, etc.) do not occur in
  these matchups, or they occur without changing the outcome.
- **The Mayari fixes are nearly invisible head-to-head.** Direct play is
  8–8–16, with no fixed-only wins. The fixed variant has a slightly better
  decisive record against the other versions (64.7% vs 61.1%) because it
  converts some losses into draws, but it does not win more games.
- **UTT 2 favors MayariJava over CoacAIJava.** On the standard 8x8 bases, 16x16 bases,
  and 16x16 melee maps, the Mayari family wins all 16 cross games. Coac wins
  the 16x16 barracks map (8–0–8) and is favored on 14x12 melee (4–0–12).
  8x8 obstacles, 24x24, and 32x32 are exact 8–8 side splits.
- **Large maps produce draws**: Mayari mirrors on 24x24 and 32x32 hit the
  4000-cycle cap four times, and the 16x16 bases mirror is also all draws.
- **UTT 2 changes the family balance.** Under UTT 1 the earlier 8x8 pilot had
  MayariJava beating CoacAIJava; on 16x16 bases UTT 1 favored CoacAIJava. Under UTT 2, MayariJava
  sweeps 16x16 bases. The finetuned table’s shorter produce times change the
  economy race enough to flip several matchups.

## Cycle-cap sensitivity

The evaluation was rerun with the size-based caps described above. All 176
map/pair cells produced identical W-L-D records. The only changes were longer
draws:

- 24x24 Mayari mirror: 4000 → 6000 cycles (still a draw).
- 32x32 Mayari mirror: 4000 → 7000 cycles (still a draw).
- 16x16 barracks Coac–Mayari draws: average 2717.5 → 3217.5 cycles (still
  draws).

This confirms that the draws are stable defensive equilibria rather than
artifacts of the 4000-cycle cutoff.

## Caveats

- Two seeds are redundant for deterministic rule-based controllers; the real
  variation comes from the two side assignments. Treat 4 games per cell as a
  coarse sample (25% resolution).
- The 4000-cycle cap produces many draws on defensive or large maps; those
  are not strength signals.
- UTT 2 and `CANCEL_BOTH` were fixed for the whole run; changing either will
  change these results.
