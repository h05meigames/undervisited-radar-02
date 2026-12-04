# Undervisited Radar: Rank the Next Roblox Breakout

[![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/h05meigames/undervisited-radar-02/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/h05meigames/undervisited-radar-02/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) on make.fun.

Referral: https://make.fun/r/0ene8b3q

## What it does

`main.ts` (Node 22, stdlib only, deterministic) reads one Roblox snapshot
from `MAKEFUN_INPUT_DIR` (default `/input`) and writes a ranked shortlist of
game ids to `MAKEFUN_OUTPUT_DIR/<id>.out` (default `/output`): the eligible
games (under 25,000 total visits) most likely to pass 100,000 visits within
the next 30 days, likeliest first, at most 10.

## How it ranks

1. **Week kind from the whole platform.** The median per-game daily-growth
   slope and median week-2/week-1 visit ratio separate the four simulated
   week kinds (measured on the 12 public practice snapshots: no-breakout
   ~slope -0.013 / ratio 0.90, quiet ~0.000 / 0.98, normal ~+0.011 / 1.08,
   viral ~+0.035 / 1.30). A no-breakout week answers with an empty list
   (any pick there scores 0; empty scores 1). List length follows the
   kind: none 0, quiet 2, normal 5, viral 10 — with only 2–4 breakouts in
   a quiet week, extra picks dilute the score.
2. **Logistic breakout probability.** Thirteen features per game (daily-growth
   slope of log visits, log-linear fit quality, recent level, week-2/week-1
   growth, spike ratio, favorites share, session length, age, total visits,
   largest day-over-day jump, share of days with visits, last-day level, and
   the 30-day exponential projection) feed a logistic regression whose
   weights were fitted offline on the 12 public practice snapshots
   (2,325 eligible games, 68 breakouts; gradient descent, 2000 iterations)
   and hard-coded in `main.ts`. No training or network at run time.
3. **Projection gate.** A pick must project to at least 100,000 total
   visits in 30 days (recent level grown exponentially at the fitted slope,
   discounted by fit quality). The gate keeps out flat games the model
   likes for the wrong reasons; the ranking itself comes from the
   probability, not the projection.

## Why not pure projection (v1 → v2)

v1 ranked by exponential projection alone and scored 4.52/13 on the public
cases: projection crowns launch spikes and one-day spikes — a game jumping
from 0 to 1,000 visits in three days projects to millions, but in the
simulation those launches fade within days. v2 ranks by the fitted
probability instead (spike and jump features push one-day wonders down)
and keeps projection only as the gate. Result: **11/13 public cases pass
(sum 8.69)**; leave-one-case-out check of the same model: 10/12 pass
(sum 7.71), so the score is not memorisation of the practice set. The two
misses (p01 0.387, p06 0.381) sit just under the 0.4 bar.

## Local results (kit checker, `node examples/reference/checker/pack/main.ts`)

| case | score | bar | result | picks | hits |
|---|---|---|---|---|---|
| ex1 | 1.000 | 1 | PASS | 1 | 1/1 |
| p01 (quiet) | 0.387 | 0.4 | fail | 2 | 1/2 |
| p02 (quiet) | 0.613 | 0.4 | PASS | 2 | 1/2 |
| p03 (quiet) | 0.469 | 0.4 | PASS | 2 | 1/3 |
| p04 (normal) | 0.509 | 0.4 | PASS | 5 | 2/5 |
| p05 (normal) | 0.553 | 0.4 | PASS | 5 | 2/4 |
| p06 (normal) | 0.381 | 0.4 | fail | 5 | 2/7 |
| p07 (viral) | 0.545 | 0.4 | PASS | 10 | 6/15 |
| p08 (viral) | 0.797 | 0.4 | PASS | 10 | 7/14 |
| p09 (viral) | 0.434 | 0.4 | PASS | 10 | 5/16 |
| p10 (none) | 1.000 | 0.4 | PASS | 0 | 0/0 |
| p11 (none) | 1.000 | 0.4 | PASS | 0 | 0/0 |
| p12 (none) | 1.000 | 0.4 | PASS | 0 | 0/0 |
| **TOTAL** | **sum 8.69** | | **11/13** | | |

- Deterministic: two runs of p07 byte-identical.
- Synthetic checks: quiet week — steady growers at 8%/day and 6%/day ranked
  [g1, g2]; viral week — steady grower picked, one-day spike game (100/day,
  one 5,000 day, back to 100) not picked; no-breakout week (all declining)
  → empty list. All exit 0.
- Edge cases: empty games / broken JSON / empty file → `{"ranked":[]}`,
  exit 0. No pick in any of the 13 cases has ≥ 25,000 visits.
- Runtime ~140–300 ms per case, far under the 2 s cap.
