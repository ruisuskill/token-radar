# Token Radar

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/ruisuskill/token-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/ruisuskill/token-radar/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Ranks pre-token protocols by implied launch value, from a sealed DefiLlama snapshot
(758 protocols, as of 2026-11-14). Built for the make.fun `token-radar-01` bounty:
[Build the best token launch radar](https://make.fun/bounty/token-radar-01).

## What it does

- Covers the full 40-protocol watchlist (TVL ≥ $50M, no token on record) and every
  other pre-token protocol the snapshot lets the radar rank — 191 scored rows in `board.json`.
  The audit accounts for all 758 filed protocols: 191 ranked, 128 in the training set,
  288 tokenised but without a market cap in the snapshot, and 151 excluded with a stated
  reason (exchanges, versioned pools, wrapped/bridged products, staking receipts) —
  191 + 128 + 288 + 151 = 758, each protocol counted once, so nothing is double-counted.
  (An earlier README said 154 excluded; that was an arithmetic slip — 42 + 11 + 51 + 47
  is 151.) The excluded stay out because none of the four kinds is a standalone protocol
  that could launch its own token, and the tokenised-but-unvalued protocols already have
  a token on record, so they are not pre-token either. The board stays at 191 honest
  rows rather than padding to a rounder number.
- **Implied value**: an OLS log-log regression of market cap on TVL, fit on the 128
  snapshot protocols that record both. Eight candidate terms were tested held-out
  four ways — walk-forward (older listings fit, newer ones tested), leave-one-out,
  ten-fold cross-validation on a fixed-seed shuffle, and split-half — and chosen by
  greedy forward selection on the leave-one-out error, starting from
  the slope. The slope survives (leave-one-out x1.10 vs flat); the other seven —
  per-category offsets, 7-day growth tilt, curvature, chain count, listing age,
  category tokenised share, recent-listing flag — do not, so radar-8 is a slope-only
  model. A placebo test (log-TVL shuffled with a fixed seed) lands on flat (x0.99),
  and three whole-fit alternatives (a trimmed refit, a fit on the board's own kinds
  only, and per-category slopes — a category with at least 10 training rows gets its
  own log-log slope, shrunk toward the global slope and re-centred on the category
  centroid) were tested held-out twice and not adopted, with the reasons printed on
  the board: the per-category slopes lose leave-one-out (2.12 vs the kept 2.11) and
  tie walk-forward (2.31 vs 2.31), so the slope stays single. The
  walk-forward test does not beat flat (x0.90) and the board says so: the value
  multiple drifts with listing cohort.
- **Proof, not assertion**: the dashboard re-derives every row's implied value in the
  browser from the fitted coefficients (dashboard/parity.js, the same formula as
  lib/model.ts) and prints the match count on the cover — 191 of 191 rows recompute
  identically — and the build fails if any row disagrees. A bootstrap stability
  check refits the kept model on 200 resampled training sets (fixed seed) and
  re-ranks the whole board each time; it finds the rank cannot move (the kept model
  is slope-only, so its rank is the TVL rank in every resample) while the value
  itself moves ±23% for the median row — both numbers are printed, not just the
  flattering one.
- **Honest intervals and rank ranges**: split-conformal 80% intervals from the
  training residuals, calibrated per kind where a kind has at least ten training
  rows (empirical coverage 81%, pooled interval factor x11.1). The ranges are
  wide because launched tokens really do land far from any line — the board prints
  the interval under every value. Within 3x of the real market cap: 44% of the
  training set (42% leave-one-out). Every row also carries a rank range: its lowest
  and highest rank across the eight fitted variants the board tested (the kept model
  plus each single-term addition). The top rows barely move; the middle of the board
  does.
- **Launch odds**: a logistic tokenisation curve fitted on the snapshot's own 758
  protocols (ln TVL, age with no token, category tokenised share); each row reports
  its 12-month conditional launch odds (median 23%). The clock's shape is printed
  too: for a median-size protocol the odds rise with age (6% at 6 months, 8% at 1
  year, 13% at 2 years, 26% at 4 years). Unlike the value model, the clock went
  untested until radar-7: now each of its three terms is tested held-out two ways —
  a time split (older listings fit, newer ones tested: AUC 0.75, Brier 0.19 against
  a base-rate 0.28) and five-fold out-of-fold predictions (AUC 0.79, Brier 0.19
  against 0.25) — and all three terms stay, the category share carrying the most
  signal. The out-of-fold predictions are calibrated by decile (mean absolute
  calibration error 0.026: the lowest band predicts 0.08 and observes 0.14, the
  highest predicts 0.92 and observes 0.92).
- **Farm verdicts**: every row gets FARM / THIN / SKIP from a netted expected value in
  dollars — implied value x 12-month odds x the farmer's share of supply (10% community
  pool, farmers together hold 5% of TVL), minus the plan's gas cost — plus the break-even
  deposit, the break-even community-pool share, and minimum viable capital. 75 FARM, 47 THIN, 69 SKIP. Each verdict is also
  priced per hour of active plan time, and at six fixed deposits ($100–$5,000), so the
  smallest deposit that turns a row FARM is visible, and a 2D farm matrix prices every
  deposit tier again at 5%, 10% and 20% pool shares. Every verdict is also stress-tested:
  re-priced under pessimistic assumptions (a 5% pool, farmers together holding 2.5% of
  TVL, gas doubled) and optimistic ones (a 20% pool, farmers holding 10% of TVL); 38 of
  the 75 FARM rows stay FARM under the pessimistic case — the robust FARM rows.
- **Nearest priced peers**: every row's detail view names its three nearest priced
  peers — the training-set protocols closest to it in log TVL — with each peer's TVL,
  actual market cap and the model's predicted market cap from the same fitted
  coefficients, so the model's local error is visible per row instead of only in
  aggregate. Across the board the peer predictions miss by a median absolute log
  error of 1.18 (about x3.26), printed on the cover.
- **Farm plans**: 9 concrete steps per row, each with a day (Day 1 through the hold
  day), a USD cost, an active time and a transaction count, and a gas-aware minimum
  viable capital (gas kept to roughly ≤8% of the position). The plan's total
  transaction count is shown next to its total cost and time in the detail view.
  The step count changed from 7 to 9 without moving any verdict: 75 FARM, 47 THIN,
  69 SKIP, 38 robust FARM — the same as radar-7, because the plan's gas bill and
  action count are unchanged.
- **Compare and CSV**: pin any two board rows to see them side by side (rank, value
  with interval, rank range, odds, verdict, $/hour, break-even deposit, robust
  verdict, first farm steps); pinning a third replaces the oldest pin. An Export CSV
  button downloads the whole board as CSV, generated in the browser with no network.

## Run

```
mkdir -p out
MAKEFUN_OUTPUT_DIR=out node main.ts --input snapshot.json
```

Node 22+, standard library only. The run is deterministic: two runs on the same
snapshot produce byte-identical output. It writes `board.json`, `data.js`,
`dashboard/`, `screenshots/` and `dossier.json` to the output directory.

## Layout

- `main.ts` — entry point; reads the snapshot, writes the outputs.
- `lib/model.ts` — the radar-8 model (validated regression, per-kind conformal intervals, rank
  ranges, bootstrap stability, fitted launch clock with held-out validation and calibration,
  farm verdicts with $/hour, deposit tiers, break-even pool share, a 2D farm matrix and a
  pessimistic/optimistic stress test, audit, nearest priced peers, per-category-slopes test,
  9-step farm plans with day, cost, time and transactions).
- `dashboard/` — static board: sortable, searchable, category and watchlist
  filters, per-protocol detail drawer with nearest priced peers, pin-to-compare and
  CSV export. Renders with no network. `parity.js`
  re-derives every row's implied value in the browser; `scripts/parity-check.mjs`
  runs the same check at build time and fails the build on any mismatch.
- `vendor/makefun-board.ts` — board/dossier helpers from the competition kit.
- `screenshots/` — the board, a protocol detail view, and a filtered view.

MIT licensed (see `LICENSE`).
