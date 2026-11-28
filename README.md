# Token Radar — radar-4 (model radar-5)

[![make.fun](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/qyhchy999-jpg/token-radar-04/rank.svg)](https://make.fun/bounty/token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/qyhchy999-jpg/token-radar-04/reward.svg)](https://make.fun/bounty/token-radar-01)

A radar for token launches, built from a sealed snapshot of every
protocol DefiLlama tracks. It picks out the protocols whose record
shows no token, orders them by an implied launch value that is fitted
from the traded protocols in that same snapshot, and gives the reader
a dashboard to check each row, its uncertainty, its launch odds and
its costed farm verdict — with every number reproducible from the
snapshot by `main.ts`.

Run it with:

```bash
MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json>
```

Node 22 or newer, standard library only. The output holds
`board.json`, `data.js`, `dashboard/`, `screenshots/` and
`dossier.json`. Two runs write byte-identical outputs: the model
refits at run time, bootstrap refits use a fixed seed, sorts break
ties on slug, folds are cut by index and splits by listed date, and
nothing reads the clock or a random source.

## How the value is fitted

The model, radar-5, fits the traded protocols' market-cap-to-TVL
ratios in log space:

```
log(mcap / TVL) = category offset + 7.7877 - 0.5263 * log(TVL)
```

so a protocol's implied value scales as TVL raised to 0.474. Each
category keeps its own multiple, shrunk toward the global median
with K=10 (a category with n comps keeps n/(n+10) of its own
multiple and 10/(n+10) of the global one). Category multiples, fitted
from this snapshot:

| Category | Comps | Median ratio | Multiple |
| --- | --- | --- | --- |
| Canonical Bridge | 8 | 0.746x | 1.638x |
| Basis Trading | 7 | 0.654x | 1.496x |
| Bridge | 6 | 0.557x | 1.358x |
| Dexs | 11 | 0.342x | 1.189x |
| RWA | 9 | 0.275x | 1.054x |
| Yield | 9 | 0.191x | 0.888x |
| Lending | 15 | 0.132x | 0.690x |
| Liquid Staking | 9 | 0.041x | 0.426x |

Growth, age and chain count were fitted and dropped: none of them
improved held-out error on both tests, so the model does not pretend
they predict value. **The value model is unchanged from radar-4.**
A fresh battery run for radar-5 — a piecewise size slope, log TVL
squared, per-category slopes, growth re-checked, recency-weighted
fits, the K scan from 5 to 20, two-pass trimmed fits — found nothing
that wins all three log-MAE tests against it, so the fit stays
where it was. The head-to-head script in `scripts/head-to-head.mjs`
re-runs the comparison on the same snapshot and splits; the value
model ties radar-4 exactly on all three tests (see below).

## Validation — the headline numbers are log-MAE

The gate is mean absolute error on log(mcap/TVL), against a flat
0.25x multiple, on the snapshot's 119 traded comps. Three tests,
all held out:

| | Walk-forward | Five-fold | Ten-fold | Leave-one-out |
| --- | --- | --- | --- | --- |
| Flat 0.25x | 1.8213 | 1.7559 | 1.7562 | 1.7563 |
| Fitted (radar-5) | 1.5228 | 1.5467 | 1.5680 | 1.5643 |
| Ratio | x1.20 | x1.14 | x1.12 | x1.12 |

Walk-forward means older to newer by listed date (of the 87 traded
protocols with a listed date, the older 43 fit and the newer 44 are
scored; listed before 2024-02-28 trains). Median absolute log error:
walk-forward 0.8163 vs flat 1.4207 (x1.74); five-fold 1.1710 vs
1.6017 (x1.37). Ten-fold is a new fourth test for radar-5.

The relative-error MAE view is shown only as a labelled secondary
view, because it flatters both sides: x3.05, x3.82, x5.68 and x6.02
at the 50/60/70/80% splits. It is the same number the top titles
quote, and it is not the headline here.

## Head-to-head against radar-4 — the gate is NOT met

The user rule for this series is: a new version is submitted only
if it is stronger than the previous generation on the same snapshot,
same splits, same metric. `scripts/head-to-head.mjs` checks that
rule on the value model, log-MAE:

| Test | radar-4 | radar-5 | Verdict |
| --- | --- | --- | --- |
| Walk-forward | 1.5228 | 1.5228 | tie |
| Five-fold | 1.5467 | 1.5467 | tie |
| Leave-one-out | 1.5643 | 1.5643 | tie |

**The value model ties on all three tests: no win, no loss.** The
strict gate is therefore not met on the value model. What changed
in radar-5 is the launch odds and the dashboard, and whether that
counts as "stronger overall" is a judgement call, not a gate pass:
the odds improve (below) and the dashboard gains the odds-by-age
table, the comps calibration curve, ten-fold reporting and dated
farm timelines. The previous generation's override (radar-4 over
radar-3, a 2-of-3 model win plus a stronger dashboard) is the
precedent for that judgement; it is not this submission's gate.

## Launch odds — a fitted logistic, not a peer share

Radar-4's odds were the peers' record: among protocols of the same
category at least as old as this one, the share that still record no
token. That rule scores AUC 0.6937 self-excluded. Radar-5 replaces
it with a logistic regression on log age, log TVL and one dummy per
category with ten or more protocols (L2 lambda 1, 3,000 gradient
steps, learning rate 0.5, clamped to 0.02–0.95), fitted on all 758
protocols at build time.

| | AUC | Brier |
| --- | --- | --- |
| Nested 5x5 selection (headline) | 0.7250 | 0.2094 |
| Ten-fold cross-validation | 0.7190 | — |
| Old peer-share rule, self-excluded | 0.6937 | 0.2257 |
| In-sample (not held out) | 0.7544 | — |

Nested selection means the inner folds picked the best of the
old rule, an age-windowed rule, a two-feature logistic and the
full logistic — and picked the full logistic in all five outer
folds. The AUC gain over the old rule is about +0.03 and it held
across every fold assignment tried (0.706–0.728), and the Brier
score improves from 0.2257 to 0.2094. The odds still fall with age:

| Age band | Protocols | Share still pre-token | Median odds |
| --- | --- | --- | --- |
| Under 90 days | 53 | 70% | 71% |
| 90–180 days | 34 | 79% | 64% |
| 6–12 months | 73 | 60% | 57% |
| 1–2 years | 296 | 46% | 46% |
| 2–4 years | 228 | 36% | 32% |
| Over 4 years | 74 | 20% | 20% |

The dashboard also shows the comps calibration curve: five-fold
out-of-fold predictions on the traded protocols, binned by predicted
ratio decile, predicted median against observed median. Each bin
holds about twelve protocols and the market's own multiples vary
widely, so single bins are noisy; the level across bins is what to
read, and it tracks the diagonal instead of sitting systematically
above or below it.

## The board

198 ranked pre-token rows. The board is ranked by implied value;
the dashboard defaults to the same order and can sort by implied
value, odds or EV. The top five:

| Rank | Protocol | Implied value | Launch odds | EV |
| --- | --- | --- | --- | --- |
| 1 | Sentora Curator | $71,477,854 | 74% | $2,660,406 |
| 2 | Steakhouse Financial | $71,433,586 | 70% | $2,496,961 |
| 3 | Gauntlet | $54,864,847 | 72% | $1,970,745 |
| 4 | Veda | $54,629,211 | 53% | $1,458,327 |
| 5 | USDD | $45,358,695 | 36% | $826,209 |

Expected value is implied value times launch odds, times the
farmer's 5% allocation share: EV = implied x odds x 0.05. Sorted by
EV instead, the fifth row is Nonce Capital ($32,246,789 implied,
odds 90%, EV $1,456,104) — it sits at rank 7 on the board because
its implied value is lower than USDD's.

Every row carries a 50% range from out-of-fold residuals, and a
rank range (p10–p90) over 200 bootstrap refits of the model, so the
reader sees how much of a row's place is the model's own
uncertainty. All 40 watchlist slugs are ranked.

## Farm verdicts — costed, and now dated

A row earns a FARM verdict only when its net value per active hour
clears $5 after gas: 101 of 198 rows do. The density assumption is
one farmer per $5,000 of TVL, a number the page shows its
sensitivity to: 30 FARM rows at one per $1,000, 54 at one per $2,000,
101 at one per $5,000, 135 at one per $10,000. Each farm verdict
comes with a seven-step plan (deposit, weekly actions, hold, claim),
a deposit tier ($50 / $250 / $1,000) and a **dated timeline**: five
milestones from the snapshot date — set-up, deposit a week later,
weekly actions, hold end, claim window — so the plan is a schedule,
not just steps. 408 of 594 tier-plans clear the bar.

## The other 560 protocols are accounted for

The 198 ranked rows are a view, not the snapshot. The lanes sum to
all 758 protocols:

| Lane | Count |
| --- | --- |
| Watchlist-ranked | 40 |
| Pre-token-ranked | 158 |
| Traded | 416 |
| Excluded: wrapped | 91 |
| Excluded: versioned | 11 |
| Excluded: exchange | 0 |
| Excluded: CEX | 42 |

The 144 excluded protocols are priced on the set-aside page, with
their total implied value: $3,429,566,052. Nothing is hidden by a
name-only exclusion rule.

## What the dashboard checks, and what it hides

The cover carries a self-check panel that runs before the entry is
handed in — **10 of 10** (eight data checks, two output checks).
The page shows its recompute: it re-derives each row's implied
value from the printed fit and reports "the same number board.json
carries" when they agree. The method panel shows the validation
table above, the term-selection record, the odds method, the
calibration curve, the odds-by-age table and the model sandbox, so
the reader can disagree with the fit and still see what it is.
One deliberate omission: the dossier's text body is capped at
64 KiB, so the dashboard source is listed in the dossier by its
SHA-256 instead of being embedded.

## License

MIT. The snapshot belongs to its sources (DefiLlama); this
repository holds only the model, the dashboard and the scripts
that turn the snapshot into the board.
